"""Intake API v1 (Flask): batches of phone videos, resumable chunk uploads, submit to `analyze`.

Guard on every request (before_request): the Host must be a loopback host on this port or, when remote mode is on, a
configured remote host whose request carries an allowed Tailscale-User-Login (403); every route except GET /v1/health
needs a valid, unrevoked device token (401) whose scope the route allows (403 "scope": phones hold "intake", headsets
"headset"; classes.py). No cookies, no CORS headers, Cache-Control: no-store.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from ..pipeline import local_jobs, paths, takes
from ..pipeline import probe as pprobe
from ..pipeline.util import TAKE_RE
from . import API_VERSION, CHUNK_BYTES, DEFAULT_PORT, launcher as launcher_mod
from . import classes as classes_mod
from . import probe as iprobe
from .auth import Audit, Devices, RateLimit, Settings, loopback_hosts, remote_host_match
from .store import ID_RE, MAX_FILES, MAX_TOTAL, SCHEMA, Store, ext_of, kind_of, read_json, safe_stem, \
    write_json_atomic

MAX_BODY = 9 << 20
RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
SHA_RE = re.compile(r"^[0-9a-fA-F]{64}$")
RECEIVED_VIA = ("quickshare", "share", "picker", "hotspot")
IDLE_S = 3600.0
PUT_RESERVE_BYTES = 256 << 20   # PUT answers 507 before the disk drops below this
META_KEYS = ("mtime", "duration_s", "width", "height", "fps", "rotation", "codec", "creation_time", "received_via")
SUBMITTED = ("submitted", "running", "done", "failed")
AUDITED_GET = ("/v1/headset/", "/v1/headsets", "/v1/classes")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details or {}


class Intake:
    """Server state: the store, devices, settings, upload jobs on the monitor, the sha256 streams."""

    def __init__(self, root: Path | None, probe_fn, launcher, port: int):
        self.store = Store(root)
        self.root = self.store.root
        self.devices = Devices(self.root)
        self.settings = Settings(self.root)
        self.audit = Audit(self.root)
        self.rate = RateLimit()
        self.probe_fn = probe_fn or iprobe.probe
        self.launcher = launcher or launcher_mod.detached
        self.port = port
        self.jobs: dict[str, dict] = {}            # batch_id -> {job, last_write, last_activity}
        self.jobs_lock = threading.Lock()
        self.create_lock = threading.Lock()   # serialises the disk-space reservation in POST /v1/batches
        self.hashers: dict[tuple[str, str], tuple[int, object]] = {}
        self.stop = threading.Event()

    # ------------------------------------------------------------------ monitor visibility (local_jobs)
    def upload_job(self, doc: dict, received: int) -> None:
        b = doc["batch_id"]
        now = time.time()
        with self.jobs_lock:
            ent = self.jobs.get(b)
            if ent is None:
                label = f"phone upload {doc.get('label') or b}"
                j = local_jobs.Job(label, take=None, total=round(doc["bytes"] / 1e6, 1), unit="MB")
                ent = self.jobs[b] = {"job": j, "last_write": 0.0, "last_activity": now}
                doc["upload_job_id"] = j.id
            ent["last_activity"] = now
            if now - ent["last_write"] >= 1.0:
                ent["last_write"] = now
                ent["job"].update(done=round(received / 1e6, 1), phase=f"{doc.get('device') or 'phone'} uploading")

    def end_upload_job(self, b: str, state: str, received: int | None = None) -> None:
        with self.jobs_lock:
            ent = self.jobs.pop(b, None)
        if ent:
            if received is not None:
                ent["job"].update(done=round(received / 1e6, 1))
            ent["job"].end(state)

    def reap(self, now: float | None = None) -> list[str]:
        """End the upload jobs idle for an hour as failed (the batch stays resumable)."""
        now = time.time() if now is None else now
        with self.jobs_lock:
            idle = [b for b, e in self.jobs.items() if now - e["last_activity"] >= IDLE_S]
        for b in idle:
            self.end_upload_job(b, "failed")
        return idle

    def _reaper(self) -> None:
        while not self.stop.wait(60.0):
            try:
                self.reap()
            except Exception:  # noqa: BLE001 - the reaper never dies
                pass


# ---------------------------------------------------------------------------------------------- helpers

def _file_status(st: Store, doc: dict, fr: dict) -> dict:
    return {"received": st.received(doc, fr), "size": int(fr["size"]), "done": bool(fr.get("done")),
            "verified": bool(fr.get("verified"))}


def _file_out(st: Store, doc: dict, fr: dict) -> dict:
    return {"file_id": fr["file_id"], "idx": fr["idx"], "stored_as": fr["stored_as"], "name": fr["name"],
            **_file_status(st, doc, fr)}


def _find_file(doc: dict, f: str) -> dict:
    for fr in doc["files"]:
        if fr["file_id"] == f:
            return fr
    raise ApiError(404, "not_found", "no such file in this batch")


def _num(v, typ=(int, float)):
    return isinstance(v, typ) and not isinstance(v, bool)


def _validate_create(d: dict) -> tuple[list[dict], list[dict]]:
    problems: list[dict] = []

    def bad(field, msg):
        problems.append({"field": field, "message": msg})

    if not ID_RE.match(str(d.get("batch_id") or "")):
        bad("batch_id", "8-64 characters of [A-Za-z0-9_-]")
    files = d.get("files")
    if not isinstance(files, list) or not files:
        bad("files", "at least one file")
        return problems, []
    if len(files) > MAX_FILES:
        bad("files", f"at most {MAX_FILES} files")
    out, seen, n_video, n_audio, total = [], set(), 0, 0, 0
    for i, f in enumerate(files):
        p = f"files[{i}]"
        if not isinstance(f, dict):
            bad(p, "an object")
            continue
        fid = str(f.get("file_id") or "")
        if not ID_RE.match(fid):
            bad(f"{p}.file_id", "8-64 characters of [A-Za-z0-9_-]")
        elif fid in seen:
            bad(f"{p}.file_id", "used twice")
        seen.add(fid)
        name = str(f.get("name") or "")
        ext = ext_of(name)
        kind = kind_of(ext)
        if not name or kind is None:
            bad(f"{p}.name", f"a video ({', '.join(takes.VIDEO_EXT)}) or audio ({', '.join(takes.AUDIO_EXT)}) file")
        size = f.get("size")
        if not _num(size, int) or size <= 0:
            bad(f"{p}.size", "a positive integer")
            size = 0
        total += size
        if not SHA_RE.match(str(f.get("sha256") or "")):
            bad(f"{p}.sha256", "64 hex characters")
        rv = f.get("received_via")
        if rv is not None and rv not in RECEIVED_VIA:
            bad(f"{p}.received_via", " | ".join(RECEIVED_VIA))
        if kind == "video":
            n_video += 1
            stored, idx = f"{n_video:02d}_{safe_stem(name)}{ext}", n_video
        elif kind == "audio":
            n_audio += 1
            stored, idx = f"song{ext}", 0
        else:
            continue
        out.append({"file_id": fid, "idx": idx, "name": name[:200], "stored_as": stored, "kind": kind,
                    "size": size, "sha256": str(f.get("sha256") or "").lower(), "received": 0, "done": False,
                    "verified": False, "meta": {k: f.get(k) for k in META_KEYS if f.get(k) is not None}})
    if n_audio > 1:
        bad("files", "at most one audio file (the song)")
    if files and n_video == 0 and not problems:
        bad("files", "at least one video")
    if total > MAX_TOTAL:
        bad("files", f"total over {MAX_TOTAL >> 30} GiB")
    return problems, out


def _signature(files: list[dict]) -> list[tuple]:
    return [(f["file_id"], f["name"], int(f["size"]), f["sha256"].lower()) for f in files]


def _summary(st: Store, doc: dict) -> dict:
    return {k: doc.get(k) for k in ("batch_id", "label", "state", "take", "job_id", "analysis_run", "bytes",
                                    "received", "created", "updated")}


def _analysis_for(take: str | None, since: float = 0.0) -> dict | None:
    if not take:
        return None
    from ..pipeline import analyze
    for d in analyze.list_runs(60):
        if d.get("take") == take and float(d.get("created") or 0) >= since - 120:
            return d
    return None


def _refresh_state(st: Store, doc: dict) -> dict:
    """submitted -> running -> done | failed, from the analysis run (newest of the take) or the local_jobs record."""
    if doc.get("state") not in SUBMITTED or not doc.get("take"):
        return doc
    sub = read_json(st.bdir(doc["batch_id"]) / "submit.json", {}) or {}
    if not doc.get("job_id") and sub.get("launched"):
        doc["job_id"] = launcher_mod.find_job(doc["take"], float(sub.get("launched_at") or 0), wait_s=0)
    run = _analysis_for(doc["take"], float(sub.get("launched_at") or 0))
    job = launcher_mod.job_record(doc.get("job_id"))
    new = doc["state"]
    if run:
        doc["analysis_run"] = run.get("run")
        s = run.get("status")
        new = "done" if s == "done" else "failed" if s in ("failed", "cancelled") else "running"
    elif job:
        js = job.get("state")
        new = "running" if js == "running" else "failed" if js in ("failed", "lost") else \
            "done" if js == "ok" else new
    doc["state"] = new
    return doc


# ---------------------------------------------------------------------------------------------- app factory

def create_app(root: Path | None = None, probe_fn=None, launcher=None, port: int = DEFAULT_PORT,
               reaper: bool = True):
    from flask import Flask, Response, g, request

    app = Flask("dancecap-intake", static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY
    I = Intake(root, probe_fn, launcher, port)
    app.intake = I
    st = I.store
    if reaper:
        threading.Thread(target=I._reaper, name="intake-reaper", daemon=True).start()

    def ok(obj, status: int = 200):
        return Response(json.dumps(obj, ensure_ascii=False, default=str), status=status, mimetype="application/json")

    def body() -> dict:
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            raise ApiError(400, "bad_request", "a JSON object body is expected")
        return d

    def blk(b: str):
        """st.lock(b) for an id from the URL: an invalid id is a 404 and never gets a lock entry."""
        if not ID_RE.match(b or ""):
            raise ApiError(404, "not_found", "no such batch")
        return st.lock(b)

    def load(b: str) -> dict:
        if not ID_RE.match(b or ""):
            raise ApiError(404, "not_found", "no such batch")
        doc = st.load(b)
        if doc is None:
            raise ApiError(404, "not_found", "no such batch")
        return doc

    @app.errorhandler(ApiError)
    def _api_err(e: ApiError):
        return ok({"error": {"code": e.code, "message": e.message, "details": e.details}}, e.status)

    @app.errorhandler(Exception)
    def _err(e):
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            code = e.code or 500
            name = {404: "not_found", 405: "method_not_allowed", 413: "too_large"}.get(code, "bad_request")
            return ok({"error": {"code": name, "message": e.description or e.name, "details": {}}}, code)
        import traceback
        traceback.print_exc()
        return ok({"error": {"code": "internal", "message": f"{type(e).__name__}", "details": {}}}, 500)

    @app.before_request
    def guard():
        g.device = None
        host = (request.host or "").lower()
        if host not in loopback_hosts(I.port):
            rem = I.settings.remote()
            if not rem["enabled"] or not remote_host_match(host, rem["hosts"]):
                raise ApiError(403, "forbidden", "host not allowed")
            login = (request.headers.get("Tailscale-User-Login") or "").strip()
            if not login or login not in rem["allowed_logins"]:
                raise ApiError(403, "forbidden", "Tailscale login not allowed")
        if request.path == "/v1/health" and request.method in ("GET", "HEAD"):
            return None
        auth = request.headers.get("Authorization") or ""
        token = auth[7:].strip() if auth[:7].lower() == "bearer " else None
        dev = I.devices.check(token)
        if not dev:
            raise ApiError(401, "unauthorized", "missing, wrong or revoked device token")
        g.device = dev
        # scopes (docs/REMOTE_AND_HEADSET.md 11): a route declares its scope with classes.scoped(); every other
        # route needs "intake" (phones), so a headset token can only reach the headset routes and whoami
        view = app.view_functions.get(request.endpoint) if request.endpoint else None
        if view is not None:
            need = getattr(view, "_hm_scope", "intake")
            if need != "any" and need not in I.devices.scopes(dev):
                raise ApiError(403, "scope", f"this token does not have the {need!r} scope")
        I.devices.touch(dev)
        return None

    @app.after_request
    def headers(resp):
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers.pop("Access-Control-Allow-Origin", None)
        resp.headers.pop("Set-Cookie", None)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            n = int(getattr(g, "nbytes", 0) or 0) if request.method == "PUT" else int(request.content_length or 0)
            I.audit.write(request.method, request.path, getattr(g, "device", None), resp.status_code, n)
        elif request.path.startswith(AUDITED_GET):   # who read which class: every class/headset read is logged
            n = int(getattr(g, "nbytes", 0) or 0)
            I.audit.write(request.method, request.path, getattr(g, "device", None), resp.status_code, n)
        return resp

    # ------------------------------------------------------------------ system
    @app.get("/v1/health")
    def health():
        return ok({"ok": True, "version": API_VERSION, "chunk_bytes": CHUNK_BYTES, "server_time": time.time()})

    @app.get("/v1/whoami")
    @classes_mod.scoped("any")
    def whoami():
        return ok({"device": g.device, "scopes": I.devices.scopes(g.device)})

    # ------------------------------------------------------------------ batches
    @app.post("/v1/batches")
    def create():
        d = body()
        problems, files = _validate_create(d)
        if problems:
            raise ApiError(422, "invalid", "the batch is not valid", {"problems": problems})
        b = d["batch_id"]
        with blk(b):
            doc = st.load(b)
            if doc is not None:
                if _signature(doc["files"]) != _signature(files):
                    raise ApiError(409, "batch_conflict", "this batch id exists with other files")
                return ok({"batch_id": b, "chunk_bytes": CHUNK_BYTES,
                           "files": [_file_out(st, doc, fr) for fr in doc["files"]]}, 200)
            # count the disk other open batches were already promised, so several batches that each fit
            # cannot together fill the disk (the creates are serialised so two cannot both see the same space)
            total = sum(f["size"] for f in files)
            with I.create_lock:
                pending = st.outstanding_bytes(exclude=b)
                free = st.free_bytes()
                if free < 1.2 * (total + pending):
                    raise ApiError(507, "insufficient_storage", "not enough free disk on the PC",
                                   {"free": free, "needed": int(1.2 * (total + pending)), "pending": pending})
                return _create_new(b, d, files)

    def _create_new(b: str, d: dict, files: list[dict]):
        now = time.time()
        doc = {"schema": SCHEMA, "batch_id": b, "label": str(d.get("label") or "")[:120],
               "device": str(d.get("device") or g.device)[:64], "paired_device": g.device, "created": now,
               "state": "uploading", "take": None, "job_id": None, "upload_job_id": None, "analysis_run": None,
               "warnings": [], "files": files}
        (st.media_dir(b) / ".parts").mkdir(parents=True, exist_ok=True)
        (st.bdir(b) / "probe").mkdir(parents=True, exist_ok=True)
        st.save(doc)
        I.upload_job(doc, 0)
        st.save(doc)
        return ok({"batch_id": b, "chunk_bytes": CHUNK_BYTES,
                   "files": [_file_out(st, doc, fr) for fr in doc["files"]]}, 201)

    @app.get("/v1/batches")
    def listing():
        try:
            lim = max(1, min(200, int(request.args.get("limit", 50))))
        except ValueError:
            lim = 50
        out = []
        for doc in st.all()[:lim]:
            with st.lock(doc["batch_id"]):
                doc = _refresh_state(st, doc)
            out.append(_summary(st, doc))
        return ok({"batches": out})

    @app.get("/v1/batches/<b>")
    def batch_get(b):
        doc = load(b)
        with blk(b):
            doc = _refresh_state(st, load(b))
            if doc.get("state") in SUBMITTED:
                st.save(doc)
        out = _summary(st, doc)
        out["files"] = [_file_out(st, doc, fr) for fr in doc["files"]]
        out["warnings"] = doc.get("warnings") or []
        jr = launcher_mod.job_record(doc.get("job_id") or doc.get("upload_job_id"))
        out["job"] = {k: jr.get(k) for k in ("id", "label", "state", "phase", "last_line", "done", "total", "unit")} \
            if jr else None
        out["monitor_route"] = f"#/analysis/{doc['analysis_run']}" if doc.get("analysis_run") else None
        return ok(out)

    @app.delete("/v1/batches/<b>")
    def batch_delete(b):
        with blk(b):
            doc = load(b)
            if doc.get("state") not in ("uploading", "complete"):
                raise ApiError(409, "submitted", "a take references these files: delete it on the PC")
            I.end_upload_job(b, "failed")
            st.remove(b)
            for k in [k for k in I.hashers if k[0] == b]:
                I.hashers.pop(k, None)
        return ok({"deleted": True})

    # ------------------------------------------------------------------ files
    @app.get("/v1/batches/<b>/files/<f>")
    def file_get(b, f):
        doc = load(b)
        return ok(_file_status(st, doc, _find_file(doc, f)))

    @app.put("/v1/batches/<b>/files/<f>")
    def file_put(b, f):
        if not I.rate.take(g.device):
            raise ApiError(429, "rate_limited", "too many chunk uploads: slow down", {"retry_after_s": 1})
        data = request.get_data(cache=False)
        g.nbytes = len(data)
        with blk(b):
            doc = load(b)
            fr = _find_file(doc, f)
            received = st.received(doc, fr)
            m = RANGE_RE.match(request.headers.get("Content-Range") or "")
            if not m:
                raise ApiError(416, "bad_range", "Content-Range: bytes <start>-<end>/<size> is required")
            start, end, size = (int(x) for x in m.groups())
            if size != int(fr["size"]):
                raise ApiError(416, "bad_range", f"size {size} != the declared {fr['size']}")
            if fr.get("done") or start != received:
                raise ApiError(409, "offset_mismatch", f"resume from {received}", {"received": received})
            if end >= size or end < start or len(data) != end - start + 1:
                raise ApiError(416, "bad_range", "the range is out of bounds or does not match the body length")
            if len(data) > CHUNK_BYTES:
                raise ApiError(413, "too_large", f"a chunk is at most {CHUNK_BYTES} bytes")
            part = st.part_path(b, f)
            part.parent.mkdir(parents=True, exist_ok=True)
            key = (b, f)
            off, hasher = I.hashers.get(key, (-1, None))
            if hasher is None or off != start:   # rebuild the stream from disk (a restart, a resync)
                hasher = hashlib.sha256()
                if start:
                    with open(part, "rb") as pf:
                        remaining = start
                        while remaining:
                            buf = pf.read(min(1 << 20, remaining))
                            if not buf:
                                break
                            hasher.update(buf)
                            remaining -= len(buf)
            free = st.free_bytes()
            if free < len(data) + PUT_RESERVE_BYTES:
                raise ApiError(507, "insufficient_storage", "the PC's disk is full: free space and resume",
                               {"free": free, "received": start})
            try:
                with open(part, "ab") as pf:
                    pf.write(data)
                    pf.flush()
                    os.fsync(pf.fileno())
            except OSError as e:
                if e.errno not in (errno.ENOSPC, errno.EDQUOT):
                    raise
                with open(part, "ab") as pf:   # drop the partial chunk so the resume offset stays `start`
                    pf.truncate(start)
                I.hashers.pop(key, None)
                raise ApiError(507, "insufficient_storage", "the PC's disk is full: free space and resume",
                               {"free": st.free_bytes(), "received": start})
            hasher.update(data)
            received = end + 1
            I.hashers[key] = (received, hasher)
            fr["received"] = received
            if received < size:
                I.upload_job(doc, sum(st.received(doc, x) for x in doc["files"]))
                st.save(doc)
                return ok({"received": received, "done": False, "verified": False})
            I.hashers.pop(key, None)
            if hasher.hexdigest() != fr["sha256"]:
                part.unlink(missing_ok=True)
                fr["received"] = 0
                st.save(doc)
                raise ApiError(422, "sha256_mismatch", "the file's sha256 does not match: upload it again from 0",
                               {"received": 0})
            dest = st.media_dir(b) / fr["stored_as"]
            os.replace(part, dest)
            fr.update(done=True, verified=True, received=size)
            try:
                pr = I.probe_fn(dest)
            except Exception as e:  # noqa: BLE001 - a file ffprobe cannot read is reported by complete
                pr = {"error": str(e)[:300], "problems": ["cannot read the file"]}
            write_json_atomic(st.probe_path(b, f), pr)
            I.upload_job(doc, sum(st.received(doc, x) for x in doc["files"]))
            st.save(doc)
            return ok({"received": size, "done": True, "verified": True})

    # ------------------------------------------------------------------ complete
    @app.post("/v1/batches/<b>/complete")
    def complete(b):
        with blk(b):
            doc = load(b)
            missing = [fr["file_id"] for fr in doc["files"] if not fr.get("verified")]
            if missing:
                raise ApiError(409, "incomplete", "files are not all uploaded and verified", {"missing": missing})
            videos = [fr for fr in doc["files"] if fr["kind"] == "video"]
            files, warnings = [], []
            for fr in doc["files"]:
                pr = read_json(st.probe_path(b, fr["file_id"]), {}) or {}
                tag = f"{fr['stored_as']} ({fr['name']})"
                if fr["kind"] == "video":
                    hard = pprobe.check_video(pr) if not pr.get("error") else ["cannot read the video"]
                    okf = not [h for h in hard if not h.startswith("too short")] and not pr.get("error")
                    if not pr.get("audio"):
                        warnings.append(f"{tag}: no audio track" + (
                            ": it will be excluded from the audio clocks (2+ cameras)" if len(videos) >= 2 else ""))
                    if (pr.get("duration_s") or 0) < 5.0:
                        warnings.append(f"{tag}: under 5 s ({pr.get('duration_s') or 0:.1f} s): too short to analyse")
                        okf = False
                    meta = fr.get("meta") or {}
                    differs = (meta.get("width") and pr.get("width") and
                               {meta.get("width"), meta.get("height")} != {pr.get("width"), pr.get("height")})
                    if pr.get("reencoded_hint") or differs:
                        warnings.append(f"{tag}: possibly re-encoded (encoder {pr.get('encoder') or '?'}"
                                        f"{', size differs from the phone' if differs else ''}): send the original "
                                        "with Quick Share or AirDrop if you can")
                else:
                    okf = bool(pr.get("audio")) and not pr.get("error")
                    if not okf:
                        warnings.append(f"{tag}: the song has no readable audio")
                files.append({"file_id": fr["file_id"], "idx": fr["idx"], "ok": bool(okf), "codec":
                              pr.get("codec") or pr.get("audio_codec"), "fps": pr.get("fps"),
                              "has_audio": bool(pr.get("audio")), "duration_s": pr.get("duration_s"),
                              "width": pr.get("width"), "height": pr.get("height"), "model": pr.get("model"),
                              "creation_time": pr.get("creation_time")})
            if doc["state"] == "uploading":
                doc["state"] = "complete"
                doc["completed"] = time.time()
            doc["warnings"] = warnings
            doc["complete"] = {"files": files, "warnings": warnings}
            I.end_upload_job(b, "ok", doc["bytes"])
            st.save(doc)
            return ok({"files": files, "warnings": warnings})

    # ------------------------------------------------------------------ submit
    @app.post("/v1/batches/<b>/submit")
    def submit(b):
        d = body()
        with blk(b):
            doc = load(b)
            subp = st.bdir(b) / "submit.json"
            if doc["state"] in SUBMITTED:
                prev = read_json(subp, {}) or {}
                if prev.get("answer"):
                    return ok(prev["answer"], 202)
            if doc["state"] != "complete":
                raise ApiError(409, "incomplete", "complete the batch first (POST .../complete)")
            take = str(d.get("take") or "").strip()
            problems = []
            if not TAKE_RE.match(take):
                raise ApiError(422, "invalid", "bad take name", {"problems": [
                    {"field": "take", "message": "lowercase letters, digits and _ (1-48, starting with a letter or "
                                                 "digit)"}]})
            spec, spec_problems, confirmed = _spec_from(d)
            problems += spec_problems
            if problems:
                raise ApiError(422, "invalid", "the submission is not valid", {"problems": problems})
            with st.submit_lock:
                if paths.take_toml(take).exists():
                    raise ApiError(409, "take_exists", f"takes/{take}.toml already exists: pick another take name")
                for other in st.all():
                    if other["batch_id"] != b and other.get("take") == take:
                        raise ApiError(409, "take_in_use", f"take {take} is used by batch {other['batch_id']}")
                media = st.media_dir(b).resolve()
                vids, snd = [], None
                for fr in doc["files"]:
                    pr = read_json(st.probe_path(b, fr["file_id"]), None)
                    item = {"path": str(media / fr["stored_as"])}
                    if isinstance(pr, dict) and not pr.get("error"):
                        item["probe"] = pr
                    if fr["kind"] == "video":
                        vids.append({"cam": f"{fr['idx']:02d}", **item})
                    else:
                        snd = item
                req = {"take": take, "source_mode": "reference", "videos": vids, **spec}
                if snd:
                    req["soundtrack"] = snd
                from ..pipeline import intake
                try:
                    res = intake.create(req, dry_run=True, probe_fn=I.probe_fn)
                except intake.IntakeError as e:
                    raise ApiError(422, "invalid", "the take is not valid", {"problems": e.problems})
                spec_path = st.bdir(b) / "spec.json"
                write_json_atomic(spec_path, spec)
                argv = launcher_mod.build_argv(take, media, spec_path.resolve(),
                                               speech=bool((d.get("options") or {}).get("speech")))
                doc["take"] = take
                doc["state"] = "submitted"
                st.save(doc)
            t0 = time.time()
            try:
                started = I.launcher(argv, launcher_mod.cwd(), st.bdir(b) / "submit.log") or {}
            except Exception as e:  # noqa: BLE001 - nothing started: the batch can be submitted again
                doc["state"], doc["take"] = "complete", None
                st.save(doc)
                raise ApiError(500, "launch_failed", f"could not start the analysis: {type(e).__name__}: {e}"[:300])
            job_id = started.get("job_id")
            if started.get("launched") and not job_id:
                job_id = launcher_mod.find_job(take, t0, wait_s=10.0)
            answer = {"take": take, "job_id": job_id, "state": "submitted", "warnings": res.get("warnings") or []}
            write_json_atomic(subp, {"confirmed_by": confirmed.get("confirmed_by"),
                                     "confirmed_at": confirmed.get("confirmed_at"), "device": g.device,
                                     "argv": argv, "launched": bool(started.get("launched")), "launched_at": t0,
                                     "pid": started.get("pid"), "job_id": job_id, "answer": answer})
            doc["job_id"] = job_id
            doc["submitted"] = t0
            st.save(doc)
            return ok(answer, 202)

    # ------------------------------------------------------------------ classes and headsets (classes.py)
    classes_mod.register(app, I, ok, body, ApiError)
    return app


def _spec_from(d: dict) -> tuple[dict, list[dict], dict]:
    """The phone's submit body -> spec.json {dancers, dance, consent} (the analyze --spec / pipeline.intake format)
    plus the consent confirmation, which goes to submit.json, not the spec."""
    P: list[dict] = []
    dancers = {}
    din = d.get("dancers") if isinstance(d.get("dancers"), dict) else {}
    for role in takes.ROLES:
        x = din.get(role) if isinstance(din.get(role), dict) else {}
        st_m = x.get("stature_m")
        if not _num(st_m) or not 1.2 <= float(st_m) <= 2.2:
            P.append({"field": f"dancers.{role}.stature_m", "message": "metres, 1.2-2.2"})
        dancers[role] = {"name": str(x.get("name") or "").strip()[:80], "stature_m": st_m}
    dn = d.get("dance") if isinstance(d.get("dance"), dict) else {}
    dance = {k: dn.get(k) for k in ("level", "category", "date") if dn.get(k) is not None}
    song = d.get("song") if isinstance(d.get("song"), dict) else None
    if song:
        if song.get("title"):
            dance["song"] = str(song["title"])[:120]
        if song.get("artist"):
            dance["artist"] = str(song["artist"])[:120]
    cin = d.get("consent") if isinstance(d.get("consent"), dict) else {}
    consent = {}
    for role in takes.ROLES:
        r = cin.get(role) if isinstance(cin.get(role), dict) else {}
        for k in ("cloud_processing", "publication"):
            if not isinstance(r.get(k), bool):
                P.append({"field": f"consent.{role}.{k}", "message": "true or false"})
        consent[role] = {"cloud_processing": r.get("cloud_processing") is True,
                         "publication": r.get("publication") is True}
    consent["source_rights"] = "?"
    consent["bystanders"] = "?"
    confirmed = {"confirmed_by": str(cin.get("confirmed_by") or "").strip()[:80] or None,
                 "confirmed_at": str(cin.get("confirmed_at") or "").strip()[:40] or None}
    if not confirmed["confirmed_by"]:
        P.append({"field": "consent.confirmed_by", "message": "who confirmed the dancers' consent"})
    return {"dancers": dancers, "dance": dance, "consent": consent}, P, confirmed


def serve(port: int = DEFAULT_PORT, no_launch: bool = False, root: Path | None = None) -> None:
    import waitress
    app = create_app(root=root, launcher=launcher_mod.record_only if no_launch else None, port=port)
    print(f"[intake] Intake API v1 on http://127.0.0.1:{port}/ (root {app.intake.root})"
          f"{' --no-launch: submit records the argv only' if no_launch else ''}", flush=True)
    waitress.serve(app, host="127.0.0.1", port=port, threads=8, max_request_body_size=16 << 20,
                   ident="dancecap-intake", channel_timeout=120)
