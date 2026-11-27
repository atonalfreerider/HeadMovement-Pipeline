"""Classes and headsets on the intake server (docs/REMOTE_AND_HEADSET.md 11): the phone lists finished classes and sends one
to a headset (a publish job on the PC); the headset reads its catalog from the shelf (work/publish/) and downloads blobs.

Scopes: the routes here declare theirs with @scoped(...) and the app's guard enforces it after the token check (403
"scope"). Phones (hmi_) hold "intake", headsets (hmq_) hold "headset". Nothing here can start a pod or spend money: the
only process it starts is `local_jobs run -- python -m dancecap.publish <take> --headset <h> --want`.
"""
from __future__ import annotations

import re
import threading
import time

from .. import publish as pub
from ..pipeline import local_jobs
from . import launcher as launcher_mod
from .auth import DEVICE_RE

RANGE_HDR = re.compile(r"^bytes=(\d*)-(\d*)$")
STREAM_CHUNK = 1 << 20


def scoped(scope: str):
    """Mark a view function with the scope it needs ("any" = every valid token)."""
    def deco(fn):
        fn._hm_scope = scope
        return fn
    return deco


def register(app, I, ok, body, ApiError):  # noqa: N803 - the app's names
    from flask import Response, g, request

    send_lock = threading.Lock()
    ref_cache: dict[str, tuple] = {}
    consent_cache: dict[str, tuple] = {}   # class_id -> (take TOML mtime_ns, still publishable)

    # ------------------------------------------------------------------ helpers
    def headset_rec(name: str) -> dict | None:
        if not DEVICE_RE.match(name or ""):
            return None
        r = I.devices.record(name)
        return r if r and r["kind"] == "headset" and not r["revoked"] else None

    def me() -> dict:
        r = headset_rec(g.device)
        if not r:   # the guard let a headset-scoped token through, so this is a revoked/odd record
            raise ApiError(403, "scope", "this token is not a headset's")
        return r

    def job_state(class_id: str, headset: str, published_at: float | None = None) -> dict | None:
        """The last publish job the phone started for this pair; None when there is none, or when it finished and the
        class was published again after it started (e.g. from the CLI), so an old failure does not stick."""
        j = pub.read_jobs().get(f"{class_id}|{headset}")
        if not isinstance(j, dict):
            return None
        js = _job_state(class_id, headset, j)
        if js["state"] != "running" and published_at and float(published_at) >= float(j.get("started") or 0):
            return None
        return js

    def _job_state(class_id: str, headset: str, j: dict) -> dict:
        out = {"label": j.get("label") or launcher_mod.publish_label(class_id, headset),
               "started": j.get("started")}
        if j.get("pid") and local_jobs.pid_alive(j["pid"]):
            return dict(out, state="running")
        if not j.get("launched"):
            return dict(out, state="failed")
        rec = launcher_mod.job_record(j.get("job_id")) if j.get("job_id") else None
        if rec is None:
            jid = launcher_mod.find_job_label(out["label"], float(j.get("started") or 0), wait_s=0)
            rec = launcher_mod.job_record(jid)
        st = (rec or {}).get("state")
        return dict(out, state="running" if st == "running" else "ok" if st == "ok" else "failed")

    def class_by_id(class_id: str) -> dict | None:
        if not pub.CLASS_RE.match(class_id or ""):
            return None
        for c in pub.discover():
            if c["class_id"] == class_id:
                return c
        return None

    def consent_now(class_id: str) -> bool:
        """Both dancers' publication consent, as the take TOML says right now (cached by its mtime): a class whose
        consent was withdrawn after it was published is never served to a headset again."""
        sig = pub.consent_signature(class_id)
        hit = consent_cache.get(class_id)
        if hit and hit[0] == sig and sig is not None:
            return hit[1]
        okay = sig is not None and not pub.consent_blockers(class_id, pub.take_cfg(class_id))
        consent_cache[class_id] = (sig, okay)
        return okay

    def catalog_for(tier: str) -> dict[str, dict]:
        out = {}
        for cid, tiers in pub.read_shelf().items():
            e = (tiers or {}).get(tier) if isinstance(tiers, dict) else None
            if pub.CLASS_RE.match(cid) and isinstance(e, dict) and pub.VERSION_RE.match(str(e.get("version") or "")) \
                    and consent_now(cid):
                out[cid] = e
        return out

    def referenced_blobs(tier: str) -> set[str]:
        try:
            st = pub.shelf_path().stat()
        except OSError:
            return set()
        cat = catalog_for(tier)
        sig = (st.st_mtime_ns, st.st_size, tuple(sorted((c, e["version"]) for c, e in cat.items())))
        hit = ref_cache.get(tier)
        if hit and hit[0] == sig:
            return hit[1]
        refs: set[str] = set()
        for cid, e in cat.items():
            m = pub._read_json(pub.manifest_path(cid, tier, e["version"]), {}) or {}
            for f in m.get("files") or []:
                h = str(f.get("sha256") or "")
                if pub.BLOB_RE.match(h):
                    refs.add(h)
        ref_cache[tier] = (sig, refs)
        return refs

    # ------------------------------------------------------------------ intake scope (the phone)
    @app.get("/v1/headsets")
    @scoped("intake")
    def headsets():
        out = []
        for r in I.devices.headsets():
            inst = r.get("installed") if isinstance(r.get("installed"), list) else []
            out.append({"name": r["name"], "tier": r.get("tier"), "created": r.get("created"),
                        "revoked": r["revoked"], "last_seen": r.get("last_seen"), "installed": inst,
                        "free_bytes": r.get("free_bytes") if isinstance(r.get("free_bytes"), int) else None})
        return ok({"headsets": out})

    @app.get("/v1/classes")
    @scoped("intake")
    def classes():
        hs = [h for h in I.devices.headsets() if not h["revoked"]]
        shelf = pub.read_shelf()
        wanted = {h["name"]: pub.read_wanted(h["name"]) for h in hs}
        out = []
        for c in pub.discover():
            per = {}
            for h in hs:
                se = (shelf.get(c["class_id"]) or {}).get(h["tier"]) or {}
                pv = se.get("version")
                iv = next((x.get("version") for x in (h.get("installed") or [])
                           if isinstance(x, dict) and x.get("class_id") == c["class_id"]), None)
                per[h["name"]] = {"wanted": c["class_id"] in wanted[h["name"]], "published_version": pv,
                                  "installed_version": iv,
                                  "job": job_state(c["class_id"], h["name"], se.get("published_at"))}
            out.append({"class_id": c["class_id"], "take": c["take"], "capture": c["capture"], "title": c["title"],
                        "subtitle": c["subtitle"], "created": c["created"], "has_splats": c["has_splats"],
                        "consent": c["consent"], "publishable": not c["blockers"], "blockers": c["blockers"],
                        "headsets": per})
        return ok({"classes": out})

    @app.post("/v1/classes/<class_id>/send-to-headset")
    @scoped("intake")
    def send_to_headset(class_id):
        d = body()
        name = str(d.get("headset") or "")
        c = class_by_id(class_id)
        if not c:
            raise ApiError(404, "unknown_class", "no such class")
        h = headset_rec(name)
        if not h:
            raise ApiError(404, "unknown_headset", "no such headset (pair it on the PC: intake_server pair-headset)")
        consent = [b for b in c["blockers"] if b.startswith(("publication consent", "no take file"))]
        if consent:
            raise ApiError(409, "consent", "both dancers must have publication consent",
                           {"blockers": c["blockers"]})
        if c["blockers"]:
            raise ApiError(409, "blocked", "this class cannot be published yet", {"blockers": c["blockers"]})
        answer = {"class_id": class_id, "headset": name}
        with send_lock:
            js = job_state(class_id, name)
            if js and js["state"] == "running":
                return ok(dict(answer, state="publishing"), 202)
            cur = (pub.read_shelf().get(class_id) or {}).get(h["tier"])
            if isinstance(cur, dict) and float(cur.get("published_at") or 0) >= \
                    pub.source_mtime(c["take"], c["capture"], c["src"], h["tier"]):
                pub.set_wanted(name, class_id, True)
                with pub.shelf_lock():   # the shelf is current: an older job record (e.g. a failure) is history
                    jobs = pub.read_jobs()
                    if jobs.pop(f"{class_id}|{name}", None) is not None:
                        pub.write_jobs(jobs)
                return ok(dict(answer, state="queued"), 200)
            argv = launcher_mod.build_publish_argv(class_id, c["take"], name)
            t0 = time.time()
            log = pub.publish_dir() / "logs" / f"{class_id}__{name}.log"
            try:
                started = I.launcher(argv, launcher_mod.cwd(), log) or {}
            except Exception as e:  # noqa: BLE001
                raise ApiError(500, "launch_failed", f"could not start the publish job: {type(e).__name__}"[:300])
            with pub.shelf_lock():
                jobs = pub.read_jobs()
                jobs[f"{class_id}|{name}"] = {"pid": started.get("pid"), "launched": bool(started.get("launched")),
                                              "started": t0, "label": launcher_mod.publish_label(class_id, name),
                                              "job_id": started.get("job_id"), "device": g.device, "argv": argv}
                pub.write_jobs(jobs)
            return ok(dict(answer, state="publishing"), 202)

    @app.delete("/v1/classes/<class_id>/headsets/<headset>")
    @scoped("intake")
    def unwant(class_id, headset):
        if not headset_rec(headset):
            raise ApiError(404, "unknown_headset", "no such headset")
        if not pub.CLASS_RE.match(class_id or "") or (class_id not in pub.read_shelf()
                                                      and class_id not in pub.read_wanted(headset)
                                                      and not class_by_id(class_id)):
            raise ApiError(404, "unknown_class", "no such class")
        pub.set_wanted(headset, class_id, False)
        return ok({"class_id": class_id, "headset": headset, "wanted": False})

    # ------------------------------------------------------------------ headset scope (the viewer)
    @app.get("/v1/headset/catalog")
    @scoped("headset")
    def catalog():
        h = me()
        w = pub.read_wanted(h["name"])
        out = []
        for cid, e in sorted(catalog_for(h["tier"]).items()):
            out.append({"class_id": cid, "version": e["version"], "title": str(e.get("title") or cid),
                        "subtitle": str(e.get("subtitle") or ""), "capture": str(e.get("capture") or ""),
                        "bytes": int(e.get("bytes") or 0), "wanted": cid in w,
                        "manifest_sha256": str(e.get("manifest_sha256") or "")})
        return ok({"schema": 1, "headset": h["name"], "tier": h["tier"], "generated_at": time.time(),
                   "classes": out})

    @app.get("/v1/headset/manifest/<class_id>/<version>")
    @scoped("headset")
    def manifest(class_id, version):
        h = me()
        e = catalog_for(h["tier"]).get(class_id) if pub.CLASS_RE.match(class_id or "") else None
        if not e or e["version"] != version:
            raise ApiError(404, "not_found", "this version is not on the shelf for this headset")
        try:
            data = pub.manifest_path(class_id, h["tier"], version).read_bytes()
        except OSError:
            raise ApiError(404, "not_found", "this version is not on the shelf for this headset")
        return Response(data, status=200, mimetype="application/json")

    @app.get("/v1/headset/blob/<sha>")
    @scoped("headset")
    def blob(sha):
        h = me()
        if not pub.BLOB_RE.match(sha or "") or sha not in referenced_blobs(h["tier"]):
            raise ApiError(404, "not_found", "no such blob for this headset")
        p = pub.blob_path(sha)
        try:
            size = p.stat().st_size
        except OSError:
            raise ApiError(404, "not_found", "no such blob for this headset")
        start, end, status = 0, size - 1, 200
        rng = (request.headers.get("Range") or "").strip()
        m = RANGE_HDR.match(rng) if rng else None
        if m and (m.group(1) or m.group(2)):
            a, b = m.group(1), m.group(2)
            if a:
                start = int(a)
                end = min(int(b), size - 1) if b else size - 1
            else:   # bytes=-N: the last N bytes
                n = int(b)
                start, end = max(0, size - n), size - 1
                if n == 0:
                    start = size
            if start >= size or (a and b and int(b) < start):
                r = Response(b"", status=416)
                r.headers["Content-Range"] = f"bytes */{size}"
                r.headers["Accept-Ranges"] = "bytes"
                r.headers["ETag"] = f'"{sha}"'
                return r
            status = 206
        length = end - start + 1 if size else 0
        g.nbytes = length

        def gen():
            with open(p, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    buf = f.read(min(STREAM_CHUNK, left))
                    if not buf:
                        break
                    left -= len(buf)
                    yield buf

        r = Response(gen() if request.method != "HEAD" else b"", status=status,
                     mimetype="application/octet-stream", direct_passthrough=True)
        r.headers["Content-Length"] = str(length)
        r.headers["Accept-Ranges"] = "bytes"
        r.headers["ETag"] = f'"{sha}"'
        if status == 206:
            r.headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        return r

    @app.post("/v1/headset/want")
    @scoped("headset")
    def want():
        h = me()
        d = body()
        cid = str(d.get("class_id") or "")
        if not isinstance(d.get("wanted"), bool):
            raise ApiError(422, "invalid", "wanted: true or false")
        if cid not in catalog_for(h["tier"]):
            raise ApiError(404, "not_found", "this class is not on the shelf")
        pub.set_wanted(h["name"], cid, d["wanted"])
        return ok({"class_id": cid, "wanted": d["wanted"]})

    @app.post("/v1/headset/report")
    @scoped("headset")
    def report():
        h = me()
        d = body()
        inst = []
        for x in (d.get("installed") or [])[:500] if isinstance(d.get("installed"), list) else []:
            if isinstance(x, dict) and pub.CLASS_RE.match(str(x.get("class_id") or "")) \
                    and pub.VERSION_RE.match(str(x.get("version") or "")):
                inst.append({"class_id": x["class_id"], "version": x["version"]})
        fb = d.get("free_bytes")
        fb = fb if isinstance(fb, int) and not isinstance(fb, bool) and fb >= 0 else None
        av = str(d.get("app_version") or "")[:64]
        I.devices.touch(h["name"], force=True, installed=inst, free_bytes=fb, app_version=av)
        return ok({})

    return app

