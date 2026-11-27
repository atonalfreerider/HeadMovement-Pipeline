"""Phone intake server (Intake API v1): guard, batches, resumable chunk uploads, sha256, complete, submit (stubbed
launcher), DELETE, rate limit, the reference upload client against a live waitress. Never starts analyze (except the
opt-in slow test, which runs `analyze --dry-run`), never touches the real work/ tree (paths.set_root -> tmp)."""
import errno
import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from collections import namedtuple
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pipeline_fixtures import have_ffmpeg, make_audio, make_root  # noqa: E402
from dancecap.intake_server import CHUNK_BYTES, app as appmod, auth, launcher as launcher_mod  # noqa: E402
from dancecap.intake_server import __main__ as cli  # noqa: E402
from dancecap.pipeline import intake, paths  # noqa: E402

BASE = "http://127.0.0.1:8800"
needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not found")


def clip(path: Path, seconds=6.0, audio=True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100"]
    cmd += ["-t", f"{seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast"]
    cmd += (["-c:a", "aac", "-shortest"] if audio else [])
    subprocess.run(cmd + [str(path)], check=True, capture_output=True)
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    if not have_ffmpeg():
        pytest.skip("ffmpeg/ffprobe not found")
    d = tmp_path_factory.mktemp("clips")
    return {"a": clip(d / "IMG_4821.MOV"), "b": clip(d / "pixel cam #2.mp4"),
            "mute": clip(d / "mute.mp4", audio=False), "short": clip(d / "short.mov", seconds=3.0),
            "song": make_audio(d / "song.m4a", seconds=7.0)}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fmeta(p: Path, fid: str) -> dict:
    return {"file_id": fid, "name": p.name, "size": p.stat().st_size, "sha256": sha(p), "mtime": None,
            "received_via": "quickshare"}


class Env:
    def __init__(self, tmp_path, **kw):
        self.tmp = tmp_path
        self.root = make_root(tmp_path)        # paths -> tmp (local_jobs records land in tmp too)
        self.iroot = self.root / "work" / "intake"
        self.launched = []
        self.app = self.new_app(**kw)
        self.token = self.app.intake.devices.pair("pixel")

    def fake_launcher(self, argv, cwd, log):
        self.launched.append({"argv": argv, "cwd": cwd, "log": log})
        return {"pid": None, "launched": False}

    def new_app(self, **kw):
        kw.setdefault("launcher", self.fake_launcher)
        return appmod.create_app(root=self.iroot, reaper=False, **kw)

    def c(self, app=None):
        return (app or self.app).test_client()

    def h(self, **extra):
        return {"Authorization": f"Bearer {self.token}", **extra}

    def req(self, method, url, app=None, headers=None, base=BASE, **kw):
        return getattr(self.c(app), method)(url, base_url=base, headers=self.h(**(headers or {})), **kw)

    def create(self, files, b="batch0001", label="Demo class", app=None):
        return self.req("post", "/v1/batches", app=app, json={"batch_id": b, "label": label, "device": "pixel",
                                                              "files": files})

    def put(self, b, f, data, start, size, app=None, end=None):
        end = start + len(data) - 1 if end is None else end
        return self.req("put", f"/v1/batches/{b}/files/{f}", app=app, data=data, headers={
            "Content-Type": "application/octet-stream", "Content-Range": f"bytes {start}-{end}/{size}"})

    def upload(self, b, f, p, chunk=CHUNK_BYTES, app=None):
        data = Path(p).read_bytes()
        off = 0
        r = None
        while off < len(data):
            r = self.put(b, f, data[off:off + chunk], off, len(data), app=app)
            assert r.status_code == 200, r.get_json()
            off = r.get_json()["received"]
        return r


@pytest.fixture()
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    paths.set_root(None)


# ------------------------------------------------------------------------------------------------ guard

def test_health_without_auth_and_token_rules(env):
    c = env.c()
    r = c.get("/v1/health", base_url=BASE)
    assert r.status_code == 200 and r.get_json()["chunk_bytes"] == 8388608 and r.get_json()["version"] == 1
    assert r.headers["Cache-Control"] == "no-store" and "Set-Cookie" not in r.headers
    assert "Access-Control-Allow-Origin" not in r.headers
    assert c.get("/v1/whoami", base_url=BASE).status_code == 401
    assert c.get("/v1/whoami", base_url=BASE, headers={"Authorization": "Bearer nope"}).status_code == 401
    r = env.req("get", "/v1/whoami")
    assert r.status_code == 200 and r.get_json() == {"device": "pixel", "scopes": ["intake"]}
    for host in ("localhost:8800", "[::1]:8800"):
        assert env.req("get", "/v1/whoami", base=f"http://{host}").status_code == 200
    env.app.intake.devices.revoke("pixel")
    assert env.req("get", "/v1/whoami").status_code == 401
    err = env.req("get", "/v1/whoami").get_json()["error"]
    assert set(err) == {"code", "message", "details"}


def test_bad_host_and_remote_mode(env):
    rh = "pc.tail1234.ts.net:8443"
    assert env.req("get", "/v1/health", base="http://evil.example:8800").status_code == 403
    assert env.req("get", "/v1/whoami", base="http://127.0.0.1:9999").status_code == 403
    assert env.req("get", "/v1/whoami", base=f"https://{rh}").status_code == 403          # remote mode off
    env.app.intake.settings.update_remote(enable=True, hosts=[rh], logins=["owner@example.com"])
    assert env.req("get", "/v1/whoami", base=f"https://{rh}").status_code == 403          # no login header
    assert env.req("get", "/v1/whoami", base=f"https://{rh}",
                   headers={"Tailscale-User-Login": "someone@else.com"}).status_code == 403
    r = env.req("get", "/v1/whoami", base=f"https://{rh}", headers={"Tailscale-User-Login": "owner@example.com"})
    assert r.status_code == 200
    # the login alone is not enough: the device token is still required
    r = env.c().get("/v1/whoami", base_url=f"https://{rh}", headers={"Tailscale-User-Login": "owner@example.com"})
    assert r.status_code == 401
    assert env.req("get", "/v1/whoami", base="http://other.ts.net:8443",
                   headers={"Tailscale-User-Login": "owner@example.com"}).status_code == 403
    env.app.intake.settings.update_remote(enable=False)
    assert env.req("get", "/v1/whoami", base=f"https://{rh}",
                   headers={"Tailscale-User-Login": "owner@example.com"}).status_code == 403


def test_tokens_hashed_and_never_logged(env, clips):
    dev = json.loads((env.iroot / "devices.json").read_text())
    assert dev["pixel"]["sha256"] == hashlib.sha256(env.token.encode()).hexdigest()
    assert env.token not in (env.iroot / "devices.json").read_text()
    env.create([fmeta(clips["a"], "file0001")])
    log = (env.iroot / "intake.log").read_text()
    assert "POST /v1/batches device=pixel status=201" in log and env.token not in log


# ------------------------------------------------------------------------------------------------ create

def test_create_idempotent_conflict_and_validation(env, clips, monkeypatch):
    files = [fmeta(clips["a"], "file0001"), fmeta(clips["b"], "file0002"), fmeta(clips["song"], "file0003")]
    r = env.create(files)
    assert r.status_code == 201, r.get_json()
    out = r.get_json()
    assert out["chunk_bytes"] == CHUNK_BYTES
    assert [f["stored_as"] for f in out["files"]] == ["01_IMG_4821.mov", "02_pixel_cam_2.mp4", "song.m4a"]
    assert [f["idx"] for f in out["files"]] == [1, 2, 0]
    assert all(f["received"] == 0 and not f["done"] and not f["verified"] for f in out["files"])
    assert env.create(files).status_code == 200                                           # idempotent
    other = [dict(files[0], size=files[0]["size"] + 1)] + files[1:]
    r = env.create(other)
    assert r.status_code == 409 and r.get_json()["error"]["code"] == "batch_conflict"
    # validation (422)
    assert env.create([dict(files[0], name="x.exe")], b="batch0002").status_code == 422
    assert env.create(files, b="bad").status_code == 422
    assert env.create([dict(files[0], file_id="f/1")], b="batch0002").status_code == 422
    many = [dict(files[0], file_id=f"file{i:04d}") for i in range(25)]
    assert env.create(many, b="batch0002").status_code == 422
    two_songs = [files[0], files[2], dict(files[2], file_id="file0009", name="b.mp3")]
    assert env.create(two_songs, b="batch0002").status_code == 422
    huge = [dict(files[0], size=65 << 30)]
    assert env.create(huge, b="batch0002").status_code == 422
    # 507 when free disk < 1.2 x total
    monkeypatch.setattr(appmod.Store, "free_bytes", lambda self: int(files[0]["size"] * 1.1))
    r = env.create([files[0]], b="batch0003")
    assert r.status_code == 507 and r.get_json()["error"]["code"] == "insufficient_storage"


def test_create_507_via_disk_usage(env, clips, monkeypatch):
    import shutil
    DU = namedtuple("DU", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: DU(10, 9, 1))
    assert env.create([fmeta(clips["a"], "file0001")], b="batch0004").status_code == 507


# ------------------------------------------------------------------------------------------------ upload

def test_chunked_upload_odd_sizes_resync_416_and_restart(env, clips):
    p = clips["a"]
    data = p.read_bytes()
    size = len(data)
    env.create([fmeta(p, "file0001")])
    r = env.put("batch0001", "file0001", data[:1001], 0, size)
    assert r.status_code == 200 and r.get_json() == {"received": 1001, "done": False, "verified": False}
    r = env.put("batch0001", "file0001", data[5:10], 5, size)                             # wrong offset
    assert r.status_code == 409 and r.get_json()["error"]["details"]["received"] == 1001
    assert env.put("batch0001", "file0001", data[1001:1011], 1001, size, end=1020).status_code == 416   # len mismatch
    assert env.put("batch0001", "file0001", data[1001:1011], 1001, size + 1).status_code == 416         # wrong size
    assert env.put("batch0001", "file0001", b"x", 1001, size, end=size).status_code == 416              # end >= size
    r = env.req("put", "/v1/batches/batch0001/files/file0001", data=b"abc",
                headers={"Content-Type": "application/octet-stream"})
    assert r.status_code == 416
    assert env.put("batch0001", "nofile01", b"x", 0, 1).status_code == 404
    assert env.put("nobatch1", "file0001", b"x", 0, 1).status_code == 404
    r = env.put("batch0001", "file0001", data[1001:1001 + 7777], 1001, size)
    assert r.get_json()["received"] == 8778
    # "restart": a new app instance on the same root resumes from the .part on disk
    app2 = env.new_app()
    r = env.req("get", "/v1/batches/batch0001/files/file0001", app=app2)
    assert r.get_json() == {"received": 8778, "size": size, "done": False, "verified": False}
    off = 8778
    while off < size:
        n = 33333
        r = env.put("batch0001", "file0001", data[off:off + n], off, size, app=app2)
        assert r.status_code == 200, r.get_json()
        off = r.get_json()["received"]
    assert r.get_json() == {"received": size, "done": True, "verified": True}
    media = env.iroot / "batch0001" / "media"
    assert (media / "01_IMG_4821.mov").read_bytes() == data
    assert not (media / ".parts" / "file0001.part").exists()
    pr = json.loads((env.iroot / "batch0001" / "probe" / "file0001.json").read_text())
    assert pr["kind"] == "video" and pr["audio"] is True and pr["width"] == 320 and "model" in pr
    # a PUT after done is an offset mismatch that tells the client it is all there
    r = env.put("batch0001", "file0001", b"x", 0, size)
    assert r.status_code == 409 and r.get_json()["error"]["details"]["received"] == size
    assert env.put("batch0001", "file0001", b"x" * (CHUNK_BYTES + 1), 0, size).status_code in (409, 413)


def test_body_over_9mib_is_413(env, clips):
    env.create([fmeta(clips["a"], "file0001")])
    r = env.put("batch0001", "file0001", b"\0" * (9 << 20) + b"\0", 0, clips["a"].stat().st_size)
    assert r.status_code == 413


def test_sha_mismatch_resets_to_zero(env, clips):
    p = clips["b"]
    m = dict(fmeta(p, "file0001"), sha256="0" * 64)
    env.create([m])
    data = p.read_bytes()
    r = env.put("batch0001", "file0001", data[:4000], 0, len(data))
    r = env.put("batch0001", "file0001", data[4000:], 4000, len(data))
    assert r.status_code == 422 and r.get_json()["error"]["code"] == "sha256_mismatch"
    r = env.req("get", "/v1/batches/batch0001/files/file0001")
    assert r.get_json()["received"] == 0 and not r.get_json()["done"]
    assert not (env.iroot / "batch0001" / "media" / ".parts" / "file0001.part").exists()


# ------------------------------------------------------------------------------------------------ complete

def _upload_all(env, files_paths, b="batch0001", **kw):
    metas = [fmeta(p, f"file{i:04d}") for i, p in enumerate(files_paths, start=1)]
    assert env.create(metas, b=b, **kw).status_code == 201
    for m, p in zip(metas, files_paths):
        env.upload(b, m["file_id"], p, chunk=50000)
    return metas


def test_complete_warnings_and_incomplete(env, clips):
    metas = [fmeta(clips["a"], "file0001"), fmeta(clips["mute"], "file0002"), fmeta(clips["short"], "file0003")]
    env.create(metas)
    env.upload("batch0001", "file0001", clips["a"])
    r = env.req("post", "/v1/batches/batch0001/complete")
    assert r.status_code == 409 and r.get_json()["error"]["details"]["missing"] == ["file0002", "file0003"]
    env.upload("batch0001", "file0002", clips["mute"])
    env.upload("batch0001", "file0003", clips["short"])
    r = env.req("post", "/v1/batches/batch0001/complete")
    assert r.status_code == 200, r.get_json()
    out = r.get_json()
    w = " | ".join(out["warnings"])
    assert "02_mute.mp4 (mute.mp4): no audio track" in w and "excluded" in w
    assert "03_short.mov (short.mov): under 5 s" in w
    f = {x["file_id"]: x for x in out["files"]}
    assert f["file0001"]["ok"] and f["file0001"]["has_audio"] and f["file0001"]["width"] == 320
    assert f["file0001"]["codec"] == "h264" and abs(f["file0001"]["duration_s"] - 6.0) < 0.2
    assert not f["file0002"]["has_audio"] and not f["file0003"]["ok"]
    assert set(f["file0001"]) >= {"file_id", "idx", "ok", "codec", "fps", "has_audio", "duration_s", "width", "height",
                                  "model", "creation_time"}
    r = env.req("get", "/v1/batches/batch0001")
    assert r.get_json()["state"] == "complete" and r.get_json()["warnings"] == out["warnings"]


# ------------------------------------------------------------------------------------------------ submit

def submit_body(take="demo_class_01", **over):
    b = {"take": take,
         "dancers": {"lead": {"name": "Lee", "stature_m": 1.80}, "follow": {"name": "Fay", "stature_m": 1.62}},
         "dance": {"level": "intermediate", "category": "demo", "date": "2026-11-26"},
         "consent": {"lead": {"cloud_processing": True, "publication": False},
                     "follow": {"cloud_processing": True, "publication": False},
                     "confirmed_by": "John", "confirmed_at": "2026-11-26T20:00:00+01:00"},
         "song": {"title": "Song", "artist": "Artist"}, "options": {"speech": False}}
    b.update(over)
    return b


def test_submit_needs_no_consent_input(env, clips):
    """Owner decision 2026-11-26: consent is optional, informational metadata. A submit without any consent object
    (no booleans, no confirmed_by) is accepted and recorded as the owner's attestation; an explicit false is kept."""
    _upload_all(env, [clips["a"], clips["b"], clips["song"]])
    env.req("post", "/v1/batches/batch0001/complete")
    body = submit_body()
    del body["consent"]
    r = env.req("post", "/v1/batches/batch0001/submit", json=body)
    assert r.status_code == 202, r.get_json()
    assert len(env.launched) == 1
    spec = json.loads((env.iroot / "batch0001" / "spec.json").read_text())
    for role in ("lead", "follow"):
        assert spec["consent"][role] == {"cloud_processing": True, "publication": True}
    sub = json.loads((env.iroot / "batch0001" / "submit.json").read_text())
    assert sub["confirmed_by"] == "owner_attested"
    assert not any("consent" in w for w in r.get_json()["warnings"])


def test_submit_keeps_explicit_false_consent_as_record(env, clips):
    _upload_all(env, [clips["a"], clips["b"], clips["song"]])
    env.req("post", "/v1/batches/batch0001/complete")
    body = submit_body()
    body["consent"] = {"lead": {"cloud_processing": False}, "follow": {"publication": "maybe"}}
    r = env.req("post", "/v1/batches/batch0001/submit", json=body)
    assert r.status_code == 202, r.get_json()
    spec = json.loads((env.iroot / "batch0001" / "spec.json").read_text())
    assert spec["consent"]["lead"] == {"cloud_processing": False, "publication": True}
    assert spec["consent"]["follow"] == {"cloud_processing": True, "publication": True}


def test_submit_validates_writes_spec_and_never_approves_pods(env, clips):
    _upload_all(env, [clips["a"], clips["b"], clips["song"]])
    assert env.req("post", "/v1/batches/batch0001/submit", json=submit_body()).status_code == 409   # not complete
    env.req("post", "/v1/batches/batch0001/complete")
    bad = submit_body(dancers={"lead": {"name": "Lee", "stature_m": 3.5}, "follow": {"name": "", "stature_m": 1.6}})
    r = env.req("post", "/v1/batches/batch0001/submit", json=bad)
    assert r.status_code == 422
    fields = {p["field"] for p in r.get_json()["error"]["details"]["problems"]}
    assert "dancers.lead.stature_m" in fields
    r = env.req("post", "/v1/batches/batch0001/submit", json=submit_body(dancers={
        "lead": {"name": "", "stature_m": 1.8}, "follow": {"name": "Fay", "stature_m": 1.6}}))
    assert r.status_code == 422 and {"field": "dancers.lead.name", "message": "required"} in \
        r.get_json()["error"]["details"]["problems"]                                       # from intake.validate
    assert env.req("post", "/v1/batches/batch0001/submit", json=submit_body(take="Bad Take")).status_code == 422
    assert not env.launched
    r = env.req("post", "/v1/batches/batch0001/submit", json=submit_body(options={"speech": True}))
    assert r.status_code == 202, r.get_json()
    ans = r.get_json()
    assert ans["take"] == "demo_class_01" and ans["state"] == "submitted" and "job_id" in ans
    assert len(env.launched) == 1
    argv = env.launched[0]["argv"]
    assert "--yes" not in argv and not any(a.startswith("--max-cost") for a in argv)
    media = (env.iroot / "batch0001" / "media").resolve()
    spec_p = (env.iroot / "batch0001" / "spec.json").resolve()
    assert argv[1:9] == ["-m", "dancecap.pipeline.local_jobs", "run", "--label", "class demo_class_01", "--take",
                         "demo_class_01", "--"]
    assert argv[10:] == ["-m", "dancecap.pipeline", "analyze", str(media), "--take", "demo_class_01", "--spec",
                         str(spec_p), "--detach", "--speech"]
    spec = json.loads(spec_p.read_text())
    assert set(spec) == {"dancers", "dance", "consent"}
    assert spec["dance"]["song"] == "Song" and spec["consent"]["lead"]["cloud_processing"] is True
    assert "confirmed_by" not in json.dumps(spec)
    sub = json.loads((env.iroot / "batch0001" / "submit.json").read_text())
    assert sub["confirmed_by"] == "John" and sub["confirmed_at"].startswith("2026-11-26")
    # spec.json is what analyze._intake merges into the TakeCreate request: it passes intake.validate
    vids = sorted(p for p in media.iterdir() if p.is_file() and p.suffix != ".m4a")
    req = {"take": "demo_class_02", "source_mode": "reference",
           "videos": [{"cam": f"{i:02d}", "path": str(p)} for i, p in enumerate(vids, 1)],
           "soundtrack": {"path": str(media / "song.m4a")}, **spec}
    stub = {"kind": "video", "duration_s": 6.0, "fps": 30.0, "audio": True, "width": 320, "height": 240,
            "rotation": 0, "playable": True, "vfr": False, "problems": []}
    _, problems, _ = intake.validate(req, probe_fn=lambda p: stub)
    assert problems == []
    # idempotent, and no take was created
    r2 = env.req("post", "/v1/batches/batch0001/submit", json=submit_body(take="something_else"))
    assert r2.status_code == 202 and r2.get_json() == ans and len(env.launched) == 1
    assert not (env.root / "takes" / "demo_class_01.toml").exists()
    r = env.req("get", "/v1/batches/batch0001")
    j = r.get_json()
    assert j["state"] == "submitted" and j["take"] == "demo_class_01" and j["monitor_route"] is None
    # the take is now used by this batch: another batch cannot submit it
    _upload_all(env, [clips["a"]], b="batch0002")
    env.req("post", "/v1/batches/batch0002/complete")
    r = env.req("post", "/v1/batches/batch0002/submit", json=submit_body())
    assert r.status_code == 409 and r.get_json()["error"]["code"] == "take_in_use"
    (env.root / "takes" / "taken_one.toml").write_text('name = "taken_one"\n')
    r = env.req("post", "/v1/batches/batch0002/submit", json=submit_body(take="taken_one"))
    assert r.status_code == 409 and r.get_json()["error"]["code"] == "take_exists"


def test_status_follows_local_job_and_analysis_run(env, clips, monkeypatch):
    _upload_all(env, [clips["a"]])
    env.req("post", "/v1/batches/batch0001/complete")
    from dancecap.pipeline import local_jobs

    def launch(argv, cwd, log):
        j = local_jobs.Job("class solo_take", take="solo_take")
        return {"pid": None, "launched": True, "job_id": j.id}
    env.app.intake.launcher = launch
    r = env.req("post", "/v1/batches/batch0001/submit", json=submit_body(take="solo_take"))
    jid = r.get_json()["job_id"]
    assert jid
    assert env.req("get", "/v1/batches/batch0001").get_json()["state"] == "running"
    run = time.strftime("%Y%m%d-%H%M%S") + "-solo_take"
    rd = env.root / "work" / "pipeline" / "analyses" / run
    rd.mkdir(parents=True)
    (rd / "analysis.json").write_text(json.dumps({"run": run, "take": "solo_take", "status": "done",
                                                  "created": time.time()}))
    j = env.req("get", "/v1/batches/batch0001").get_json()
    assert j["state"] == "done" and j["analysis_run"] == run and j["monitor_route"] == f"#/analysis/{run}"
    assert j["job"]["id"] == jid
    lst = env.req("get", "/v1/batches?limit=5").get_json()["batches"]
    assert lst[0]["batch_id"] == "batch0001" and lst[0]["state"] == "done" and lst[0]["analysis_run"] == run
    assert set(lst[0]) == {"batch_id", "label", "state", "take", "job_id", "analysis_run", "bytes", "received",
                           "created", "updated"}


# ------------------------------------------------------------------------------------------------ delete, jobs

def test_delete_rules_and_upload_job_on_monitor(env, clips):
    from dancecap.pipeline import local_jobs
    env.create([fmeta(clips["a"], "file0001")], label="Tuesday class")
    running = local_jobs.listing()["running"]
    assert any(j["label"] == "phone upload Tuesday class" and j["unit"] == "MB" for j in running)
    r = env.req("delete", "/v1/batches/batch0001")
    assert r.status_code == 200 and r.get_json() == {"deleted": True}
    assert not (env.iroot / "batch0001").exists()
    assert any(j["label"] == "phone upload Tuesday class" and j["state"] == "failed"
               for j in local_jobs.listing()["recent"])
    assert env.req("delete", "/v1/batches/batch0001").status_code == 404
    _upload_all(env, [clips["a"]], b="batch0002")
    env.req("post", "/v1/batches/batch0002/complete")
    assert any(j["label"].startswith("phone upload") and j["state"] == "ok" for j in local_jobs.listing()["recent"])
    env.req("post", "/v1/batches/batch0002/submit", json=submit_body())
    r = env.req("delete", "/v1/batches/batch0002")
    assert r.status_code == 409


def test_reaper_ends_idle_upload_jobs(env, clips):
    from dancecap.pipeline import local_jobs
    env.create([fmeta(clips["a"], "file0001")])
    assert env.app.intake.reap(time.time() + 60) == []
    assert env.app.intake.reap(time.time() + 3601) == ["batch0001"]
    assert any(j["state"] == "failed" for j in local_jobs.listing()["recent"])


def test_rate_limit(env, clips):
    t = [0.0]
    env.app.intake.rate = auth.RateLimit(per_min=600, clock=lambda: t[0])
    env.create([fmeta(clips["a"], "file0001")])
    codes = [env.put("batch0001", "file0001", b"x", 5, clips["a"].stat().st_size).status_code for _ in range(601)]
    assert codes[:600] == [409] * 600 and codes[600] == 429
    t[0] += 1.0                                         # 10 tokens a second come back
    assert env.put("batch0001", "file0001", b"x", 5, clips["a"].stat().st_size).status_code == 409


def test_pair_cli_prints_once_and_revokes(env, capsys):
    root = str(env.iroot)
    assert cli.main(["--root", root, "pair", "--device", "pixel2"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("hmintake://pair?u=http%3A%2F%2F127.0.0.1%3A8800&t=") and out[0].endswith("&d=pixel2")
    tok = out[0].split("&t=")[1].split("&d=")[0]
    assert out[1] == f"adb shell \"am start -a android.intent.action.VIEW -d '{out[0]}' dev.hm.intake\""
    # what the phone runs: adb joins the words after `shell` with spaces, the phone's sh splits them again
    words = shlex.split(out[1])
    assert words[:2] == ["adb", "shell"]
    remote = shlex.split(" ".join(words[2:]))
    assert remote[:4] == ["am", "start", "-a", "android.intent.action.VIEW"]
    assert remote[remote.index("-d") + 1] == out[0] and "&t=" in out[0] and remote[-1] == "dev.hm.intake"
    assert tok not in (env.iroot / "devices.json").read_text()
    assert env.c().get("/v1/whoami", base_url=BASE, headers={"Authorization": f"Bearer {tok}"}).get_json()["device"] \
        == "pixel2"
    assert cli.main(["--root", root, "pair", "--device", "pixel3", "--url", "https://pc.x.ts.net:8443"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("hmintake://pair?u=https%3A%2F%2Fpc.x.ts.net%3A8443&t=") and "adb" not in out[1] \
        and "Settings" in out[1]
    assert cli.main(["--root", root, "pair", "--revoke", "pixel2"]) == 0
    assert env.c().get("/v1/whoami", base_url=BASE, headers={"Authorization": f"Bearer {tok}"}).status_code == 401
    assert cli.main(["--root", root, "settings", "--remote-host", "pc.x.ts.net:8443", "--allow-login", "a@b.c",
                     "--enable-remote"]) == 0
    s = json.loads((env.iroot / "settings.json").read_text())
    assert s["remote"] == {"enabled": True, "hosts": ["pc.x.ts.net:8443"], "allowed_logins": ["a@b.c"]}


# ------------------------------------------------------------------------------------------------ live client

def test_reference_upload_client_against_live_waitress(env, clips, capsys):
    import waitress
    from waitress.server import create_server
    assert waitress
    server = create_server(env.app, host="127.0.0.1", port=0, threads=4, max_request_body_size=16 << 20)
    env.app.intake.port = server.effective_port
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{server.effective_port}"
        rc = cli.main(["upload", "--url", url, "--token", env.token, "--label", "live", "--take", "live_take",
                       "--lead", "Lee:1.80", "--follow", "Fay:1.62", "--level", "intermediate", "--category", "demo",
                       str(clips["a"]), str(clips["b"]), str(clips["song"])])
        out = capsys.readouterr().out
        assert rc == 0, out
        assert '"state": "submitted"' in out and '"http": 202' in out
        assert len(env.launched) == 1 and "--yes" not in env.launched[0]["argv"]
        # a second run of the same files: same batch id, already submitted -> same answer, no second launch
        rc = cli.main(["upload", "--url", url, "--token", env.token, "--label", "live", "--take", "live_take",
                       "--lead", "Lee:1.80", "--follow", "Fay:1.62",
                       str(clips["a"]), str(clips["b"]), str(clips["song"])])
        assert rc == 0 and len(env.launched) == 1
    finally:
        server.close()


# ------------------------------------------------------------------------------------------------ slow, opt-in

@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("DANCECAP_SLOW"), reason="slow: set DANCECAP_SLOW=1")
def test_analyze_dry_run_sees_cameras_and_song(env, clips):
    _upload_all(env, [clips["a"], clips["b"], clips["song"]])
    media = env.iroot / "batch0001" / "media"
    (media / ".parts").mkdir(exist_ok=True)
    p = subprocess.run([sys.executable, "-m", "dancecap.pipeline", "analyze", str(media), "--dry-run", "--take",
                        "slow_take", "--no-upload", "--json"], capture_output=True, text=True, timeout=300,
                       cwd=str(launcher_mod.cwd()), env={**os.environ, "DANCECAP_PIPELINE_ROOT": str(env.root)})
    assert p.returncode == 0, p.stderr[-2000:]
    doc = json.loads(p.stdout[p.stdout.index("{"):])
    vids = doc["input"]["videos"]
    assert [v["cam"] for v in vids] == ["01", "02"]
    assert [Path(v["path"]).name for v in vids] == ["01_IMG_4821.mov", "02_pixel_cam_2.mp4"]
    assert Path(str(doc["input"]["soundtrack"])).name == "song.m4a"
    assert not (env.root / "takes" / "slow_take.toml").exists()


# ------------------------------------------------------------------------------------------------ disk reservation

def _meta(fid: str, data: bytes, name="clip.mp4") -> dict:
    return {"file_id": fid, "name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "mtime": None,
            "received_via": "share"}


def test_create_counts_outstanding_bytes_of_open_batches(env, monkeypatch):
    gib = 1 << 30
    big = {"file_id": "file0001", "name": "a.mp4", "size": 24 * gib, "sha256": "0" * 64, "mtime": None,
           "received_via": "share"}
    monkeypatch.setattr(appmod.Store, "free_bytes", lambda self: 30 * gib)
    assert env.create([big], b="batch0001").status_code == 201
    r = env.create([big], b="batch0002")               # 24 GiB fits alone, not on top of batch0001's 24 GiB
    assert r.status_code == 507 and r.get_json()["error"]["details"]["pending"] == 24 * gib
    assert env.create([big], b="batch0001").status_code == 200       # a retried create is not double counted
    assert env.req("delete", "/v1/batches/batch0001").status_code == 200
    assert env.create([big], b="batch0002").status_code == 201       # deleting frees the reservation


def test_put_507_when_disk_full_and_resume(env, monkeypatch):
    data = os.urandom(4096)
    assert env.create([_meta("file0001", data)]).status_code == 201
    assert env.put("batch0001", "file0001", data[:1000], 0, len(data)).status_code == 200
    monkeypatch.setattr(appmod.Store, "free_bytes", lambda self: 100 << 20)    # under the 256 MiB PUT reserve
    r = env.put("batch0001", "file0001", data[1000:2000], 1000, len(data))
    assert r.status_code == 507 and r.get_json()["error"]["details"]["received"] == 1000
    monkeypatch.undo()

    real_open = open
    calls = {"n": 0}

    def full_open(p, mode="r", *a, **kw):                # the append hits ENOSPC after writing part of the chunk
        f = real_open(p, mode, *a, **kw)
        if str(p).endswith(".part") and mode == "ab" and calls["n"] == 0:
            calls["n"] += 1
            w = f.write

            def write(buf):
                w(buf[:10])
                raise OSError(errno.ENOSPC, "No space left on device")
            f.write = write
        return f
    monkeypatch.setattr("builtins.open", full_open)
    r = env.put("batch0001", "file0001", data[1000:2000], 1000, len(data))
    assert r.status_code == 507 and r.get_json()["error"]["code"] == "insufficient_storage"
    monkeypatch.undo()
    assert env.req("get", "/v1/batches/batch0001/files/file0001").get_json()["received"] == 1000
    r = env.put("batch0001", "file0001", data[1000:], 1000, len(data))
    assert r.status_code == 200 and r.get_json()["verified"] is True


def test_bad_batch_ids_get_no_lock(env):
    st = env.app.intake.store
    n = len(st._locks)
    for i in range(50):
        assert env.req("delete", f"/v1/batches/{'x' * 200}{i}").status_code == 404
        assert env.req("post", f"/v1/batches/{'y' * 200}{i}/complete").status_code == 404
    assert len(st._locks) == n
    with pytest.raises(ValueError):
        st.lock("../etc")


def test_tokens_never_start_with_dash(tmp_path):
    from dancecap.intake_server.auth import Devices
    d = Devices(tmp_path)
    toks = [d.pair(f"dev{i}") for i in range(64)]
    assert all(t.startswith("hmi_") and 43 <= len(t) <= 64 for t in toks)
