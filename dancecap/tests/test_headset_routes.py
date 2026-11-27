"""Intake API v1 additions (docs/REMOTE_AND_HEADSET.md 11): token scopes (hmi_ intake / hmq_ headset), the classes and
headsets routes of the phone, the headset's catalog / manifest / blob / want / report, send-to-headset (stubbed launcher:
nothing is started), headset pairing, remote-setup and remote-check. Flask test client on a tmp tree; no network."""
import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pipeline_fixtures import make_root  # noqa: E402
from _publish_fixtures import CAPTURE, CONSENT_HALF, make_class  # noqa: E402
from dancecap import publish as pub  # noqa: E402
from dancecap.intake_server import app as appmod, auth, launcher as launcher_mod  # noqa: E402
from dancecap.intake_server import __main__ as cli  # noqa: E402
from dancecap.pipeline import paths  # noqa: E402

RH = "pc.tail1234.ts.net:8443"
OWNER = {"Tailscale-User-Login": "owner@example.com"}


class Client:
    """The Flask test client with the loopback Host the guard expects (http://127.0.0.1:8800) unless base_url says."""

    def __init__(self, app):
        self._c = app.test_client()

    def open(self, path, method="GET", **kw):
        kw.setdefault("base_url", "http://127.0.0.1:8800")
        return self._c.open(path, method=method, **kw)

    def get(self, path, **kw):
        return self.open(path, "GET", **kw)

    def post(self, path, **kw):
        return self.open(path, "POST", **kw)

    def delete(self, path, **kw):
        return self.open(path, "DELETE", **kw)


class Env:
    def __init__(self, tmp_path, launcher=None):
        self.root = make_root(tmp_path)
        self.iroot = self.root / "work" / "intake"
        self.launched = []
        self.app = appmod.create_app(root=self.iroot, reaper=False, launcher=launcher or self.fake)
        self.c = Client(self.app)
        dev = self.app.intake.devices
        self.phone = dev.pair("pixel")
        self.quest = dev.pair("quest3", kind="headset", tier="quest_10k")
        self.pid_result = {"pid": None, "launched": False}

    def fake(self, argv, cwd, log):
        self.launched.append(argv)
        return dict(self.pid_result)

    @staticmethod
    def h(tok, **extra):
        return {"Authorization": f"Bearer {tok}", **extra}

    def publish(self, take="synthclass", tier="quest_10k"):
        t, cap, src = pub.resolve(take)
        p = pub.build_plan(t, cap, src, tier)
        pub.to_shelf(p)
        return p


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.delenv("DANCECAP_LOCAL_JOB", raising=False)
    e = Env(tmp_path)
    yield e
    paths.set_root(None)


def test_token_prefixes_and_whoami(env):
    assert env.phone.startswith("hmi_") and env.quest.startswith("hmq_")
    r = env.c.get("/v1/whoami", headers=env.h(env.phone))
    assert r.status_code == 200 and r.get_json() == {"device": "pixel", "scopes": ["intake"]}
    r = env.c.get("/v1/whoami", headers=env.h(env.quest))
    assert r.get_json() == {"device": "quest3", "scopes": ["headset"]}
    assert r.headers["Cache-Control"] == "no-store"
    raw = (env.iroot / "devices.json").read_text()
    assert env.phone not in raw and env.quest not in raw


def test_scope_separation_both_ways(env):
    q, p = env.h(env.quest), env.h(env.phone)
    for method, path in (("GET", "/v1/batches"), ("POST", "/v1/batches"), ("GET", "/v1/classes"),
                         ("GET", "/v1/headsets"), ("POST", "/v1/classes/x/send-to-headset"),
                         ("DELETE", "/v1/classes/x/headsets/quest3"), ("GET", "/v1/batches/abcdefgh12")):
        r = env.c.open(path, method=method, headers=q, json={})
        assert r.status_code == 403 and r.get_json()["error"]["code"] == "scope", (method, path)
    for method, path in (("GET", "/v1/headset/catalog"), ("GET", "/v1/headset/manifest/a/0123456789ab"),
                         ("GET", "/v1/headset/blob/" + "a" * 64), ("POST", "/v1/headset/want"),
                         ("POST", "/v1/headset/report")):
        r = env.c.open(path, method=method, headers=p, json={})
        assert r.status_code == 403 and r.get_json()["error"]["code"] == "scope", (method, path)
    assert env.c.get("/v1/headset/catalog", headers=env.h("hmq_wrong")).status_code == 401
    assert env.c.get("/v1/headset/catalog").status_code == 401


def test_legacy_devices_json_without_scopes(env):
    tok = "hmi_legacy-token-value"
    d = json.loads((env.iroot / "devices.json").read_text())
    d["oldpixel"] = {"sha256": auth.sha256_hex(tok), "created": 1.0, "revoked": False}
    (env.iroot / "devices.json").write_text(json.dumps(d))
    r = env.c.get("/v1/whoami", headers=env.h(tok))
    assert r.get_json() == {"device": "oldpixel", "scopes": ["intake"]}
    assert env.c.get("/v1/batches", headers=env.h(tok)).status_code == 200
    assert env.c.get("/v1/headset/catalog", headers=env.h(tok)).status_code == 403
    assert env.app.intake.devices.record("oldpixel")["kind"] == "phone"


def test_guard_spoofed_tailscale_headers(env):
    env.app.intake.settings.update_remote(enable=True, hosts=[RH], logins=["owner@example.com"])
    for base in ("http://evil.example:8800", "http://192.168.1.5:8800", "http://pc.tail1234.ts.net.evil.com:8443",
                 "http://127.0.0.1:9999"):
        for path, tok in (("/v1/headset/catalog", env.quest), ("/v1/classes", env.phone), ("/v1/health", None)):
            r = env.c.get(path, base_url=base, headers={**OWNER, **(env.h(tok) if tok else {})})
            assert r.status_code == 403 and r.get_json()["error"]["code"] == "forbidden", (base, path)
    good = f"https://{RH}"
    assert env.c.get("/v1/headset/catalog", base_url=good, headers=env.h(env.quest)).status_code == 403
    r = env.c.get("/v1/headset/catalog", base_url=good,
                  headers={**env.h(env.quest), "Tailscale-User-Login": "intruder@example.com"})
    assert r.status_code == 403
    assert env.c.get("/v1/headset/catalog", base_url=good, headers={**env.h(env.quest), **OWNER}).status_code == 200
    # remote off again: the tailnet host is refused even with the right login
    env.app.intake.settings.update_remote(enable=False)
    assert env.c.get("/v1/headset/catalog", base_url=good, headers={**env.h(env.quest), **OWNER}).status_code == 403
    # loopback never needs the header
    assert env.c.get("/v1/headset/catalog", headers=env.h(env.quest)).status_code == 200


def test_classes_listing_and_consent_never_blocks(env):
    make_class(env.root)
    make_class(env.root, "halfclass", consent=CONSENT_HALF)
    r = env.c.get("/v1/classes", headers=env.h(env.phone))
    cl = {c["class_id"]: c for c in r.get_json()["classes"]}
    ok, half = cl["synthclass"], cl["halfclass"]
    assert ok["publishable"] and ok["blockers"] == [] and ok["has_splats"] and ok["capture"] == CAPTURE
    assert ok["consent"] == {"lead": {"publication": True}, "follow": {"publication": True}}
    assert ok["headsets"]["quest3"] == {"wanted": False, "published_version": None, "installed_version": None,
                                        "job": None}
    # consent is an informational record (owner decision 2026-11-26): an explicit "no" is shown, never a blocker
    assert half["consent"]["follow"] == {"publication": False} and half["publishable"] and half["blockers"] == []
    r = env.c.post("/v1/classes/halfclass/send-to-headset", headers=env.h(env.phone), json={"headset": "quest3"})
    assert r.status_code == 202 and len(env.launched) == 1
    r = env.c.post("/v1/classes/nosuch/send-to-headset", headers=env.h(env.phone), json={"headset": "quest3"})
    assert r.status_code == 404 and r.get_json()["error"]["code"] == "unknown_class"
    r = env.c.post("/v1/classes/synthclass/send-to-headset", headers=env.h(env.phone), json={"headset": "quest9"})
    assert r.status_code == 404 and r.get_json()["error"]["code"] == "unknown_headset"
    r = env.c.post("/v1/classes/synthclass/send-to-headset", headers=env.h(env.phone), json={"headset": "pixel"})
    assert r.get_json()["error"]["code"] == "unknown_headset"   # a phone is not a headset


def test_send_to_headset_argv_idempotent_and_queued(env):
    make_class(env.root)
    env.pid_result = {"pid": os.getpid(), "launched": True}     # "running" while this test process lives
    r = env.c.post("/v1/classes/synthclass/send-to-headset", headers=env.h(env.phone), json={"headset": "quest3"})
    assert r.status_code == 202 and r.get_json() == {"class_id": "synthclass", "headset": "quest3",
                                                     "state": "publishing"}
    argv = env.launched[0]
    assert argv[1:5] == ["-m", "dancecap.pipeline.local_jobs", "run", "--label"]
    assert argv[5] == "publish synthclass -> quest3"
    tail = argv[argv.index("--") + 1:]
    assert tail[1:] == ["-m", "dancecap.publish", "synthclass", "--headset", "quest3", "--want"]
    assert not [a for a in argv if a in launcher_mod.FORBIDDEN or a.startswith("--max-cost")]
    r = env.c.post("/v1/classes/synthclass/send-to-headset", headers=env.h(env.phone), json={"headset": "quest3"})
    assert r.status_code == 202 and len(env.launched) == 1          # idempotent while it runs
    job = env.c.get("/v1/classes", headers=env.h(env.phone)).get_json()["classes"][0]["headsets"]["quest3"]["job"]
    assert job["state"] == "running" and job["label"] == "publish synthclass -> quest3"
    # the job ends; the shelf has the current version: queued, marked wanted, nothing launched
    pub.write_jobs({})
    env.publish()
    r = env.c.post("/v1/classes/synthclass/send-to-headset", headers=env.h(env.phone), json={"headset": "quest3"})
    assert r.status_code == 200 and r.get_json()["state"] == "queued" and len(env.launched) == 1
    assert pub.read_wanted("quest3") == {"synthclass": True}
    r = env.c.delete("/v1/classes/synthclass/headsets/quest3", headers=env.h(env.phone))
    assert r.get_json() == {"class_id": "synthclass", "headset": "quest3", "wanted": False}
    assert pub.read_wanted("quest3") == {}
    assert env.c.delete("/v1/classes/synthclass/headsets/nope", headers=env.h(env.phone)).status_code == 404


def test_send_to_headset_record_only_launcher(tmp_path, monkeypatch):
    monkeypatch.delenv("DANCECAP_LOCAL_JOB", raising=False)
    e = Env(tmp_path, launcher=launcher_mod.record_only)
    try:
        make_class(e.root)
        r = e.c.post("/v1/classes/synthclass/send-to-headset", headers=e.h(e.phone), json={"headset": "quest3"})
        assert r.status_code == 202
        log = (pub.publish_dir() / "logs" / "synthclass__quest3.log").read_text()
        argv = json.loads(log.splitlines()[1])
        assert "dancecap.pipeline.local_jobs" in argv and "dancecap.publish" in argv
        assert not set(argv) & set(launcher_mod.FORBIDDEN)
        j = pub.read_jobs()["synthclass|quest3"]
        assert j["launched"] is False and j["argv"] == argv
    finally:
        paths.set_root(None)


def test_catalog_manifest_blob_ranges(env):
    make_class(env.root)
    p = env.publish()
    q = env.h(env.quest)
    cat = env.c.get("/v1/headset/catalog", headers=q).get_json()
    assert cat["schema"] == 1 and cat["headset"] == "quest3" and cat["tier"] == "quest_10k"
    (c,) = cat["classes"]
    assert c["class_id"] == "synthclass" and c["version"] == p.version and c["wanted"] is False
    r = env.c.get(f"/v1/headset/manifest/synthclass/{p.version}", headers=q)
    assert r.status_code == 200 and hashlib.sha256(r.data).hexdigest() == c["manifest_sha256"]
    man = r.get_json()
    assert man["library_entry"]["direction"] == "films/synthclass/direction.json"
    assert env.c.get("/v1/headset/manifest/synthclass/000000000000", headers=q).status_code == 404
    assert env.c.get("/v1/headset/manifest/../x", headers=q).status_code == 404
    big = max(man["files"], key=lambda f: f["size"])
    h, size = big["sha256"], big["size"]
    r = env.c.get(f"/v1/headset/blob/{h}", headers=q)
    assert r.status_code == 200 and hashlib.sha256(r.data).hexdigest() == h and len(r.data) == size
    assert r.headers["ETag"] == f'"{h}"' and r.headers["Accept-Ranges"] == "bytes"
    assert r.headers["Content-Type"] == "application/octet-stream" and r.headers["Cache-Control"] == "no-store"
    full = r.data
    r = env.c.get(f"/v1/headset/blob/{h}", headers={**q, "Range": "bytes=10-19"})
    assert r.status_code == 206 and r.data == full[10:20] and r.headers["Content-Range"] == f"bytes 10-19/{size}"
    r = env.c.get(f"/v1/headset/blob/{h}", headers={**q, "Range": "bytes=100-"})
    assert r.status_code == 206 and r.data == full[100:] and r.headers["Content-Range"] == f"bytes 100-{size - 1}/{size}"
    r = env.c.get(f"/v1/headset/blob/{h}", headers={**q, "Range": f"bytes={size}-"})
    assert r.status_code == 416 and r.headers["Content-Range"] == f"bytes */{size}"
    # a blob on disk that this headset's catalog does not reference: 404 (the quest_8k splats)
    p8 = env.publish(tier="quest_8k")
    only8 = {f["sha256"] for f in p8.files_list()} - {f["sha256"] for f in man["files"]}
    assert only8
    for x in only8:
        assert pub.blob_path(x).is_file()
        assert env.c.get(f"/v1/headset/blob/{x}", headers=q).status_code == 404
    assert env.c.get("/v1/headset/blob/" + "A" * 64, headers=q).status_code == 404
    assert env.c.get("/v1/headset/blob/..%2f..%2fdevices.json", headers=q).status_code == 404
    log = (env.iroot / "intake.log").read_text()
    assert f"/v1/headset/blob/{h}" in log and "device=quest3" in log and env.quest not in log


def test_want_and_report(env):
    make_class(env.root)
    p = env.publish()
    q = env.h(env.quest)
    r = env.c.post("/v1/headset/want", headers=q, json={"class_id": "nosuch", "wanted": True})
    assert r.status_code == 404
    r = env.c.post("/v1/headset/want", headers=q, json={"class_id": "synthclass", "wanted": True})
    assert r.status_code == 200 and r.get_json() == {"class_id": "synthclass", "wanted": True}
    assert env.c.get("/v1/headset/catalog", headers=q).get_json()["classes"][0]["wanted"] is True
    r = env.c.post("/v1/headset/report", headers=q, json={
        "installed": [{"class_id": "synthclass", "version": p.version}, {"class_id": "../x", "version": "zz"}],
        "free_bytes": 12345678, "app_version": "0.9.1"})
    assert r.status_code == 200 and r.get_json() == {}
    (hs,) = env.c.get("/v1/headsets", headers=env.h(env.phone)).get_json()["headsets"]
    assert hs["name"] == "quest3" and hs["tier"] == "quest_10k" and hs["revoked"] is False
    assert hs["installed"] == [{"class_id": "synthclass", "version": p.version}] and hs["free_bytes"] == 12345678
    assert hs["last_seen"] and time.time() - hs["last_seen"] < 60
    cl = env.c.get("/v1/classes", headers=env.h(env.phone)).get_json()["classes"][0]["headsets"]["quest3"]
    assert cl == {"wanted": True, "published_version": p.version, "installed_version": p.version, "job": None}
    r = env.c.post("/v1/headset/want", headers=q, json={"class_id": "synthclass", "wanted": False})
    assert r.get_json()["wanted"] is False and pub.read_wanted("quest3") == {}


def test_revoked_headset_401(env):
    cli.main(["--root", str(env.iroot), "pair", "--revoke", "quest3"])
    assert env.c.get("/v1/headset/catalog", headers=env.h(env.quest)).status_code == 401


def test_pair_headset_out(env, tmp_path, capsys):
    out = tmp_path / "sync" / "sync.json"
    rc = cli.main(["--root", str(env.iroot), "pair-headset", "--name", "quest2", "--tier", "quest_8k", "--out",
                   str(out), "--url", "https://pc.tail1234.ts.net:8443", "--url", "http://127.0.0.1:8800"])
    printed = capsys.readouterr()
    assert rc == 0 and printed.out.strip() == "paired headset quest2" and "hmq_" not in printed.out + printed.err
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    doc = json.loads(out.read_text())
    assert doc["schema"] == 1 and doc["headset"] == "quest2" and doc["token"].startswith("hmq_")
    assert doc["urls"] == ["https://pc.tail1234.ts.net:8443", "http://127.0.0.1:8800"]
    r = env.c.get("/v1/whoami", headers=env.h(doc["token"]))
    assert r.get_json() == {"device": "quest2", "scopes": ["headset"]}
    assert env.app.intake.devices.record("quest2")["tier"] == "quest_8k"
    # plain http is for adb reverse only
    rc = cli.main(["--root", str(env.iroot), "pair-headset", "--name", "q", "--out", str(out), "--url",
                   "http://192.168.1.2:8800"])
    assert rc == 2


def test_remote_setup_writes_both(env, capsys):
    mon = paths.monitor_dir() / "settings.json"
    mon.parent.mkdir(parents=True, exist_ok=True)
    mon.write_text(json.dumps({"keep": 1, "remote": {"enabled": False, "hosts": ["old.ts.net"]}}))
    rc = cli.main(["--root", str(env.iroot), "remote-setup", "--host", "hm-pc.tail1234.ts.net", "--login",
                   "owner@example.com"])
    out = capsys.readouterr().out
    assert rc == 0 and "monitor --launch --no-window --replace" in out and "funnel" in out
    s = json.loads((env.iroot / "settings.json").read_text())["remote"]
    assert s == {"enabled": True, "hosts": ["hm-pc.tail1234.ts.net:8443"], "allowed_logins": ["owner@example.com"]}
    m = json.loads(mon.read_text())
    assert m["keep"] == 1 and m["remote"] == {"enabled": True, "hosts": ["old.ts.net", "hm-pc.tail1234.ts.net"],
                                              "allowed_logins": ["owner@example.com"]}
    # the intake server picks it up: the tailnet host with the login now passes
    r = env.c.get("/v1/headset/catalog", base_url="https://hm-pc.tail1234.ts.net:8443",
                  headers={**env.h(env.quest), "Tailscale-User-Login": "owner@example.com"})
    assert r.status_code == 200


def test_remote_check_without_tailscale(env, capsys, monkeypatch):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    rc = cli.main(["--root", str(env.iroot), "remote-check"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "tailscale is not installed" in out and "still to do" in out and "remote-setup" in out


def test_remote_check_complete_with_fake_tailscale(env, capsys, monkeypatch):
    host = "hm-pc.tail1234.ts.net"
    cli.main(["--root", str(env.iroot), "remote-setup", "--host", host, "--login", "owner@example.com"])
    capsys.readouterr()
    serve = {"Web": {f"{host}:8443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8800"}}},
                     f"{host}:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8790"}}}}}
    answers = {("version",): "1.104.2\n", ("status", "--json"): json.dumps({"BackendState": "Running",
                                                                            "Self": {"DNSName": host + "."}}),
               ("serve", "status", "--json"): json.dumps(serve)}
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/tailscale")
    monkeypatch.setattr(cli, "_tailscale", lambda *a, **k: (0, answers[a]))
    rc = cli.main(["--root", str(env.iroot), "remote-check"])
    out = capsys.readouterr().out
    assert rc == 0 and "remote access is complete" in out, out
    serve["AllowFunnel"] = {f"{host}:443": True}
    answers[("serve", "status", "--json")] = json.dumps(serve)
    rc = cli.main(["--root", str(env.iroot), "remote-check"])
    out = capsys.readouterr().out
    assert rc == 1 and "FUNNEL IS ON" in out


# ---------------------------------------------------------------------------------------------- review fixes

def _set_follow_publication(root, take: str, value: str) -> None:
    toml = root / "takes" / f"{take}.toml"
    import re
    text, n = re.subn(r"follow = \{ publication = [^,]+, cloud_processing = true \}",
                      f"follow = {{ publication = {value}, cloud_processing = true }}", toml.read_text())
    assert n == 1
    toml.write_text(text)
    st = toml.stat()
    os.utime(toml, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))   # a new mtime even on a coarse clock


def test_consent_record_never_hides_class_from_headsets(env):
    """Owner decision 2026-11-26: the [consent] record (or a missing take file) never hides a published class."""
    make_class(env.root)
    p = env.publish()
    q = env.h(env.quest)
    man = env.c.get(f"/v1/headset/manifest/synthclass/{p.version}", headers=q).get_json()
    sha = man["files"][0]["sha256"]
    assert env.c.get(f"/v1/headset/blob/{sha}", headers=q).status_code == 200   # warms both caches
    _set_follow_publication(env.root, "synthclass", "false")
    assert [c["class_id"] for c in env.c.get("/v1/headset/catalog", headers=q).get_json()["classes"]] == ["synthclass"]
    assert env.c.get(f"/v1/headset/manifest/synthclass/{p.version}", headers=q).status_code == 200
    assert env.c.get(f"/v1/headset/blob/{sha}", headers=q).status_code == 200
    r = env.c.post("/v1/headset/want", headers=q, json={"class_id": "synthclass", "wanted": True})
    assert r.status_code < 300
    # no take file at all: still served (only --unpublish takes a class off the shelf)
    (env.root / "takes" / "synthclass.toml").unlink()
    assert [c["class_id"] for c in env.c.get("/v1/headset/catalog", headers=q).get_json()["classes"]] == ["synthclass"]


def test_unpublish_cli(env, capsys):
    make_class(env.root)
    p = env.publish()
    pub.set_wanted("quest3", "synthclass", True)
    pub.write_jobs({"synthclass|quest3": {"launched": False, "started": 1.0}, "other|quest3": {"launched": False}})
    blobs = {f["sha256"] for f in p.files_list()}
    assert all(pub.blob_path(h).is_file() for h in blobs)
    assert pub.main(["synthclass", "--unpublish"]) == 0
    assert "synthclass" not in pub.read_shelf() and pub.read_wanted("quest3") == {}
    assert list(pub.read_jobs()) == ["other|quest3"]
    assert not (pub.publish_dir() / "classes" / "synthclass").exists()
    assert all(pub.blob_path(h).is_file() for h in blobs)          # inside the grace period: kept
    assert pub.gc_blobs(grace_s=0)[0] == len(blobs)
    assert not any(pub.blob_path(h).exists() for h in blobs)
    q = env.h(env.quest)
    assert env.c.get("/v1/headset/catalog", headers=q).get_json()["classes"] == []
    assert pub.main(["synthclass", "--unpublish"]) == 0             # idempotent
    assert "not on the shelf" in capsys.readouterr().out
    assert pub.main(["../x", "--unpublish"]) == 2


def test_gc_keeps_blobs_of_other_classes(env):
    make_class(env.root)
    make_class(env.root, "twinclass")
    p1 = env.publish()
    p2 = env.publish("twinclass")
    shared = {f["sha256"] for f in p1.files_list()} & {f["sha256"] for f in p2.files_list()}
    assert shared
    pub.unpublish("synthclass", log=lambda m: None)
    pub.gc_blobs(log=lambda m: None, grace_s=0)
    assert all(pub.blob_path(h).is_file() for h in shared)
    assert all(pub.blob_path(f["sha256"]).is_file() for f in p2.files_list())


def test_stale_failed_job_cleared(env):
    make_class(env.root)
    r = env.c.post("/v1/classes/synthclass/send-to-headset", headers=env.h(env.phone), json={"headset": "quest3"})
    assert r.status_code == 202                                     # pid None, launched False: a failed launch
    ph = env.h(env.phone)
    job = env.c.get("/v1/classes", headers=ph).get_json()["classes"][0]["headsets"]["quest3"]["job"]
    assert job["state"] == "failed"
    # published afterwards (e.g. from the CLI): the old failure no longer shows
    time.sleep(0.01)
    env.publish()
    assert env.c.get("/v1/classes", headers=ph).get_json()["classes"][0]["headsets"]["quest3"]["job"] is None
    # and the queued answer drops the record
    r = env.c.post("/v1/classes/synthclass/send-to-headset", headers=ph, json={"headset": "quest3"})
    assert r.status_code == 200 and r.get_json()["state"] == "queued"
    assert "synthclass|quest3" not in pub.read_jobs()


def test_send_to_headset_blocked_code(env):
    make_class(env.root)
    (env.root / "work" / "synthclass" / "export" / CAPTURE / "audio.wav").unlink()   # no film possible
    c = env.c.get("/v1/classes", headers=env.h(env.phone)).get_json()["classes"][0]
    if not c["blockers"]:
        pytest.skip("this fixture still yields a film without audio")
    r = env.c.post("/v1/classes/synthclass/send-to-headset", headers=env.h(env.phone), json={"headset": "quest3"})
    assert r.status_code == 409 and r.get_json()["error"]["code"] == "blocked"
    assert r.get_json()["error"]["details"]["blockers"] == c["blockers"]


def _fake_adb(tmp_path, files_dir_exists: bool) -> Path:
    log = tmp_path / "adb.log"
    exe = tmp_path / "adb"
    exe.write_text("#!/bin/sh\n"
                   f"printf '%s\\n' \"$*\" >> '{log}'\n"
                   'case "$*" in *"if [ -d"*) '
                   + ("echo HM_OK" if files_dir_exists else "echo HM_MISSING") + ";; esac\nexit 0\n")
    exe.chmod(0o755)
    return exe


def test_pair_headset_adb_needs_viewer_started_and_opens_folder(env, tmp_path, capsys, monkeypatch):
    exe = _fake_adb(tmp_path, files_dir_exists=False)
    monkeypatch.setattr(pub, "find_adb", lambda: str(exe))
    args = ["--root", str(env.iroot), "pair-headset", "--name", "questx", "--adb", "SER", "--url",
            "http://127.0.0.1:8800"]
    assert cli.main(args) == 1
    err = capsys.readouterr().err
    assert "start it once" in err and "hmq_" not in err
    assert env.app.intake.devices.record("questx") is None          # nothing minted
    (tmp_path / "ok").mkdir()
    exe = _fake_adb(tmp_path / "ok", files_dir_exists=True)
    monkeypatch.setattr(pub, "find_adb", lambda: str(exe))
    assert cli.main(args) == 0
    out = capsys.readouterr()
    assert "hmq_" not in out.out + out.err
    log = (exe.parent / "adb.log").read_text()
    assert "chmod 777 /sdcard/Android/data/com.headmovement.viewer/files/hm_classes" in log
    assert "hmq_" not in log


def test_pair_headset_preserves_phone_servers(env, tmp_path, capsys):
    """pair-headset merges into existing sync.json so phone `servers` entries are never dropped."""
    out = tmp_path / "sync.json"
    phone_server = {"url": "https://192.168.1.42:8443", "token": "hmq_phone_tok", "spki_sha256": "a" * 64,
                    "phone_id": "a" * 16, "name": "Pixel 10"}
    out.write_text(json.dumps({"schema": 1, "headset": "quest3", "servers": [phone_server]}))
    rc = cli.main(["--root", str(env.iroot), "pair-headset", "--name", "quest3", "--out", str(out), "--url",
                   "https://pc.tail1234.ts.net:8443"])
    assert rc == 0
    doc = json.loads(out.read_text())
    assert doc["servers"] == [phone_server]
    assert doc["urls"] == ["https://pc.tail1234.ts.net:8443"] and doc["token"].startswith("hmq_")
