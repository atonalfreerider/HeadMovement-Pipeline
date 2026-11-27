"""The Pipeline Monitor's trusted-proxy (remote) mode and the read-only phone intake listing.

Remote mode (docs/PIPELINE_MONITOR.md, "Linux, phone and remote access") is off by default. When work/monitor/settings.json
has remote = {enabled: true, hosts: [...], allowed_logins: [...]}, a request whose Host is a configured host (what
`tailscale serve` forwards) must carry an allowed Tailscale-User-Login on EVERY request, before index() hands out the
token or the cookie. Loopback hosts never need the header. No server, no network: the Flask test client on a temp root."""
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pipeline_fixtures import FakePoller, make_root  # noqa: E402
from dancecap.pipeline import paths  # noqa: E402
from dancecap.pipeline.monitor import server  # noqa: E402

LOOP = "http://127.0.0.1:8790"
RH = "pc.tail1234.ts.net:8443"
REMOTE = f"https://{RH}"
OWNER = {"Tailscale-User-Login": "owner@example.com"}


@pytest.fixture()
def root(tmp_path):
    r = make_root(tmp_path)
    yield r
    paths.set_root(None)


def make(root, remote=None):
    if remote is not None:
        d = paths.monitor_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / "settings.json").write_text(json.dumps({"remote": remote}))
    m = server.Monitor(port=8790, poller=FakePoller())
    return m, server.create_app(m)


ON = {"enabled": True, "hosts": [RH], "allowed_logins": ["owner@example.com"]}


def test_remote_off_by_default_rejects_tailnet_host(root):
    m, app = make(root)
    c = app.test_client()
    for path in ("/", "/index.html", "/style.css", "/api/health"):
        assert c.get(path, base_url=REMOTE, headers=OWNER).status_code == 403
    # configured but disabled: still off
    m2, app2 = make(root, dict(ON, enabled=False))
    assert app2.test_client().get("/", base_url=REMOTE, headers=OWNER).status_code == 403
    m.helper.shutdown(wait=True)
    m2.helper.shutdown(wait=True)


def test_remote_on_requires_allowed_login_on_every_request(root):
    m, app = make(root, ON)
    c = app.test_client()
    for path in ("/", "/index.html", "/style.css", "/manifest.webmanifest", "/api/health", "/api/config"):
        r = c.get(path, base_url=REMOTE)
        assert r.status_code == 403, path
        body = r.get_data(as_text=True)
        assert "dancecap-token" not in body and m.token not in body
        assert "Set-Cookie" not in r.headers
    r = c.get("/", base_url=REMOTE, headers={"Tailscale-User-Login": "intruder@example.com"})
    assert r.status_code == 403 and m.token not in r.get_data(as_text=True)
    # an unconfigured tailnet name is refused even with the allowed login
    assert c.get("/", base_url="https://other.tail1234.ts.net:8443", headers=OWNER).status_code == 403
    m.helper.shutdown(wait=True)


def test_remote_allowed_login_gets_page_token_and_secure_cookie(root):
    m, app = make(root, ON)
    c = app.test_client()
    r = c.get("/", base_url=REMOTE, headers=OWNER)
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert f'<meta name="dancecap-token" content="{m.token}">' in html
    ck = r.headers["Set-Cookie"]
    assert ck.startswith("dcm_8790=") and "Secure" in ck and "HttpOnly" in ck and "SameSite=Strict" in ck
    # cookie-guarded GETs work through the proxy with the login
    assert c.get("/api/config", base_url=REMOTE, headers=OWNER).status_code == 200
    assert c.get("/style.css", base_url=REMOTE, headers=OWNER).status_code == 200
    # the cookie alone is not enough: the login header is checked on every request
    assert c.get("/api/config", base_url=REMOTE).status_code == 403
    m.helper.shutdown(wait=True)


def test_https_origin_accepted_for_writes_only_on_the_configured_host(root):
    m, app = make(root, ON)
    c = app.test_client()
    c.get("/", base_url=REMOTE, headers=OWNER)
    h = {"X-Monitor-Token": m.token, **OWNER}
    r = c.put("/api/settings", base_url=REMOTE, json={"theme": "dark"}, headers=dict(h, Origin=REMOTE))
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["remote"]["enabled"] is True                    # PUT /api/settings keeps the remote block
    r = c.put("/api/settings", base_url=REMOTE, json={"theme": "dark"},
              headers=dict(h, Origin="https://other.tail1234.ts.net:8443"))
    assert r.status_code == 403
    r = c.put("/api/settings", base_url=REMOTE, json={"theme": "dark"}, headers=dict(h, Origin=f"http://{RH}"))
    assert r.status_code == 403
    # loopback never accepts the https tailnet origin
    lc = app.test_client()
    lc.get("/", base_url=LOOP)
    r = lc.put("/api/settings", base_url=LOOP, json={"theme": "dark"},
               headers={"X-Monitor-Token": m.token, "Origin": REMOTE})
    assert r.status_code == 403
    # remote settings cannot be changed through the API (edit work/monitor/settings.json)
    r = lc.put("/api/settings", base_url=LOOP, json={"remote": {"enabled": False}},
               headers={"X-Monitor-Token": m.token, "Origin": LOOP})
    assert r.status_code == 422
    m.helper.shutdown(wait=True)


def test_loopback_unchanged_with_remote_on(root):
    m, app = make(root, ON)
    c = app.test_client()
    r = c.get("/", base_url=LOOP)                                      # no Tailscale header needed
    assert r.status_code == 200 and m.token in r.get_data(as_text=True)
    assert "Secure" not in r.headers["Set-Cookie"]
    assert c.get("/api/config", base_url=LOOP).status_code == 200
    r = c.put("/api/settings", base_url=LOOP, json={"theme": "dark"},
              headers={"X-Monitor-Token": m.token, "Origin": LOOP})
    assert r.status_code == 200
    assert c.get("/", base_url="http://evil.example:8790").status_code == 403
    # a proxy that says https marks the cookie Secure on loopback too
    r = app.test_client().get("/", base_url=LOOP, headers={"X-Forwarded-Proto": "https"})
    assert "Secure" in r.headers["Set-Cookie"]
    m.helper.shutdown(wait=True)


def test_csp_allows_the_service_worker_and_manifest(root):
    m, app = make(root)
    r = app.test_client().get("/", base_url=LOOP)
    csp = r.headers["Content-Security-Policy"]
    assert "worker-src 'self'" in csp and "manifest-src 'self'" in csp
    c = app.test_client()
    sw = c.get("/sw.js", base_url=LOOP)
    assert sw.status_code == 200 and sw.mimetype == "text/javascript"
    man = c.get("/manifest.webmanifest", base_url=LOOP).get_json(force=True)
    purposes = {(i["src"], i.get("purpose", "any")) for i in man["icons"]}
    assert ("icon-192.png", "any") in purposes and ("icon-512.png", "any") in purposes
    assert ("icon-maskable-512.png", "maskable") in purposes and any(s == "icon.svg" for s, _ in purposes)
    for i in man["icons"]:
        assert c.get("/" + i["src"], base_url=LOOP).status_code == 200
    m.helper.shutdown(wait=True)


def test_intake_batches_reads_fixture_json(root):
    m, app = make(root)
    c = app.test_client()
    assert c.get("/api/intake/batches", base_url=LOOP).status_code == 403    # cookie-guarded like other GETs
    c.get("/", base_url=LOOP)
    assert c.get("/api/intake/batches", base_url=LOOP).get_json() == {"batches": []}
    d = paths.work() / "intake"
    now = time.time()
    for i, (b, state) in enumerate([("batchAAA1", "uploading"), ("batchBBB2", "submitted")]):
        (d / b).mkdir(parents=True)
        (d / b / "batch.json").write_text(json.dumps({
            "batch_id": b, "label": f"class {i}", "state": state, "take": "t1" if state == "submitted" else None,
            "bytes": 2_000_000, "received": 1_000_000 * (i + 1), "created": now + i, "updated": now + i,
            "files": [{"file_id": "x"}, {"file_id": "y"}]}))
    (d / "broken01").mkdir()
    (d / "broken01" / "batch.json").write_text("{nope")
    (d / "devices.json").write_text("{}")
    out = c.get("/api/intake/batches", base_url=LOOP).get_json()["batches"]
    assert [x["batch_id"] for x in out] == ["batchBBB2", "batchAAA1"]          # newest first, broken skipped
    assert out[0] == {"batch_id": "batchBBB2", "label": "class 1", "state": "submitted", "take": "t1",
                      "bytes": 2_000_000, "received": 2_000_000, "created": now + 1, "updated": now + 1, "files": 2}
    for k in range(25):
        (d / f"many{k:05d}").mkdir()
        (d / f"many{k:05d}" / "batch.json").write_text(json.dumps({"batch_id": f"many{k:05d}", "created": now - k}))
    assert len(c.get("/api/intake/batches", base_url=LOOP).get_json()["batches"]) == 20
    m.helper.shutdown(wait=True)


def test_loopback_host_on_monitor_port_range_allowed_for_adb_reverse(root):
    # the phone reaches the monitor through `adb reverse tcp:8790 tcp:<bound port>`: its Host says 8790
    m = server.Monitor(port=8791, poller=FakePoller())
    c = server.create_app(m).test_client()
    assert c.get("/", base_url="http://127.0.0.1:8790").status_code == 200
    assert c.get("/", base_url="http://localhost:8799").status_code == 200
    assert c.get("/", base_url="http://127.0.0.1:9000").status_code == 403
    assert c.get("/", base_url="http://evil.example:8790").status_code == 403
