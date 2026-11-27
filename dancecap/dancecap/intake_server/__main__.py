"""python -m dancecap.intake_server serve | pair | pair-headset | devices | settings | remote-setup | remote-check | upload
(see the package docstring and docs/REMOTE_AND_HEADSET.md)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlsplit

from . import CHUNK_BYTES, DEFAULT_PORT
from .auth import Devices, Settings
from .store import default_root

APP_PACKAGE = "dev.hm.intake"


def _root(a) -> Path:
    r = Path(a.root) if getattr(a, "root", None) else default_root()
    r.mkdir(parents=True, exist_ok=True)
    return r


def cmd_serve(a) -> int:
    from .app import serve
    serve(port=a.port, no_launch=a.no_launch, root=Path(a.root) if a.root else None)
    return 0


def cmd_pair(a) -> int:
    dev = Devices(_root(a))
    if a.revoke:
        if not dev.revoke(a.revoke):
            print(f"no device {a.revoke!r}", file=sys.stderr)
            return 1
        print(f"revoked {a.revoke}: its token no longer works")
        return 0
    if not a.device:
        print("pair: --device NAME or --revoke NAME", file=sys.stderr)
        return 2
    try:
        token = dev.pair(a.device)
    except ValueError as e:
        print(f"pair: {e}", file=sys.stderr)
        return 2
    uri = f"hmintake://pair?u={quote(a.url, safe='')}&t={token}&d={quote(a.device, safe='')}"
    # printed once, never logged: only sha256(token) is stored (work/intake/devices.json)
    print(uri)
    print(pair_command(uri, a.url))
    return 0


# hosts the app accepts from a deep link (Pairing.LOCAL_HTTP_HOSTS): anything else must be pasted in Settings
DEEP_LINK_HOSTS = ("127.0.0.1", "localhost", "10.0.2.2")


def pair_command(uri: str, url: str) -> str:
    """The second line `pair` prints. adb joins the words after `shell` with spaces and runs them through the phone's
    sh, so the whole remote command is double-quoted here (the PC shell strips those) and the link is single-quoted
    inside it (the phone shell strips those); otherwise the phone's sh splits the link at `&` and the token is lost."""
    host = (urlsplit(url).hostname or "").lower()
    if host not in DEEP_LINK_HOSTS:
        return f"paste the link above into ClassCap Settings -> Pairing (deep links only pair to {', '.join(DEEP_LINK_HOSTS)})"
    return f"adb shell \"am start -a android.intent.action.VIEW -d '{uri}' {APP_PACKAGE}\""


def cmd_devices(a) -> int:
    for d in Devices(_root(a)).listing():
        seen = time.strftime('%Y-%m-%d %H:%M', time.localtime(d['last_seen'])) if d.get('last_seen') else "never"
        print(f"{d['device']:<20} {d['kind']:<8} {d.get('tier') or '':<10} {'revoked' if d['revoked'] else 'active':<8} "
              f"paired {time.strftime('%Y-%m-%d %H:%M', time.localtime(d['created'] or 0))}  last seen {seen}")
    return 0


# ------------------------------------------------------------------------------------------------ headset pairing

HEADSET_SYNC = "/sdcard/Android/data/com.headmovement.viewer/files/hm_classes/sync.json"


def sync_doc(name: str, urls: list[str], token: str, existing: dict | None = None) -> dict:
    """Merge the PC pairing (urls + token) into an existing sync.json, preserving any phone `servers` entries."""
    doc = dict(existing) if isinstance(existing, dict) else {}
    doc.update({"schema": 1, "headset": name, "urls": urls, "token": token})
    return doc


def _read_existing_sync_file(path: Path) -> dict | None:
    try:
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        pass
    return None


def _read_existing_sync_adb(pub, adb: str, serial: str) -> dict | None:
    try:
        raw = pub.adb_run(adb, serial, "shell", f"if [ -f {HEADSET_SYNC} ]; then cat {HEADSET_SYNC}; fi", timeout=30)
        if raw and raw.strip():
            doc = json.loads(raw)
            return doc if isinstance(doc, dict) else None
    except Exception:  # noqa: BLE001 - absent or unreadable sync.json: start fresh
        pass
    return None


def _write_private(path: Path, doc: dict) -> None:
    """Write a file only its owner can read (0600), atomically; the token never passes through a world-readable file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".sync_", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc, indent=1) + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def cmd_pair_headset(a) -> int:
    from .. import publish as pub
    for u in a.url:
        sp = urlsplit(u)
        if sp.scheme not in ("http", "https") or not sp.hostname:
            print(f"pair-headset: --url {u!r}: http(s)://host[:port]", file=sys.stderr)
            return 2
        if sp.scheme == "http" and sp.hostname not in ("127.0.0.1", "localhost"):
            print(f"pair-headset: --url {u!r}: plain http only to 127.0.0.1 (adb reverse); use the Tailscale https "
                  "address otherwise", file=sys.stderr)
            return 2
    if bool(a.adb) == bool(a.out):
        print("pair-headset: give --adb SERIAL (push it to the headset) or --out PATH (write it here)", file=sys.stderr)
        return 2
    adb = None
    if a.adb:
        adb = pub.find_adb()
        if not adb:
            print("pair-headset: adb not found (PATH or ~/Android/Sdk/platform-tools/adb)", file=sys.stderr)
            return 2
    hm_classes = os.path.dirname(HEADSET_SYNC)
    files_dir = os.path.dirname(hm_classes)
    if adb:
        # the viewer must have run once: its files/ folder is then the app's own. A folder the shell makes is owner
        # shell, mode 770, which the app cannot list (head-movement/docs/QUEST.md), so it would never see sync.json.
        try:
            out = pub.adb_run(adb, a.adb, "shell", f"if [ -d {files_dir} ]; then echo HM_OK; else echo HM_MISSING; fi",
                              timeout=60)
        except (pub.PublishError, OSError, subprocess.SubprocessError) as e:
            print(f"pair-headset: {e}", file=sys.stderr)
            return 1
        if "HM_OK" not in out:
            print(f"pair-headset: {files_dir} does not exist: install the viewer, start it once on the headset, quit "
                  "it, then pair again (nothing was paired)", file=sys.stderr)
            return 1
    dev = Devices(_root(a))
    try:
        token = dev.pair(a.name, kind="headset", tier=a.tier)
    except ValueError as e:
        print(f"pair-headset: {e}", file=sys.stderr)
        return 2
    existing = _read_existing_sync_file(Path(a.out)) if a.out else _read_existing_sync_adb(pub, adb, a.adb)
    doc = sync_doc(a.name, list(a.url), token, existing=existing)
    if a.out:
        _write_private(Path(a.out), doc)
        print(f"paired headset {a.name}")
        return 0
    tmpdir = Path(tempfile.mkdtemp(prefix="hm_pair_"))
    local = tmpdir / "sync.json"
    remote_tmp = "/data/local/tmp/hm_sync.json"
    try:
        _write_private(local, doc)
        # hm_classes: the viewer writes its downloads here, so a shell-made folder must be open to it (777); when the
        # viewer made it itself the chmod is refused and not needed.
        pub.adb_run(adb, a.adb, "shell", f"mkdir -p {hm_classes} && {{ chmod 777 {hm_classes} 2>/dev/null; true; }}")
        pub.adb_run(adb, a.adb, "push", str(local), remote_tmp)
        pub.adb_run(adb, a.adb, "shell", f"cp {remote_tmp} {HEADSET_SYNC} && chmod 644 {HEADSET_SYNC}; "
                                          f"rc=$?; rm -f {remote_tmp}; exit $rc")
    except (pub.PublishError, OSError, subprocess.SubprocessError) as e:
        dev.revoke(a.name)   # the token never reached the headset: it must not stay valid
        print(f"pair-headset: {e} (the new token was revoked; nothing was paired)", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print(f"paired headset {a.name}")
    return 0


# ------------------------------------------------------------------------------------------------ Tailscale helpers

MONITOR_RESTART = "python -m dancecap.pipeline monitor --launch --no-window --replace"
SERVE_CMDS = ("tailscale serve --bg --https=8443 8800", "tailscale serve --bg 8790")


def _monitor_settings_path() -> Path:
    from ..pipeline import paths
    return paths.monitor_dir() / "settings.json"


def merge_monitor_remote(host: str, login: str) -> dict:
    from .store import read_json, write_json_atomic
    p = _monitor_settings_path()
    s = read_json(p, {}) or {}
    s = s if isinstance(s, dict) else {}
    r = dict(s.get("remote") or {}) if isinstance(s.get("remote"), dict) else {}
    hosts = [str(h).strip().lower() for h in r.get("hosts") or [] if str(h).strip()]
    logins = [str(x).strip() for x in r.get("allowed_logins") or [] if str(x).strip()]
    if host.lower() not in hosts:
        hosts.append(host.lower())
    if login not in logins:
        logins.append(login)
    s["remote"] = dict(r, enabled=True, hosts=hosts, allowed_logins=logins)
    write_json_atomic(p, s)
    return s


def _tailscale(*args: str, timeout: float = 15) -> tuple[int, str]:
    exe = shutil.which("tailscale")
    if not exe:
        return 127, "tailscale not installed"
    try:
        r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        return 1, str(e)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def cmd_remote_setup(a) -> int:
    host = a.host.strip().lower().rstrip(".")
    if not host or "/" in host or ":" in host:
        print("remote-setup: --host is the tailnet name only, e.g. hm-pc.tail1234.ts.net", file=sys.stderr)
        return 2
    s = Settings(_root(a))
    s.update_remote(enable=True, hosts=[f"{host}:{a.intake_port}"], logins=[a.login])
    merge_monitor_remote(host, a.login)
    print(f"intake server: remote on for https://{host}:{a.intake_port} (login {a.login}); it reads the change by "
          "itself")
    print(f"Pipeline Monitor: remote on for https://{host}/ (work/monitor/settings.json); restart it to apply:\n"
          f"  {MONITOR_RESTART}")
    if a.apply_serve:
        code, out = _tailscale("status", "--json")
        if code != 0:
            print(f"--apply-serve: tailscale does not answer without sudo ({out.strip()[:200]}). Run yourself:\n  "
                  + "\n  ".join(SERVE_CMDS))
            return 1
        for c in SERVE_CMDS:
            code, out = _tailscale(*c.split()[1:], timeout=60)
            print(f"$ {c}\n{out.strip()}")
            if code != 0:
                print("--apply-serve: that failed; if it asks for root, run once: sudo tailscale set --operator=$USER")
                return 1
    else:
        print("then expose them to your tailnet (never funnel):\n  " + "\n  ".join(SERVE_CMDS))
    return 0


def _serve_handlers(js: dict) -> dict[str, str]:
    """{"<host>:<port>": proxy target} from `tailscale serve status --json`."""
    out = {}
    for hp, web in (js.get("Web") or {}).items():
        for _path, h in ((web or {}).get("Handlers") or {}).items():
            if isinstance(h, dict) and h.get("Proxy"):
                out[str(hp).lower()] = str(h["Proxy"])
    return out


def cmd_remote_check(a) -> int:
    todo: list[str] = []
    ok_all = True

    def line(ok: bool | None, msg: str):
        nonlocal ok_all
        if ok is False:
            ok_all = False
        print(f"[{'ok' if ok else '--' if ok is None else 'MISSING'}] {msg}")

    host = (a.host or "").strip().lower().rstrip(".")
    if not shutil.which("tailscale"):
        line(False, "tailscale is not installed on this PC")
        todo += ["install Tailscale and sign in (docs/REMOTE_AND_HEADSET.md 3.1): sudo apt-get install tailscale; "
                 "sudo tailscale up --hostname=hm-pc; sudo tailscale set --operator=$USER"]
    else:
        code, out = _tailscale("version")
        line(code == 0, f"tailscale {out.splitlines()[0] if out.strip() else '?'}")
        code, out = _tailscale("status", "--json")
        st = {}
        try:
            st = json.loads(out) if code == 0 else {}
        except ValueError:
            pass
        logged_in = st.get("BackendState") == "Running"
        line(logged_in, f"logged in (state {st.get('BackendState') or '?'})")
        if not logged_in:
            todo.append("sudo tailscale up --hostname=hm-pc  (sign in with your own account)")
        dns = str(((st.get("Self") or {}).get("DNSName")) or "").rstrip(".").lower()
        if dns and not host:
            host = dns
        code, out = _tailscale("serve", "status", "--json")
        sj = {}
        try:
            sj = json.loads(out) if code == 0 and out.strip() else {}
        except ValueError:
            pass
        hs = _serve_handlers(sj)
        intake = any(k.endswith(":8443") and v.rstrip("/").endswith(":8800") for k, v in hs.items())
        mon = any(k.endswith(":443") and v.rstrip("/").endswith(":8790") for k, v in hs.items())
        line(intake, "tailscale serve :8443 -> 127.0.0.1:8800 (intake)")
        line(mon, "tailscale serve :443 -> 127.0.0.1:8790 (monitor)")
        if not intake:
            todo.append(SERVE_CMDS[0])
        if not mon:
            todo.append(SERVE_CMDS[1])
        funnel = [k for k, v in (sj.get("AllowFunnel") or {}).items() if v]
        if funnel:
            ok_all = False
            print("!" * 78 + f"\n!! FUNNEL IS ON for {', '.join(funnel)}: participants' data is on the PUBLIC internet."
                  "\n!! Turn it off now: tailscale funnel reset   (or: tailscale serve reset, then re-add serve)\n"
                  + "!" * 78)
            todo.insert(0, "tailscale funnel reset")
    rem = Settings(_root(a)).remote()
    ih = f"{host}:8443" if host else None
    i_ok = rem["enabled"] and bool(rem["allowed_logins"]) and (ih in rem["hosts"] or host in rem["hosts"]
                                                                if host else bool(rem["hosts"]))
    line(i_ok, f"intake remote mode (enabled={rem['enabled']}, hosts={rem['hosts']}, "
               f"{len(rem['allowed_logins'])} login(s))")
    from .store import read_json
    ms = read_json(_monitor_settings_path(), {}) or {}
    mr = ms.get("remote") if isinstance(ms, dict) and isinstance(ms.get("remote"), dict) else {}
    mhosts = [str(h).strip().lower() for h in mr.get("hosts") or []]
    m_ok = mr.get("enabled") is True and bool(mr.get("allowed_logins")) and (host in mhosts if host else bool(mhosts))
    line(m_ok, f"monitor remote mode (enabled={mr.get('enabled') is True}, hosts={mhosts}); restart the monitor "
               "after a change")
    if not (i_ok and m_ok):
        todo.append(f"python -m dancecap.intake_server remote-setup --host {host or 'hm-pc.<tailnet>.ts.net'} "
                    "--login <your-tailscale-login>   (then restart the monitor: " + MONITOR_RESTART + ")")
    if a.probe:
        if not host:
            line(False, "probe: no host (pass --host)")
        else:
            url = f"https://{host}:8443/v1/health"
            try:
                with urllib.request.urlopen(url, timeout=10) as r:
                    good = r.status == 200 and json.loads(r.read() or b"{}").get("ok") is True
            except (urllib.error.URLError, OSError, ValueError) as e:
                good = False
                print(f"     probe error: {e}")
            line(good, f"probe {url}")
    else:
        line(None, "probe skipped (--probe to GET https://<host>:8443/v1/health)")
    if todo:
        print("\nstill to do (owner):")
        for t in todo:
            print(f"  {t}")
    else:
        print("\nremote access is complete")
    return 0 if ok_all and not todo else 1


def cmd_settings(a) -> int:
    s = Settings(_root(a))
    enable = True if a.enable_remote else False if a.disable_remote else None
    if enable is not None or a.remote_host or a.allow_login:
        s.update_remote(enable=enable, hosts=a.remote_host, logins=a.allow_login)
    print(json.dumps(s.all(), indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ reference client

class Http:
    def __init__(self, url: str, token: str):
        self.url, self.token = url.rstrip("/"), token

    def call(self, method: str, path: str, body=None, data: bytes | None = None, headers: dict | None = None):
        h = {"Authorization": f"Bearer {self.token}"}
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"null")
            except ValueError:
                return e.code, None


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def _person(v: str | None) -> dict | None:
    if not v:
        return None
    name, _, st = v.rpartition(":")
    return {"name": name, "stature_m": float(st)}


def upload_files(http: Http, files: list[Path], label: str, batch_id: str | None = None, chunk: int = CHUNK_BYTES,
                 log=print) -> tuple[str, dict]:
    shas = [_sha256(p) for p in files]
    b = batch_id or ("cli-" + hashlib.sha256("|".join(shas).encode()).hexdigest()[:24])
    meta = [{"file_id": f"f{i:02d}-{s[:12]}", "name": p.name, "size": p.stat().st_size, "sha256": s,
             "mtime": None, "received_via": "picker"} for i, (p, s) in enumerate(zip(files, shas))]
    code, res = http.call("POST", "/v1/batches", {"batch_id": b, "label": label, "device": "cli", "files": meta})
    if code not in (200, 201):
        raise RuntimeError(f"create batch: HTTP {code} {res}")
    chunk = min(chunk, int(res.get("chunk_bytes") or chunk))
    for p, m in zip(files, meta):
        fid, size = m["file_id"], m["size"]
        for attempt in range(3):
            code, st = http.call("GET", f"/v1/batches/{b}/files/{fid}")
            if code != 200:
                raise RuntimeError(f"status {p.name}: HTTP {code} {st}")
            off = st["received"]
            if st["done"]:
                break
            with open(p, "rb") as f:
                f.seek(off)
                while off < size:
                    data = f.read(chunk)
                    end = off + len(data) - 1
                    code, r = http.call("PUT", f"/v1/batches/{b}/files/{fid}", data=data, headers={
                        "Content-Type": "application/octet-stream", "Content-Range": f"bytes {off}-{end}/{size}"})
                    if code == 200:
                        off = r["received"]
                    elif code == 409:
                        off = r["error"]["details"]["received"]
                        f.seek(off)
                    elif code == 422 and r and r["error"]["code"] == "sha256_mismatch":
                        break
                    elif code == 429:
                        time.sleep(1.0)
                        f.seek(off)
                    else:
                        raise RuntimeError(f"upload {p.name}: HTTP {code} {r}")
            log(f"[upload] {p.name}: {off}/{size} bytes")
        else:
            raise RuntimeError(f"{p.name}: could not upload a verified copy")
    code, res = http.call("POST", f"/v1/batches/{b}/complete")
    if code != 200:
        raise RuntimeError(f"complete: HTTP {code} {res}")
    return b, res


def cmd_upload(a) -> int:
    http = Http(a.url, a.token)
    files = [Path(f) for f in a.files]
    for f in files:
        if not f.is_file():
            print(f"upload: {f}: no such file", file=sys.stderr)
            return 2
    b, res = upload_files(http, files, a.label, batch_id=a.batch_id)
    print(f"[upload] batch {b} complete")
    for w in res.get("warnings") or []:
        print(f"[upload] warning: {w}")
    if not a.take:
        return 0
    body = {"take": a.take,
            "dancers": {"lead": _person(a.lead), "follow": _person(a.follow)},
            "dance": {"level": a.level, "category": a.category},
            # informational record: owner-attested consent (2026-11-26); --consent-cloud is a no-op kept for scripts
            "consent": {r: {"cloud_processing": True, "publication": True} for r in ("lead", "follow")},
            "song": None, "options": {"speech": bool(a.speech)}}
    body["consent"].update(confirmed_by=a.confirmed_by, confirmed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    code, res = http.call("POST", f"/v1/batches/{b}/submit", body)
    print(json.dumps({"http": code, **(res or {})}, indent=1))
    return 0 if code == 202 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.intake_server")
    ap.add_argument("--root", help="intake root (default dancecap/work/intake)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve", help="run the Intake API on 127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--no-launch", action="store_true", help="submit records the analyze argv but starts nothing")
    p = sub.add_parser("pair", help="pair a phone (prints a one-time pairing link) or revoke one")
    p.add_argument("--device")
    p.add_argument("--url", default=f"http://127.0.0.1:{DEFAULT_PORT}")
    p.add_argument("--revoke", metavar="NAME")
    p = sub.add_parser("pair-headset", help="pair a Quest: mint an hmq_ token and write hm_classes/sync.json")
    p.add_argument("--name", required=True)
    p.add_argument("--tier", default="quest_10k")
    p.add_argument("--adb", metavar="SERIAL", help="push sync.json to this headset over adb")
    p.add_argument("--out", metavar="PATH", help="write sync.json here (mode 0600) instead, for a manual push")
    p.add_argument("--url", action="append", required=True, help="a server address the headset tries, in order")
    sub.add_parser("devices", help="list the paired devices")
    p = sub.add_parser("remote-setup", help="turn on the intake and monitor remote (Tailscale) modes")
    p.add_argument("--host", required=True, help="the PC's tailnet name, e.g. hm-pc.tail1234.ts.net")
    p.add_argument("--login", required=True, help="your Tailscale login (Tailscale-User-Login)")
    p.add_argument("--intake-port", type=int, default=8443)
    p.add_argument("--apply-serve", action="store_true", help="also run the two `tailscale serve` commands (no sudo)")
    p = sub.add_parser("remote-check", help="what remote access still needs")
    p.add_argument("--host", help="the PC's tailnet name (default: from tailscale status)")
    p.add_argument("--probe", action="store_true", help="GET https://<host>:8443/v1/health")
    p = sub.add_parser("settings", help="show or change the remote (Tailscale) settings")
    p.add_argument("--remote-host", action="append", default=[])
    p.add_argument("--allow-login", action="append", default=[])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--enable-remote", action="store_true")
    g.add_argument("--disable-remote", action="store_true")
    p = sub.add_parser("upload", help="reference client: upload files as one batch, complete it, optionally submit")
    p.add_argument("--url", default=f"http://127.0.0.1:{DEFAULT_PORT}")
    p.add_argument("--token", required=True)
    p.add_argument("--label", default="cli upload")
    p.add_argument("--batch-id")
    p.add_argument("--take")
    p.add_argument("--lead", help="NAME:STATURE_M")
    p.add_argument("--follow", help="NAME:STATURE_M")
    p.add_argument("--level", choices=["professional", "intermediate", "novice"], default="intermediate")
    p.add_argument("--category", choices=["demo", "lesson", "jack_and_jill"], default="demo")
    p.add_argument("--consent-cloud", action="store_true", help="no-op, kept for old scripts (consent is owner-attested)")
    p.add_argument("--confirmed-by", default="pc-cli", help="optional informational record of who attested consent")
    p.add_argument("--speech", action="store_true")
    p.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    return {"serve": cmd_serve, "pair": cmd_pair, "pair-headset": cmd_pair_headset, "devices": cmd_devices,
            "settings": cmd_settings, "remote-setup": cmd_remote_setup, "remote-check": cmd_remote_check,
            "upload": cmd_upload}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
