"""python -m dancecap.intake_server serve | pair | devices | settings | upload (see the package docstring)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
        print(f"{d['device']:<20} {'revoked' if d['revoked'] else 'active':<8} paired "
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(d['created'] or 0))}")
    return 0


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
            "consent": {r: {"cloud_processing": bool(a.consent_cloud), "publication": False} for r in ("lead", "follow")},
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
    sub.add_parser("devices", help="list the paired devices")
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
    p.add_argument("--consent-cloud", action="store_true")
    p.add_argument("--confirmed-by", default="pc-cli")
    p.add_argument("--speech", action="store_true")
    p.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    return {"serve": cmd_serve, "pair": cmd_pair, "devices": cmd_devices, "settings": cmd_settings,
            "upload": cmd_upload}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
