"""Device tokens, the remote (Tailscale) settings, the Host guard, the PUT rate limit and the audit log.

devices.json  {name: {sha256, created, revoked, scopes, kind, tier?}}   only sha256(token) is stored; tokens are compared in
              constant time. hmi_ tokens = phones (scope "intake"), hmq_ tokens = headsets (scope "headset")
device_state.json {name: {last_seen, installed, free_bytes, app_version}}   what a device last reported
settings.json {remote: {enabled: false, hosts: [], allowed_logins: []}}
intake.log    one line per write: time, method, path, device, status, bytes (never a token)
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
from pathlib import Path

from .store import read_json, write_json_atomic

DEVICE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
RATE_PER_MIN = 600
DEFAULT_REMOTE = {"enabled": False, "hosts": [], "allowed_logins": []}


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class _Cached:
    """A JSON file re-read when its mtime changes (the CLI edits it while the server runs)."""

    def __init__(self, path: Path, default):
        self.path, self.default = path, default
        self._sig, self._val = None, None
        self._lock = threading.Lock()

    def get(self):
        try:
            st = self.path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        with self._lock:
            if sig != self._sig or self._val is None:
                v = read_json(self.path, None) if sig else None
                self._val = v if isinstance(v, dict) else self.default()
                self._sig = sig
            return self._val

    def put(self, val: dict) -> None:
        with self._lock:
            write_json_atomic(self.path, val)
            self._sig = None


KINDS = ("phone", "headset")
SCOPE_OF_KIND = {"phone": ["intake"], "headset": ["headset"]}
PREFIX_OF_KIND = {"phone": "hmi_", "headset": "hmq_"}
DEFAULT_TIER = "quest_10k"
TIER_RE = re.compile(r"^quest_[0-9]{1,3}k$")
TOUCH_EVERY_S = 30.0
TOUCH_KEYS = ("last_seen", "installed", "free_bytes", "app_version")


class Devices:
    """devices.json {name: {sha256, created, revoked, scopes, kind, tier?}}: a record without "scopes" / "kind" (paired
    before headsets existed) is a phone with ["intake"]. What a device last reported (last_seen, installed classes,
    free bytes) lives apart in device_state.json, so the server's frequent writes can never undo a pair or a revoke
    the CLI made at the same moment."""

    def __init__(self, root: Path):
        self.f = _Cached(Path(root) / "devices.json", dict)
        self.state = _Cached(Path(root) / "device_state.json", dict)
        self._touched: dict[str, float] = {}
        self._tlock = threading.Lock()

    def pair(self, name: str, kind: str = "phone", tier: str | None = None) -> str:
        if not DEVICE_RE.match(name or ""):
            raise ValueError("device name: 1-32 of [A-Za-z0-9_-]")
        if kind not in KINDS:
            raise ValueError(f"kind: one of {', '.join(KINDS)}")
        if kind == "headset":
            tier = tier or DEFAULT_TIER
            if not TIER_RE.match(tier):
                raise ValueError("tier: quest_<N>k, e.g. quest_10k")
        # 'hmi_' / 'hmq_' prefix: a bare token_urlsafe starts with '-' 1 time in 32, and argparse then reads
        # `--token -x...` as a missing value (seen 2026-11-26 as a flaky test); the prefix also makes leaked tokens
        # greppable and tells a phone token from a headset token at a glance
        token = PREFIX_OF_KIND[kind] + secrets.token_urlsafe(32)
        rec = {"sha256": sha256_hex(token), "created": time.time(), "revoked": False,
               "scopes": list(SCOPE_OF_KIND[kind]), "kind": kind}
        if kind == "headset":
            rec["tier"] = tier
        d = dict(self.f.get())
        d[name] = rec
        self.f.put(d)
        st = dict(self.state.get())
        if st.pop(name, None) is not None:   # a re-paired device starts with a clean report
            self.state.put(st)
        return token

    def revoke(self, name: str) -> bool:
        d = dict(self.f.get())
        if name not in d:
            return False
        d[name] = dict(d[name], revoked=True, revoked_at=time.time())
        self.f.put(d)
        return True

    def record(self, name: str) -> dict | None:
        """The device's record with defaults filled in and its last report merged (never the hash)."""
        rec = self.f.get().get(name)
        if not isinstance(rec, dict):
            return None
        kind = rec.get("kind") if rec.get("kind") in KINDS else "phone"
        out = {"name": name, "kind": kind, "created": rec.get("created"), "revoked": bool(rec.get("revoked")),
               "scopes": self._scopes_of(rec)}
        if kind == "headset":
            out["tier"] = rec.get("tier") if TIER_RE.match(str(rec.get("tier") or "")) else DEFAULT_TIER
        st = self.state.get().get(name)
        st = st if isinstance(st, dict) else {}
        for k in TOUCH_KEYS:
            out[k] = st.get(k)
        return out

    @staticmethod
    def _scopes_of(rec: dict) -> list[str]:
        sc = rec.get("scopes")
        if isinstance(sc, list) and sc and all(isinstance(x, str) for x in sc):
            return list(sc)
        kind = rec.get("kind") if rec.get("kind") in KINDS else "phone"
        return list(SCOPE_OF_KIND[kind])

    def scopes(self, name: str) -> list[str]:
        rec = self.f.get().get(name)
        return self._scopes_of(rec) if isinstance(rec, dict) else []

    def headsets(self) -> list[dict]:
        return [r for r in (self.record(n) for n in sorted(self.f.get())) if r and r["kind"] == "headset"]

    def touch(self, name: str, force: bool = False, **fields) -> bool:
        """Record last_seen (now) and any of installed / free_bytes / app_version for a device. Written atomically,
        at most once per TOUCH_EVERY_S per device unless force (a headset's report is always kept)."""
        now = time.time()
        with self._tlock:
            if not force and now - self._touched.get(name, 0.0) < TOUCH_EVERY_S:
                return False
            self._touched[name] = now
            st = dict(self.state.get())
            cur = dict(st.get(name) or {})
            cur["last_seen"] = now
            cur.update({k: v for k, v in fields.items() if k in TOUCH_KEYS and k != "last_seen"})
            st[name] = cur
            self.state.put(st)
            return True

    def listing(self) -> list[dict]:
        out = []
        for k in sorted(self.f.get()):
            r = self.record(k)
            if r:
                out.append({"device": k, "created": r["created"], "revoked": r["revoked"], "kind": r["kind"],
                            "tier": r.get("tier"), "last_seen": r.get("last_seen")})
        return out

    def check(self, token: str | None) -> str | None:
        """The device name of a valid, unrevoked token (constant-time compare against every stored hash)."""
        if not token:
            return None
        h = sha256_hex(token)
        found = None
        for name, rec in self.f.get().items():
            ok = hmac.compare_digest(h, str((rec or {}).get("sha256") or ""))
            if ok and not rec.get("revoked"):
                found = name
        return found


class Settings:
    def __init__(self, root: Path):
        self.f = _Cached(Path(root) / "settings.json", dict)

    def remote(self) -> dict:
        r = dict(DEFAULT_REMOTE)
        r.update((self.f.get().get("remote") or {}))
        r["hosts"] = [str(h).strip().lower() for h in r.get("hosts") or [] if str(h).strip()]
        r["allowed_logins"] = [str(x).strip() for x in r.get("allowed_logins") or [] if str(x).strip()]
        r["enabled"] = r.get("enabled") is True
        return r

    def all(self) -> dict:
        return dict(self.f.get(), remote=self.remote())

    def update_remote(self, enable: bool | None = None, hosts: list[str] | None = None,
                      logins: list[str] | None = None) -> dict:
        s = dict(self.f.get())
        r = self.remote()
        if enable is not None:
            r["enabled"] = bool(enable)
        for h in hosts or []:
            h = h.strip().lower()
            if h and h not in r["hosts"]:
                r["hosts"].append(h)
        for x in logins or []:
            x = x.strip()
            if x and x not in r["allowed_logins"]:
                r["allowed_logins"].append(x)
        s["remote"] = r
        self.f.put(s)
        return s


def loopback_hosts(port: int) -> set[str]:
    return {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}


def remote_host_match(host: str, hosts: list[str]) -> bool:
    """A configured host with a port matches exactly; one without a port matches that name on any port."""
    host = (host or "").strip().lower()
    name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
    for h in hosts:
        if host == h or (":" not in h and name == h):
            return True
    return False


class RateLimit:
    """Token bucket per device: RATE_PER_MIN chunk PUTs a minute, bursts up to the same number."""

    def __init__(self, per_min: int = RATE_PER_MIN, clock=time.monotonic):
        self.cap, self.rate, self.clock = float(per_min), per_min / 60.0, clock
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            tokens, t = self._b.get(key, (self.cap, now))
            tokens = min(self.cap, tokens + (now - t) * self.rate)
            if tokens < 1.0:
                self._b[key] = (tokens, now)
                return False
            self._b[key] = (tokens - 1.0, now)
            return True


class Audit:
    def __init__(self, root: Path):
        self.path = Path(root) / "intake.log"
        self._lock = threading.Lock()

    def write(self, method: str, path: str, device: str | None, status: int, nbytes: int, note: str = "") -> None:
        line = (f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {method} {path} device={device or '-'} status={status} "
                f"bytes={nbytes}{(' ' + note) if note else ''}\n")
        try:
            with self._lock, open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
        except OSError:
            pass
