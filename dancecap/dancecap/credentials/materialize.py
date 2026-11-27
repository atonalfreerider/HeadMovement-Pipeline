"""Write a bundle back to files on a pod / Colab VM (or a fresh home), and wipe them afterwards.

Every file is created 0600 (the .pub 0644) in a 0700 directory via os.open(O_CREAT|O_WRONLY|O_TRUNC, 0o600).
~/.config/hm/cred.env holds `export` lines with PATHS only, never values; source it to point the tools at the files:
  GOOGLE_APPLICATION_CREDENTIALS, PYTHON_KEYRING_BACKEND, RCLONE_CONFIG, HF_TOKEN_FILE, RUNPOD_ACCOUNT_KEY_FILE,
  HM_COLAB_CLI_ARGS="--auth adc"
~/.config/hm/materialized.json lists the written paths; `wipe` zeroes, fsyncs and unlinks each one.

A file that already exists with different content is never overwritten (pass force=True), and an existing file with
identical content is left out of the manifest, so `wipe` can never delete the owner's own copy of a key.
"""
from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path
from typing import MutableMapping

from .bundle import BundleError, VERSION, entry, from_bytes, now_iso, source_host, validate
from .redact import REDACTOR
from .sources import KIND_OF, NAMES

MANIFEST = ".config/hm/materialized.json"
CRED_ENV = ".config/hm/cred.env"
_RCLONE = ".config/rclone/rclone.conf"
_RCLONE_PRIVATE = ".config/hm/rclone.conf"  # used when ~/.config/rclone/rclone.conf already holds other remotes
_TEMPLATE_MARK = "{{"  # an unsubstituted Runpod secret template, e.g. {{ RUNPOD_SECRET_hm_colab_oauth }}


_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


class MaterializeError(RuntimeError):
    pass


def env_key(name: str) -> str:
    return "HM_CRED_" + name.upper()


def _bundle_from_values(values: dict[str, str]) -> dict:
    created = now_iso()
    secrets = [entry(n, KIND_OF[n], f"env:{env_key(n)}", v, created) for n, v in values.items()]
    return validate({"schema": "hm-credentials", "version": VERSION, "created": created,
                     "source_host": source_host(), "secrets": secrets})


def load_from_env(environ: MutableMapping[str, str] | None = None, *, warn=None) -> dict:
    """HM_CRED_BUNDLE=<bundle JSON>, else HM_CRED_<NAME>=<value> per allowlisted name. Every key read is removed from
    the environment (os.environ removal also unsets it for child processes)."""
    e = os.environ if environ is None else environ
    raw = e.pop("HM_CRED_BUNDLE", None)
    values: dict[str, str] = {}
    for n in NAMES:
        v = e.pop(env_key(n), None)
        if v is None:
            continue
        REDACTOR.register(v)
        if v.strip().startswith(_TEMPLATE_MARK):
            if warn:
                warn(f"warning: {env_key(n)} is an unsubstituted secret template; skipped")
            continue
        values[n] = v
    if raw is not None:
        REDACTOR.register(raw)
        return from_bytes(raw.encode("utf-8"))
    if not values:
        raise MaterializeError("no HM_CRED_BUNDLE or HM_CRED_<NAME> variables in the environment")
    return _bundle_from_values(values)


def load_from_stdin(stream=None) -> dict:
    stream = stream if stream is not None else sys.stdin.buffer
    data = stream.read(1024 * 1024 + 1)
    if isinstance(data, str):
        data = data.encode("utf-8")
    return from_bytes(data)


def _ensure_dir(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    if (d.stat().st_mode & 0o777) != 0o700:
        os.chmod(d, 0o700)


def _write(path: Path, data: bytes, mode: int, *, force: bool, owned: set[str]) -> bool:
    """Write `data` at `path`; returns True if this run owns the file (it goes in the manifest)."""
    _ensure_dir(path.parent)
    if path.is_symlink():  # never write a secret through a link to somewhere else
        raise MaterializeError(f"{path} is a symlink; refusing to write a secret through it")
    if path.exists() and str(path) not in owned:
        try:
            same = path.read_bytes() == data
        except OSError:
            same = False
        if same:
            os.chmod(path, mode)
            return False
        if not force:
            raise MaterializeError(f"{path} exists with different content (pass --force to replace it)")
    fd = os.open(str(path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC | _NOFOLLOW, mode)
    try:
        os.fchmod(fd, mode)
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            view = view[n:]
        os.fsync(fd)
    finally:
        os.close(fd)
    return True


def _read_manifest(home: Path) -> dict:
    p = home / MANIFEST
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _rclone_target(home: Path, section: str) -> Path:
    shared = home / _RCLONE
    if shared.exists():
        text = shared.read_text(encoding="utf-8", errors="replace")
        others = [ln.strip() for ln in text.splitlines()
                  if ln.strip().startswith("[") and ln.strip() != section.splitlines()[0].strip()]
        if others and text != section:
            return home / _RCLONE_PRIVATE
    return shared


def write_all(bundle: dict, home: str | os.PathLike | None = None, *, force: bool = False) -> list[dict]:
    """Write every secret of `bundle` under `home`; returns [{name, kind, fingerprint, paths}] (no values)."""
    validate(bundle)
    home = Path(home if home is not None else Path.home()).expanduser()
    prev = _read_manifest(home)
    owned = {w["path"] for w in prev.get("written", []) if isinstance(w, dict) and "path" in w}
    written: list[dict] = [w for w in prev.get("written", []) if isinstance(w, dict) and "path" in w]
    env_lines: dict[str, str] = {}
    out = []

    def put(name: str, rel_or_path, data: bytes, mode: int = 0o600) -> str:
        p = rel_or_path if isinstance(rel_or_path, Path) else home / rel_or_path
        if _write(p, data, mode, force=force, owned=owned) and str(p) not in {w["path"] for w in written}:
            written.append({"path": str(p), "name": name})
        return str(p)

    for s in bundle["secrets"]:
        name, kind, value = s["name"], s["kind"], s["value"]
        REDACTOR.register(value)
        paths = []
        if kind == "colab_oauth":
            data = (value if value.endswith("\n") else value + "\n").encode()
            adc = put(name, ".config/hm/colab_adc.json", data)
            paths += [adc, put(name, ".config/colab-cli/token.json", data)]
            env_lines["GOOGLE_APPLICATION_CREDENTIALS"] = adc
            env_lines["PYTHON_KEYRING_BACKEND"] = "keyring.backends.fail.Keyring"
            env_lines["HM_COLAB_CLI_ARGS"] = "--auth adc"
        elif kind == "rclone_drive":
            text = value if value.endswith("\n") else value + "\n"
            p = put(name, _rclone_target(home, text), text.encode())
            paths.append(p)
            env_lines["RCLONE_CONFIG"] = p
        elif kind == "ssh_private_key":
            doc = json.loads(value)
            paths.append(put(name, ".ssh/runpod_dancecap", doc["private"].encode()))
            paths.append(put(name, ".ssh/runpod_dancecap.pub", doc["public"].encode(), 0o644))
        elif kind == "hf_token":
            p = put(name, ".config/hm/hf_token", value.strip().encode())
            paths.append(p)
            env_lines["HF_TOKEN_FILE"] = p
        elif kind == "runpod_api_key":
            p = put(name, ".config/hm/runpod_api_key", value.strip().encode())
            paths.append(p)
            env_lines["RUNPOD_ACCOUNT_KEY_FILE"] = p
        out.append({"name": name, "kind": kind, "fingerprint": s["fingerprint"], "paths": paths})

    order = ("GOOGLE_APPLICATION_CREDENTIALS", "PYTHON_KEYRING_BACKEND", "RCLONE_CONFIG", "HF_TOKEN_FILE",
             "RUNPOD_ACCOUNT_KEY_FILE", "HM_COLAB_CLI_ARGS")
    body = "# written by python -m dancecap.credentials materialize: paths only, no secret values\n" + "".join(
        f"export {k}={shlex.quote(env_lines[k])}\n" for k in order if k in env_lines)
    put("cred_env", CRED_ENV, body.encode())
    manifest = {"schema": "hm-materialized", "version": 1, "created": now_iso(), "written": written}
    _write(home / MANIFEST, (json.dumps(manifest, indent=1) + "\n").encode(), 0o600, force=True,
           owned={str(home / MANIFEST)})
    return out


def _zero_unlink(p: Path) -> None:
    try:
        size = p.stat().st_size
        fd = os.open(str(p), os.O_WRONLY | _NOFOLLOW)
        try:
            chunk = b"\0" * min(size, 65536)
            left = size
            while left > 0:
                n = os.write(fd, chunk[:min(left, len(chunk))])
                left -= n
            os.fsync(fd)
        finally:
            os.close(fd)
    except FileNotFoundError:
        return
    except OSError:  # e.g. ELOOP from O_NOFOLLOW: fall through and just unlink
        pass
    p.unlink(missing_ok=True)


def wipe(home: str | os.PathLike | None = None) -> list[str]:
    """Zero, fsync and unlink every path in the manifest, then the manifest. Returns the removed paths."""
    home = Path(home if home is not None else Path.home()).expanduser()
    m = _read_manifest(home)
    removed = []
    home_r = home.resolve()
    for w in m.get("written", []):
        raw = w.get("path") if isinstance(w, dict) else None
        if not isinstance(raw, str) or not raw:
            continue
        p = Path(raw)
        # the manifest is only trusted for files this tool could have written: absolute, under `home`, no `..`
        if not p.is_absolute() or ".." in p.parts:
            continue
        try:
            p.parent.resolve().relative_to(home_r)
        except (ValueError, OSError):
            continue
        if p.is_symlink():  # unlink the link itself, never zero whatever it points at
            p.unlink(missing_ok=True)
            removed.append(str(p))
        elif p.is_file():
            _zero_unlink(p)
            removed.append(str(p))
    mp = home / MANIFEST
    if mp.exists():
        _zero_unlink(mp)
        removed.append(str(mp))
    hm = home / ".config/hm"
    try:
        hm.rmdir()  # only when empty
    except OSError:
        pass
    return removed


__all__ = ["BundleError", "MaterializeError", "env_key", "load_from_env", "load_from_stdin", "wipe", "write_all"]
