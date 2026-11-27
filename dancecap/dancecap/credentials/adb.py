"""Push a bundle into the ClassCap app's private storage over adb.

The bytes travel on adb's stdin into `run-as dev.hm.intake sh -c '...'` (never argv, never a temp file on either
side), are written as bundle.json.part under umask 077 and renamed, then the mode is checked to be 600. run-as needs
a debuggable build (the sideloaded ClassCap APK is one).
Delivery path: /data/user/0/dev.hm.intake/files/secrets-import/bundle.json
"""
from __future__ import annotations

import os
import shlex
import subprocess

from .redact import REDACTOR

PACKAGE = "dev.hm.intake"
ACTIVITY = f"{PACKAGE}/.MainActivity"
IMPORT_DIR = "files/secrets-import"
IMPORT_PATH = f"{IMPORT_DIR}/bundle.json"
_WRITE = (f"umask 077; mkdir -p {IMPORT_DIR} && cat > {IMPORT_PATH}.part && "
          f"mv -f {IMPORT_PATH}.part {IMPORT_PATH}")
_STAT = f"stat -c %a {IMPORT_PATH}"
_RM_PART = f"rm -f {IMPORT_PATH}.part"


class AdbError(RuntimeError):
    pass


def _adb() -> str:
    return os.environ.get("HM_CRED_ADB") or "adb"


def _run(argv: list[str], *, data: bytes | None = None, timeout: float = 60) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(argv, input=data, capture_output=True, timeout=timeout,
                              stdin=None if data is not None else subprocess.DEVNULL)
    except FileNotFoundError:
        raise AdbError("adb not found (install platform-tools or put adb on PATH)") from None
    except subprocess.TimeoutExpired:
        raise AdbError(f"adb timed out after {timeout:.0f} s: {' '.join(argv[:4])} ...") from None


def _err(r: subprocess.CompletedProcess) -> str:
    text = (r.stderr or b"").decode("utf-8", "replace").strip() or (r.stdout or b"").decode("utf-8", "replace").strip()
    # scrub BEFORE truncating: cutting first could split an echoed value so the exact-match scrub misses its tail
    return REDACTOR.scrub(text)[-800:]


def _run_as(script: str) -> list[str]:
    """adb joins its trailing args with spaces into a device shell line, so the sh -c script is quoted once here;
    the device shell unquotes it and run-as gets exactly ["sh", "-c", script]."""
    return ["run-as", PACKAGE, "sh", "-c", shlex.quote(script)]


def devices() -> list[str]:
    """Serials of attached devices in the `device` state (unauthorized/offline ones are excluded)."""
    r = _run([_adb(), "devices"], timeout=20)
    if r.returncode != 0:
        raise AdbError(f"adb devices failed: {_err(r)}")
    out = []
    for line in r.stdout.decode("utf-8", "replace").splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            out.append(parts[0])
    return out


def pick_serial(serial: str | None = None) -> str:
    """--serial, else $ANDROID_SERIAL, else the single attached device."""
    chosen = serial or os.environ.get("ANDROID_SERIAL") or ""
    attached = devices()
    if chosen:
        if chosen not in attached:
            raise AdbError(f"device {chosen} is not attached/authorized (attached: {', '.join(attached) or 'none'})")
        return chosen
    if not attached:
        raise AdbError("no device attached (plug the phone in and accept the USB debugging prompt)")
    if len(attached) > 1:
        raise AdbError(f"{len(attached)} devices attached ({', '.join(attached)}): pass --serial or set ANDROID_SERIAL")
    return attached[0]


def push_bundle(serial: str, data: bytes) -> None:
    try:
        r = _run([_adb(), "-s", serial, "exec-in", *_run_as(_WRITE)], data=data, timeout=60)
    except AdbError:
        _remove_part(serial)
        raise
    if r.returncode != 0:
        _remove_part(serial)
        raise AdbError(f"writing the bundle failed: {_err(r)}")
    r = _run([_adb(), "-s", serial, "exec-out", *_run_as(_STAT)], timeout=30)
    mode = (r.stdout or b"").decode("utf-8", "replace").strip()
    if r.returncode != 0 or mode != "600":
        raise AdbError(f"bundle mode check failed (got {mode or 'nothing'}): {_err(r)}")


def _remove_part(serial: str) -> None:
    """Best effort: a transfer that died midway must not leave a plaintext partial bundle in the app's storage."""
    try:
        _run([_adb(), "-s", serial, "exec-out", *_run_as(_RM_PART)], timeout=20)
    except AdbError:
        pass


def launch_app(serial: str) -> None:
    r = _run([_adb(), "-s", serial, "shell", "am", "start", "-n", ACTIVITY], timeout=30)
    if r.returncode != 0:
        raise AdbError(f"launching {ACTIVITY} failed: {_err(r)}")
