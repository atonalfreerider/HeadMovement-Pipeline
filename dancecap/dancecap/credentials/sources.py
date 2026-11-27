"""The allowlist of credential sources. Only these exact paths/records are ever read: no glob, no directory listing,
so a decoy or unrelated key next to them (other files in ~/.secrets/api-keys/) can never end up in a bundle.

Env overrides (tests point these at fixtures):
  HM_CRED_HOME      home directory the paths are resolved against (default: the user's home)
  HM_CRED_COLAB_PY  interpreter of the google-colab-cli uv tool (default ~/.local/share/uv/tools/google-colab-cli/bin/python)
  HM_CRED_COLAB_CMD JSON argv list that prints the keyring record on stdout (replaces the keyring read; tests)
  HM_CRED_RCLONE    rclone binary (default: rclone on PATH; falls back to parsing rclone.conf when absent)
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

from .redact import REDACTOR, Secret, fingerprint

KINDS = ("runpod_api_key", "hf_token", "colab_oauth", "rclone_drive", "ssh_private_key")
KEYRING_SERVICE, KEYRING_USER = "google-colab-cli", "oauth_token"
_KEYRING_SNIPPET = ("import keyring,sys;v=keyring.get_password('google-colab-cli','oauth_token');"
                    "sys.stdout.write(v or '')")
COLAB_TIMEOUT_S = 40
RCLONE_REMOTE = "hmdrive"
MAX_FILE_BYTES = 256 * 1024  # a key file larger than this is not a key


class MissingSource(Exception):
    """A source is absent or malformed. `reason` never contains the value."""

    def __init__(self, name: str, reason: str):
        super().__init__(f"{name}: {reason}")
        self.name = name
        self.reason = reason


@dataclass(frozen=True)
class SourceSpec:
    name: str
    kind: str
    reader: Callable[["Env"], str] = field(repr=False)
    source: str  # display form: "~/..." or "keyring:service/user"


@dataclass(frozen=True)
class LoadedSecret:
    name: str
    kind: str
    source: str
    secret: Secret

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.secret.value)


class Env:
    """Resolved paths/commands for one read (from os.environ or a given mapping)."""

    def __init__(self, environ: Mapping[str, str] | None = None):
        e = os.environ if environ is None else environ
        self.home = Path(e.get("HM_CRED_HOME") or Path.home()).expanduser()
        self.colab_py = e.get("HM_CRED_COLAB_PY") or str(
            self.home / ".local/share/uv/tools/google-colab-cli/bin/python")
        self.colab_cmd = e.get("HM_CRED_COLAB_CMD") or ""
        self.rclone = e.get("HM_CRED_RCLONE") or "rclone"

    def path(self, rel: str) -> Path:
        return self.home / rel


def _read_file(env: Env, name: str, rel: str) -> str:
    p = env.path(rel)
    try:
        if not p.is_file():
            raise MissingSource(name, f"~/{rel} not found")
        if p.stat().st_size > MAX_FILE_BYTES:
            raise MissingSource(name, f"~/{rel} is larger than {MAX_FILE_BYTES} bytes")
        text = p.read_text(encoding="utf-8")
    except MissingSource:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise MissingSource(name, f"~/{rel} unreadable ({type(exc).__name__})") from None
    return text


def _stripped_file(name: str, rel: str) -> Callable[[Env], str]:
    def reader(env: Env) -> str:
        v = _read_file(env, name, rel).strip()
        if not v:
            raise MissingSource(name, f"~/{rel} is empty")
        if any(c.isspace() for c in v):
            raise MissingSource(name, f"~/{rel} holds more than one token")
        return v
    return reader


def _colab_oauth(env: Env) -> str:
    name = "colab_oauth"
    if env.colab_cmd:
        try:
            argv = json.loads(env.colab_cmd)
        except ValueError:
            raise MissingSource(name, "HM_CRED_COLAB_CMD is not a JSON argv list") from None
        if not (isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv)):
            raise MissingSource(name, "HM_CRED_COLAB_CMD is not a JSON argv list")
    else:
        if not Path(env.colab_py).is_file():
            raise MissingSource(name, f"colab CLI interpreter not found at {_display(env, Path(env.colab_py))}")
        argv = [env.colab_py, "-I", "-c", _KEYRING_SNIPPET]
    try:
        r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                           timeout=COLAB_TIMEOUT_S, cwd=str(env.home) if env.home.is_dir() else None)
    except subprocess.TimeoutExpired:
        raise MissingSource(name, f"keyring read timed out after {COLAB_TIMEOUT_S} s (locked keyring?)") from None
    except OSError as exc:
        raise MissingSource(name, f"keyring read failed to start ({type(exc).__name__})") from None
    raw = r.stdout.decode("utf-8", "replace").strip()
    if r.returncode != 0:
        raise MissingSource(name, f"keyring read exited {r.returncode}")
    if not raw:
        raise MissingSource(name, "no google-colab-cli/oauth_token record in the keyring (run `colab` once to sign in)")
    try:
        doc = json.loads(raw)
    except ValueError:
        raise MissingSource(name, "keyring record is not JSON") from None
    if not isinstance(doc, dict):
        raise MissingSource(name, "keyring record is not a JSON object")
    REDACTOR.register(raw)
    lacking = [k for k in ("refresh_token", "client_id", "client_secret") if not doc.get(k)]
    if lacking:
        raise MissingSource(name, f"keyring record lacks {', '.join(lacking)}")
    doc["type"] = "authorized_user"  # Google Application Default Credentials form (google.auth, colab --auth adc)
    doc.setdefault("token_uri", "https://oauth2.googleapis.com/token")
    return json.dumps(doc, separators=(",", ":"), sort_keys=True)


def _section_from_conf(text: str, remote: str) -> str:
    out, inside = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            inside = s[1:-1].strip() == remote
            continue
        if inside and s:
            out.append(s)
    return "\n".join([f"[{remote}]", *out]) + "\n" if out else ""


def _rclone_drive(env: Env) -> str:
    name = "rclone_drive"
    conf = env.path(".config/rclone/rclone.conf")
    argv = [env.rclone, "config", "show", RCLONE_REMOTE]
    if conf.is_file():
        argv += ["--config", str(conf)]
    try:
        r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                           timeout=30)
        text = r.stdout.decode("utf-8", "replace") if r.returncode == 0 else ""
    except FileNotFoundError:  # no rclone binary: read the plain (unencrypted) config section directly
        text = _section_from_conf(_read_file(env, name, ".config/rclone/rclone.conf"), RCLONE_REMOTE) \
            if conf.is_file() else ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MissingSource(name, f"rclone config show failed ({type(exc).__name__})") from None
    text = text.strip()
    if not text:
        raise MissingSource(name, f"rclone remote [{RCLONE_REMOTE}] not configured")
    if not text.startswith(f"[{RCLONE_REMOTE}]"):
        text = f"[{RCLONE_REMOTE}]\n" + text
    text += "\n"
    REDACTOR.register(text)
    if "type = drive" not in text:
        raise MissingSource(name, f"rclone remote [{RCLONE_REMOTE}] is not a Google Drive remote")
    return text


def _ssh_key(env: Env) -> str:
    name = "ssh_key"
    priv = _read_file(env, name, ".ssh/runpod_dancecap")
    pub = _read_file(env, name, ".ssh/runpod_dancecap.pub").strip()
    REDACTOR.register(priv)
    if not priv.startswith("-----BEGIN OPENSSH PRIVATE KEY-----"):
        raise MissingSource(name, "~/.ssh/runpod_dancecap is not an OpenSSH private key")
    if not pub.startswith("ssh-ed25519 "):
        raise MissingSource(name, "~/.ssh/runpod_dancecap.pub is not an ssh-ed25519 public key")
    if not priv.endswith("\n"):
        priv += "\n"
    return json.dumps({"private": priv, "public": pub + "\n"}, separators=(",", ":"), sort_keys=True)


ALLOWLIST: tuple[SourceSpec, ...] = (
    SourceSpec("runpod_api_key", "runpod_api_key", _stripped_file("runpod_api_key", ".secrets/api-keys/runpod-key.txt"),
               "~/.secrets/api-keys/runpod-key.txt"),
    SourceSpec("hf_token", "hf_token", _stripped_file("hf_token", ".secrets/api-keys/sam3d-body-key-hf.txt"),
               "~/.secrets/api-keys/sam3d-body-key-hf.txt"),
    SourceSpec("colab_oauth", "colab_oauth", _colab_oauth, f"keyring:{KEYRING_SERVICE}/{KEYRING_USER}"),
    SourceSpec("rclone_drive", "rclone_drive", _rclone_drive, f"~/.config/rclone/rclone.conf#{RCLONE_REMOTE}"),
    SourceSpec("ssh_key", "ssh_private_key", _ssh_key, "~/.ssh/runpod_dancecap"),
)
NAMES = tuple(s.name for s in ALLOWLIST)
KIND_OF = {s.name: s.kind for s in ALLOWLIST}


def _display(env: Env, p: Path) -> str:
    try:
        return "~/" + str(p.relative_to(env.home))
    except ValueError:
        return str(p)


def select(only: str | list[str] | None = None) -> tuple[SourceSpec, ...]:
    """The allowlist, or the subset named in `only` (comma list). Unknown names raise ValueError."""
    if not only:
        return ALLOWLIST
    names = [n.strip() for n in (only.split(",") if isinstance(only, str) else only) if n.strip()]
    unknown = [n for n in names if n not in NAMES]
    if unknown:
        raise ValueError(f"unknown source(s): {', '.join(unknown)} (known: {', '.join(NAMES)})")
    return tuple(s for s in ALLOWLIST if s.name in names)


def read_one(spec: SourceSpec, environ: Mapping[str, str] | None = None) -> LoadedSecret:
    value = spec.reader(Env(environ))
    REDACTOR.register(value)
    return LoadedSecret(spec.name, spec.kind, spec.source, Secret(spec.name, value))


def load(specs=ALLOWLIST, *, skip_missing: bool = False, environ: Mapping[str, str] | None = None,
         warn: Callable[[str], None] | None = None) -> tuple[list[LoadedSecret], list[MissingSource]]:
    """Read each spec. A missing source raises MissingSource, or with skip_missing is returned in the second list."""
    loaded, missing = [], []
    for spec in specs:
        try:
            loaded.append(read_one(spec, environ))
        except MissingSource as exc:
            if not skip_missing:
                raise
            missing.append(exc)
            if warn:
                warn(f"warning: skipping {exc.name}: {exc.reason}")
    return loaded, missing


def exists(spec: SourceSpec, environ: Mapping[str, str] | None = None) -> tuple[bool, str]:
    """(present, reason) for `check`: reads the source (to validate it) but returns no value."""
    try:
        read_one(spec, environ)
        return True, "ok"
    except MissingSource as exc:
        return False, exc.reason
