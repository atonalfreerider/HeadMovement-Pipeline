"""The hm-credentials bundle (schema v1): compact UTF-8 JSON, at most 1 MiB.

{"schema":"hm-credentials","version":1,"created":"2026-11-26T12:00:00Z","source_host":"<sha256(hostname)[:12]>",
 "secrets":[{"name","kind","created","source","fingerprint","value"}, ...]}

`value` is always a string (colab_oauth and ssh_key are JSON-encoded strings). The phone importer and
materialize.py check each fingerprint (sha256(value)[:8]) before using a value.
"""
from __future__ import annotations

import hashlib
import json
import re
import socket
from datetime import datetime, timezone

from .redact import REDACTOR, fingerprint
from .sources import KINDS, LoadedSecret, SourceSpec, read_one

SCHEMA, VERSION = "hm-credentials", 1
MAX_BYTES = 1024 * 1024
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
ENTRY_KEYS = ("name", "kind", "created", "source", "fingerprint", "value")


class BundleError(ValueError):
    """Bundle invalid. Messages name fields and secrets, never values."""


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def source_host() -> str:
    return hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:12]


def entry(name: str, kind: str, source: str, value: str, created: str | None = None) -> dict:
    REDACTOR.register(value)
    return {"name": name, "kind": kind, "created": created or now_iso(), "source": source,
            "fingerprint": fingerprint(value), "value": value}


def build(items, *, created: str | None = None) -> dict:
    """Bundle from SourceSpecs (read now) and/or LoadedSecrets (already read)."""
    created = created or now_iso()
    secrets = []
    for it in items:
        if isinstance(it, SourceSpec):
            it = read_one(it)
        if not isinstance(it, LoadedSecret):
            raise TypeError(f"build() takes SourceSpec or LoadedSecret, not {type(it).__name__}")
        secrets.append(entry(it.name, it.kind, it.source, it.secret.value, created))
    d = {"schema": SCHEMA, "version": VERSION, "created": created, "source_host": source_host(), "secrets": secrets}
    validate(d)
    return d


def validate(d) -> dict:
    if not isinstance(d, dict):
        raise BundleError("bundle is not a JSON object")
    if d.get("schema") != SCHEMA:
        raise BundleError(f"schema must be {SCHEMA!r}")
    if d.get("version") != VERSION or isinstance(d.get("version"), bool):
        raise BundleError(f"unsupported version (expected {VERSION})")
    secrets = d.get("secrets")
    if not isinstance(secrets, list):
        raise BundleError("secrets must be a list")
    seen = set()
    for i, s in enumerate(secrets):
        if not isinstance(s, dict):
            raise BundleError(f"secrets[{i}] is not an object")
        name = s.get("name")
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise BundleError(f"secrets[{i}].name is invalid (must match {NAME_RE.pattern})")
        if name in seen:
            raise BundleError(f"duplicate secret name {name}")
        seen.add(name)
        if s.get("kind") not in KINDS:
            raise BundleError(f"{name}: unknown kind (known: {', '.join(KINDS)})")
        value = s.get("value")
        if not isinstance(value, str) or not value:
            raise BundleError(f"{name}: value must be a non-empty string")
        REDACTOR.register(value)
        for k in ("created", "source", "fingerprint"):
            if not isinstance(s.get(k), str):
                raise BundleError(f"{name}: {k} must be a string")
        if s["fingerprint"] != fingerprint(value):
            raise BundleError(f"{name}: fingerprint mismatch (value damaged in transit?)")
        if s["kind"] in ("colab_oauth", "ssh_private_key"):
            try:
                doc = json.loads(value)
            except ValueError:
                raise BundleError(f"{name}: value must be a JSON-encoded object") from None
            if not isinstance(doc, dict):
                raise BundleError(f"{name}: value must be a JSON-encoded object")
            need = ("refresh_token", "client_id", "client_secret") if s["kind"] == "colab_oauth" \
                else ("private", "public")
            lacking = [k for k in need if not isinstance(doc.get(k), str) or not doc.get(k)]
            if lacking:
                raise BundleError(f"{name}: value lacks {', '.join(lacking)}")
            if s["kind"] == "ssh_private_key" and not doc["private"].startswith("-----BEGIN "):
                raise BundleError(f"{name}: private is not a PEM/OpenSSH private key")
        elif s["kind"] == "rclone_drive" and not value.lstrip().startswith("["):
            raise BundleError(f"{name}: value must be an rclone.conf section starting with [remote]")
        elif s["kind"] in ("runpod_api_key", "hf_token") and any(c.isspace() for c in value.strip()):
            raise BundleError(f"{name}: value must be a single token")
    return d


def to_bytes(d: dict) -> bytes:
    validate(d)
    data = json.dumps(d, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(data) > MAX_BYTES:
        raise BundleError(f"bundle is {len(data)} bytes (limit {MAX_BYTES})")
    return data


def from_bytes(data: bytes) -> dict:
    if len(data) > MAX_BYTES:
        raise BundleError(f"bundle is {len(data)} bytes (limit {MAX_BYTES})")
    try:
        d = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise BundleError("bundle is not UTF-8 JSON") from None
    return validate(d)


def summary(d: dict) -> list[tuple[str, str, str]]:
    return [(s["name"], s["kind"], s["fingerprint"]) for s in d.get("secrets", [])]
