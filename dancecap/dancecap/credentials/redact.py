"""Redaction: secret values never reach stdout, stderr or logs in clear text."""
from __future__ import annotations

import hashlib
import json
import logging
import threading

MIN_LEN = 6  # shorter values would scrub ordinary words
MASK = "***"
# keys whose string values inside a JSON secret (colab_oauth, rclone token) are secret on their own
_SENSITIVE_KEYS = ("token", "access_token", "refresh_token", "client_secret", "client_id", "id_token", "private",
                   "account", "password", "pass", "key")


def fingerprint(value: str) -> str:
    """First 8 hex characters of sha256(value): enough to compare two copies, useless to recover the value."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]


class Secret:
    """Holds a secret string in `.value`; every text form of the object is a placeholder.

    Not a `str` subclass on purpose: `f"{s}"`, `"%s" % s`, `str(s)`, `repr(s)` and json.dumps(s) never show the value.
    """
    __slots__ = ("name", "value")

    def __init__(self, name: str, value: str):
        self.name = name
        self.value = value

    def __repr__(self) -> str:
        return f"<secret {self.name} fp={fingerprint(self.value)}>"

    __str__ = __repr__

    def __format__(self, spec: str) -> str:
        return repr(self)

    def __len__(self) -> int:
        return len(self.value)

    def __eq__(self, other) -> bool:
        if isinstance(other, Secret):
            return self.value == other.value
        return NotImplemented

    def __hash__(self) -> int:
        return hash(("Secret", self.value))

    def __reduce__(self):  # no pickling into caches or subprocess pipes by accident
        raise TypeError("Secret values are not picklable")


def _json_forms(value: str) -> list[str]:
    """The value, its JSON-escaped form, and the escaped form of that (a JSON string inside a JSON string)."""
    one = json.dumps(value)[1:-1]
    two = json.dumps(one)[1:-1]
    ascii_one = json.dumps(value, ensure_ascii=True)[1:-1]
    return [value, one, two, ascii_one]


class Redactor:
    def __init__(self):
        self._values: set[str] = set()
        self._lock = threading.Lock()
        self._ordered: list[str] = []

    def register(self, value) -> None:
        """Register a secret (str or Secret). JSON documents also register their sensitive leaf strings, and
        multi-line values (PEM keys, rclone sections) register each long line, so a partial echo is scrubbed too."""
        if isinstance(value, Secret):
            value = value.value
        if not isinstance(value, str) or not value:
            return
        parts = {value}
        try:
            doc = json.loads(value)
        except (ValueError, TypeError):
            doc = None
        nested: list[str] = []
        if doc is not None:
            leaves = _leaf_secrets(doc)
            parts.update(leaves)
            # a multi-line leaf (the PEM inside the ssh_key JSON) also needs its lines registered: an error that
            # echoes one line of the key must be scrubbed even when the key only ever arrived in bundle form
            nested = [lf for lf in leaves if "\n" in lf and lf != value]
        if "\n" in value:
            for line in value.splitlines():
                line = line.strip()
                if line.startswith("-----") or line.startswith("[") or not line:
                    continue
                if "=" in line and not line.startswith(("ssh-", "AAAA")):
                    k, _, v = line.partition("=")
                    k, v = k.strip().lower(), v.strip()
                    if k in _SENSITIVE_KEYS or k.endswith(("secret", "token", "key")):
                        parts.add(v)
                        try:
                            parts.update(_leaf_secrets(json.loads(v)))
                        except (ValueError, TypeError):
                            pass
                    continue
                parts.add(line)
        if value.startswith("ssh-"):
            fields = value.split()
            if len(fields) >= 2:
                parts.add(fields[1])
        with self._lock:
            for p in parts:
                if len(p) >= MIN_LEN:
                    for form in _json_forms(p):
                        if len(form) >= MIN_LEN:
                            self._values.add(form)
            self._ordered = sorted(self._values, key=len, reverse=True)
        for lf in nested:
            self.register(lf)

    def scrub(self, text) -> str:
        if not isinstance(text, str):
            text = str(text)
        for v in self._ordered:
            if v in text:
                text = text.replace(v, MASK)
        return text

    def clear(self) -> None:
        with self._lock:
            self._values.clear()
            self._ordered = []

    def __len__(self) -> int:
        return len(self._values)


def _leaf_secrets(doc) -> set[str]:
    out: set[str] = set()
    if isinstance(doc, dict):
        for k, v in doc.items():
            if isinstance(v, str) and (str(k).lower() in _SENSITIVE_KEYS or str(k).lower().endswith(("secret", "token"))):
                out.add(v)
            elif isinstance(v, (dict, list)):
                out.update(_leaf_secrets(v))
            elif isinstance(v, str) and str(k).lower() in ("public",):
                fields = v.split()
                if len(fields) >= 2:
                    out.add(fields[1])
    elif isinstance(doc, list):
        for v in doc:
            if isinstance(v, (dict, list)):
                out.update(_leaf_secrets(v))
    return out


REDACTOR = Redactor()


class RedactingFilter(logging.Filter):
    def __init__(self, redactor: Redactor | None = None):
        super().__init__()
        self.redactor = redactor or REDACTOR

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # a broken format string must not leak args either
            msg = f"{record.msg!s} {record.args!s}"
        record.msg = self.redactor.scrub(msg)
        record.args = None
        if record.exc_text:
            record.exc_text = self.redactor.scrub(record.exc_text)
        return True


def install_redacting_handler(logger: logging.Logger | None = None, redactor: Redactor | None = None) -> RedactingFilter:
    """Attach a scrubbing filter to `logger` and each of its handlers (filters on a logger do not run for records
    propagated from child loggers, filters on handlers do)."""
    logger = logger if logger is not None else logging.getLogger()
    f = RedactingFilter(redactor)
    logger.addFilter(f)
    for h in logger.handlers:
        h.addFilter(f)
    return f
