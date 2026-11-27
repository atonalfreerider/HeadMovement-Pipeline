"""Credential sharing between this PC, the ClassCap phone app and cloud pods / Colab VMs.

The owner's keys and model permissions are the same everywhere (Runpod API key, Hugging Face token with gated
facebook/sam3.1 access, the Colab CLI OAuth record, the rclone Drive remote, the Runpod SSH key), so they are packed
into one allowlisted bundle (`bundle.py`), pushed to the phone over adb stdin (`adb.py`), and written back to files
on a pod or VM (`materialize.py`). No value is ever printed or logged: every CLI line goes through `redact.REDACTOR`.

    python -m dancecap.credentials check
    python -m dancecap.credentials provision-phone --dry-run
    python -m dancecap.credentials materialize --from-env
"""
from __future__ import annotations

from .redact import REDACTOR, Redactor, Secret, fingerprint, install_redacting_handler
from .sources import ALLOWLIST, KINDS, LoadedSecret, MissingSource, SourceSpec, load, select

__all__ = [
    "ALLOWLIST", "KINDS", "LoadedSecret", "MissingSource", "REDACTOR", "Redactor", "Secret", "SourceSpec",
    "fingerprint", "install_redacting_handler", "load", "select",
]
