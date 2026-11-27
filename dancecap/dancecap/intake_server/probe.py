"""Probe one received file: the pipeline's ffprobe facts (pipeline.probe.probe_file) plus the phone metadata the
pipeline probe does not read: the Apple model tag (com.apple.quicktime.model), make, creation_time and the encoder
tag (a hint that a messenger re-encoded the clip)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ..pipeline import probe as pprobe

REENCODERS = ("lavf", "handbrake", "whatsapp", "telegram", "ffmpeg")


def tags(path: str | Path) -> dict:
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json",
                            str(path)], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
        out = json.loads(p.stdout or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {}
    ft = {str(k).lower(): v for k, v in ((out.get("format") or {}).get("tags") or {}).items()}
    st = [{str(k).lower(): v for k, v in (s.get("tags") or {}).items()} for s in out.get("streams") or []]
    first = lambda key: ft.get(key) or next((s[key] for s in st if s.get(key)), None)  # noqa: E731
    return {"model": ft.get("com.apple.quicktime.model") or ft.get("com.android.model") or ft.get("model"),
            "make": ft.get("com.apple.quicktime.make") or ft.get("com.android.manufacturer") or ft.get("make"),
            "creation_time": ft.get("com.apple.quicktime.creationdate") or first("creation_time"),
            "encoder": first("encoder")}


def probe(path: str | Path) -> dict:
    pr = pprobe.probe_file(path)
    pr.update(tags(path))
    enc = str(pr.get("encoder") or "").lower()
    pr["reencoded_hint"] = bool(enc) and any(enc.startswith(x) or x in enc for x in REENCODERS)
    return pr
