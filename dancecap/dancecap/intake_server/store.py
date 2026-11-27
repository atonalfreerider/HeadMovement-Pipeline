"""Batch state for the intake server: work/intake/<batch_id>/batch.json, written atomically, one lock per batch.

Layout per batch:
    batch.json                    the state (files, received bytes, state, take, job ids)
    media/NN_<safe>.<ext>         verified videos (camera order), media/song.<ext> the optional soundtrack
    media/.parts/<file_id>.part   the file being received (append-only; its size is the received offset)
    probe/<file_id>.json          the probe of a verified file
    spec.json, submit.json, submit.log
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from ..pipeline import paths, takes

SCHEMA = "dancecap.intake.batch/1"
ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
MAX_FILES = 24
MAX_TOTAL = 64 << 30
STATES = ("uploading", "complete", "submitted", "running", "done", "failed")


def default_root() -> Path:
    return paths.work() / "intake"


def safe_stem(name: str) -> str:
    stem = Path(str(name)).stem
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")
    s = re.sub(r"_+", "_", s)[:40].strip("_-")
    return s or "clip"


def ext_of(name: str) -> str:
    return Path(str(name)).suffix.lower()


def kind_of(ext: str) -> str | None:
    if ext in takes.VIDEO_EXT:
        return "video"
    if ext in takes.AUDIO_EXT:
        return "audio"
    return None


def write_json_atomic(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}.{threading.get_ident()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def read_json(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


class Store:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else default_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.Lock] = {}
        self._glock = threading.Lock()
        self.submit_lock = threading.Lock()   # take uniqueness across batches

    # ------------------------------------------------------------------ paths
    def bdir(self, b: str) -> Path:
        if not ID_RE.match(b or ""):
            raise ValueError("bad batch id")
        return self.root / b

    def media_dir(self, b: str) -> Path:
        return self.bdir(b) / "media"

    def part_path(self, b: str, f: str) -> Path:
        return self.media_dir(b) / ".parts" / f"{f}.part"

    def probe_path(self, b: str, f: str) -> Path:
        return self.bdir(b) / "probe" / f"{f}.json"

    def lock(self, b: str) -> threading.Lock:
        """The per-batch lock. Only valid batch ids get one: the dict is never pruned, so arbitrary strings from a
        request must not be able to grow it."""
        if not ID_RE.match(b or ""):
            raise ValueError(f"bad batch id {b[:80]!r}")
        with self._glock:
            lk = self._locks.get(b)
            if lk is None:
                lk = self._locks[b] = threading.Lock()
            return lk

    # ------------------------------------------------------------------ state
    def load(self, b: str) -> dict | None:
        try:
            p = self.bdir(b) / "batch.json"
        except ValueError:
            return None
        doc = read_json(p, None)
        return doc if isinstance(doc, dict) else None

    def save(self, doc: dict) -> None:
        doc["updated"] = time.time()
        doc["bytes"] = sum(int(f["size"]) for f in doc["files"])
        doc["received"] = sum(int(f.get("received") or 0) for f in doc["files"])
        write_json_atomic(self.bdir(doc["batch_id"]) / "batch.json", doc)

    def all(self) -> list[dict]:
        out = []
        if not self.root.is_dir():
            return out
        for d in self.root.iterdir():
            if d.is_dir() and ID_RE.match(d.name):
                doc = read_json(d / "batch.json", None)
                if isinstance(doc, dict):
                    out.append(doc)
        out.sort(key=lambda x: x.get("created") or 0, reverse=True)
        return out

    def part_size(self, b: str, f: str) -> int:
        try:
            return self.part_path(b, f).stat().st_size
        except OSError:
            return 0

    def received(self, doc: dict, fr: dict) -> int:
        """The received offset: the .part file's size on disk is authoritative (survives a restart mid-chunk)."""
        if fr.get("done"):
            return int(fr["size"])
        return self.part_size(doc["batch_id"], fr["file_id"])

    def remove(self, b: str) -> None:
        shutil.rmtree(self.bdir(b), ignore_errors=True)

    def outstanding_bytes(self, exclude: str | None = None) -> int:
        """Bytes still to arrive for every batch that is uploading: disk already promised by an accepted create."""
        n = 0
        for doc in self.all():
            if doc.get("state") != "uploading" or doc.get("batch_id") == exclude:
                continue
            for fr in doc.get("files") or []:
                n += max(0, int(fr.get("size") or 0) - self.received(doc, fr))
        return n

    def free_bytes(self) -> int:
        return shutil.disk_usage(self.root).free
