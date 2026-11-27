"""Copy a published class from the pod's local shelf (work/publish/, written by dancecap.publish) onto the volume's
hm/shelf/, in the contract's order (docs/PHONE_CLOUD_JOBS.md 9.1 / 9.6):

    1. every blob of the manifest -> hm/shelf/blobs/sha256/<h[0:2]>/<h>   (sha256 verified while copying; a blob already there
                                                                             with the right size is skipped: content-addressed)
    2. hm/shelf/classes/<class_id>/<tier>/<version>/manifest.json         (the exact bytes publish.py wrote)
    3. hm/shelf/classes/<class_id>/<tier>/<version>/entry.json            (the catalog fields)
    4. hm/jobs/<job_id>/result.json
Each file is written to a tmp name in its folder and renamed. No shared shelf.json is ever written: the phone lists
hm/shelf/classes/ and reads the entry.json files.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from . import hm_root, job_dir
from . import schema as S
from .status import write_json_atomic


class ShelfError(RuntimeError):
    pass


def _tmp(p: Path) -> Path:
    return p.with_name(f".{p.name}.tmp{os.getpid()}.{threading.get_ident()}")


def copy_blob(src: Path, dst: Path, sha: str, size: int) -> bool:
    """-> True when copied, False when already there. Raises ShelfError when the source does not hash to `sha`."""
    if dst.is_file() and dst.stat().st_size == size:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(dst)
    h = hashlib.sha256()
    n = 0
    try:
        with open(src, "rb") as fi, open(tmp, "wb") as fo:
            for b in iter(lambda: fi.read(1 << 22), b""):
                h.update(b)
                n += len(b)
                fo.write(b)
            fo.flush()
            try:
                os.fsync(fo.fileno())
            except OSError:
                pass
        if h.hexdigest() != sha or n != size:
            raise ShelfError(f"blob {sha[:12]}: the local copy hashes to {h.hexdigest()[:12]} ({n} bytes, expected {size})")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def write_bytes_atomic(p: Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(p)
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def publish(manifest_file: Path, blobs_root: Path, job_id: str, root=None, *, title: str | None = None,
            subtitle: str | None = None, warnings: list[str] | None = None, created: float | None = None,
            log=print) -> dict:
    """The local manifest (work/publish/classes/<c>/<tier>/<v>/manifest.json) and its blobs (work/publish/blobs/) -> the
    volume. Returns the result.json document (also written to hm/jobs/<job_id>/result.json, last)."""
    root = hm_root(root)
    mb = Path(manifest_file).read_bytes()
    man = json.loads(mb)
    cid, tier, ver = man["class_id"], man["tier"], man["version"]
    if not (S.CLASS_RE.match(cid) and S.TIER_RE.match(tier) and S.VERSION_RE.match(ver)):
        raise ShelfError(f"bad manifest identity {cid!r} {tier!r} {ver!r}")
    files = man.get("files") or []
    if not files:
        raise ShelfError("the manifest lists no files")
    shelf = root / "shelf"
    copied = skipped = 0
    total = 0
    for f in sorted(files, key=lambda f: f["path"]):
        h, size = f["sha256"], int(f["size"])
        if not S.SHA_RE.match(h or ""):
            raise ShelfError(f"{f['path']}: bad sha256")
        src = Path(blobs_root) / "sha256" / h[:2] / h
        if not src.is_file():
            raise ShelfError(f"{f['path']}: blob {h[:12]} is missing locally ({src})")
        if copy_blob(src, shelf / "blobs" / "sha256" / h[:2] / h, h, size):
            copied += 1
        else:
            skipped += 1
        total += size
    log(f"[publish_shelf] {len(files)} blob(s): {copied} copied, {skipped} already on the volume ({total / 1e6:.1f} MB)")
    cdir = shelf / "classes" / cid / tier / ver
    write_bytes_atomic(cdir / "manifest.json", mb)
    msha = hashlib.sha256(mb).hexdigest()
    le = man.get("library_entry") or {}
    res = S.result_doc(job_id, cid, ver, tier, msha, total, title if title is not None else str(le.get("title") or cid),
                       subtitle if subtitle is not None else str(le.get("subtitle") or ""), man.get("capture") or "",
                       list(warnings or []))
    S.check_result(res)
    created = int(created if created is not None else time.time())
    write_json_atomic(cdir / "entry.json", S.entry_doc(res, created))
    write_json_atomic(job_dir(job_id, root) / "result.json", res)
    log(f"[publish_shelf] hm/shelf/classes/{cid}/{tier}/{ver}/ (manifest {msha[:12]}), result.json written")
    return res
