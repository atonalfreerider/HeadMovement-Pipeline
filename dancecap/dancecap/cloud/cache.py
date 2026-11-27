"""Persistent caches for cloud models: one layout on two backends.

    Runpod: the hm-farm network volume (EU-RO-1, Secure Cloud), mounted on a pod at /hmvol -> /hmvol/hm/cache/<key>
    Colab:  a Drive folder (rclone remote `hmdrive:`, folder hm-farm/) -> hmdrive:hm-farm/cache/<key>, restored to
            /content/hmcache/<key> on the VM by rclone (headless: no per-VM Drive consent click, unlike drive.mount)

A cache key is a relative path such as "env/e5-sam31-<hash>.tar" (a venv packed as ONE tar: the volume is slow per file),
"weights/sam3.1/sam3.1_multiplex.pt" or "code/<bundle key>.tar.gz". The VM side is remote/cloud/cache.sh (hm_cache_get /
hm_cache_put), the same on both backends: HM_CACHE_MODE=dir reads a mounted directory, =rclone a remote.

The local index (work/cloud/cache_index.json) remembers which keys each backend holds, so the router can price a warm
start without a pod; a session refreshes it after every put and a `refresh` lists the backend.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from .base import STATE_DIR, state_dir

INDEX = STATE_DIR / "cache_index.json"
CACHE_SH = Path(__file__).resolve().parents[2] / "remote" / "cloud" / "cache.sh"
RUNPOD_ROOT = "hm/cache"     # under the volume mount
COLAB_LOCAL = "/content/hmcache"


def _index_path(path: Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    return state_dir() / "cache_index.json" if INDEX == STATE_DIR / "cache_index.json" else Path(INDEX)


def load_index(path: Path | None = None) -> dict:
    p = _index_path(path)
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_index(idx: dict, path: Path | None = None) -> None:
    p = _index_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(idx, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(p)


def note(provider: str, key: str, size: int | None = None, path: Path | None = None) -> None:
    idx = load_index(path)
    idx.setdefault(provider, {})[key] = {"size": size, "ts": time.time()}
    save_index(idx, path)


def warm(provider: str, keys: list[str], idx: dict | None = None) -> bool:
    """Every key is on that backend (an empty key list is never 'warm': nothing to reuse)."""
    have = (idx if idx is not None else load_index()).get(provider, {})
    return bool(keys) and all(k in have for k in keys)


def rclone_ok(remote: str) -> bool:
    """rclone is installed and has the remote configured (no network call; never prints the config)."""
    try:
        p = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return p.returncode == 0 and f"{remote}:" in p.stdout.split()


def refresh_drive(remote: str, root: str, path: Path | None = None) -> dict:
    """List hmdrive:hm-farm/cache recursively into the index (provider 'colab')."""
    p = subprocess.run(["rclone", "lsjson", "-R", "--files-only", f"{remote}:{root}/cache"], capture_output=True,
                       text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"rclone lsjson failed (rc {p.returncode})")
    idx = load_index(path)
    idx["colab"] = {r["Path"]: {"size": r.get("Size"), "ts": time.time()} for r in json.loads(p.stdout or "[]")}
    save_index(idx, path)
    return idx["colab"]


def env_for(provider: str, cfg: dict, mount: str | None = None) -> dict[str, str]:
    """The environment a session exports so cache.sh finds the backend."""
    if provider == "runpod":
        if not mount:
            return {"HM_CACHE_MODE": "none"}
        return {"HM_CACHE_MODE": "dir", "HM_CACHE_DIR": f"{mount.rstrip('/')}/{RUNPOD_ROOT}"}
    c = cfg["colab"]
    return {"HM_CACHE_MODE": "rclone", "HM_CACHE_REMOTE": f"{c['drive_remote']}:{c['drive_root']}/cache",
            "HM_CACHE_LOCAL": COLAB_LOCAL}
