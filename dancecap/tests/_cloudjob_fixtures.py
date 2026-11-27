"""Shared helpers of the cloudjob tests: a fake hm-farm volume (a folder), a workspace and a pipeline root inside the temp dir,
a job spec. Nothing here reaches Runpod."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

JOB = "j20261126-140501-3fa2"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_volume(tmp: Path) -> Path:
    """tmp/hmvol/hm with the farm's model / weight layout (and its volume-side link mamma_data/weights -> weights/mamma)."""
    hm = tmp / "hmvol" / "hm"
    bm = hm / "models" / "mamma_data" / "body_models"
    for g in ("NEUTRAL", "MALE", "FEMALE"):
        p = bm / "smplx_locked_head" / "smplx" / f"SMPLX_{g}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(g.encode())
    (bm / "downsampled_verts").mkdir(parents=True)
    (bm / "downsampled_verts" / "verts_512.pkl").write_bytes(b"v")
    (hm / "weights" / "mamma" / "ma_2d").mkdir(parents=True)
    (hm / "weights" / "mamma" / "ma_2d" / "mamma_mask_full_cvpr.ckpt").write_bytes(b"ckpt")
    os.symlink(hm / "weights" / "mamma", hm / "models" / "mamma_data" / "weights")
    (hm / "weights" / "dancecap").mkdir(parents=True)
    (hm / "weights" / "dancecap" / "yolo11x-seg.pt").write_bytes(b"yolo")
    (hm / "models" / "smplx").mkdir(parents=True)
    (hm / "models" / "smplx" / "SMPLX_NEUTRAL.npz").write_bytes(b"n")
    return hm


def snapshot(d: Path) -> dict:
    """Every entry under d: (kind, size or link target, mtime_ns) - a write, a new link or a change shows up."""
    out = {}
    for root, dirs, files in os.walk(d, followlinks=False):
        for n in dirs + files:
            p = Path(root) / n
            st = os.lstat(p)
            out[str(p.relative_to(d))] = ("l", os.readlink(p)) if p.is_symlink() else (
                "d" if p.is_dir() else "f", st.st_size, st.st_mtime_ns)
    return out


def make_ws(tmp: Path, monkeypatch) -> Path:
    """tmp/ws (the workspace: dancecap/ is the pipeline root) with sessions under it, as on a pod."""
    from dancecap import remote_jobs
    from dancecap.pipeline import paths
    ws = tmp / "ws"
    (ws / "dancecap" / "takes").mkdir(parents=True)
    (ws / "dancecap" / "work").mkdir(parents=True)
    monkeypatch.setattr(paths, "_override", [(ws / "dancecap").resolve()])
    monkeypatch.setattr(remote_jobs, "SESSIONS", ws / "dancecap" / "work" / "runpod" / "sessions")
    return ws


def spec_doc(video: bytes = b"video-bytes", **over) -> dict:
    now = int(time.time())
    d = {"schema": "dancecap.cloudjob/1", "job_id": JOB, "created": now, "created_by": "classcap/1.4.0",
         "deploy_id": "d20261126-120000", "code_key": "3c1f0a9b2e7d", "route": "mono", "take": "ph-20261126-a3f2",
         "title": "Zouk lesson", "subtitle": "sub",
         "inputs": [{"key": f"hm/jobs/{JOB}/in/IMG_0412.MOV", "name": "IMG_0412.MOV", "bytes": len(video), "sha256": sha(video)}],
         "dancers": {"lead": {"name": "Lula", "stature_m": 1.80}, "follow": {"name": "Ana", "stature_m": 1.65}},
         "dance": {"level": "intermediate", "category": "lesson"}, "options": {"avatars": True, "splats": True},
         "publish": {"headset": "quest3", "tier": "quest_10k"}, "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1},
         "limits": {"max_minutes": 90, "max_usd": 2.5, "price_hr": 0.89, "hard_ceil": now + 6000}}
    for k, v in over.items():
        d[k] = v
    return d


def put_job(hm: Path, spec: dict, video: bytes = b"video-bytes", deploy_code: str | None = None) -> Path:
    jd = hm / "jobs" / spec["job_id"]
    (jd / "in").mkdir(parents=True, exist_ok=True)
    (jd / "in" / spec["inputs"][0]["name"]).write_bytes(video)
    (jd / "spec.json").write_text(json.dumps(spec))
    dd = hm / "cloudjob" / "deploys"
    dd.mkdir(parents=True, exist_ok=True)
    (dd / f"{spec['deploy_id']}.json").write_text(json.dumps({"deploy_id": spec["deploy_id"],
                                                               "code_key": deploy_code or spec["code_key"], "env": {},
                                                               "weights": {}}))
    return jd
