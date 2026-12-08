"""Repair short root-translation spikes in a smplx_k2 fit (the dancer's pelvis jumps tens of cm for a few frames and
comes back), by interpolating root translation and slerping every joint rotation across each spike window.

    python -m dancecap.k2_spikefix <take> [--src smplx_k2] [--dst smplx_k2fix] [--step-cm 12] [--pad 3] [--max-s 1.0]

A frame step is a spike when the root moves more than --step-cm in one frame (a dancer at 30 fps covers < 8 cm per
frame even when travelling fast). Steps within --pad frames merge into one window; windows longer than --max-s are
left alone and reported (too long to bridge). Joints are recomputed with the SMPL-X layer. Writes <dst>/<role>.npz with
'repaired' set on the bridged frames, plus spikefix.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

ROT_KEYS = ("global_orient", "body_pose", "jaw_pose", "leye_pose", "reye_pose", "left_hand_pose", "right_hand_pose")


def windows(transl: np.ndarray, step_m: float, pad: int):
    step = np.linalg.norm(np.diff(transl, axis=0), axis=1)
    bad = np.where(step > step_m)[0]
    wins = []
    for i in bad:
        a, b = max(0, i - pad), min(len(transl) - 1, i + 1 + pad)
        if wins and a <= wins[-1][1]:
            wins[-1][1] = max(wins[-1][1], b)
        else:
            wins.append([a, b])
    return [(a, b) for a, b in wins]


def bridge(d: dict, a: int, b: int):
    """Frames a+1..b-1 are replaced; a and b are the anchors."""
    n = b - a
    w = np.arange(1, n) / n
    d["transl"][a + 1:b] = d["transl"][a] * (1 - w)[:, None] + d["transl"][b] * w[:, None]
    for k in ROT_KEYS:
        x = d[k]
        J = x.shape[1] // 3
        for j in range(J):
            rv = np.stack([x[a, 3 * j:3 * j + 3], x[b, 3 * j:3 * j + 3]])
            s = Slerp([0.0, 1.0], R.from_rotvec(rv))
            x[a + 1:b, 3 * j:3 * j + 3] = s(w).as_rotvec()


def joints(d: dict, model_path: str) -> np.ndarray:
    import smplx
    import torch
    m = smplx.create(str(Path(model_path).parent.parent), model_type="smplx", gender="neutral", ext="npz",
                     use_pca=False, flat_hand_mean=bool(d["flat_hand_mean"]), num_betas=int(d["num_betas"]),
                     batch_size=len(d["t"]))
    T = lambda k: torch.tensor(d[k], dtype=torch.float32)  # noqa: E731
    with torch.no_grad():
        o = m(betas=torch.tensor(d["betas"], dtype=torch.float32)[None].repeat(len(d["t"]), 1),
              global_orient=T("global_orient"), body_pose=T("body_pose"), jaw_pose=T("jaw_pose"),
              leye_pose=T("leye_pose"), reye_pose=T("reye_pose"), left_hand_pose=T("left_hand_pose"),
              right_hand_pose=T("right_hand_pose"), transl=T("transl"))
    return o.joints[:, :d["joints"].shape[1]].numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("take")
    ap.add_argument("--src", default="smplx_k2")
    ap.add_argument("--dst", default="smplx_k2fix")
    ap.add_argument("--step-cm", type=float, default=12.0)
    ap.add_argument("--pad", type=int, default=3)
    ap.add_argument("--max-s", type=float, default=1.0)
    ap.add_argument("--model", default=None, help="SMPL-X npz (default: the path stored in the npz, else one found in the repo)")
    a = ap.parse_args(argv)
    try:
        from dancecap.take import Take
        work = Take.load(a.take).work
    except Exception:  # a work folder copied without clock/ etc.
        work = Path(__file__).resolve().parents[1] / "work" / a.take
    src, dst = work / a.src, work / a.dst
    dst.mkdir(parents=True, exist_ok=True)
    rep = {"src": a.src, "step_cm": a.step_cm, "pad": a.pad, "roles": {}}
    for f in src.iterdir():
        if f.suffix != ".npz" and f.is_file():
            shutil.copy2(f, dst / f.name)
    for role in ("lead", "follow"):
        z = np.load(src / f"{role}.npz", allow_pickle=True)
        d = {k: z[k].copy() for k in z.files}
        fps = 1.0 / float(np.median(np.diff(d["t"])))
        fixed, skipped = [], []
        for a0, b0 in windows(d["transl"], a.step_cm / 100.0, a.pad):
            if a0 == 0 or b0 == len(d["t"]) - 1 or (b0 - a0) / fps > a.max_s:
                skipped.append([int(a0), int(b0)])
                continue
            bridge(d, a0, b0)
            d["repaired"][a0 + 1:b0] = True
            fixed.append([int(a0), int(b0), round(float(d["t"][a0]), 2), round(float(d["t"][b0]), 2)])
        model = a.model or str(d["model"])
        if not Path(model).exists():
            cand = sorted(Path(__file__).resolve().parents[2].glob("mamma/data/body_models/smplx_locked_head/smplx/SMPLX_NEUTRAL.npz"))
            model = str(cand[0]) if cand else model
        d["joints"] = joints(d, model).astype(d["joints"].dtype)
        np.savez(dst / f"{role}.npz", **d)
        step = np.linalg.norm(np.diff(d["transl"], axis=0), axis=1)
        rep["roles"][role] = {"fixed": fixed, "skipped": skipped, "max_step_cm_after": round(float(step.max()) * 100, 1)}
        print(f"[spikefix] {role}: bridged {len(fixed)} windows, skipped {skipped}, max step now "
              f"{rep['roles'][role]['max_step_cm_after']} cm", flush=True)
    (dst / "spikefix.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
