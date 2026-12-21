"""Pod side of mono4d track "worldtracing" (dancecap.mono4d.cand_worldtracing): World Tracing r91b on one variant.

    python wt_pod.py run --input <input dir> --out <out dir> --ckpt <model.pt> --variant A_couple_s42
    python wt_pod.py summary --out <out dir>

The input of a window (<input>/<win>/) holds rgb/<frame>.png (504 x 504, already cropped and resized like WT does) and
alpha_<who>/<frame>.png; the RGBA list goes through WT's own preprocess_clip_for_model with center_crop=False (a no-op
crop and resize at 504; the grey composite of the background happens there) and infer_long_video (the released
long-video path: 24-frame windows at stride 16, shared noise, scale chained on the overlaps, edge-flyer cleanup, ray
gauge). Only WT's unmodified package is called. Output: <out>/wt_<variant>.npz, the valid points only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def _frames(d: Path) -> list[str]:
    return sorted(p.stem for p in (d / "rgb").glob("*.png"))


def run(args) -> None:
    import cv2
    import torch
    from wt.checkpoint import build_model_and_load_ckpt
    from wt.data import preprocess_clip_for_model
    from wt.long_video import infer_long_video

    win, who, seed = args.variant.split("_")
    seed = int(seed[1:])
    d = Path(args.input) / win
    names = _frames(d)
    if len(names) < 24:
        raise SystemExit(f"{d}: {len(names)} frames (< 24)")
    rgba = []
    for n in names:
        bgr = cv2.imread(str(d / "rgb" / f"{n}.png"), cv2.IMREAD_COLOR)
        a = cv2.imread(str(d / f"alpha_{who}" / f"{n}.png"), cv2.IMREAD_GRAYSCALE)
        if bgr is None or a is None:
            raise SystemExit(f"missing input for frame {n}")
        rgba.append(np.dstack([bgr[:, :, ::-1], a]).astype(np.uint8))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, cfg = build_model_and_load_ckpt(args.config, args.ckpt, torch.device("cuda"))
    t_load = time.time() - t0
    bg = tuple(cfg.get("bg_color", (128, 128, 128)))
    rgb_clip, mask_clip, _, rgb_resized = preprocess_clip_for_model(
        rgba, image_size=cfg["image_size"], num_layers=cfg["model_kwargs"]["num_layers"], alpha_erode_px=0,
        center_crop=False, bg_color=bg)
    if rgb_clip.shape[-1] != rgba[0].shape[1]:
        raise SystemExit(f"input is {rgba[0].shape[:2]}, model wants {cfg['image_size']}")
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    out = infer_long_video(model, cfg, rgb_clip, mask_clip, seed=seed, stride=args.stride, cleanup=True, ray_gauge=True)
    t_inf = time.time() - t1
    mask = out["mask"]
    xyz = out["xyz"][mask].astype(np.float16)
    if not np.isfinite(xyz).all():
        raise SystemExit("non-finite xyz after the float16 cast")
    meta = {"schema": "dancecap.mono4d.worldtracing.pod/1", "variant": args.variant, "config": args.config,
            "ckpt": os.path.basename(args.ckpt), "seed": seed, "stride": args.stride, "bg": list(bg),
            "num_steps": cfg.get("inference_kwargs", {}).get("num_steps"),
            "window_scale": [float(s) for s in out["window_scale"]],
            "window_starts": [int(s) for s in out["window_starts"]],
            "intrinsics_fit_p95_px_max": float(np.max(out["intrinsics_fit_p95_px"])),
            "seconds": {"load": round(t_load, 1), "infer": round(t_inf, 1)},
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "python": sys.version.split()[0]}
    dst = out_dir / f"wt_{args.variant}.npz"
    tmp = dst.with_name(dst.stem + ".part.npz")
    np.savez_compressed(tmp, mask_bits=np.packbits(mask.ravel()), mask_shape=np.asarray(mask.shape), xyz=xyz,
                        K=out["K"], frames=np.asarray([int(n) for n in names]), owner_window=out["owner_window"],
                        intrinsics_fit_p95_px=out["intrinsics_fit_p95_px"], rgb=np.stack(rgb_resized).astype(np.uint8),
                        meta=json.dumps(meta))
    tmp.replace(dst)
    per_layer = mask.reshape(mask.shape[0], mask.shape[1], -1).sum(-1).mean(0)
    print(f"[wt_pod] {args.variant}: {mask.shape[0]} frames, {len(xyz)} points, per-layer mean {per_layer.astype(int).tolist()}, "
          f"f {out['K'][0, 0, 0]:.1f}, scales {meta['window_scale']}, load {t_load:.0f}s infer {t_inf:.0f}s, "
          f"peak {meta['peak_gib']} GiB -> {dst} ({dst.stat().st_size / 2**20:.0f} MB)", flush=True)


def summary(args) -> None:
    rows = {}
    for p in sorted(Path(args.out).glob("wt_*.npz")):
        if p.name.endswith(".part.npz"):
            continue
        with np.load(p, allow_pickle=False) as z:
            rows[p.stem] = json.loads(str(z["meta"])) | {"MB": round(p.stat().st_size / 2**20, 1)}
    (Path(args.out) / "wt_pod_summary.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--input", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--ckpt", required=True)
    a.add_argument("--variant", required=True)
    a.add_argument("--config", default=os.environ.get("WT_CONFIG", "r91b"))
    a.add_argument("--stride", type=int, default=16)
    a = sub.add_parser("summary")
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"run": run, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
