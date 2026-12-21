r"""mono4d track "worldtracing" (2026-12-20): World Tracing (World Labs + UIUC, NeurIPS 2026 spotlight) on ONE phone.

World Tracing ("WT", github.com/haoz19/world-tracing @ aa38768, CC BY-NC-ND 4.0, inference-only release) is a flow-
matching diffusion transformer that predicts, for every pixel of an RGBA input, a STACK of camera-space 3D points: layer 0
is the visible surface, layers 1..5 the successive front-to-back intersections of the pixel's ray with surfaces it cannot
see. The dynamic model `r91b` (haoz19/dynamic-model-v2 @ 655f186, 2.1B parameters, 504 x 504, 24-frame clips, metric
units, ~44 GB peak) runs on clips of RGBA frames whose alpha is the object mask, composited on mid-grey; longer videos are
covered by its own `wt.long_video.infer_long_video` (24-frame windows at stride 16, shared noise, per-window scale chained
on the overlaps, every frame mapped to frame 0's intrinsics). No colour is predicted for hidden layers.

What runs (pod, dancecap/remote/cand_worldtracing/): phone 06 of larissa_kadu_38 over two 4-s windows (120 canonical
frames each, the windows of fit B / fit B + SAM 3D Body: A = 58-62 s, B = 44-48 s), one fixed square crop per window
(WT's own rule: the union box of both dancers over the window, longest side = 2/3 of the crop side, centred on the box),
resized to 504 here exactly as WT resizes (RGB INTER_LINEAR, alpha INTER_NEAREST) so the pod passes the frames through
unchanged (center_crop=False). Variants, pre-registered and in priority order:
    A_couple_s42   alpha = both dancers (SAM 2.1 masks, hair included)          the primary input
    A_lead_s42     alpha = the lead only (the follow composited grey like the room)
    A_follow_s42   alpha = the follow only
    B_couple_s42 / B_lead_s42 / B_follow_s42       the same on the confirmation window
    A_couple_s43   a second seed of the primary input (sampling variance)
The pod writes, per variant, `wt_<variant>.npz`: the valid points only (float16 xyz in WT's camera, the packed per-layer
mask), WT's intrinsics (frame 0's, ray gauge on), window bookkeeping, the model input RGB and timings.

Coordinates. WT's xyz is in ITS camera (pixel centres at +0.5, intrinsics fitted to layer 0). `to_phone` keeps WT's depth
z and re-casts the point on OUR ray of the same 504-grid pixel (p' = K504^-1 K_wt p, the long-video "ray gauge" with our
K504 instead of frame 0's), K504 being phone 06's calibrated K moved into the crop (pixel centres at integers, CONTRACTS).
`to_world` applies phone 06's track at that frame (x_cam = R X + t, sync-corrected clock). Phone 06's SIMPLE_RADIAL k1
(-0.0023) moves pixels inside the crop by < 0.5 px and is ignored. WT's metric scale is kept as predicted ('raw'); the
benchmark reports it against the reference.

    python -m dancecap.mono4d.cand_worldtracing prep      # RGB + alpha at 504 -> mono4d/worldtracing/input/
    python -m dancecap.mono4d.cand_worldtracing job       # dancecap/remote/cand_worldtracing/pod_job.json
    (python -m dancecap remote run --jobs <abs path> --max-cost 7 --max-minutes 150 --gpus "<80 GB ladder>")
    python -m dancecap.mono4d.cand_worldtracing status    # what the pod delivered
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..take import PACKAGE_ROOT, WORKSPACE

TAKE, CAM = "larissa_kadu_38", "06"
WORK = PACKAGE_ROOT / "work" / TAKE
OUT = WORK / "mono4d" / "worldtracing"
INPUT = OUT / "input"
POD_OUT = OUT / "pod_out"
JOB_DIR = PACKAGE_ROOT / "remote" / "cand_worldtracing"
WT_REPO = "https://github.com/haoz19/world-tracing.git"
WT_COMMIT = "aa387688f759a3527cd93405b7fb24ef6c910d6c"
HF_REPO, HF_REV, HF_FILE, HF_SIZE = "haoz19/dynamic-model-v2", "655f1865943911a37a7ce3f3417d7f70f2de0bdf", "model.pt", 7799056428
CONFIG = "r91b"
IMAGE_SIZE = 504
CROP_RATIO = 2.0 / 3.0          # WT's default --crop-ratio (object longest side / crop side)
BG = 128                         # r91b trains on mid-grey
WINDOWS = {"A": (58.0, 62.0), "B": (44.0, 48.0)}
# pre-registered order: if the pod runs out of time, the earliest variants are the ones that matter most
VARIANTS = ["A_couple_s42", "A_lead_s42", "A_follow_s42", "B_couple_s42", "B_lead_s42", "B_follow_s42", "A_couple_s43"]
ROLE_PID = {"lead": "01", "follow": "02"}
# The r91b repository is GATED on Hugging Face (gated: auto - approved on accepting the model's terms on its page); a model
# listing works without access, only a download (HEAD) proves it (check-access). The token goes to the pod as a runner secret.
# kept as "~/..." in the job files (the runner expands it): no home path in tracked files
HF_KEY_FILE = os.environ.get("DANCECAP_HF_KEY_FILE", "~/.secrets/api-keys/sam3d-body-key-hf.txt")
LICENCE = ("World Tracing code + r91b weights: CC BY-NC-ND 4.0 (World Labs; non-commercial research, no redistribution "
           "of derivatives). The repository only calls the unmodified package on the pod; weights and outputs stay out of git.")


def log(msg: str) -> None:
    print(f"[cand_worldtracing] {msg}", flush=True)


def _ws(p: Path) -> str:
    return str(Path(p).resolve().relative_to(WORKSPACE.resolve())).replace("\\", "/")


def parse_variant(v: str) -> tuple[str, str, int]:
    win, who, seed = v.split("_")
    if win not in WINDOWS or who not in ("couple", "lead", "follow") or not seed.startswith("s"):
        raise ValueError(f"bad variant {v!r}")
    return win, who, int(seed[1:])


# ------------------------------------------------------------------------------------------------ crop geometry


def shared_crop(union_masks: list[np.ndarray], ratio: float = CROP_RATIO) -> tuple[int, int, int]:
    """(y1, x1, side): WT's compute_clip_shared_crop on the union of the window's masks (re-implemented: same rule)."""
    ys0, ys1, xs0, xs1 = np.inf, -np.inf, np.inf, -np.inf
    for m in union_masks:
        ys, xs = np.nonzero(m)
        if not len(xs):
            continue
        ys0, ys1 = min(ys0, ys.min()), max(ys1, ys.max())
        xs0, xs1 = min(xs0, xs.min()), max(xs1, xs.max())
    if not np.isfinite(ys0):
        raise ValueError("no foreground in the window")
    side = int(np.ceil(max(ys1 - ys0 + 1, xs1 - xs0 + 1) / ratio))
    cy, cx = (ys0 + ys1) / 2.0, (xs0 + xs1) / 2.0
    return int(round(cy - side / 2)), int(round(cx - side / 2)), side


def crop_pad(img: np.ndarray, y1: int, x1: int, side: int) -> np.ndarray:
    """WT's crop_with_padding: out-of-image pixels are zero (alpha 0 -> background)."""
    out = np.zeros((side, side) + img.shape[2:], img.dtype)
    h, w = img.shape[:2]
    sy0, sx0, sy1, sx1 = max(0, y1), max(0, x1), min(h, y1 + side), min(w, x1 + side)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y1:sy1 - y1, sx0 - x1:sx1 - x1] = img[sy0:sy1, sx0:sx1]
    return out


def crop_K(K: np.ndarray, y1: int, x1: int, side: int, size: int = IMAGE_SIZE) -> np.ndarray:
    """Phone K (pixel centres at integers) -> K of the `size` grid of the crop, same convention. cv2.resize maps pixel
    centres as x_src + 0.5 = (u + 0.5) * side / size."""
    s = size / side
    K2 = np.array(K, np.float64).copy()
    K2[0, 0] *= s
    K2[1, 1] *= s
    K2[0, 2] = (K[0, 2] - x1 + 0.5) * s - 0.5
    K2[1, 2] = (K[1, 2] - y1 + 0.5) * s - 0.5
    return K2


def grid_to_full(u: np.ndarray, v: np.ndarray, crop: dict) -> tuple[np.ndarray, np.ndarray]:
    """504-grid pixel centres -> full-frame pixel coordinates (centres at integers)."""
    s = crop["side"] / crop["size"]
    return crop["x1"] + (u + 0.5) * s - 0.5, crop["y1"] + (v + 0.5) * s - 0.5


# ------------------------------------------------------------------------------------------------ prep


def _read_mask(cam: str, i: int, pid: str) -> np.ndarray:
    import cv2
    p = WORK / "dancers" / cam / "masks" / f"mask_{i:04d}_{pid}.png"
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(p)
    return m > 127


def window_frames(win: str) -> dict:
    from .. import mamma_dyn as md
    from . import candidates as C
    t0, t1 = WINDOWS[win]
    tr = md.load_tracks(WORK, cams=[CAM])[CAM]           # cams= is required (cameras/*_world.npz would crash the glob)
    idx = np.where((tr.t >= t0) & (tr.t <= t1))[0]
    with open(WORK / "frames" / CAM / "frames.json") as f:
        fj = json.load(f)
    t_raw = np.array([fj["frames"][int(i)]["t"] if isinstance(fj.get("frames"), list) else np.nan for i in idx])
    if not np.isfinite(t_raw).all():
        t_raw = None
    else:
        ref = C.frame_to_ref(TAKE, CAM, t_raw)
        if np.abs(ref - tr.t[idx]).max() > 1e-6:
            raise SystemExit(f"clock mismatch: frame_to_ref vs load_tracks {np.abs(ref - tr.t[idx]).max():.2e} s")
    return {"idx": idx, "t_ref": tr.t[idx], "t_raw": t_raw, "track": tr}


def prep(wins: list[str] | None = None) -> dict:
    """RGB at 504 (PNG, lossless) + per-variant alpha at 504 for each window; prep.json holds the crop, both Ks, the
    frame indices and both clocks, and phone 06's world-from-camera per frame (for to_world)."""
    import cv2
    wins = wins or list(WINDOWS)
    summary = {}
    for win in wins:
        wf = window_frames(win)
        idx, tr = wf["idx"], wf["track"]
        lead = [_read_mask(CAM, int(i), "01") for i in idx]
        foll = [_read_mask(CAM, int(i), "02") for i in idx]
        union = [a | b for a, b in zip(lead, foll)]
        y1, x1, side = shared_crop(union)
        d = INPUT / win
        (d / "rgb").mkdir(parents=True, exist_ok=True)
        for who in ("couple", "lead", "follow"):
            (d / f"alpha_{who}").mkdir(parents=True, exist_ok=True)
        fg_frac = {"couple": [], "lead": [], "follow": []}
        for k, i in enumerate(idx):
            img = cv2.imread(str(tr.files[int(i)]), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(tr.files[int(i)])
            rgb = cv2.resize(crop_pad(img, y1, x1, side), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(d / "rgb" / f"{int(i):06d}.png"), rgb)
            for who, m in (("couple", union[k]), ("lead", lead[k]), ("follow", foll[k])):
                a = cv2.resize(crop_pad(m.astype(np.uint8) * 255, y1, x1, side), (IMAGE_SIZE, IMAGE_SIZE),
                               interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(str(d / f"alpha_{who}" / f"{int(i):06d}.png"), a)
                fg_frac[who].append(float((a > 127).mean()))
        K = tr.K[idx]
        if np.abs(K - K[0]).max() > 1e-6:
            log(f"window {win}: phone K varies over the window (max {np.abs(K - K[0]).max():.3g}); per-frame K504 saved")
        crop = {"y1": y1, "x1": x1, "side": side, "size": IMAGE_SIZE, "ratio": CROP_RATIO}
        meta = {"schema": "dancecap.mono4d.worldtracing.prep/1", "take": TAKE, "cam": CAM, "window": WINDOWS[win],
                "frames": [int(i) for i in idx], "t_ref": wf["t_ref"].tolist(),
                "t_raw": None if wf["t_raw"] is None else wf["t_raw"].tolist(),
                "ok": tr.ok[idx].astype(bool).tolist(), "crop": crop,
                "K_phone": K.tolist(), "K504": [crop_K(k, y1, x1, side).tolist() for k in K],
                "k1": float(np.ravel(tr.k1)[0]) if np.size(tr.k1) else 0.0,
                "R": tr.R[idx].tolist(), "tvec": tr.tvec[idx].tolist(),
                "image_wh": [int(tr.width), int(tr.height)] if np.ndim(tr.width) == 0 else None,
                "fg_frac_mean": {k: float(np.mean(v)) for k, v in fg_frac.items()},
                "bg": BG, "note": "RGB resized like WT (INTER_LINEAR), alpha INTER_NEAREST; frames named by canonical index"}
        (d / "prep.json").write_text(json.dumps(meta, indent=1), newline="\n")
        summary[win] = {"frames": [int(idx[0]), int(idx[-1]), len(idx)], "crop": crop,
                        "fg_frac_mean": meta["fg_frac_mean"]}
        log(f"window {win}: frames {idx[0]}..{idx[-1]} ({len(idx)}), crop y1={y1} x1={x1} side={side}, "
            f"fg {meta['fg_frac_mean']}")
    return summary


# ------------------------------------------------------------------------------------------------ job


# Measured on the first real run (2026-12-20, A100-SXM4-80GB): 4.4 min per 24-frame window (20 sampling steps, bf16,
# the official settings), so a 120-frame variant (7 windows) needs about 32 min. The first job file gave each variant 22
# min and would have killed every one of them; one job per variant also brings each result home as soon as it ends.
PER_VARIANT_MIN = 45


def job(variants: list[str] | None = None, per_variant_min: int = PER_VARIANT_MIN) -> list[Path]:
    """One pod job per variant -> remote/cand_worldtracing/jobs/<variant>.json (run several in one session: the pod is
    shared, install.sh is idempotent (about 15 s after the first job), and each job is packed and downloaded when it ends)."""
    rel = lambda p: _ws(p)[len("dancecap/"):]  # noqa: E731  (cwd of the commands is <ws>/dancecap)
    variants = variants or VARIANTS
    root = "/workspace/wt_cand"
    py = f"{root}/venv/bin/python"
    out_dir = JOB_DIR / "jobs"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for v in variants:
        parse_variant(v)
        npz = POD_OUT / f"wt_{v}.npz"
        # install: the first try on 2026-12-20 spent 220 s creating the uv venv and timed out at 20 min in the torch
        # download; once the venv, code and checkpoint exist it only re-checks them
        cmds = [{"name": "install", "timeout_min": 35, "cmd": "bash remote/cand_worldtracing/install.sh"},
                {"name": f"wt_{v}", "timeout_min": per_variant_min,
                 "cmd": f"{py} remote/cand_worldtracing/wt_pod.py run --input {rel(INPUT)} --out {rel(POD_OUT)} "
                        f"--ckpt {root}/ckpt/{HF_FILE} --variant {v}"}]
        d = {"schema": "dancecap.pod_job/1", "name": f"cand_worldtracing_{v}", "take": TAKE,
             "max_minutes": per_variant_min, "needs": [], "base": False, "min_vram_gb": 80,
             "inputs": [_ws(INPUT) + "/"],
             "exclude": ["dancecap/work/runpod/pywheels", "dancecap/work/runpod/wheelhouse", "mamma-turing"],
             "secrets": {"HF_TOKEN": HF_KEY_FILE},
             "env": {"WT_ROOT": root, "WT_REPO": WT_REPO, "WT_COMMIT": WT_COMMIT, "WT_HF_REPO": HF_REPO,
                     "WT_HF_REV": HF_REV, "WT_HF_FILE": HF_FILE, "WT_HF_SIZE": str(HF_SIZE), "WT_CONFIG": CONFIG,
                     "HF_HOME": f"{root}/hf_home", "UV_LINK_MODE": "hardlink", "TQDM_DISABLE": "1",
                     "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0",
                     "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
             "commands": cmds,
             "outputs": [_ws(npz)],
             "verify": [_ws(npz)],
             "after_download": ["python -m dancecap.mono4d.cand_worldtracing status"],
             "notes": [f"World Tracing r91b (CC BY-NC-ND 4.0, public gated weights downloaded on the pod at a pinned "
                       f"revision) on phone 06 of larissa_kadu_38, variant {v} (windows A 58-62 s, B 44-48 s; couple / "
                       f"lead / follow alpha). Weights stay on the pod; the dancers' frames go to our own pod only."]}
        p = out_dir / f"{v}.json"
        p.write_text(json.dumps(d, indent=1), newline="\n")
        paths.append(p)
    log(f"wrote {len(paths)} job files to {out_dir} ({per_variant_min} min per variant)")
    return paths


# ------------------------------------------------------------------------------------------------ loading + coordinates


@dataclass
class WTResult:
    variant: str
    win: str
    who: str
    seed: int
    frames: np.ndarray            # (N,) canonical frame indices of phone 06
    t_ref: np.ndarray             # (N,) sync-corrected reference seconds
    mask: np.ndarray              # (N, L, H, W) bool
    xyz: np.ndarray               # (M, 3) float32, WT camera, in np.nonzero(mask) order
    K_wt: np.ndarray              # (N, 3, 3) WT intrinsics on the 504 grid, pixel centres at +0.5
    K504: np.ndarray              # (N, 3, 3) phone 06 K on the 504 grid, pixel centres at integers
    R: np.ndarray                 # (N, 3, 3) world -> camera
    tvec: np.ndarray              # (N, 3)
    ok: np.ndarray                # (N,) phone-06 registration flags
    rgb: np.ndarray | None        # (N, H, W, 3) uint8 model input
    meta: dict

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return self.mask.shape

    def dense(self, frame: int | None = None, space: str = "wt") -> np.ndarray:
        """(N or 1, L, H, W, 3) float32, NaN outside the mask; space 'wt' | 'phone' | 'world'."""
        pts = {"wt": self.xyz, "phone": self.phone_xyz(), "world": self.world_xyz()}[space]
        out = np.full(self.mask.shape + (3,), np.nan, np.float32)
        out[self.mask] = pts
        return out if frame is None else out[frame:frame + 1]

    def _nz(self):
        nz = self.__dict__.get("_nz_cache")
        if nz is None:
            nz = np.nonzero(self.mask)
            self.__dict__["_nz_cache"] = nz
        return nz

    def phone_xyz(self) -> np.ndarray:
        """Our camera (OpenCV), metres: WT depth kept, re-cast on our ray of the same grid pixel (p' = K504^-1 K_wt p)."""
        n = self._nz()[0]
        p = self.xyz.astype(np.float64)
        # WT pixel centres are at +0.5: K_wt p = [u+0.5, v+0.5, 1] z; K504 expects [u, v, 1] z -> shift by -0.5 z
        q = np.einsum("mij,mj->mi", self.K_wt[n], p)
        q[:, 0] -= 0.5 * p[:, 2]
        q[:, 1] -= 0.5 * p[:, 2]
        out = np.einsum("mij,mj->mi", np.linalg.inv(self.K504)[n], q)
        return out.astype(np.float32)

    def world_xyz(self) -> np.ndarray:
        n = self._nz()[0]
        X = self.phone_xyz().astype(np.float64)
        Rt = np.transpose(self.R, (0, 2, 1))
        return np.einsum("mij,mj->mi", Rt[n], X - self.tvec[n]).astype(np.float32)

    def pixel_uv(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(frame, layer, v, u) of every point (504 grid)."""
        n, l, v, u = self._nz()
        return n, l, v, u


def load(variant: str, pod_out: Path = POD_OUT, with_rgb: bool = True) -> WTResult:
    win, who, seed = parse_variant(variant)
    p = pod_out / f"wt_{variant}.npz"
    with np.load(p, allow_pickle=False) as z:
        shape = tuple(int(s) for s in z["mask_shape"])
        mask = np.unpackbits(z["mask_bits"], count=int(np.prod(shape))).astype(bool).reshape(shape)
        xyz = z["xyz"].astype(np.float32)
        K_wt = z["K"].astype(np.float64)
        rgb = z["rgb"] if (with_rgb and "rgb" in z.files) else None
        frames = z["frames"].astype(int)
        meta = json.loads(str(z["meta"]))
    if int(mask.sum()) != len(xyz):
        raise ValueError(f"{p}: mask has {int(mask.sum())} points, xyz {len(xyz)}")
    prep_meta = json.loads((INPUT / win / "prep.json").read_text())
    pf = np.asarray(prep_meta["frames"])
    if not np.array_equal(pf, frames):
        raise ValueError(f"{p}: frames differ from prep.json")
    return WTResult(variant, win, who, seed, frames, np.asarray(prep_meta["t_ref"]), mask, xyz, K_wt,
                    np.asarray(prep_meta["K504"], np.float64), np.asarray(prep_meta["R"], np.float64),
                    np.asarray(prep_meta["tvec"], np.float64), np.asarray(prep_meta["ok"], bool), rgb,
                    {**meta, "prep": prep_meta})


def check_access() -> dict:
    """HEAD of the pinned model.pt with the owner's token: the only proof of access to the gated repository (no download)."""
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url
    tok = Path(HF_KEY_FILE).expanduser().read_text().strip()
    out = {"repo": HF_REPO, "revision": HF_REV, "account": HfApi(token=tok).whoami().get("name")}
    try:
        m = get_hf_file_metadata(hf_hub_url(HF_REPO, HF_FILE, revision=HF_REV), token=tok)
        out.update(access=True, size=m.size, size_ok=(m.size == HF_SIZE))
    except Exception as e:  # GatedRepoError (403) until the account accepts the terms on huggingface.co
        out.update(access=False, error=f"{type(e).__name__}: {str(e).splitlines()[0][:160]}",
                   fix=f"sign in to huggingface.co as {out['account']} and accept the terms on "
                       f"https://huggingface.co/{HF_REPO} (gated: auto)")
    log(json.dumps(out))
    return out


def status() -> dict:
    rows = {}
    for v in VARIANTS:
        p = POD_OUT / f"wt_{v}.npz"
        if not p.exists():
            rows[v] = None
            continue
        r = load(v, with_rgb=False)
        n, L = r.mask.shape[:2]
        per_layer = r.mask.reshape(n, L, -1).sum(-1).mean(0)
        z = r.phone_xyz()[:, 2]
        rows[v] = {"MB": round(p.stat().st_size / 2**20, 1), "frames": int(n), "points": int(len(r.xyz)),
                   "per_layer_mean": [int(x) for x in per_layer], "z_median_m": round(float(np.median(z)), 3),
                   "f_wt": round(float(r.K_wt[0, 0, 0]), 1), "f_504": round(float(r.K504[0, 0, 0]), 1),
                   "window_scale": r.meta.get("window_scale"), "sec": r.meta.get("seconds")}
    POD_OUT.mkdir(parents=True, exist_ok=True)
    (POD_OUT / "status.json").write_text(json.dumps(rows, indent=1), newline="\n")
    for v, row in rows.items():
        log(f"{v}: {row}")
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m dancecap.mono4d.cand_worldtracing")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("--windows", default=",".join(WINDOWS))
    a = sub.add_parser("job")
    a.add_argument("--variants", default=",".join(VARIANTS))
    a.add_argument("--per-variant-min", type=int, default=PER_VARIANT_MIN)
    sub.add_parser("status")
    sub.add_parser("check-access")
    args = ap.parse_args(argv)
    if args.cmd == "prep":
        print(json.dumps(prep(args.windows.split(",")), indent=1))
    elif args.cmd == "job":
        print(",".join(str(p) for p in job(args.variants.split(","), args.per_variant_min)))
    elif args.cmd == "status":
        status()
    elif args.cmd == "check-access":
        raise SystemExit(0 if check_access()["access"] else 3)


if __name__ == "__main__":
    main()
