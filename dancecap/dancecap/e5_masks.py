"""E5 "masks in the embrace" (docs/BODY_TRACKING_RESEARCH_2026-11.md, E5): do distractor-aware video masks stop the
drops and swaps of our dancer masks while the couple is in the embrace?

Scope (2026-11-26): larissa_kadu_38, phone 06, windows 40-50 s and 56-64 s on the REFERENCE clock (phone frames.json t +
the phone's sync delta, mono4d.candidates.frame_to_ref). lucas_luiza is not on this PC; the d4sm arm is skipped.

Arms (every arm starts from OUR production masks on the same clean start frame before each window, same two prompts):
    prod   A0  dancers/06/masks/mask_<i>_0{1 lead, 2 follow}.png: re-anchored SAM 2.1 (dancers_sam.py), as shipped
    sam21  A1  stock SAM 2.1-L (sam2.1_hiera_large), mask prompts on the start frame, FORWARD only, no re-anchoring;
               local 2080 Ti with dancers_sam's fp16 / Turing handling (fp16 autocast + fp16 memory storage)
    sam31  A2  SAM 3.1 Object Multiplex (facebookresearch/sam3 @ 7f473cf, facebook/sam3.1 sam3.1_multiplex.pt, GATED),
               the same mask prompts, forward only; POD only (remote/cand_e5/{install.sh, sam31_pod.py})

Start frame rule (prep): among the frames whose reference time lies in [t0 - START_SEARCH_S, t0 - START_MIN_LEAD_S], the
LATEST one where (a) roles.json says no embrace and swap_prob < 0.5, (b) both production masks hold >= 50 % of their
median area over that span, and (c) the two masks' bounding boxes overlap by IoU <= START_BOX_IOU (in a couple dance
the hands touch: the pixel gap between the masks is ~0 nearly always, the box overlap is the usable separation).
No frame passes (c): the one with the smallest box IoU (the latest on ties) among (a), (b). Same frame for every arm.

Reference: each dancer's VISIBLE silhouette rendered from the eight-phone fit (default work/<take>/smplx = the fit
mono4d.candidates.score / holdout.load_fit compare against; --fit smplx_rf2_noslip is its pose_refine'd copy) into
phone 06 per frame (cameras/06.npz + world_from_sfm, SIMPLE_RADIAL k1, avatar_texture.project) with a z-buffer over both
bodies (avatar_raster.rasterize; visible = own depth <= partner's), closed 5x5 as avatar_texture.silhouette_iou. Also the
FULL (unoccluded) silhouette, for the visible fraction. Masks of every source are compared on a SCORE_WH grid.

Metrics per frame per arm per dancer (score):
    iou        IoU(arm mask, own visible reference)
    swap       IoU with the partner's visible reference > own, and >= SWAP_MIN_IOU (two near-zero IoUs are no swap)
    drop       mask area < DROP_FRAC x the dancer's FULL silhouette area while >= VIS_MIN (20 %) of that is visible
    episode    a run of consecutive swap/drop frames of one dancer = one event (its kind = the first frame's);
               recovery = frames until the first good frame (censored at the window end: "recovered": false)
Summaries per window and pooled: median IoU on visible frames (visible fraction >= VIS_MIN), swaps, drops,
swaps + drops (events), failing frames, mean recovery frames. Pass (spec): swaps + drops -50 % or more vs the SAM 2.1
arms (prod and sam21) with no IoU loss on visible frames (median within IOU_TOL).

    python -m dancecap.e5_masks prep                       # windows, start frames -> work/<take>/e5/plan.json
    python -m dancecap.e5_masks ref [--fit smplx]          # reference silhouettes -> e5/ref/<fit>/<win>.npz
    python -m dancecap.e5_masks run-sam21                  # A1 on the local GPU -> e5/arms/sam21/<win>/
    python -m dancecap.e5_masks run-sam31 [--dry-run]      # A2 on one RTX 4090 pod (<= $1, 40 min) -> e5/arms/sam31/
    python -m dancecap.e5_masks import --arm sam31 --src <tar|dir>   # a pod result fetched by hand
    python -m dancecap.e5_masks score                      # -> e5/score.json
    python -m dancecap.e5_masks sheet                      # -> e5/sheet.md + e5/worst.jpg
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np

from .take import PACKAGE_ROOT, WORKSPACE

TAKE = "larissa_kadu_38"
CAM = "06"
WINDOWS = {"w40": (40.0, 50.0), "w56": (56.0, 64.0)}
ROLES = ("lead", "follow")
PIDS = {"lead": 1, "follow": 2}
ARMS = ("prod", "sam21", "sam31")
ARM_LABEL = {"prod": "A0 prod (re-anchored SAM 2.1)", "sam21": "A1 stock SAM 2.1-L fwd", "sam31": "A2 SAM 3.1 multiplex fwd"}
SAM21_BASELINES = ("prod", "sam21")

START_SEARCH_S = 3.0      # start frame searched in [t0 - 3 s, t0 - 0.1 s] (reference clock)
START_MIN_LEAD_S = 0.1
START_BOX_IOU = 0.05      # bounding-box IoU of the two production masks at most this
SCORE_WH = (540, 960)     # (w, h) grid every mask is compared on (native 1080 x 1920 / 2)
VIS_MIN = 0.20            # a dancer counts as visible when >= 20 % of the full silhouette is visible
DROP_FRAC = 0.03          # drop: mask area < 3 % of the full silhouette area (while visible)
SWAP_MIN_IOU = 0.10
IOU_TOL = 0.01            # "no IoU loss": median IoU on visible frames within 0.01 of the baseline
PASS_REDUCTION = 0.5      # swaps + drops at most half of each SAM 2.1 arm's

HF_KEY_FILE = Path(os.environ.get("DANCECAP_HF_KEY_FILE", Path.home() / ".secrets" / "api-keys" / "sam3d-body-key-hf.txt"))
RUNPOD_KEY_FILE = Path(os.environ.get("DANCECAP_RUNPOD_KEY_FILE_E5", Path.home() / ".secrets" / "api-keys" / "runpod-key.txt"))
POD_GPU = ["NVIDIA GeForce RTX 4090"]
POD_MAX_COST = 1.0
POD_MAX_MINUTES = 40.0
POD_ROOT = "/workspace/e5"
REMOTE_DIR = PACKAGE_ROOT / "remote" / "cand_e5"


def work(take: str = TAKE) -> Path:
    return PACKAGE_ROOT / "work" / take


def e5_dir(take: str = TAKE) -> Path:
    return work(take) / "e5"


def log(msg: str) -> None:
    print(f"[e5 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ pure metric logic


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def frame_metrics(pred: np.ndarray, vis: np.ndarray, full: np.ndarray) -> list[dict]:
    """pred, vis, full: (2, h, w) bool (lead, follow) on one grid -> per dancer {iou, iou_other, vis_frac, area,
    full_area, visible, swap, drop, fail}."""
    out = []
    for k in range(2):
        o = 1 - k
        fa, va = int(full[k].sum()), int(vis[k].sum())
        vf = va / fa if fa else 0.0
        area = int(pred[k].sum())
        i_own, i_oth = iou(pred[k], vis[k]), iou(pred[k], vis[o])
        visible = vf >= VIS_MIN
        drop = bool(visible and area < DROP_FRAC * fa)
        swap = bool(not drop and area > 0 and i_oth > i_own and i_oth >= SWAP_MIN_IOU)
        out.append({"iou": i_own, "iou_other": i_oth, "vis_frac": vf, "area": area, "full_area": fa,
                    "visible": bool(visible), "swap": swap, "drop": drop, "fail": swap or drop})
    return out


def episodes(swap: np.ndarray, drop: np.ndarray) -> list[dict]:
    """Per-frame swap / drop flags of one dancer (consecutive frames) -> events {start, frames, kind, recovered}:
    a run of failing frames is one event; kind = the first frame's ("drop" wins a tie); recovered = a good frame
    follows inside the series (else the run is censored at the end); frames = the run length = frames to recover."""
    fail = np.asarray(swap, bool) | np.asarray(drop, bool)
    ev, i, n = [], 0, len(fail)
    while i < n:
        if not fail[i]:
            i += 1
            continue
        j = i
        while j < n and fail[j]:
            j += 1
        ev.append({"start": int(i), "frames": int(j - i), "kind": "drop" if drop[i] else "swap", "recovered": bool(j < n)})
        i = j
    return ev


def summarize(rows: list[list[dict]]) -> dict:
    """rows: per frame (in order) the two dancers' frame_metrics -> summary over the series."""
    s = {"frames": len(rows), "per_role": {}}
    tot = {"swaps": 0, "drops": 0, "fail_frames": 0, "rec": [], "iou_vis": [], "censored": 0}
    for k, role in enumerate(ROLES):
        sw = np.array([r[k]["swap"] for r in rows], bool)
        dr = np.array([r[k]["drop"] for r in rows], bool)
        ev = episodes(sw, dr)
        iv = [r[k]["iou"] for r in rows if r[k]["visible"]]
        rec = [e["frames"] for e in ev if e["recovered"]]
        pr = {"swaps": sum(e["kind"] == "swap" for e in ev), "drops": sum(e["kind"] == "drop" for e in ev),
              "swap_frames": int(sw.sum()), "drop_frames": int(dr.sum()), "fail_frames": int((sw | dr).sum()),
              "visible_frames": len(iv), "median_iou_visible": float(np.median(iv)) if iv else None,
              "mean_recovery_frames": float(np.mean(rec)) if rec else None,
              "unrecovered": sum(not e["recovered"] for e in ev), "events": ev}
        s["per_role"][role] = pr
        tot["swaps"] += pr["swaps"]
        tot["drops"] += pr["drops"]
        tot["fail_frames"] += pr["fail_frames"]
        tot["rec"] += rec
        tot["iou_vis"] += iv
        tot["censored"] += pr["unrecovered"]
    s.update({"swaps": tot["swaps"], "drops": tot["drops"], "swaps_plus_drops": tot["swaps"] + tot["drops"],
              "fail_frames": tot["fail_frames"], "visible_dancer_frames": len(tot["iou_vis"]),
              "median_iou_visible": float(np.median(tot["iou_vis"])) if tot["iou_vis"] else None,
              "mean_recovery_frames": float(np.mean(tot["rec"])) if tot["rec"] else None,
              "unrecovered": tot["censored"]})
    return s


def verdict(test: dict, baselines: dict[str, dict]) -> dict:
    """Spec pass: swaps + drops of `test` <= PASS_REDUCTION x each baseline's (a baseline with 0 events cannot be
    halved: the test then needs 0 too) and its median IoU on visible frames >= the baseline's - IOU_TOL."""
    why, ok = [], True
    for name, b in baselines.items():
        sd_t, sd_b = test["swaps_plus_drops"], b["swaps_plus_drops"]
        if sd_t > PASS_REDUCTION * sd_b or (sd_b == 0 and sd_t > 0):
            ok = False
            why.append(f"swaps+drops {sd_t} vs {name} {sd_b} (needs <= {PASS_REDUCTION * sd_b:g})")
        it, ib = test["median_iou_visible"], b["median_iou_visible"]
        if it is None or ib is None or it < ib - IOU_TOL:
            ok = False
            why.append(f"median IoU {it} vs {name} {ib}")
    return {"pass": ok, "why": why}


def start_frame_rule(cands: list[dict]) -> dict:
    """cands (time order): {i, t_ref, ok_roles, area (2,), box_iou} -> the chosen one + why (rule in the docstring)."""
    if not cands:
        raise ValueError("no candidate start frames")
    med = np.median(np.array([c["area"] for c in cands], float), axis=0)
    good = [c for c in cands if c["ok_roles"] and all(c["area"][k] >= 0.5 * med[k] and c["area"][k] > 0 for k in (0, 1))]
    far = [c for c in good if c["box_iou"] <= START_BOX_IOU]
    if far:
        return {**far[-1], "why": f"latest frame with mask box IoU <= {START_BOX_IOU:g}"}
    pool = good or cands
    best = min(pool, key=lambda c: (c["box_iou"], -c["t_ref"]))
    return {**best, "why": f"no frame with box IoU <= {START_BOX_IOU:g}: the smallest box IoU"}


# ------------------------------------------------------------------------------------------------ io helpers


def frames_meta(take: str = TAKE, cam: str = CAM) -> tuple[list[str], np.ndarray, np.ndarray]:
    from .mono4d.candidates import frame_to_ref
    meta = json.loads((work(take) / "frames" / cam / "frames.json").read_text())
    files = [f["file"] for f in meta["frames"]]
    t = np.array([float(f["t"]) for f in meta["frames"]])
    return files, t, frame_to_ref(take, cam, t)


def to_grid(m: np.ndarray) -> np.ndarray:
    import cv2
    m = np.asarray(m)
    if m.shape[:2] == (SCORE_WH[1], SCORE_WH[0]):
        return m.astype(bool)
    return cv2.resize(m.astype(np.uint8) * 255, SCORE_WH, interpolation=cv2.INTER_AREA) > 127


def read_mask(p: Path) -> np.ndarray | None:
    import cv2
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 127


def arm_dir(arm: str, win: str, take: str = TAKE, cam: str = CAM) -> Path:
    if arm == "prod":
        return work(take) / "dancers" / cam / "masks"
    return e5_dir(take) / "arms" / arm / win


def load_arm(arm: str, win: str, frames: list[int], take: str = TAKE, cam: str = CAM) -> np.ndarray | None:
    """(F, 2, h, w) bool on the score grid; None when the arm has no masks for this window. A missing frame inside an
    existing arm = an empty mask (a tracker that output nothing)."""
    d = arm_dir(arm, win, take, cam)
    if not d.exists() or not any(d.glob(f"mask_{frames[-1]:04d}_0*.png")):
        return None
    out = np.zeros((len(frames), 2, SCORE_WH[1], SCORE_WH[0]), bool)
    for n, i in enumerate(frames):
        for k, role in enumerate(ROLES):
            m = read_mask(d / f"mask_{i:04d}_{PIDS[role]:02d}.png")
            if m is not None:
                out[n, k] = to_grid(m)
    return out


def plan_path(take: str = TAKE) -> Path:
    return e5_dir(take) / "plan.json"


def load_plan(take: str = TAKE) -> dict:
    p = plan_path(take)
    if not p.exists():
        raise SystemExit(f"{p} missing: run `python -m dancecap.e5_masks prep` first")
    return json.loads(p.read_text())


# ------------------------------------------------------------------------------------------------ prep


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of the bounding boxes of two masks (0 when one is empty)."""
    if not a.any() or not b.any():
        return 0.0
    bb = []
    for m in (a, b):
        ys, xs = np.nonzero(m)
        bb.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = bb
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return float(inter / ua) if ua else 0.0


def mask_gap_px(a: np.ndarray, b: np.ndarray, scale: float) -> float:
    """Smallest distance (native px) between two masks given at `scale` x native; 0 when they touch."""
    import cv2
    if not a.any() or not b.any():
        return 0.0
    dt = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    return float(dt[b].min() / scale)


def cmd_prep(args) -> dict:
    import cv2
    take, cam = args.take, args.cam
    files, t_raw, t_ref = frames_meta(take, cam)
    roles = json.loads((work(take) / "dancers" / "roles.json").read_text())["cams"][cam]["frames"]
    rinfo = {f["i"]: f for f in roles}
    md = work(take) / "dancers" / cam / "masks"
    plan = {"take": take, "cam": cam, "sync_delta_s": float(np.median(t_ref - t_raw)), "windows": {},
            "rule": {"search_s": START_SEARCH_S, "min_lead_s": START_MIN_LEAD_S, "box_iou": START_BOX_IOU,
                     "text": __doc__.split("Start frame rule (prep): ")[1].split("\n\n")[0].replace("\n", " ")}}
    sc = 0.25
    for win, (t0, t1) in WINDOWS.items():
        cidx = np.flatnonzero((t_ref >= t0 - START_SEARCH_S) & (t_ref <= t0 - START_MIN_LEAD_S))
        cands = []
        for i in cidx:
            ms = []
            for role in ROLES:
                m = cv2.imread(str(md / f"mask_{i:04d}_{PIDS[role]:02d}.png"), cv2.IMREAD_GRAYSCALE)
                ms.append(cv2.resize(m, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) > 127)
            r = rinfo.get(int(i), {})
            cands.append({"i": int(i), "t_ref": float(t_ref[i]), "area": [int(m.sum() / sc ** 2) for m in ms],
                          "gap_px": round(mask_gap_px(ms[0], ms[1], sc), 1), "box_iou": round(box_iou(ms[0], ms[1]), 3),
                          "ok_roles": (not r.get("embrace", False)) and float(r.get("swap_prob", 0.0)) < 0.5})
        st = start_frame_rule(cands)
        inwin = np.flatnonzero((t_ref >= t0) & (t_ref <= t1))
        end = int(inwin[-1])
        plan["windows"][win] = {"t0": t0, "t1": t1, "start": st["i"], "start_t_ref": st["t_ref"],
                                "start_gap_px": st["gap_px"], "start_box_iou": st["box_iou"], "start_why": st["why"], "first": int(inwin[0]), "end": end,
                                "n_run": end - st["i"] + 1, "n_scored": len(inwin)}
        log(f"{win} [{t0}, {t1}] s: start frame {st['i']} (t_ref {st['t_ref']:.3f}, box IoU {st['box_iou']}, gap {st['gap_px']} px, {st['why']}); "
            f"scored frames {inwin[0]}..{end} ({len(inwin)}), tracked {end - st['i'] + 1} frames")
    plan_path(take).parent.mkdir(parents=True, exist_ok=True)
    plan_path(take).write_text(json.dumps(plan, indent=1))
    return plan


# ------------------------------------------------------------------------------------------------ reference


def load_fit_bodies(fit_dir: Path, device: str = "cpu") -> dict:
    from .avatar_texture import model_dir_for
    from .avatar_uv import Body
    bodies = {}
    for role in ROLES:
        with np.load(fit_dir / f"{role}.npz", allow_pickle=True) as z:
            d = {k: z[k] for k in z.files}
        b = Body(d, model_dir_for(d), device)
        if b.fk_err_m > 1e-3:
            raise ValueError(f"{fit_dir.name}/{role}: FK misses the stored joints by {b.fk_err_m * 1e3:.1f} mm")
        bodies[role] = b
    return bodies


def smplx_faces(fit_dir: Path) -> np.ndarray:
    import smplx

    from .avatar_texture import model_dir_for
    with np.load(fit_dir / "lead.npz", allow_pickle=True) as z:
        d = {"model": z["model"]}
    m = smplx.create(str(model_dir_for(d)), model_type="smplx", gender="neutral", ext="npz", use_pca=False)
    return np.asarray(m.faces, np.int64)


def render_reference(bodies: dict, faces: np.ndarray, cams: dict, frames: list[int], t_ref: np.ndarray,
                     H: int, W: int, device: str) -> tuple[np.ndarray, np.ndarray, list[bool]]:
    """-> vis, full (F, 2, h, w) bool on the score grid, ok per frame (bodies posed and camera ok)."""
    import torch

    from .avatar_raster import rasterize
    from .avatar_texture import project
    F = len(frames)
    vis = np.zeros((F, 2, SCORE_WH[1], SCORE_WH[0]), bool)
    full = np.zeros_like(vis)
    ok = []
    fc = torch.as_tensor(faces, device=device)

    def close(m):
        x = m.float()[None, None]
        x = torch.nn.functional.max_pool2d(x, 5, 1, 2)
        return ((-torch.nn.functional.max_pool2d(-x, 5, 1, 2))[0, 0] > 0.5)

    for n, i in enumerate(frames):
        posed = [bodies[r].at(float(t_ref[i])) for r in ROLES]
        if any(p is None for p in posed) or not cams["ok"][i]:
            ok.append(False)
            continue
        K = torch.as_tensor(cams["K"][i], dtype=torch.float32, device=device)
        R = torch.as_tensor(cams["R"][i], dtype=torch.float32, device=device)
        tv = torch.as_tensor(cams["t"][i], dtype=torch.float32, device=device)
        zb = []
        for p in posed:
            V = torch.as_tensor(p[0], dtype=torch.float32, device=device)
            px, z, _ = project(torch, V, K, R, tv, float(cams["k1"][i]))
            zb.append(rasterize(torch, px, z, fc, H, W)[0])
        for k in range(2):
            own, oth = zb[k], zb[1 - k]
            f = close(own < 1e8)
            v = close((own < 1e8) & (own <= oth))
            full[n, k] = to_grid(f.cpu().numpy())
            vis[n, k] = to_grid(v.cpu().numpy())
        ok.append(True)
    return vis, full, ok


def ref_path(fit: str, win: str, take: str = TAKE) -> Path:
    return e5_dir(take) / "ref" / fit / f"{win}.npz"


def cmd_ref(args) -> dict:
    import torch

    from .mamma_dyn import world_cameras
    take, cam = args.take, args.cam
    plan = load_plan(take)
    files, t_raw, t_ref = frames_meta(take, cam)
    fit_dir = work(take) / args.fit
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    bodies = load_fit_bodies(fit_dir)
    faces = smplx_faces(fit_dir)
    z = np.load(work(take) / "cameras" / f"{cam}.npz")
    sim3_p = work(take) / "cameras" / "world_from_sfm.json"
    Rw, tw = world_cameras(z["R"], z["tvec"], json.loads(sim3_p.read_text()) if sim3_p.exists() else None)
    cams = {"K": z["K"], "R": Rw, "t": tw, "k1": z["dist"] if "dist" in z.files else np.zeros(len(Rw)),
            "ok": z["ok"] if "ok" in z.files else np.ones(len(Rw), bool)}
    meta = json.loads((work(take) / "frames" / cam / "frames.json").read_text())
    H, W = int(meta["height"]), int(meta["width"])
    log(f"fit {args.fit}: bodies posed in {time.time() - t0:.0f} s ({device}); native {W}x{H}")
    rep = {}
    for win, w in plan["windows"].items():
        frames = list(range(w["start"], w["end"] + 1))
        t1 = time.time()
        vis, full, ok = render_reference(bodies, faces, cams, frames, t_ref, H, W, device)
        p = ref_path(args.fit, win, take)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, frames=np.array(frames), t_ref=t_ref[frames], ok=np.array(ok),
                            vis=np.packbits(vis, axis=-1), full=np.packbits(full, axis=-1), wh=np.array(SCORE_WH),
                            fit=args.fit)
        rep[win] = {"frames": len(frames), "ok": int(sum(ok)), "seconds": round(time.time() - t1, 1)}
        log(f"{win}: {len(frames)} reference frames ({sum(ok)} ok) in {time.time() - t1:.0f} s -> {p}")
    val = validate_reference(take, cam, args.fit)
    log(f"validation vs prod on clearly separated frames: {json.dumps(val)}")
    return {"windows": rep, "validation": val}


def load_ref(fit: str, win: str, take: str = TAKE) -> dict:
    p = ref_path(fit, win, take)
    if not p.exists():
        raise SystemExit(f"{p} missing: run `python -m dancecap.e5_masks ref --fit {fit}` first")
    z = np.load(p)
    W = int(z["wh"][0])
    return {"frames": z["frames"].tolist(), "t_ref": z["t_ref"], "ok": z["ok"],
            "vis": np.unpackbits(z["vis"], axis=-1, count=W).astype(bool),
            "full": np.unpackbits(z["full"], axis=-1, count=W).astype(bool)}


def validate_reference(take: str, cam: str, fit: str) -> dict:
    """The reference against the production masks on clearly separated frames (both dancers >= 90 % visible in the
    reference, i.e. neither hides the other): a wrong projection or clock shows as a low median IoU here (the SMPL-X
    body has no hair or loose clothes, so ~0.75 is the ceiling, not 0.95; the IoU peaks at frame shift 0)."""
    plan = load_plan(take)
    ious, swapped = [], 0
    for win in plan["windows"]:
        ref = load_ref(fit, win, take)
        pm = load_arm("prod", win, ref["frames"], take, cam)
        for n in range(len(ref["frames"])):
            if not ref["ok"][n]:
                continue
            f, v = ref["full"][n], ref["vis"][n]
            vf = [v[k].sum() / max(f[k].sum(), 1) for k in (0, 1)]
            if min(vf) < 0.9:
                continue
            fm = frame_metrics(pm[n], v, f)
            ious += [m["iou"] for m in fm]
            swapped += sum(m["swap"] for m in fm)
    return {"fit": fit, "separated_dancer_frames": len(ious),
            "median_iou_prod": round(float(np.median(ious)), 3) if ious else None,
            "p10_iou_prod": round(float(np.percentile(ious, 10)), 3) if ious else None, "prod_swaps_there": swapped}


# ------------------------------------------------------------------------------------------------ A1: stock SAM 2.1-L


def build_stock_sam21(device: str = "cuda"):
    """Stock SAM 2.1-L video predictor (no dancecap overrides) with dancers_sam's Turing handling: fp16 storage of the
    memory features (the predictor's hard-coded bf16 cast) - the caller runs it under gpu.amp_dtype() autocast."""
    import sam2.sam2_video_predictor as svp
    from sam2.build_sam import build_sam2_video_predictor

    from .dancers_sam import CHECKPOINT, CONFIG, _fp16_storage
    if not CHECKPOINT.exists():
        fetch_sam21()
    _fp16_storage(svp)
    return build_sam2_video_predictor(CONFIG, str(CHECKPOINT), device=device)


def fetch_sam21() -> None:
    from .front_pod import fetch_sam2
    fetch_sam2()


def cmd_run_sam21(args) -> dict:
    import cv2
    import torch

    from . import gpu
    from .dancers_sam import init_state, work_size
    take, cam = args.take, args.cam
    plan = load_plan(take)
    files, _, _ = frames_meta(take, cam)
    fdir = work(take) / "frames" / cam
    meta = json.loads((fdir / "frames.json").read_text())
    native = (int(meta["width"]), int(meta["height"]))
    wwh = work_size(*native)
    pred = build_stock_sam21()
    rep = {"model": "sam2.1_hiera_large (stock config, no overrides)", "amp": str(gpu.amp_dtype()), "work_wh": wwh,
           "gpu": torch.cuda.get_device_name(0), "windows": {}}
    for win, w in plan["windows"].items():
        if args.only and win not in args.only.split(","):
            continue
        frames = list(range(w["start"], w["end"] + 1))
        paths = [fdir / files[i] for i in frames]
        out = arm_dir("sam21", win, take, cam)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        t0 = time.time()
        md = work(take) / "dancers" / cam / "masks"
        with torch.inference_mode(), torch.autocast("cuda", dtype=gpu.amp_dtype()):
            st = init_state(pred, paths, wwh)
            for role in ROLES:
                m = read_mask(md / f"mask_{w['start']:04d}_{PIDS[role]:02d}.png")
                pred.add_new_mask(st, frame_idx=0, obj_id=PIDS[role], mask=torch.from_numpy(m))
            n = 0
            for fi, obj_ids, logits in pred.propagate_in_video(st, start_frame_idx=0, reverse=False):
                order = [list(obj_ids).index(PIDS[r]) for r in ROLES]
                m = (logits[order, 0] > 0).cpu().numpy()
                for k, role in enumerate(ROLES):
                    cv2.imwrite(str(out / f"mask_{frames[fi]:04d}_{PIDS[role]:02d}.png"), m[k].astype(np.uint8) * 255)
                n += 1
                if n % 50 == 0:
                    log(f"sam21 {win}: {n}/{len(frames)} frames, {(time.time() - t0) / n:.2f} s/frame")
        dt = time.time() - t0
        rep["windows"][win] = {"frames": n, "seconds": round(dt, 1), "s_per_frame": round(dt / max(n, 1), 3),
                               "start": w["start"], "prompt": "masks (production, start frame), forward only"}
        log(f"sam21 {win}: {n} frames in {dt:.0f} s -> {out}")
        del st
        torch.cuda.empty_cache()
    (e5_dir(take) / "arms" / "sam21" / "run.json").write_text(json.dumps(rep, indent=1))
    return rep


# ------------------------------------------------------------------------------------------------ A2: SAM 3.1 (pod)


def pack_sam31_bundle(take: str, cam: str, dst: Path) -> dict:
    """bundle.tar: <win>/frames/00000.jpg ... (the start frame first), <win>/prompts/obj_0{1,2}.png (production masks of
    the start frame, native res), <win>/meta.json {frames (global indices), start, obj_ids}."""
    plan = load_plan(take)
    files, _, _ = frames_meta(take, cam)
    fdir = work(take) / "frames" / cam
    md = work(take) / "dancers" / cam / "masks"
    stage = dst.parent / "bundle_stage"
    if stage.exists():
        shutil.rmtree(stage)
    info = {}
    for win, w in plan["windows"].items():
        frames = list(range(w["start"], w["end"] + 1))
        (stage / win / "frames").mkdir(parents=True)
        (stage / win / "prompts").mkdir(parents=True)
        for n, i in enumerate(frames):
            os.link(fdir / files[i], stage / win / "frames" / f"{n:05d}.jpg")
        for role in ROLES:
            shutil.copyfile(md / f"mask_{w['start']:04d}_{PIDS[role]:02d}.png",
                            stage / win / "prompts" / f"obj_{PIDS[role]:02d}.png")
        (stage / win / "meta.json").write_text(json.dumps({"win": win, "frames": frames, "start": w["start"],
                                                           "obj_ids": {r: PIDS[r] for r in ROLES}}))
        info[win] = len(frames)
    with tarfile.open(dst, "w") as tar:
        tar.add(stage, arcname="bundle")
    shutil.rmtree(stage)
    return {"bundle": str(dst), "mb": round(dst.stat().st_size / 1e6, 1), "frames": info}


def hf_access(repo_id: str = "facebook/sam3.1", filename: str = "sam3.1_multiplex.pt") -> dict:
    """Can our HF token read the gated checkpoint? A HEAD request (no download, the token never printed)."""
    if not HF_KEY_FILE.exists():
        return {"ok": False, "why": f"no HF key file {HF_KEY_FILE}"}
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    try:
        md = get_hf_file_metadata(hf_hub_url(repo_id, filename), token=HF_KEY_FILE.read_text().strip())
        return {"ok": True, "size_mb": round((md.size or 0) / 1e6), "commit": md.commit_hash}
    except Exception as e:  # noqa: BLE001 - gated (403) / missing: reported, never raised with the token
        return {"ok": False, "why": f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"}


def import_arm(arm: str, src: Path, take: str = TAKE) -> dict:
    """Pod output (a tar holding out/<win>/mask_<i>_0k.png, or such a directory) -> e5/arms/<arm>/<win>/."""
    src = Path(src)
    tmp = None
    if src.is_file():
        tmp = e5_dir(take) / "arms" / f"_{arm}_import"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        with tarfile.open(src) as tar:
            tar.extractall(tmp, filter="data")
        src = tmp
    got = {}
    for win in WINDOWS:
        hits = sorted(src.rglob(f"{win}/mask_*_0*.png"))
        if not hits:
            continue
        d = arm_dir(arm, win, take)
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for h in hits:
            shutil.copyfile(h, d / h.name)
        got[win] = len(hits) // 2
        rj = hits[0].parent / "run.json"
        if rj.exists():
            shutil.copyfile(rj, d / "run.json")
    for rj in src.rglob("run.json"):
        if rj.parent.name not in WINDOWS:
            shutil.copyfile(rj, e5_dir(take) / "arms" / arm / "run.json")
            break
    if tmp is not None:
        shutil.rmtree(tmp)
    log(f"import {arm}: {got}")
    return got


def cmd_run_sam31(args) -> dict:
    """One pod session: RTX 4090, <= $POD_MAX_COST, <= POD_MAX_MINUTES. Refuses before any pod exists when the HF
    token cannot read facebook/sam3.1 (gated: 403 until the owner's access request is granted)."""
    take, cam = args.take, args.cam
    pd = e5_dir(take) / "pod"
    pd.mkdir(parents=True, exist_ok=True)
    b = pack_sam31_bundle(take, cam, pd / "bundle.tar")
    acc = hf_access()
    log(f"bundle {b['mb']} MB {b['frames']}; HF access to facebook/sam3.1: {acc}")
    plan = {"gpus": POD_GPU, "max_cost": args.max_cost, "max_minutes": args.max_minutes, "bundle": b, "hf": acc,
            "steps": ["put install.sh, sam31_pod.py, bundle.tar", "put_secret HF_TOKEN", "bash install.sh",
                      "python sam31_pod.py run --bundle ... --out ...", "tar out -> e5/pod/sam31_out.tar", "import"]}
    (pd / "plan.json").write_text(json.dumps(plan, indent=1))
    if args.dry_run:
        log("dry run: no pod")
        return plan
    if not acc["ok"]:
        raise SystemExit(f"SAM 3.1 checkpoint not readable with our HF token ({acc['why']}); no pod started")
    if not os.environ.get("RUNPOD_API_KEY") and RUNPOD_KEY_FILE.exists():
        os.environ["RUNPOD_API_KEY"] = RUNPOD_KEY_FILE.read_text().strip()   # this process only; never printed
    from . import remote
    plog = pd / "pod.log"
    got = pd / "sam31_out.tar"
    got.unlink(missing_ok=True)
    res: dict = {}
    with remote.pod_session("e5_sam31", max_minutes=args.max_minutes, gpus=POD_GPU, max_cost=args.max_cost) as pod:
        res["pod"] = {"id": pod.id, "gpu": pod.gpu, "cost_per_hr": pod.cost_per_hr}
        pod.run(f"mkdir -p {POD_ROOT}", log=plog)
        for f in ("install.sh", "sam31_pod.py"):
            pod.put(REMOTE_DIR / f, f"{POD_ROOT}/{f}")
        pod.put(pd / "bundle.tar", f"{POD_ROOT}/bundle.tar")
        pod.put_secret("HF_TOKEN", HF_KEY_FILE.read_text().strip())
        env = (f'export HF_TOKEN="$(cat /workspace/.secrets/HF_TOKEN)" E5_ROOT={POD_ROOT} HF_HOME={POD_ROOT}/hf_home; '
               f'cd {POD_ROOT}; ')
        t0 = time.time()
        pod.run(env + "tar xf bundle.tar && bash install.sh", log=plog, timeout=25 * 60)
        res["install_min"] = round((time.time() - t0) / 60, 1)
        t0 = time.time()
        res["run_rc"] = pod.run(env + f"{POD_ROOT}/venv/bin/python sam31_pod.py run --bundle {POD_ROOT}/bundle "
                                f"--out {POD_ROOT}/out", check=False, log=plog, timeout=12 * 60)
        res["run_min"] = round((time.time() - t0) / 60, 1)
        pod.run(f"cd {POD_ROOT} && tar cf sam31_out.tar out", check=False, log=plog)
        try:
            pod.get(f"{POD_ROOT}/sam31_out.tar", got)
        except Exception as e:  # noqa: BLE001 - the session deletes the pod either way
            res["download_error"] = str(e)
    if got.exists():
        res["imported"] = import_arm("sam31", got, take)
    (pd / "result.json").write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------------------ score + sheet


def score_arm(pred: np.ndarray, ref: dict) -> tuple[list[list[dict]], list[int]]:
    rows, idx = [], []
    for n in range(len(ref["frames"])):
        if not ref["ok"][n]:
            continue
        rows.append(frame_metrics(pred[n], ref["vis"][n], ref["full"][n]))
        idx.append(n)
    return rows, idx


def cmd_score(args) -> dict:
    take, cam = args.take, args.cam
    plan = load_plan(take)
    out = {"take": take, "cam": cam, "fit": args.fit, "params": {"score_wh": SCORE_WH, "vis_min": VIS_MIN,
           "drop_frac": DROP_FRAC, "swap_min_iou": SWAP_MIN_IOU, "iou_tol": IOU_TOL, "pass_reduction": PASS_REDUCTION},
           "plan": plan, "validation": validate_reference(take, cam, args.fit), "windows": {}, "pooled": {},
           "per_frame": {}}
    pooled: dict = {}
    for win, w in plan["windows"].items():
        ref = load_ref(args.fit, win, take)
        frames = ref["frames"]
        sel = [n for n, i in enumerate(frames) if w["t0"] <= ref["t_ref"][n] <= w["t1"]]
        sref = {"frames": [frames[n] for n in sel], "ok": ref["ok"][sel], "vis": ref["vis"][sel], "full": ref["full"][sel],
                "t_ref": ref["t_ref"][sel]}
        out["windows"][win] = {}
        for arm in ARMS:
            pred = load_arm(arm, win, sref["frames"], take, cam)
            if pred is None:
                continue
            rows, idx = score_arm(pred, sref)
            s = summarize(rows)
            s["skipped_ref_frames"] = int(len(sref["frames"]) - len(idx))
            out["windows"][win][arm] = s
            out["per_frame"].setdefault(arm, {})[win] = [
                {"i": sref["frames"][n], "t_ref": round(float(sref["t_ref"][n]), 4),
                 **{f"{r}_{k}": (round(v, 4) if isinstance(v, float) else v) for kk, r in enumerate(ROLES)
                    for k, v in rows[j][kk].items()}} for j, n in enumerate(idx)]
            pooled.setdefault(arm, []).append(rows)
    for arm, parts in pooled.items():
        if len(parts) != len(plan["windows"]):
            continue
        s = {"frames": sum(len(p) for p in parts), "swaps": 0, "drops": 0, "fail_frames": 0}
        recs, ivs, unrec = [], [], 0
        for win in plan["windows"]:
            ws = out["windows"][win][arm]
            s["swaps"] += ws["swaps"]
            s["drops"] += ws["drops"]
            s["fail_frames"] += ws["fail_frames"]
            unrec += ws["unrecovered"]
            for role in ROLES:
                recs += [e["frames"] for e in ws["per_role"][role]["events"] if e["recovered"]]
        for p in parts:
            ivs += [r[k]["iou"] for r in p for k in range(2) if r[k]["visible"]]
        s.update({"swaps_plus_drops": s["swaps"] + s["drops"], "visible_dancer_frames": len(ivs),
                  "median_iou_visible": float(np.median(ivs)) if ivs else None,
                  "mean_recovery_frames": float(np.mean(recs)) if recs else None, "unrecovered": unrec})
        out["pooled"][arm] = s
    if "sam31" in out["pooled"]:
        out["verdict_sam31"] = verdict(out["pooled"]["sam31"], {b: out["pooled"][b] for b in SAM21_BASELINES
                                                                if b in out["pooled"]})
    p = e5_dir(take) / "score.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    for arm, s in out["pooled"].items():
        log(f"{arm}: median IoU (visible) {s['median_iou_visible']:.3f}, swaps {s['swaps']}, drops {s['drops']}, "
            f"swaps+drops {s['swaps_plus_drops']}, fail frames {s['fail_frames']}, mean recovery "
            f"{s['mean_recovery_frames']} frames, unrecovered {s['unrecovered']}")
    log(f"-> {p}")
    return out


def _fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def cmd_sheet(args) -> Path:
    import cv2
    take, cam = args.take, args.cam
    sc = json.loads((e5_dir(take) / "score.json").read_text())
    L = [f"# E5 masks in the embrace: {take} phone {cam}", "",
         f"Reference: `{sc['fit']}` visible silhouettes (z-buffered over both bodies) on a {SCORE_WH[0]}x{SCORE_WH[1]} grid. "
         f"Sync delta {sc['plan']['sync_delta_s'] * 1e3:.1f} ms (reference = frames.json t + delta).", "",
         f"Reference check vs prod on clearly separated frames: median IoU **{sc['validation']['median_iou_prod']}** "
         f"(p10 {sc['validation']['p10_iou_prod']}, {sc['validation']['separated_dancer_frames']} dancer-frames).", "",
         "Start frames (" + sc["plan"]["rule"]["text"] + "):", ""]
    for win, w in sc["plan"]["windows"].items():
        L.append(f"- {win} [{w['t0']}, {w['t1']}] s: start frame {w['start']} (t_ref {w['start_t_ref']:.3f} s, mask box IoU "
                 f"{w['start_box_iou']}, gap {w['start_gap_px']} px; {w['start_why']}), scored frames {w['first']}..{w['end']}")
    L += ["", "| window | arm | median IoU (visible) | swaps | drops | swaps+drops | fail frames | mean recovery (frames) | unrecovered |",
          "|---|---|---|---|---|---|---|---|---|"]
    for win in list(sc["windows"]) + ["pooled"]:
        rows = sc["pooled"] if win == "pooled" else sc["windows"][win]
        for arm, s in rows.items():
            L.append(f"| {win} | {ARM_LABEL[arm]} | {_fmt(s['median_iou_visible'])} | {s['swaps']} | {s['drops']} | "
                     f"{s['swaps_plus_drops']} | {s['fail_frames']} | {_fmt(s['mean_recovery_frames'], 1)} | {s['unrecovered']} |")
    L += ["", "Per dancer (pooled over windows):", "", "| window | arm | role | median IoU | swaps | drops | fail frames |",
          "|---|---|---|---|---|---|---|"]
    for win, rows in sc["windows"].items():
        for arm, s in rows.items():
            for role, pr in s["per_role"].items():
                L.append(f"| {win} | {arm} | {role} | {_fmt(pr['median_iou_visible'])} | {pr['swaps']} | {pr['drops']} | "
                         f"{pr['fail_frames']} |")
    if "verdict_sam31" in sc:
        v = sc["verdict_sam31"]
        L += ["", f"**SAM 3.1 verdict: {'PASS' if v['pass'] else 'FAIL'}** " + "; ".join(v["why"])]
    else:
        L += ["", "SAM 3.1 (A2): not run yet (gated checkpoint; pod runner ready: `python -m dancecap.e5_masks run-sam31`)."]
    # contact sheet: per arm the 4 worst (frame, dancer) by own IoU among visible ones
    files, _, _ = frames_meta(take, cam)
    tiles_rows = []
    for arm, per in sc["per_frame"].items():
        cand = []
        for win, rows in per.items():
            for r in rows:
                for role in ROLES:
                    if r[f"{role}_visible"]:
                        cand.append((r[f"{role}_iou"], win, r["i"], role))
        cand.sort()
        tiles = []
        for val, win, i, role in cand[:4]:
            img = cv2.imread(str(work(take) / "frames" / cam / files[i]))
            img = cv2.resize(img, SCORE_WH, interpolation=cv2.INTER_AREA)
            ref = load_ref(sc["fit"], win, take)
            n = ref["frames"].index(i)
            pred = load_arm(arm, win, [i], take, cam)[0]
            ov = img.copy()
            ov[pred[0]] = (0.5 * ov[pred[0]] + 0.5 * np.array([40, 40, 230])).astype(np.uint8)
            ov[pred[1]] = (0.5 * ov[pred[1]] + 0.5 * np.array([230, 120, 30])).astype(np.uint8)
            for k, col in ((0, (0, 255, 0)), (1, (0, 255, 255))):
                cs, _ = cv2.findContours(ref["vis"][n][k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cs, -1, col, 2)
            ov = cv2.resize(ov, (270, 480), interpolation=cv2.INTER_AREA)
            cv2.rectangle(ov, (0, 0), (270, 40), (0, 0, 0), -1)
            cv2.putText(ov, f"{arm} {win} f{i} {role}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(ov, f"IoU {val:.2f}", (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(ov)
        while len(tiles) < 4:
            tiles.append(np.zeros((480, 270, 3), np.uint8))
        tiles_rows.append(np.hstack(tiles))
    jp = e5_dir(take) / "worst.jpg"
    if tiles_rows:
        cv2.imwrite(str(jp), np.vstack(tiles_rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        L += ["", f"Worst frames per arm (rows: {', '.join(sc['per_frame'])}): `worst.jpg` - fill red = arm lead, "
              "blue = arm follow; contour green = reference lead, yellow = reference follow."]
    p = e5_dir(take) / "sheet.md"
    p.write_text("\n".join(L) + "\n")
    log(f"-> {p}, {jp}")
    return p


# ------------------------------------------------------------------------------------------------ cli


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--take", default=TAKE)
    ap.add_argument("--cam", default=CAM)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    p = sub.add_parser("ref")
    p.add_argument("--fit", default="smplx")
    p = sub.add_parser("run-sam21")
    p.add_argument("--only", help="comma-separated windows")
    p = sub.add_parser("run-sam31")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-cost", type=float, default=POD_MAX_COST)
    p.add_argument("--max-minutes", type=float, default=POD_MAX_MINUTES)
    p = sub.add_parser("import")
    p.add_argument("--arm", default="sam31", choices=[a for a in ARMS if a != "prod"])
    p.add_argument("--src", required=True)
    p = sub.add_parser("score")
    p.add_argument("--fit", default="smplx")
    sub.add_parser("sheet")
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        cmd_prep(a)
    elif a.cmd == "ref":
        cmd_ref(a)
    elif a.cmd == "run-sam21":
        cmd_run_sam21(a)
    elif a.cmd == "run-sam31":
        cmd_run_sam31(a)
    elif a.cmd == "import":
        import_arm(a.arm, Path(a.src), a.take)
    elif a.cmd == "score":
        cmd_score(a)
    else:
        cmd_sheet(a)


if __name__ == "__main__":
    main()
