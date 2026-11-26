"""E5 "masks in the embrace" (docs/BODY_TRACKING_RESEARCH_2026-11.md, E5): do distractor-aware video masks stop the
drops and swaps of our dancer masks while the couple is in the embrace?

Scope: any take + camera + windows (`prep --take T --cam C --windows w112=112.7:117.7,...`; PRESETS hold the two
studied ones). Every later command reads take / camera / windows / sources from work/<take>/e5/plan.json, so `--take` is
the only argument they need. Windows are on the REFERENCE clock (camera frames.json t + the camera's sync delta).
    larissa_kadu_38 phone 06, w40 40-50 s, w56 56-64 s (2026-11-26: SAM 3.1 ties SAM 2.1, 0 swaps / drops)
    lucas_luiza camera 01 (Steadicam), w112 112.7-117.7 s, w160 160.7-165.1 s (ll clock = the tripod original's time;
        hmr_test.py). Its sources come from the farm chunk ll3g2760 (k 3206-6378 = 106.87-212.6 s, both windows):
        sync/offsets.json and dancers/roles.json of work/lucas_luiza_ll3g2760, the fit lucas_luiza_ll3g2760/smplx_rf2_noslip;
        cameras/01.npz + world_from_sfm.json of work/lucas_luiza (ll_in.tar). No production SAM masks exist for it (the
        farm returns none): prompts are SEEDED (below) and the prod arm is absent.
The d4sm arm is skipped.

Sources (plan.json "sources"): frames = work/<take>/frames/<cam>/ when it exists, else e5/frames/<cam>/ written by
`frames` (the window spans decoded from the take's source video, file = video frame number, t = the take's audio clock
of that frame); sync = work/<sync_take>/sync/offsets.json; roles = work/<roles_take>/dancers/roles.json, matched to the
frames by time; camera rows matched to the frames by time (cameras/<cam>.npz t). Prompt masks: "prod" = the production
masks of the start frame (dancers/<cam>/masks); "seed" (no production masks) = stock SAM 2.1-L on the start frame alone,
prompted with roles.json's box of each dancer (`seed`, local GPU), written to e5/prompts/<win>/; every arm gets the same.
Score grid = native / 2 (plan "score_wh").

Arms (every arm starts from OUR production masks on the same clean start frame before each window, same two prompts):
    prod   A0  dancers/06/masks/mask_<i>_0{1 lead, 2 follow}.png: re-anchored SAM 2.1 (dancers_sam.py), as shipped
    sam21  A1  stock SAM 2.1-L (sam2.1_hiera_large), mask prompts on the start frame, FORWARD only, no re-anchoring;
               local 2080 Ti with dancers_sam's fp16 / Turing handling (fp16 autocast + fp16 memory storage)
    sam31  A2  SAM 3.1 Object Multiplex (facebookresearch/sam3 @ 7f473cf, facebook/sam3.1 sam3.1_multiplex.pt, GATED),
               the same mask prompts, forward only; POD only (remote/cand_e5/sam31_pod.py, run in the hm-farm SAM venv)
    sam21r A1r SAM 2.1-L through dancers_sam.propagate (the production overrides: max_cond_frames_in_attn=4,
               clear_non_cond_mem_around_input, forget_frame) + dancers.make_check = PRODUCTION re-anchoring; local GPU
    sam31r A2r the same through the SAM 3.1 backend (dancers_sam31.propagate: the ported re-anchoring); POD
    The re-anchored arms start from the same start-frame mask prompts (propagate(anchor_masks=...)), forward over the
    window. Re-anchor candidates = what dancers.run_camera would hand make_check, rebuilt from the take's reviewed teacher
    tracks (people/teachers_<cam>.npz, slot 0 = lead; recap_front's chunk route: tracks = the teacher tracks, evidence = 3.0
    where both are present and pair IoU <= evidence_iou, HM_REANCHOR_LOST=1 for lucas_luiza): clean = both present, pair box
    IoU < clean_iou, no box at the image bottom (re-prompt when either mask's box IoU < drift_iou); lost = pair IoU <
    evidence_iou, edge allowed (re-prompt only when a role is lost: IoU < lost_iou); DancersConfig defaults otherwise.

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

    python -m dancecap.e5_masks --take lucas_luiza frames  # (no frames dir) window spans from the source video
    python -m dancecap.e5_masks --take lucas_luiza prep    # windows, start frames -> work/<take>/e5/plan.json
    python -m dancecap.e5_masks --take lucas_luiza seed    # (no production masks) start-frame prompt masks
    python -m dancecap.e5_masks ref [--fit smplx]          # reference silhouettes -> e5/ref/<fit>/<win>.npz
    python -m dancecap.e5_masks run-sam21                  # A1 on the local GPU -> e5/arms/sam21/<win>/
    python -m dancecap.e5_masks --take T run-reanchor      # A1r on the local GPU -> e5/arms/sam21r/<win>/
    python -m dancecap.e5_masks run-sam31 [--dry-run]      # A2 + A2r on one pod on hm-farm (<= $1.5) -> e5/arms/sam31{,r}/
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
# per take: camera, windows (reference clock), and where its sources live (work/<x>/ names; default the take itself)
PRESETS = {
    "larissa_kadu_38": {"cam": "06", "windows": WINDOWS},
    "lucas_luiza": {"cam": "01", "windows": {"w112": (112.7, 117.7), "w160": (160.7, 165.1)},
                    "sync_take": "lucas_luiza_ll3g2760", "roles_take": "lucas_luiza_ll3g2760",
                    "fit": "lucas_luiza_ll3g2760/smplx_rf2_noslip"},
}
T_MATCH_S = 0.002         # a frame and a camera row / roles entry are the same frame within 2 ms
ROLES = ("lead", "follow")
PIDS = {"lead": 1, "follow": 2}
ARMS = ("prod", "sam21", "sam21r", "sam31", "sam31r")
ARM_LABEL = {"prod": "A0 prod (re-anchored SAM 2.1)", "sam21": "A1 stock SAM 2.1-L fwd",
             "sam21r": "A1r SAM 2.1-L + prod re-anchoring", "sam31": "A2 SAM 3.1 multiplex fwd",
             "sam31r": "A2r SAM 3.1 + ported re-anchoring"}
SAM21_BASELINES = ("prod", "sam21", "sam21r")
SAM31_ARMS = ("sam31", "sam31r")
REANCHOR_ARMS = {"sam21r": "sam21", "sam31r": "sam31"}   # arm -> dancers_sam backend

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
POD_GPU = ["NVIDIA GeForce RTX 4090"]   # the old fresh-install route (remote/cand_e5); the volume route uses sam_pod.GPUS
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


def parse_windows(s: str) -> dict[str, tuple[float, float]]:
    """'w112=112.7:117.7,w160=160.7:165.1' -> {name: (t0, t1)} (reference seconds, t0 < t1, unique names)."""
    out: dict[str, tuple[float, float]] = {}
    for part in [p.strip() for p in s.split(",") if p.strip()]:
        name, _, span = part.partition("=")
        a, _, b = span.partition(":")
        if not name or not a or not b:
            raise ValueError(f"window {part!r}: expected name=t0:t1")
        t0, t1 = float(a), float(b)
        if not t1 > t0 or name in out:
            raise ValueError(f"window {part!r}: t1 must exceed t0 and names must be unique")
        out[name.strip()] = (t0, t1)
    if not out:
        raise ValueError("no windows")
    return out


def match_times(src_t: np.ndarray, t: np.ndarray, tol: float = T_MATCH_S) -> np.ndarray:
    """For each t, the row of src_t within tol (nearest), else -1."""
    src_t, t = np.asarray(src_t, float), np.asarray(t, float)
    if not len(src_t):
        return np.full(len(t), -1, int)
    order = np.argsort(src_t)
    s = src_t[order]
    j = np.clip(np.searchsorted(s, t), 1, max(len(s) - 1, 1))
    lo = np.clip(j - 1, 0, len(s) - 1)
    hi = np.clip(j, 0, len(s) - 1)
    pick = np.where(np.abs(s[lo] - t) <= np.abs(s[hi] - t), lo, hi)
    return np.where(np.abs(s[pick] - t) <= tol, order[pick], -1)


def score_grid(width: int, height: int) -> tuple[int, int]:
    """(w, h) of the comparison grid: half the native size (1080 x 1920 -> SCORE_WH)."""
    return int(width) // 2, int(height) // 2


def plan_path(take: str = TAKE) -> Path:
    return e5_dir(take) / "plan.json"


def load_plan(take: str = TAKE) -> dict:
    p = plan_path(take)
    if not p.exists():
        raise SystemExit(f"{p} missing: run `python -m dancecap.e5_masks --take {take} prep` first")
    plan = json.loads(p.read_text())
    plan.setdefault("cam", CAM)
    plan.setdefault("sources", {"sync_take": take, "roles_take": take})
    plan.setdefault("prompt", "prod")
    plan.setdefault("score_wh", list(SCORE_WH))
    return plan


def frames_dir(take: str = TAKE, cam: str = CAM) -> Path:
    d = work(take) / "frames" / cam
    return d if (d / "frames.json").exists() else e5_dir(take) / "frames" / cam


def frames_meta(take: str = TAKE, cam: str = CAM, sync_take: str | None = None) -> tuple[list[str], np.ndarray, np.ndarray]:
    """frames.json files, raw t, reference t (t + the camera's delta from work/<sync_take>/sync/offsets.json)."""
    from . import mamma_dyn as md
    meta = json.loads((frames_dir(take, cam) / "frames.json").read_text())
    files = [f["file"] for f in meta["frames"]]
    t = np.array([float(f["t"]) for f in meta["frames"]])
    off = md.read_sync_offsets(work(sync_take or take)).get(cam)
    return files, t, md.apply_offset(t, off)


def plan_frames(plan: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    return frames_meta(plan["take"], plan["cam"], plan["sources"]["sync_take"])


def frames_size(take: str, cam: str) -> tuple[int, int]:
    meta = json.loads((frames_dir(take, cam) / "frames.json").read_text())
    return int(meta["width"]), int(meta["height"])


def load_roles(plan_or_take, cam: str | None = None, roles_take: str | None = None, t_raw: np.ndarray | None = None) -> dict:
    """{frame i: roles.json entry} of the camera, matched to frames.json by time (roles i is the index into the roles
    take's own frames, which need not be ours)."""
    if isinstance(plan_or_take, dict):
        take, cam, roles_take = plan_or_take["take"], plan_or_take["cam"], plan_or_take["sources"]["roles_take"]
    else:
        take = plan_or_take
    rows = json.loads((work(roles_take or take) / "dancers" / "roles.json").read_text())["cams"][cam]["frames"]
    if t_raw is None:
        _, t_raw, _ = frames_meta(take, cam, take)
    rt = np.array([float(r.get("t", np.nan)) for r in rows])
    if np.isnan(rt).any():   # no t in the roles: positional (the original larissa layout)
        return {int(r["i"]): r for r in rows}
    idx = match_times(rt, t_raw)
    return {int(i): rows[j] for i, j in enumerate(idx) if j >= 0}


def to_grid(m: np.ndarray, wh: tuple[int, int] = SCORE_WH) -> np.ndarray:
    import cv2
    m = np.asarray(m)
    wh = (int(wh[0]), int(wh[1]))
    if m.shape[:2] == (wh[1], wh[0]):
        return m.astype(bool)
    return cv2.resize(m.astype(np.uint8) * 255, wh, interpolation=cv2.INTER_AREA) > 127


def read_mask(p: Path) -> np.ndarray | None:
    import cv2
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 127


def arm_dir(arm: str, win: str, take: str = TAKE, cam: str = CAM) -> Path:
    if arm == "prod":
        return work(take) / "dancers" / cam / "masks"
    return e5_dir(take) / "arms" / arm / win


def load_arm(arm: str, win: str, frames: list[int], take: str = TAKE, cam: str = CAM,
             wh: tuple[int, int] = SCORE_WH) -> np.ndarray | None:
    """(F, 2, h, w) bool on the score grid; None when the arm has no masks for this window. A missing frame inside an
    existing arm = an empty mask (a tracker that output nothing)."""
    d = arm_dir(arm, win, take, cam)
    if not d.exists() or not any(d.glob(f"mask_{frames[-1]:04d}_0*.png")):
        return None
    out = np.zeros((len(frames), 2, int(wh[1]), int(wh[0])), bool)
    for n, i in enumerate(frames):
        for k, role in enumerate(ROLES):
            m = read_mask(d / f"mask_{i:04d}_{PIDS[role]:02d}.png")
            if m is not None:
                out[n, k] = to_grid(m, wh)
    return out


def prompt_path(plan: dict, win: str, role: str) -> Path:
    """The start frame's prompt mask of one dancer: production (dancers/<cam>/masks) or seeded (e5/prompts/<win>/)."""
    i = plan["windows"][win]["start"]
    name = f"mask_{i:04d}_{PIDS[role]:02d}.png"
    if plan["prompt"] == "prod":
        return work(plan["take"]) / "dancers" / plan["cam"] / "masks" / name
    return e5_dir(plan["take"]) / "prompts" / win / name


def read_prompt(plan: dict, win: str, role: str) -> np.ndarray:
    p = prompt_path(plan, win, role)
    m = read_mask(p)
    if m is None:
        raise SystemExit(f"prompt mask {p} missing" + (": run `seed` first" if plan["prompt"] == "seed" else ""))
    return m


# ------------------------------------------------------------------------------------------------ frames (no frames dir)


def cmd_frames(args) -> dict:
    """Decode the frames the E5 windows need (start search .. window end, +-0.5 s) from the take's source video into
    e5/frames/<cam>/ with a frames.json in the pipeline's layout (+ "n" = video frame number). t = the take's audio
    clock of the frame (slope * n / fps + offset), the clock cameras/<cam>.npz and roles.json use."""
    import cv2

    from .take import Take
    take, cam = args.take, args.cam
    if (work(take) / "frames" / cam / "frames.json").exists():
        log(f"work/{take}/frames/{cam} exists: nothing to do")
        return {"frames_dir": str(work(take) / "frames" / cam)}
    windows = parse_windows(args.windows) if args.windows else PRESETS.get(take, {}).get("windows", WINDOWS)
    src = Take.load(take).source(cam)
    if not src.path.exists():
        raise SystemExit(f"source video {src.path} missing")
    cap = cv2.VideoCapture(str(src.path))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nmax = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want: set[int] = set()
    for t0, t1 in windows.values():
        a = src.to_source(t0 - START_SEARCH_S - 0.5)
        b = src.to_source(t1 + 0.5)
        want |= set(range(max(0, int(np.floor(a * fps))), min(nmax, int(np.ceil(b * fps)) + 1)))
    want_l = sorted(want)
    out = e5_dir(take) / "frames" / cam
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, want_l[0])
    n = want_l[0]
    while n <= want_l[-1]:
        ok, img = cap.read()
        if not ok:
            break
        if n in want:
            f = f"{n:06d}.jpg"
            cv2.imwrite(str(out / f), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            pts = n / fps
            rows.append({"file": f, "n": n, "pts": round(pts, 6), "t": round(src.to_reference(pts), 6)})
        n += 1
    cap.release()
    meta = {"camera": cam, "source": src.path.name, "width": W, "height": H, "slope": src.slope, "offset": src.offset,
            "fps": fps, "frame_count": len(rows), "partial": "E5 window spans only", "frames": rows}
    (out / "frames.json").write_text(json.dumps(meta, indent=1))
    log(f"frames: {len(rows)} of {nmax} ({W}x{H} @ {fps:g} fps) -> {out}")
    return {"frames_dir": str(out), "frames": len(rows)}


# ------------------------------------------------------------------------------------------------ prep


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of the bounding boxes of two masks (0 when one is empty)."""
    if not a.any() or not b.any():
        return 0.0
    bb = []
    for m in (a, b):
        ys, xs = np.nonzero(m)
        bb.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return xyxy_iou(*bb)


def xyxy_iou(a, b) -> float:
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = a, b
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return float(inter / ua) if ua else 0.0


def box_gap_px(a, b) -> float:
    """Smallest distance between two xyxy boxes (0 when they overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def mask_gap_px(a: np.ndarray, b: np.ndarray, scale: float) -> float:
    """Smallest distance (native px) between two masks given at `scale` x native; 0 when they touch."""
    import cv2
    if not a.any() or not b.any():
        return 0.0
    dt = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    return float(dt[b].min() / scale)


def roles_ok(r: dict) -> bool:
    return bool(r) and (not r.get("embrace", False)) and float(r.get("swap_prob", 0.0)) < 0.5


def cmd_prep(args) -> dict:
    import cv2
    take = args.take
    pre = PRESETS.get(take, {})
    cam = args.cam or pre.get("cam", CAM)
    windows = parse_windows(args.windows) if args.windows else pre.get("windows", WINDOWS)
    sources = {"sync_take": args.sync_take or pre.get("sync_take", take),
               "roles_take": args.roles_take or pre.get("roles_take", take),
               "fit": args.fit or pre.get("fit", "smplx")}
    plan = {"take": take, "cam": cam, "sources": sources, "windows": {}}
    files, t_raw, t_ref = plan_frames(plan)
    W, H = frames_size(take, cam)
    plan["score_wh"] = list(score_grid(W, H))
    plan["frames_dir"] = str(frames_dir(take, cam).relative_to(PACKAGE_ROOT))
    rinfo = load_roles(plan, t_raw=t_raw)
    md = work(take) / "dancers" / cam / "masks"
    plan["prompt"] = "prod" if md.exists() and any(md.glob("mask_*_01.png")) else "seed"
    plan.update({"sync_delta_s": float(np.median(t_ref - t_raw)),
                 "rule": {"search_s": START_SEARCH_S, "min_lead_s": START_MIN_LEAD_S, "box_iou": START_BOX_IOU,
                          "text": __doc__.split("Start frame rule (prep): ")[1].split("\n\n")[0].replace("\n", " "),
                          "seed": "no production masks: area and box IoU from roles.json boxes"
                          if plan["prompt"] == "seed" else None}})
    sc = 0.25
    for win, (t0, t1) in windows.items():
        cidx = np.flatnonzero((t_ref >= t0 - START_SEARCH_S) & (t_ref <= t0 - START_MIN_LEAD_S))
        cands = []
        for i in cidx:
            r = rinfo.get(int(i), {})
            if plan["prompt"] == "prod":
                ms = []
                for role in ROLES:
                    m = cv2.imread(str(md / f"mask_{i:04d}_{PIDS[role]:02d}.png"), cv2.IMREAD_GRAYSCALE)
                    ms.append(cv2.resize(m, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) > 127)
                area = [int(m.sum() / sc ** 2) for m in ms]
                gap, biou = round(mask_gap_px(ms[0], ms[1], sc), 1), round(box_iou(ms[0], ms[1]), 3)
            else:
                bx = [(r.get(role) or {}).get("box") for role in ROLES]
                if not r or any(b is None for b in bx):
                    continue
                area = [int(max(0, b[2] - b[0]) * max(0, b[3] - b[1])) for b in bx]
                gap, biou = round(box_gap_px(*bx), 1), round(xyxy_iou(*bx), 3)
            cands.append({"i": int(i), "t_ref": float(t_ref[i]), "area": area, "gap_px": gap, "box_iou": biou,
                          "ok_roles": roles_ok(r)})
        st = start_frame_rule(cands)
        inwin = np.flatnonzero((t_ref >= t0) & (t_ref <= t1))
        if not len(inwin):
            raise SystemExit(f"{win} [{t0}, {t1}]: no frames of camera {cam} on the reference clock there")
        end = int(inwin[-1])
        plan["windows"][win] = {"t0": t0, "t1": t1, "start": st["i"], "start_t_ref": st["t_ref"],
                                "start_gap_px": st["gap_px"], "start_box_iou": st["box_iou"], "start_why": st["why"],
                                "first": int(inwin[0]), "end": end, "n_run": end - st["i"] + 1, "n_scored": len(inwin)}
        if plan["prompt"] == "seed":
            r = rinfo[st["i"]]
            plan["windows"][win]["start_boxes"] = {role: [float(v) for v in r[role]["box"]] for role in ROLES}
        log(f"{win} [{t0}, {t1}] s: start frame {st['i']} (t_ref {st['t_ref']:.3f}, box IoU {st['box_iou']}, gap {st['gap_px']} px, {st['why']}); "
            f"scored frames {inwin[0]}..{end} ({len(inwin)}), tracked {end - st['i'] + 1} frames")
    log(f"prompt: {plan['prompt']}; score grid {plan['score_wh']}; sources {sources}")
    plan_path(take).parent.mkdir(parents=True, exist_ok=True)
    plan_path(take).write_text(json.dumps(plan, indent=1))
    return plan


def cmd_seed(args) -> dict:
    """Prompt masks for a take without production masks: stock SAM 2.1-L on the start frame alone, one box prompt per
    dancer (roles.json, native px), written to e5/prompts/<win>/mask_<start>_0k.png at native size."""
    import cv2
    import torch

    from . import gpu
    from .dancers_sam import init_state, work_size
    plan = load_plan(args.take)
    if plan["prompt"] != "seed":
        log("production masks exist: nothing to seed")
        return {}
    files, _, _ = plan_frames(plan)
    fdir = frames_dir(plan["take"], plan["cam"])
    W, H = frames_size(plan["take"], plan["cam"])
    wwh = work_size(W, H)
    s = wwh[0] / W
    pred = build_stock_sam21()
    rep = {}
    for win, w in plan["windows"].items():
        out = e5_dir(plan["take"]) / "prompts" / win
        out.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=gpu.amp_dtype()):
            st = init_state(pred, [fdir / files[w["start"]]], wwh)
            for role in ROLES:
                pred.add_new_points_or_box(st, frame_idx=0, obj_id=PIDS[role],
                                           box=np.asarray(w["start_boxes"][role], np.float32) * s)
            for _, obj_ids, logits in pred.propagate_in_video(st, start_frame_idx=0, reverse=False):
                order = [list(obj_ids).index(PIDS[r]) for r in ROLES]
                m = (logits[order, 0] > 0).cpu().numpy()
        rep[win] = {}
        for k, role in enumerate(ROLES):
            mk = cv2.resize(m[k].astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out / f"mask_{w['start']:04d}_{PIDS[role]:02d}.png"), mk)
            rep[win][role] = int((mk > 127).sum())
        log(f"seed {win}: start frame {w['start']} areas {rep[win]} -> {out}")
        del st
        torch.cuda.empty_cache()
    (e5_dir(plan["take"]) / "prompts" / "seed.json").write_text(json.dumps(
        {"model": "sam2.1_hiera_large stock, box prompts from roles.json, start frame alone", "areas": rep}, indent=1))
    return rep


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
                     H: int, W: int, device: str, wh: tuple[int, int] = SCORE_WH) -> tuple[np.ndarray, np.ndarray, list[bool]]:
    """-> vis, full (F, 2, h, w) bool on the score grid, ok per frame (bodies posed and camera ok). cams arrays are
    indexed by frames.json row (cmd_ref maps the camera rows by time)."""
    import torch

    from .avatar_raster import rasterize
    from .avatar_texture import project
    F = len(frames)
    vis = np.zeros((F, 2, int(wh[1]), int(wh[0])), bool)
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
            full[n, k] = to_grid(f.cpu().numpy(), wh)
            vis[n, k] = to_grid(v.cpu().numpy(), wh)
        ok.append(True)
    return vis, full, ok


def fit_key(fit: str) -> str:
    """A fit name as a directory name ('lucas_luiza_ll3g2760/smplx_rf2_noslip' -> 'lucas_luiza_ll3g2760__smplx_rf2_noslip')."""
    return fit.strip("/").replace("/", "__")


def fit_path(take: str, fit: str) -> Path:
    """'smplx' = work/<take>/smplx; a name with a '/' is relative to work/ (a fit of another work tree, e.g. a chunk)."""
    return work(take) / fit if "/" not in fit.strip("/") else PACKAGE_ROOT / "work" / fit.strip("/")


def ref_path(fit: str, win: str, take: str = TAKE) -> Path:
    return e5_dir(take) / "ref" / fit_key(fit) / f"{win}.npz"


def camera_by_frame(take: str, cam: str, t_raw: np.ndarray) -> dict:
    """cameras/<cam>.npz in the world frame, one row per frames.json row (matched by time; no row = not ok)."""
    from .mamma_dyn import world_cameras
    z = np.load(work(take) / "cameras" / f"{cam}.npz")
    sim3_p = work(take) / "cameras" / "world_from_sfm.json"
    Rw, tw = world_cameras(z["R"], z["tvec"], json.loads(sim3_p.read_text()) if sim3_p.exists() else None)
    n = len(Rw)
    rows = match_times(z["t"], t_raw) if "t" in z.files and len(z["t"]) == n else np.arange(len(t_raw))
    have = (rows >= 0) & (rows < n)
    r = np.where(have, rows, 0)
    k1 = z["dist"] if "dist" in z.files else np.zeros(n)
    okc = z["ok"].astype(bool) if "ok" in z.files else np.ones(n, bool)
    return {"K": z["K"][r], "R": Rw[r], "t": tw[r], "k1": np.asarray(k1)[r], "ok": have & okc[r],
            "matched": int(have.sum())}


def cmd_ref(args) -> dict:
    import torch
    take = args.take
    plan = load_plan(take)
    cam = plan["cam"]
    fit = args.fit or plan["sources"].get("fit", "smplx")
    files, t_raw, t_ref = plan_frames(plan)
    fit_dir = fit_path(take, fit)
    wh = tuple(plan["score_wh"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    bodies = load_fit_bodies(fit_dir)
    faces = smplx_faces(fit_dir)
    cams = camera_by_frame(take, cam, t_raw)
    W, H = frames_size(take, cam)
    log(f"fit {fit}: bodies posed in {time.time() - t0:.0f} s ({device}); native {W}x{H}; camera rows matched "
        f"{cams['matched']}/{len(t_raw)}, ok {int(cams['ok'].sum())}")
    rep = {}
    for win, w in plan["windows"].items():
        frames = list(range(w["start"], w["end"] + 1))
        t1 = time.time()
        vis, full, ok = render_reference(bodies, faces, cams, frames, t_ref, H, W, device, wh)
        p = ref_path(fit, win, take)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, frames=np.array(frames), t_ref=t_ref[frames], ok=np.array(ok),
                            vis=np.packbits(vis, axis=-1), full=np.packbits(full, axis=-1), wh=np.array(wh),
                            fit=fit)
        rep[win] = {"frames": len(frames), "ok": int(sum(ok)), "seconds": round(time.time() - t1, 1)}
        log(f"{win}: {len(frames)} reference frames ({sum(ok)} ok) in {time.time() - t1:.0f} s -> {p}")
    val = validate_reference(take, cam, fit)
    log(f"validation on clearly separated frames: {json.dumps(val)}")
    return {"windows": rep, "validation": val}


def load_ref(fit: str, win: str, take: str = TAKE) -> dict:
    p = ref_path(fit, win, take)
    if not p.exists():
        raise SystemExit(f"{p} missing: run `python -m dancecap.e5_masks --take {take} ref --fit {fit}` first")
    z = np.load(p)
    W = int(z["wh"][0])
    return {"frames": z["frames"].tolist(), "t_ref": z["t_ref"], "ok": z["ok"], "wh": (W, int(z["wh"][1])),
            "vis": np.unpackbits(z["vis"], axis=-1, count=W).astype(bool),
            "full": np.unpackbits(z["full"], axis=-1, count=W).astype(bool)}


def validate_reference(take: str, cam: str, fit: str) -> dict:
    """The reference against the production masks on clearly separated frames (both dancers >= 90 % visible in the
    reference, i.e. neither hides the other): a wrong projection or clock shows as a low median IoU here (the SMPL-X
    body has no hair or loose clothes, so ~0.75 is the ceiling, not 0.95; the IoU peaks at frame shift 0).
    Without production masks (a seeded take) the stock SAM 2.1 arm stands in ("against" says which)."""
    plan = load_plan(take)
    ious, swapped, against = [], 0, None
    for win in plan["windows"]:
        ref = load_ref(fit, win, take)
        pm = None
        for arm in ("prod", "sam21"):
            pm = load_arm(arm, win, ref["frames"], take, cam, ref["wh"])
            if pm is not None:
                against = arm
                break
        if pm is None:
            continue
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
    return {"fit": fit, "against": against, "separated_dancer_frames": len(ious),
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
    take = args.take
    plan = load_plan(take)
    cam = plan["cam"]
    files, _, _ = plan_frames(plan)
    fdir = frames_dir(take, cam)
    native = frames_size(take, cam)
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
        with torch.inference_mode(), torch.autocast("cuda", dtype=gpu.amp_dtype()):
            st = init_state(pred, paths, wwh)
            for role in ROLES:
                m = read_prompt(plan, win, role)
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
                               "start": w["start"], "prompt": f"masks ({plan['prompt']}, start frame), forward only"}
        log(f"sam21 {win}: {n} frames in {dt:.0f} s -> {out}")
        del st
        torch.cuda.empty_cache()
    (e5_dir(take) / "arms" / "sam21" / "run.json").write_text(json.dumps(rep, indent=1))
    return rep


# ------------------------------------------------------------------------------------------------ A1r / A2r: re-anchored


def teachers_path(plan: dict) -> Path:
    src = plan.get("sources", {}).get("teachers")
    return PACKAGE_ROOT / "work" / src if src else work(plan["take"]) / "people" / f"teachers_{plan['cam']}.npz"


def reanchor_cfg() -> dict:
    """dancers.DancersConfig's re-anchor settings (reanchor_lost on: the teacher-track route of lucas_luiza)."""
    from .dancers import DancersConfig
    c = DancersConfig()
    return {"drift_iou": c.drift_iou, "lost_iou": c.lost_iou, "reanchor_gap": c.reanchor_gap, "reanchor_lost": True,
            "clean_iou": c.clean_iou, "evidence_iou": c.evidence_iou}


def reanchor_candidates(plan: dict, win: str, cfg: dict | None = None) -> dict:
    """-> {"role_dets": {i: {lead, follow}}, "lost_dets": {...}} for the window's run frames (global indices; the start frame
    excluded: it is the mask-prompted anchor), as dancers.frame_role_boxes builds them on the teacher-track route (module
    docstring). Boxes native px."""
    from .dancers import box_iou
    cfg = cfg or reanchor_cfg()
    w = plan["windows"][win]
    _, t_raw, _ = plan_frames(plan)
    T = np.load(teachers_path(plan))
    idx = match_times(np.asarray(T["t"], float), t_raw)
    h = frames_size(plan["take"], plan["cam"])[1]
    rd, ld = {}, {}
    for i in range(w["start"] + 1, w["end"] + 1):
        j = int(idx[i])
        if j < 0:
            continue
        row, b = T["row"][j], np.asarray(T["box"][j], float)
        if (row < 0).any() or not np.isfinite(b).all():
            continue
        piou = box_iou(b[0], b[1])
        det = {"lead": [float(x) for x in b[0]], "follow": [float(x) for x in b[1]]}
        if piou < cfg["clean_iou"] and not (b[:, 3] > 0.985 * h).any():
            rd[int(i)] = det
        elif cfg["reanchor_lost"] and piou < cfg["evidence_iou"]:
            ld[int(i)] = det
    return {"role_dets": rd, "lost_dets": ld, "teachers": str(teachers_path(plan).relative_to(PACKAGE_ROOT))}


def reanchor_track(pred, paths: list[Path], gidx: list[int], prompts: dict[int, np.ndarray], cands: dict, cfg: dict,
                   out: Path, logf=log) -> dict:
    """One window through dancers_sam.propagate (either backend): mask prompts on paths[0], make_check from the candidates
    (global frame keys -> local), forward. Writes out/mask_<i>_0k.png (native res) + returns the run record."""
    import cv2

    from .dancers import DancersConfig, make_check, mask_box
    from .dancers_sam import propagate, work_size
    img = cv2.imread(str(paths[0]))
    native = (img.shape[1], img.shape[0])
    ww = work_size(*native)
    loc = {g: n for n, g in enumerate(gidx)}

    def to_local(d):
        return {loc[int(k)]: {r: np.asarray(v[r], float) for r in ROLES} for k, v in d.items() if int(k) in loc}
    dc = DancersConfig(drift_iou=cfg["drift_iou"], lost_iou=cfg["lost_iou"], reanchor_gap=cfg["reanchor_gap"],
                       reanchor_lost=cfg["reanchor_lost"])
    check = make_check(native, ww, to_local(cands["role_dets"]), dc, to_local(cands["lost_dets"]))
    boxes = {o: mask_box(m) for o, m in prompts.items()}
    res = propagate(pred, paths, native, 0, boxes, check=check, min_gap=cfg["reanchor_gap"],
                    log=logf, anchor_masks=prompts)
    out.mkdir(parents=True, exist_ok=True)
    for n, i in enumerate(gidx):
        for k, o in enumerate((1, 2)):
            p = res["probs"][n, k]
            if p.shape != (native[1], native[0]):
                p = cv2.resize(p, native, interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(out / f"mask_{i:04d}_{o:02d}.png"), (p > 127).astype(np.uint8) * 255)
    first = [float(np.logical_and(res["probs"][0, k] > 127, prompts[o]).sum()
                   / max(np.logical_or(res["probs"][0, k] > 127, prompts[o]).sum(), 1)) for k, o in enumerate((1, 2))] \
        if res["probs"].shape[2:] == prompts[1].shape else None
    r = {"backend": res.get("backend", "sam21"), "frames": len(gidx), "seconds": round(res["seconds"], 1),
         "s_per_frame": round(res["seconds"] / len(gidx), 4), "frame_evals": res["frame_evals"],
         "anchors": [gidx[a] for a in sorted(res["anchors"])], "reanchors": len(res["anchors"]) - 1,
         "lost_reprompts": [gidx[a] for a in check.lost_frames], "check_stats": {k: v for k, v in check.stats.items() if k != "ious"},
         "candidates": {"clean": len(cands["role_dets"]), "lost": len(cands["lost_dets"])},
         "done_all": bool(res["done"].all()), "prompt_iou": first, "cfg": cfg,
         "prompt": "masks (start frame) via propagate(anchor_masks), forward; re-anchors = boxes (make_check)"}
    (out / "run.json").write_text(json.dumps(r, indent=1))
    return r


def cmd_run_reanchor(args) -> dict:
    """A1r locally (backend sam21; sam31 needs an Ampere+ GPU: the pod route of run-sam31)."""
    import torch

    from .dancers_sam import build_predictor
    take = args.take
    plan = load_plan(take)
    cam = plan["cam"]
    arm = {v: k for k, v in REANCHOR_ARMS.items()}[args.backend]
    files, _, _ = plan_frames(plan)
    fdir = frames_dir(take, cam)
    pred = build_predictor(backend=args.backend)
    cfg = reanchor_cfg()
    rep = {"arm": arm, "backend": args.backend, "gpu": torch.cuda.get_device_name(0),
           "overrides": getattr(pred, "dancecap_overrides", None), "windows": {}}
    for win, w in plan["windows"].items():
        if args.only and win not in args.only.split(","):
            continue
        gidx = list(range(w["start"], w["end"] + 1))
        prompts = {PIDS[r]: read_prompt(plan, win, r) for r in ROLES}
        out = arm_dir(arm, win, take, cam)
        if out.exists():
            shutil.rmtree(out)
        r = reanchor_track(pred, [fdir / files[i] for i in gidx], gidx, prompts, reanchor_candidates(plan, win, cfg), cfg, out)
        rep["windows"][win] = r
        log(f"{arm} {win}: {r['frames']} frames {r['s_per_frame']} s/frame, re-anchors {r['anchors'][1:]} "
            f"(lost {r['lost_reprompts']}), candidates {r['candidates']}, prompt IoU {r['prompt_iou']}")
        torch.cuda.empty_cache()
    (e5_dir(take) / "arms" / arm / "run.json").write_text(json.dumps(rep, indent=1))
    return rep


def cmd_pod_reanchor(args) -> dict:
    """ON THE POD (the SAM venv): every <bundle>/<win>/ (frames/, prompts/, meta.json, reanchor.json) -> <out>/<win>/."""
    import torch
    from PIL import Image

    from .dancers_sam import build_predictor
    pred = build_predictor(backend=args.backend)
    rep = {"backend": args.backend, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "overrides": getattr(pred, "dancecap_overrides", None), "windows": {}}
    out = Path(args.out)
    for wdir in sorted(p for p in Path(args.bundle).iterdir() if (p / "meta.json").exists()):
        meta = json.loads((wdir / "meta.json").read_text())
        ra = json.loads((wdir / "reanchor.json").read_text())
        prompts = {int(o): np.asarray(Image.open(wdir / "prompts" / f"obj_{int(o):02d}.png").convert("L")) > 127
                   for o in meta["obj_ids"].values()}
        paths = sorted((wdir / "frames").glob("*.jpg"))
        try:
            rep["windows"][wdir.name] = reanchor_track(pred, paths, meta["frames"], prompts, ra, ra["cfg"], out / wdir.name)
        except Exception as e:  # noqa: BLE001 - recorded; the other window still runs
            import traceback
            rep["windows"][wdir.name] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}",
                                         "tb": traceback.format_exc()[-2000:]}
        log(f"{args.backend} {wdir.name}: {json.dumps(rep['windows'][wdir.name])[:600]}")
        torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(rep, indent=1))
    return rep


# ------------------------------------------------------------------------------------------------ A2: SAM 3.1 (pod)


def pack_sam31_bundle(take: str, cam: str, dst: Path) -> dict:
    """bundle.tar: <win>/frames/00000.jpg ... (the start frame first), <win>/prompts/obj_0{1,2}.png (production masks of
    the start frame, native res), <win>/meta.json {frames (global indices), start, obj_ids}."""
    plan = load_plan(take)
    files, _, _ = plan_frames(plan)
    fdir = frames_dir(take, cam)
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
            shutil.copyfile(prompt_path(plan, win, role),
                            stage / win / "prompts" / f"obj_{PIDS[role]:02d}.png")
        (stage / win / "meta.json").write_text(json.dumps({"win": win, "frames": frames, "start": w["start"],
                                                           "obj_ids": {r: PIDS[r] for r in ROLES}}))
        if teachers_path(plan).exists():   # A2r's re-anchor candidates (global frame keys)
            cfg = reanchor_cfg()
            (stage / win / "reanchor.json").write_text(json.dumps({**reanchor_candidates(plan, win, cfg), "cfg": cfg}))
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
    windows = load_plan(take)["windows"]
    for win in windows:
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
        if rj.parent.name not in windows:
            shutil.copyfile(rj, e5_dir(take) / "arms" / arm / "run.json")
            break
    if tmp is not None:
        shutil.rmtree(tmp)
    log(f"import {arm}: {got}")
    return got


def cmd_run_sam31(args) -> dict:
    """One GPU pod on the hm-farm volume (owner rule: cached SAM venv + checkpoints, sam_pod.setup; GPUs sam_pod.GPUS, the
    volume's data center first), <= max_cost / max_minutes: A2 (remote/cand_e5/sam31_pod.py, forward) and A2r
    (cmd_pod_reanchor, backend sam31) on the same bundle. Refuses before any pod exists when the HF token cannot read
    facebook/sam3.1."""
    from . import remote, sam_pod
    take = args.take
    cam = load_plan(take)["cam"]
    pd = e5_dir(take) / "pod"
    pd.mkdir(parents=True, exist_ok=True)
    b = pack_sam31_bundle(take, cam, pd / "bundle.tar")
    acc = hf_access()
    log(f"bundle {b['mb']} MB {b['frames']}; HF access to facebook/sam3.1: {acc}")
    plan = {"gpus": sam_pod.GPUS, "max_cost": args.max_cost, "max_minutes": args.max_minutes, "bundle": b, "hf": acc,
            "volume": sam_pod.volume_spec(), "env_key": sam_pod.env_key(),
            "steps": ["sam_pod.setup (venv + checkpoints from hm-farm)", "put_code", "put sam31_pod.py + bundle.tar",
                      "A2: $SAM_PY sam31_pod.py run --ckpt $DANCECAP_SAM31_CKPT",
                      "A2r: $SAM_PY -m dancecap.e5_masks pod-reanchor --backend sam31", "tar -> e5/pod/*.tar", "import"]}
    (pd / "plan.json").write_text(json.dumps(plan, indent=1, default=str))
    if args.dry_run:
        log("dry run: no pod")
        return plan
    if not acc["ok"]:
        raise SystemExit(f"SAM 3.1 checkpoint not readable with our HF token ({acc['why']}); no pod started")
    if not os.environ.get("RUNPOD_API_KEY") and RUNPOD_KEY_FILE.exists():
        os.environ["RUNPOD_API_KEY"] = RUNPOD_KEY_FILE.read_text().strip()   # this process only; never printed
    plog = pd / "pod.log"
    tars = {"sam31": pd / "sam31_out.tar", "sam31r": pd / "sam31r_out.tar"}
    for t in tars.values():
        t.unlink(missing_ok=True)
    res: dict = {}
    t_start = time.time()
    with remote.pod_session("e5_sam31", max_minutes=args.max_minutes, gpus=sam_pod.GPUS, max_cost=args.max_cost,
                            volume=sam_pod.volume_spec(), min_ram_gb=30) as pod:
        res["pod"] = {"id": pod.id, "gpu": pod.gpu, "cost_per_hr": pod.cost_per_hr, "volume": getattr(pod, "volume", None),
                      "choice": getattr(pod, "choice", None)}
        (pd / "result.json").write_text(json.dumps(res, indent=1, default=str))
        t0 = time.time()
        env = sam_pod.setup(pod, log=plog)
        res["setup_min"] = round((time.time() - t0) / 60, 1)
        res["env_key"] = env.get("SAM_ENV_KEY")
        sam_pod.put_code(pod, [], log=plog)
        pod.run(f"mkdir -p {POD_ROOT}", log=plog)
        pod.put(REMOTE_DIR / "sam31_pod.py", f"{POD_ROOT}/sam31_pod.py")
        pod.put(pd / "bundle.tar", f"{POD_ROOT}/bundle.tar")
        pod.run(f"cd {POD_ROOT} && tar xf bundle.tar", log=plog)
        pre = sam_pod.env_prefix(env)
        t0 = time.time()
        res["a2_rc"] = pod.run(pre + f"cd {POD_ROOT} && $SAM_PY sam31_pod.py run --bundle {POD_ROOT}/bundle "
                               f"--out {POD_ROOT}/out/sam31 --ckpt $DANCECAP_SAM31_CKPT", check=False, log=plog, timeout=15 * 60)
        res["a2_min"] = round((time.time() - t0) / 60, 1)
        t0 = time.time()
        res["a2r_rc"] = pod.run(pre + f"cd {sam_pod.POD_WS}/dancecap && $SAM_PY -m dancecap.e5_masks pod-reanchor --backend sam31 "
                                f"--bundle {POD_ROOT}/bundle --out {POD_ROOT}/out/sam31r", check=False, log=plog, timeout=15 * 60)
        res["a2r_min"] = round((time.time() - t0) / 60, 1)
        for arm, t in tars.items():
            pod.run(f"cd {POD_ROOT}/out && tar cf ../{arm}_out.tar {arm}", check=False, log=plog)
            try:
                pod.get(f"{POD_ROOT}/{arm}_out.tar", t)
            except Exception as e:  # noqa: BLE001 - the session deletes the pod either way
                res[f"{arm}_download_error"] = str(e)[:300]
    res["wall_min"] = round((time.time() - t_start) / 60, 1)
    res["imported"] = {arm: import_arm(arm, t, take) for arm, t in tars.items() if t.exists()}
    (pd / "result.json").write_text(json.dumps(res, indent=1, default=str))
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
    take = args.take
    plan = load_plan(take)
    cam = plan["cam"]
    fit = args.fit or plan["sources"].get("fit", "smplx")
    wh = tuple(plan["score_wh"])
    out = {"take": take, "cam": cam, "fit": fit, "params": {"score_wh": list(wh), "vis_min": VIS_MIN,
           "drop_frac": DROP_FRAC, "swap_min_iou": SWAP_MIN_IOU, "iou_tol": IOU_TOL, "pass_reduction": PASS_REDUCTION},
           "plan": plan, "validation": validate_reference(take, cam, fit), "windows": {}, "pooled": {},
           "per_frame": {}}
    pooled: dict = {}
    out["agreement_vs_sam21"] = {}
    for win, w in plan["windows"].items():
        ref = load_ref(fit, win, take)
        frames = ref["frames"]
        sel = [n for n, i in enumerate(frames) if w["t0"] <= ref["t_ref"][n] <= w["t1"]]
        sref = {"frames": [frames[n] for n in sel], "ok": ref["ok"][sel], "vis": ref["vis"][sel], "full": ref["full"][sel],
                "t_ref": ref["t_ref"][sel]}
        out["windows"][win] = {}
        for arm in ARMS:
            pred = load_arm(arm, win, sref["frames"], take, cam, wh)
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
        # arm-vs-arm: per-frame IoU of each arm's masks with A1's (same role) and with A1's OTHER role (a swap between arms
        # shows as cross > own). Events every arm shares while the arms agree point at the reference, not the trackers.
        base = load_arm("sam21", win, sref["frames"], take, cam, wh)
        if base is not None:
            fail = {r["i"] for r in out["per_frame"].get("sam21", {}).get(win, [])
                    if any(r[f"{ro}_swap"] or r[f"{ro}_drop"] for ro in ROLES)}
            for arm in ARMS:
                pred = load_arm(arm, win, sref["frames"], take, cam, wh) if arm != "sam21" else None
                if pred is None:
                    continue
                own = np.array([[iou(pred[n, k], base[n, k]) for k in range(2)] for n in range(len(sref["frames"]))])
                cross = np.array([[iou(pred[n, k], base[n, 1 - k]) for k in range(2)] for n in range(len(sref["frames"]))])
                fm = np.array([i in fail for i in sref["frames"]])
                out["agreement_vs_sam21"].setdefault(arm, {})[win] = {
                    "median_iou": round(float(np.median(own)), 4), "p05_iou": round(float(np.percentile(own, 5)), 4),
                    "frames_cross_gt_own": int((cross > own).any(1).sum()),
                    "median_iou_on_sam21_fail_frames": round(float(np.median(own[fm])), 4) if fm.any() else None,
                    "sam21_fail_frames": int(fm.sum())}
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
    base = {b: out["pooled"][b] for b in SAM21_BASELINES if b in out["pooled"]}
    for a in SAM31_ARMS:
        if a in out["pooled"]:
            out[f"verdict_{a}"] = verdict(out["pooled"][a], base)
    if "sam31r" in out["pooled"] and "sam21r" in out["pooled"]:   # like for like: both with the production re-anchoring
        out["verdict_sam31r_vs_sam21r"] = verdict(out["pooled"]["sam31r"], {"sam21r": out["pooled"]["sam21r"]})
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
    take = args.take
    sc = json.loads((e5_dir(take) / "score.json").read_text())
    plan = load_plan(take)
    cam = plan["cam"]
    wh = tuple(plan["score_wh"])
    tw, th = wh[0] // 2, wh[1] // 2
    L = [f"# E5 masks in the embrace: {take} camera {cam}", "",
         f"Reference: `{sc['fit']}` visible silhouettes (z-buffered over both bodies) on a {wh[0]}x{wh[1]} grid. "
         f"Sync delta {sc['plan']['sync_delta_s'] * 1e3:.1f} ms (reference = frames.json t + delta).", "",
         f"Reference check vs {sc['validation'].get('against') or 'prod'} on clearly separated frames: median IoU **{sc['validation']['median_iou_prod']}** "
         f"(p10 {sc['validation']['p10_iou_prod']}, {sc['validation']['separated_dancer_frames']} dancer-frames).", "",
         "Start frames (" + sc["plan"]["rule"]["text"] + "):", ""]
    if sc["plan"].get("prompt") == "seed":
        L.append(f"Prompts SEEDED (no production masks for this camera): {sc['plan']['rule'].get('seed')}; the start frame's "
                 "masks = stock SAM 2.1-L on that frame alone with roles.json's boxes; the prod arm (A0) is absent.")
        L.append("")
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
    if sc.get("agreement_vs_sam21"):
        L += ["", "Agreement with A1 (per-frame mask IoU, same role; frames where an arm's role overlaps A1's OTHER role more = "
              "a swap between the arms):", "", "| arm | window | median IoU | p05 | frames cross > own | median IoU on A1's fail frames |",
              "|---|---|---|---|---|---|"]
        for arm, per in sc["agreement_vs_sam21"].items():
            for win, a in per.items():
                L.append(f"| {arm} | {win} | {_fmt(a['median_iou'])} | {_fmt(a['p05_iou'])} | {a['frames_cross_gt_own']} | "
                         f"{_fmt(a['median_iou_on_sam21_fail_frames'])} ({a['sam21_fail_frames']} frames) |")
    vs = [k for k in ("verdict_sam31", "verdict_sam31r", "verdict_sam31r_vs_sam21r") if k in sc]
    if vs:
        L += ["", f"Pass rule (spec): swaps + drops at most {PASS_REDUCTION:g} x each SAM 2.1 arm's ("
              + ", ".join(b for b in SAM21_BASELINES if b in sc["pooled"]) + f") and pooled median IoU (visible) within "
              f"{IOU_TOL} of each.", ""]
        for k in vs:
            v = sc[k]
            L.append(f"- **{k.replace('verdict_', '')}: {'PASS' if v['pass'] else 'FAIL'}** " + "; ".join(v["why"]))
    else:
        L += ["", f"SAM 3.1 (A2): not run yet (pod runner: `python -m dancecap.e5_masks --take {take} run-sam31`)."]
    # contact sheet: per arm the 4 worst (frame, dancer) by own IoU among visible ones
    files, _, _ = plan_frames(plan)
    fdir = frames_dir(take, cam)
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
            img = cv2.imread(str(fdir / files[i]))
            img = cv2.resize(img, wh, interpolation=cv2.INTER_AREA)
            ref = load_ref(sc["fit"], win, take)
            n = ref["frames"].index(i)
            pred = load_arm(arm, win, [i], take, cam, wh)[0]
            ov = img.copy()
            ov[pred[0]] = (0.5 * ov[pred[0]] + 0.5 * np.array([40, 40, 230])).astype(np.uint8)
            ov[pred[1]] = (0.5 * ov[pred[1]] + 0.5 * np.array([230, 120, 30])).astype(np.uint8)
            for k, col in ((0, (0, 255, 0)), (1, (0, 255, 255))):
                cs, _ = cv2.findContours(ref["vis"][n][k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ov, cs, -1, col, 2)
            ov = cv2.resize(ov, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(ov, (0, 0), (tw, 40), (0, 0, 0), -1)
            cv2.putText(ov, f"{arm} {win} f{i} {role}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(ov, f"IoU {val:.2f}", (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(ov)
        while len(tiles) < 4:
            tiles.append(np.zeros((th, tw, 3), np.uint8))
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
    ap.add_argument("--cam", default=None, help="prep / frames: the camera (default: the take's preset, else 06); "
                    "later commands read it from plan.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("frames")
    p.add_argument("--windows", help="name=t0:t1,... reference seconds (default: the take's preset)")
    p = sub.add_parser("prep")
    p.add_argument("--windows", help="name=t0:t1,... reference seconds (default: the take's preset)")
    p.add_argument("--sync-take", help="work/<x>/sync/offsets.json gives the camera's delta (default: preset, else the take)")
    p.add_argument("--roles-take", help="work/<x>/dancers/roles.json (default: preset, else the take)")
    p.add_argument("--fit", help="reference fit: a dir of work/<take>/, or <work tree>/<dir> (default: preset, else smplx)")
    sub.add_parser("seed")
    p = sub.add_parser("ref")
    p.add_argument("--fit", default=None, help="default: plan.json sources.fit")
    p = sub.add_parser("run-sam21")
    p.add_argument("--only", help="comma-separated windows")
    p = sub.add_parser("run-reanchor")
    p.add_argument("--backend", default="sam21", choices=list(REANCHOR_ARMS.values()))
    p.add_argument("--only", help="comma-separated windows")
    p = sub.add_parser("pod-reanchor")
    p.add_argument("--backend", default="sam31", choices=list(REANCHOR_ARMS.values()))
    p.add_argument("--bundle", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("run-sam31")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-cost", type=float, default=1.5)
    p.add_argument("--max-minutes", type=float, default=POD_MAX_MINUTES)
    p = sub.add_parser("import")
    p.add_argument("--arm", default="sam31", choices=[a for a in ARMS if a != "prod"])
    p.add_argument("--src", required=True)
    p = sub.add_parser("score")
    p.add_argument("--fit", default=None, help="default: plan.json sources.fit")
    sub.add_parser("sheet")
    a = ap.parse_args(argv)
    if a.cmd in ("frames", "prep") and a.cam is None:
        a.cam = PRESETS.get(a.take, {}).get("cam", CAM)
    if a.cmd == "frames":
        cmd_frames(a)
    elif a.cmd == "prep":
        cmd_prep(a)
    elif a.cmd == "seed":
        cmd_seed(a)
    elif a.cmd == "ref":
        cmd_ref(a)
    elif a.cmd == "run-sam21":
        cmd_run_sam21(a)
    elif a.cmd == "run-reanchor":
        cmd_run_reanchor(a)
    elif a.cmd == "pod-reanchor":
        cmd_pod_reanchor(a)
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
