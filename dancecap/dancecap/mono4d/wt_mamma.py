r"""mono4d track "worldtracing", pose part (2026-12-20): World Tracing as a MAMMA_MONO term (docs/WORLD_TRACING.md 2.2).

The term (mamma-turing optimization/utils/mono.py `wt_points_loss`, env MAMMA_WT_POINTS; optimization.py `_wt_points_loss`):
each dancer's World Tracing points (that dancer's OWN WT run, alpha = that dancer, every layer: the visible surface and the
surfaces behind it along each pixel ray) pull the dancer's full-resolution SMPL-X surface. One-sided point-to-surface, data ->
model (each point wants the surface near it, the model is free where WT has no point); the closest point on the triangles
around each point's nearest vertex, refreshed once per outer LBFGS iteration (review 2026-12-20: the nearest vertex alone
left exact surface points a median 0.8 cm / p90 1.5 cm away and ate most of the dead zone); residual = relu(distance -
1.5 cm) (clothing dead zone); Geman-McClure sigma 3 cm; weighted by point confidence x the frame's visible mask area.
Scale: 'window' refits ONE depth scale per body (= per WT run) about the camera centre (only WT's relative depth is trusted),
'none' keeps WT's metric scale. Everything below is fixed by the
pre-registration; this module only builds the inputs, the configs, the pod job, the import and the decision.

    prior    work/<derived take>/mamma/wt_points_<tag>.npz, one per window (A -> larissa_kadu_38_mono06, B ->
             larissa_kadu_38_mono06_w44), from the per-dancer variants <win>_lead_s42 (body 0) and <win>_follow_s42 (body 1):
               - points = WTResult.world_xyz() (phone 06's track at each phone frame, the sync-corrected clock);
               - kept only inside the dancer's BODY mask (dancers/06/body/mask_<frame>_0X.png, hair excluded) resampled onto
                 WT's 504 grid with prep.json's crop exactly as the alpha was (crop_pad + INTER_NEAREST);
               - a layer of a pixel closer than 1 cm in phone depth to any earlier kept layer of that pixel is a duplicate
                 (kept: the first): real WT may repeat its last surface on rays with fewer intersections than 6 layers, so
                 the 6 layers are NOT assumed distinct; a depth <= 0 (zero-filled padding) is never a surface;
               - outliers: points whose phone DEPTH is > 0.6 m from the median depth of that dancer's points in the frame
                 are dropped (OUTLIER_MODE 'depth', the default). A point's image position is pinned by the body mask, so
                 its only way to be wrong is along its ray (WT's edge flyers): the 0.6 m gate is applied there. The literal
                 3D reading (> 0.6 m from the median POINT, OUTLIER_MODE '3d') drops a body's head, feet and hands: on the
                 "perfect WT" stand-in it removed 14-24 % of exact points, all on the extremities (both counts are reported);
               - a 1.5 cm voxel grid keeps one point per voxel (the shallowest layer, then the first pixel), then a seeded
                 subsample (numpy default_rng([grid index, body])) caps a frame at 2048 points per body;
               - conf = 1.0 for layer-0 points, 0.7 for hidden-layer points (WT's hidden layers are a generative guess, the
                 visible layer is anchored by the pixels: a deliberate 0.7, not tuned);
               - frame_conf = cand_fitb.mask_conf of the dancer's visible body-mask area (full frame) against its window
                 median (an occluded dancer is where a one-phone model errs most), 0 on frames where phone 06's
                 registration is not ok (917, 918, 951, 952 in window A), where no WT frame lies within 5 ms of the grid
                 instant, or where no point survives;
               - t = the derived take's prepare.json grid (120 instants), matched to WT's frames BY TIME (<= 5 ms).
             npz: xyz (T, B, P, 3) float32 NaN-padded, conf (T, B, P), layer (T, B, P) int8 (-1 = padding), frame_conf (T, B),
             t (T,), phone_frame (T, B), cam_center (T, B, 3) (prep track, diagnostic), sigma_m, margin_m, scale_mode,
             source (json: variants, pod_out, fake), schema. The report (json + md) adds the counts of every filter and,
             DIAGNOSTIC ONLY (never an input), the points against the 8-phone reference surface and the term's value at
             the reference / fit B / 3db_w05 meshes (`term_check`: on the "perfect WT" stand-in the reference must cost ~0).
             A prior built from the fake stand-ins (pod_out_fake) is tagged 'fake' and the job refuses it.
    configs  ma3d_config_<tag>.yaml + prepare.json sets <tag> of each derived take (cand_fitb.configs_3db's pattern; the base
             config is the take's own, the pose prior is pose_prior_loss w 0.5 = 3db_w05, the WT term wt_points_loss w 1 in
             all four stages): window A c3db (control: the 3db_w05 recipe re-run on the current code), wt1 (primary: c3db +
             WT, scale window), wt1raw (scale none), wtonly (fit B + WT, no pose prior); window B c3db, wt1; plus wt_smoke
             (wt1, 2 iterations a stage, window A). The c3db yaml is checked equal to the take's existing 3db_w05 yaml.
             Replicates (2.2 addendum, written before any pose fit: identical reruns differ by up to ~90 mm pelvis): the
             decision recipes c3db and wt1 run REPLICATES = 3 times on both windows; the first run keeps the pre-registered
             tag, runs 2 and 3 are the sets <tag>_r2 / <tag>_r3, which name the FIRST run's yaml (one file: the same config
             by construction) and get their own fits/<tag>_r<k>/, ma_3d log and candidate.
    job      dancecap/remote/wt_mamma/pod_job.json (job_spec builds it, job() checks then writes it): the smoke (not
             optional), then the FIRST run of the four decision fits (c3db, wt1 on A; c3db, wt1 on B), then replicate 2 of
             those four, then replicate 3, then wt1raw and wtonly on A (ORDER: a time-out loses the least important fits);
             ONE AFTER ANOTHER (side by side on one GPU the 3db weights ran 3-7x slower, session 20261019-193207-batch),
             each fit optional with its own timeout (25 min); per-command env in the shell (MAMMA_MONO_INIT / MAMMA_STATURE
             of that take, MAMMA_POSE_PRIOR only for prior recipes, MAMMA_WT_POINTS + MAMMA_WT_POINTS_SCALE only for WT
             recipes; everything else unset first; a replicate's command is its first run's with only --tag changed).
             min_vram_gb 24 (the runner's GPU_LADDER then starts at the RTX 4090, where these fits took 530-555 s, session
             20261020-101002-batch); max_minutes = 15 fits x FIT_EST_MIN + setup + margin. An optional fit starts only if
             the pod's kill switch (/workspace/.dancecap_kill_at) leaves its timeout + KILL_RESERVE_MIN: the kill switch
             deletes the pod before anything is packed, so a session that runs long skips its last fits instead of
             losing all of them. Refuses a prior that is missing or built from the fake stand-ins.
    import   fits/<tag> (every run that exists, replicates included) -> candidates mamma_mono06_<tag> (window A) /
             mamma_mono06_<tag>_w44 (window B; replicates mamma_mono06_c3db_r2, mamma_mono06_wt1_r3_w44, ...) via
             cand_fitb.import_fit (pointed at the window's derived take), scored with candidates.score on 58-62 / 44-48 s
             (the *_w44 convention); the final per-body WT scale and fit stats are read from that run's own ma_3d log, which
             must show the recipe's scale and 'surface' correspondences for both bodies (the control's: no WT line) or
             decide() refuses the run; a final window scale at the clamp [0.25, 4] is flagged (review 2026-12-20: was
             [0.8, 1.25]; the REAL r91b output's depth is 2.14x too shallow on phone 06).
    decide   the pre-registered rule (wt1 vs c3db on BOTH windows: the mean of the lead and follow PA-MPJPE-22 medians
             lower than c3db's, the mean pelvis median not worse by > 5 mm, the mean accel_rr median <= 1.2 x c3db's),
             applied twice (2.2 addendum): (a) to the FIRST run of each recipe, as pre-registered; (b) to the per-criterion
             medians over the 3 runs (each run's criterion value as in (a), then the median over the runs; a pass needs
             all 3 runs of both recipes on both windows, fewer -> INCOMPLETE with the count). Final: PASS (wt1 becomes the
             default) only if (a) and (b) both pass; KEEP CURRENT if either fails; else INCOMPLETE. wt1raw / wtonly are
             reported against the first c3db run only. -> mono4d/worldtracing/mamma/decision.{json,md}: every run's
             numbers, the medians, the run-to-run spread (min / max) of each criterion per recipe, both verdicts.

    python -m dancecap.mono4d.wt_mamma prior [--pod-out DIR] [--windows A,B] [--tag s42]   # fake: --pod-out .../pod_out_fake
    python -m dancecap.mono4d.wt_mamma configs [--prior-tag s42]
    python -m dancecap.mono4d.wt_mamma job [--prior-tag s42]
    (python -m dancecap remote run --jobs <abs path of dancecap/remote/wt_mamma/pod_job.json> --max-cost 3.5
     without --max-minutes: the runner's kill switch is then bootstrap + upload + the job's max_minutes + download + margin)
    python -m dancecap.mono4d.wt_mamma import [--session SID]
    python -m dancecap.mono4d.wt_mamma decide
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import re
import time
from pathlib import Path

import numpy as np

from ..take import PACKAGE_ROOT
from . import cand_fitb as F
from . import cand_worldtracing as WT

REF = "larissa_kadu_38"
CAM = "06"
REF_WORK = PACKAGE_ROOT / "work" / REF
OUT = WT.OUT / "mamma"
JOB_DIR = PACKAGE_ROOT / "remote" / "wt_mamma"
POD_WS = "/workspace/HeadMovement"
ROLES = ("lead", "follow")
ROLE_PID = {"lead": "01", "follow": "02"}
WINDOWS = {"A": {"take": "larissa_kadu_38_mono06", "window": (58.0, 62.0), "suffix": ""},
           "B": {"take": "larissa_kadu_38_mono06_w44", "window": (44.0, 48.0), "suffix": "_w44"}}
SEED = 42                     # the WT sampling seed of the per-dancer variants used by the prior
DT_MAX = 5e-3                 # s: a grid instant takes the WT frame nearest to it within this
DUP_M = 0.01                  # consecutive layers of a pixel closer than this (phone depth) are one surface
OUTLIER_M = 0.6               # m from the frame's median (depth, see OUTLIER_MODE) of that dancer
OUTLIER_MODES = ("depth", "3d")
OUTLIER_MODE = "depth"        # 'depth': |z - median z| along phone 06's axis; '3d': |X - median X| (drops head / feet / hands)
VOXEL_M = 0.015
MAX_PTS = 2048                # per frame per body
CONF_VISIBLE, CONF_HIDDEN = 1.0, 0.7
SIGMA_M, MARGIN_M = 0.03, 0.015
PRIOR_W = 0.5                 # pose_prior_loss weight of the 3db_w05 recipe (the current best one-camera pose)
WT_W = 1.0
# tag: windows it runs on, pose prior weight (None = no prior), WT scale mode (None = no WT term), role
TAGS = {"c3db": {"windows": ("A", "B"), "prior": PRIOR_W, "wt": None, "role": "control (3db_w05 re-run)"},
        "wt1": {"windows": ("A", "B"), "prior": PRIOR_W, "wt": "window", "role": "PRIMARY"},
        "wt1raw": {"windows": ("A",), "prior": PRIOR_W, "wt": "none", "role": "secondary (WT metric scale)"},
        "wtonly": {"windows": ("A",), "prior": None, "wt": "window", "role": "ablation (no SAM 3D Body prior)"}}
SMOKE = "wt_smoke"            # wt1, 2 iterations a stage, window A: a crash check before the real fits
REPLICATES = 3                # 2.2 addendum: every decision recipe (DECISION) runs this many times
DECISION = (("A", "c3db"), ("A", "wt1"), ("B", "c3db"), ("B", "wt1"))     # one round of the fits the decision needs
REPORT_ONLY = (("A", "wt1raw"), ("A", "wtonly"))                          # run once, reported only


def rep_tag(tag: str, k: int) -> str:
    """Run k (1-based) of a recipe: the first run keeps the pre-registered tag, later runs are <tag>_r<k>."""
    return tag if k == 1 else f"{tag}_r{k}"


def recipe_of(tag: str) -> tuple[str, int]:
    """(recipe, run number) of a fit tag: 'wt1_r3' -> ('wt1', 3), 'wt1' -> ('wt1', 1), anything else -> (tag, 1)."""
    m = re.fullmatch(r"(.+)_r(\d+)", tag)
    return (m.group(1), int(m.group(2))) if m and m.group(1) in TAGS else (tag, 1)


# pod order: the smoke first (job_spec), then round 1 of the four decision fits (the pre-registered first runs), round 2, round
# 3, then the secondary / ablation: a session that runs out of time loses the least important fits
ORDER = list(DECISION) + [(w, rep_tag(t, k)) for k in range(2, REPLICATES + 1) for w, t in DECISION] + list(REPORT_ONLY)
# one fit on an RTX 4090: 530-555 s measured for the 3db recipes (20261020-101002-batch); the WT term added ~4 % to the optimisation
# in the local fake end-to-end check (2080 Ti, no pytorch_sdf: wt1 319 s vs c3db 308 s)
FIT_EST_MIN = 10.0
FIT_TIMEOUT_MIN = 25          # per fit (2.5 x the estimate)
SMOKE_TIMEOUT_MIN = 12
JOB_SETUP_MIN = 2.0           # the job's own setup (body-model links, nvidia-smi); the runner adds bootstrap / upload / download
JOB_MARGIN_MIN = 20.0
KILL_RESERVE_MIN = 5.0        # an optional fit starts only if its timeout + this is left before the pod's kill switch (pack + download)
KILL_AT = "/workspace/.dancecap_kill_at"  # epoch s of the on-pod kill switch (remote.arm_killswitch writes it)
MIN_VRAM_GB = 24              # remote.gpus_for([24]) = GPU_LADDER from the RTX 4090 (MAMMA_MONO on 120 frames needs far less)
SCHEMA = "dancecap.mono4d.wt_mamma.points/1"
WT_SCALE_RANGE = (0.25, 4.0)  # mamma-turing utils/mono.py WT_SCALE_RANGE (the 'window' scale's clamp)
RULE = {"pelvis_worse_mm_max": 5.0, "accel_ratio_max": 1.2}
FOCAL_WARN = 0.05             # |f_wt / f_504 - 1| above this: the prior report warns (see build_prior)


def log(msg: str) -> None:
    print(f"[wt_mamma {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def take_work(win: str) -> Path:
    return PACKAGE_ROOT / "work" / WINDOWS[win]["take"]


def cand_name(win: str, tag: str) -> str:
    return f"mamma_mono06_{tag}{WINDOWS[win]['suffix']}"


def prior_path(win: str, tag: str = f"s{SEED}") -> Path:
    return take_work(win) / "mamma" / f"wt_points_{tag}.npz"


def tags_for(win: str) -> list[str]:
    return [t for t, r in TAGS.items() if win in r["windows"]]


def run_tags(win: str) -> list[str]:
    """Every fit tag of a window: each recipe's first run, and runs 2..REPLICATES of the decision recipes."""
    return [rep_tag(t, k) for t in tags_for(win) for k in range(1, (REPLICATES if (win, t) in DECISION else 1) + 1)]


def config_name(tag: str) -> str:
    """The ma3d yaml of a fit tag: a replicate runs its first run's file (the same config by construction)."""
    return f"ma3d_config_{recipe_of(tag)[0]}.yaml"


def _md_table(rows: list[dict], cols: list[str]) -> str:
    f = lambda v: "" if v is None else ((f"{v:.1f}" if abs(v) >= 10 else f"{v:.4g}") if isinstance(v, float) else str(v))  # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(f(r.get(c)) for c in cols) + " |" for r in rows])


# ------------------------------------------------------------------------------------------------ prior (points)


def body_mask(frame_i: int, role: str) -> np.ndarray:
    """Full-frame body-only mask (hair excluded) of one dancer at phone-06 canonical frame i (bool)."""
    import cv2
    p = REF_WORK / "dancers" / CAM / "body" / f"mask_{frame_i:04d}_{ROLE_PID[role]}.png"
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(p)
    return m > 127


def mask_to_grid(m: np.ndarray, crop: dict) -> np.ndarray:
    """A full-frame mask on WT's 504 grid, exactly as cand_worldtracing.prep made the alpha (crop_pad + INTER_NEAREST)."""
    import cv2
    a = cv2.resize(WT.crop_pad(m.astype(np.uint8) * 255, crop["y1"], crop["x1"], crop["side"]),
                   (crop["size"], crop["size"]), interpolation=cv2.INTER_NEAREST)
    return a > 127


def merge_duplicate_layers(z: np.ndarray, dup_m: float = DUP_M) -> np.ndarray:
    """z (L, H, W) phone depth per layer (NaN = no point) -> keep (L, H, W) bool: a layer is kept unless it lies within dup_m of
    ANY earlier KEPT layer of the same pixel (real WT may repeat its last surface on rays with fewer intersections; comparing with
    every kept layer, not only the last one, also merges a padding that repeats an earlier layer). A depth <= 0 (a zero-filled
    padding layer, or a point behind the camera) is never a surface: not kept and not compared with (review 2026-12-20: a zero
    layer in the middle used to become the 'last kept' surface, so the repeats behind it survived as duplicates)."""
    keep = np.zeros(z.shape, bool)
    kept: list[np.ndarray] = []
    for l in range(z.shape[0]):
        zl = z[l]
        k = np.isfinite(zl) & (zl > 0)
        for zk in kept:
            k &= ~(np.abs(zl - zk) < dup_m)                         # NaN (no kept layer there) -> False -> no veto
        keep[l] = k
        kept.append(np.where(k, zl, np.nan))
    return keep


def voxel_subsample(X: np.ndarray, layer: np.ndarray, voxel: float = VOXEL_M, max_pts: int = MAX_PTS,
                    seed=None) -> np.ndarray:
    """Indices into X (n, 3): one point per voxel (the shallowest layer, then the first index), then a seeded subsample to at
    most max_pts; returned sorted (deterministic for a given seed)."""
    if not len(X):
        return np.zeros(0, int)
    key = np.floor(X / voxel).astype(np.int64)
    order = np.lexsort((np.arange(len(X)), layer))
    _, first = np.unique(key[order], axis=0, return_index=True)
    idx = np.sort(order[first])
    if len(idx) > max_pts:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_pts, replace=False))
    return idx


def outlier_keep(world: np.ndarray, zph: np.ndarray, mode: str = OUTLIER_MODE, gate: float = OUTLIER_M) -> np.ndarray:
    """bool (n,): inside the gate around the frame's median ('depth': phone depth; '3d': the per-axis median point)."""
    if not len(zph):
        return np.zeros(0, bool)
    if mode == "depth":
        return np.abs(zph - np.median(zph)) <= gate
    if mode == "3d":
        return np.linalg.norm(world - np.median(world, axis=0), axis=1) <= gate
    raise ValueError(f"outlier mode {mode!r}: expected one of {OUTLIER_MODES}")


def frame_points(world: np.ndarray, zph: np.ndarray, l: np.ndarray, v: np.ndarray, u: np.ndarray, body504: np.ndarray,
                 L: int, seed=None, outlier_mode: str = OUTLIER_MODE) -> tuple[np.ndarray, np.ndarray, dict]:
    """One WT frame of one dancer: points (n, 3) world, their phone depth, layer and 504-grid pixel -> (indices kept, layers kept,
    counts of every filter; 'outliers_3d_rule' / 'outliers_depth_rule' = what each rule alone would drop)."""
    S = body504.shape[0]
    st = {"wt": int(len(world))}
    inb = body504[v, u]
    st["in_body_mask"] = int(inb.sum())
    z = np.full((L, S, S), np.nan)
    z[l[inb], v[inb], u[inb]] = zph[inb]
    keep_d = merge_duplicate_layers(z)
    keep = inb & keep_d[l, v, u]
    st["after_dedup"] = int(keep.sum())
    idx = np.flatnonzero(keep)
    for m in OUTLIER_MODES:
        st[f"outliers_{m}_rule"] = int((~outlier_keep(world[idx], zph[idx], m)).sum())
    idx = idx[outlier_keep(world[idx], zph[idx], outlier_mode)]
    st["after_outliers"] = int(len(idx))
    sub = voxel_subsample(world[idx], l[idx], seed=seed)
    st["after_voxel_cap"] = int(len(sub))
    idx = idx[sub]
    return idx, l[idx], st


def build_prior(win: str, pod_out: Path = WT.POD_OUT, tag: str | None = None, seed: int = SEED, ref_diag: bool = True,
                term: bool = True, outlier_mode: str = OUTLIER_MODE) -> dict:
    """The MAMMA_WT_POINTS npz of one window (see the module doc) + its report (json + md)."""
    spec = WINDOWS[win]
    root = take_work(win) / "mamma"
    prep = json.loads((root / "prepare.json").read_text())
    tg = np.asarray(prep["grid"]["t"], float)
    T, B = len(tg), len(ROLES)
    xyz = np.full((T, B, MAX_PTS, 3), np.nan, np.float32)
    conf = np.zeros((T, B, MAX_PTS), np.float32)
    layer = np.full((T, B, MAX_PTS), -1, np.int8)
    fconf = np.zeros((T, B), np.float32)
    phone_frame = np.full((T, B), -1, int)
    cam_c = np.full((T, B, 3), np.nan)
    rep = {"window": win, "take": spec["take"], "T": T, "grid": [float(tg[0]), float(tg[-1])], "pod_out": str(pod_out),
           "outlier_mode": outlier_mode, "bodies": {}}
    fake = []
    for b, role in enumerate(ROLES):
        variant = f"{win}_{role}_s{seed}"
        if not (Path(pod_out) / f"wt_{variant}.npz").exists():
            raise SystemExit(f"{variant}: no wt_{variant}.npz in {pod_out} (both dancers' runs are needed for window {win})")
        r = WT.load(variant, pod_out=pod_out, with_rgb=False)
        fake.append(bool(r.meta.get("fake", False)))
        crop = r.meta["prep"]["crop"]
        k, near = F.grid_index(r.t_ref, tg, DT_MAX)
        n_, l_, v_, u_ = r.pixel_uv()
        world, zph = r.world_xyz(), r.phone_xyz()[:, 2]
        starts = np.searchsorted(n_, np.arange(len(r.frames) + 1))
        L = r.mask.shape[1]
        C = -np.einsum("nji,nj->ni", r.R, r.tvec)
        # cand_worldtracing.phone_xyz keeps WT's depth and re-casts it on OUR ray: when WT's focal differs from phone 06's, the cloud
        # is stretched laterally by f_wt / f_504 against its depth extent, which no scale about the camera ('window') can undo
        f_ratio = float(np.median(np.sqrt(r.K_wt[:, 0, 0] * r.K_wt[:, 1, 1] / (r.K504[:, 0, 0] * r.K504[:, 1, 1]))))
        if abs(f_ratio - 1.0) > FOCAL_WARN:
            log(f"WARNING window {win} {role}: WT's focal is {f_ratio:.3f} x phone 06's on the 504 grid: the re-cast cloud is "
                f"anisotropic by that factor (lateral vs depth); the 'window' scale cannot absorb it")
        area = np.zeros(T)
        counts = {}
        npts = np.zeros(T, int)
        for g in np.flatnonzero(near):
            n = int(k[g])
            fi = int(r.frames[n])
            bm = body_mask(fi, role)
            area[g] = bm.sum()
            sl = slice(starts[n], starts[n + 1])
            idx, lay, st = frame_points(world[sl], zph[sl], l_[sl], v_[sl], u_[sl], mask_to_grid(bm, crop), L,
                                        seed=[int(g), b], outlier_mode=outlier_mode)
            for key, val in st.items():
                counts[key] = counts.get(key, 0) + val
            m = len(idx)
            npts[g] = m
            xyz[g, b, :m] = world[sl][idx]
            layer[g, b, :m] = lay
            conf[g, b, :m] = np.where(lay == 0, CONF_VISIBLE, CONF_HIDDEN)
            phone_frame[g, b] = fi
            cam_c[g, b] = C[n]
        ok_cam = np.zeros(T, bool)
        ok_cam[near] = r.ok[k[near]]
        fc = np.zeros(T)
        if near.any():
            fc[near] = F.mask_conf(np.maximum(area[near], 1.0))
        fc = np.where(ok_cam & (npts > 0), fc, 0.0)
        fconf[:, b] = fc
        lay_hist = {int(x): int((layer[:, b] == x).sum()) for x in range(L)}
        rep["bodies"][role] = {
            "variant": variant, "fake": fake[-1], "grid_instants_matched": int(near.sum()),
            "focal_ratio_wt_over_504": round(f_ratio, 4),
            "grid_dt_ms_max": round(1e3 * float(np.abs(r.t_ref[k[near]] - tg[near]).max()), 3) if near.any() else None,
            "unmatched_grid_instants": np.flatnonzero(~near).tolist(),
            "camera_not_ok_phone_frames": sorted(int(r.frames[k[g]]) for g in np.flatnonzero(near & ~ok_cam)),
            "frames_with_weight": int((fc > 0).sum()), "points_per_frame_median": int(np.median(npts[fc > 0])) if (fc > 0).any() else 0,
            "points_per_frame_min": int(npts[fc > 0].min()) if (fc > 0).any() else 0,
            "filter_counts_total": counts,
            "duplicate_share": round(1 - counts.get("after_dedup", 0) / max(counts.get("in_body_mask", 1), 1), 4),
            "outlier_share": round(1 - counts.get("after_outliers", 0) / max(counts.get("after_dedup", 1), 1), 4),
            "outlier_share_by_rule": {m: round(counts.get(f"outliers_{m}_rule", 0) / max(counts.get("after_dedup", 1), 1), 4)
                                      for m in OUTLIER_MODES},
            "final_layer_histogram": lay_hist, "frame_conf_mean": round(float(fc[fc > 0].mean()), 3) if (fc > 0).any() else 0.0,
            "frame_conf_below_0.5": int(((fc > 0) & (fc < 0.5)).sum())}
        log(f"window {win} {role}: {rep['bodies'][role]['frames_with_weight']} frames with weight, "
            f"{rep['bodies'][role]['points_per_frame_median']} points/frame (median), dup share "
            f"{rep['bodies'][role]['duplicate_share']}, layers {lay_hist}")
    is_fake = any(fake)
    tag = tag or ("fake" if is_fake else f"s{seed}")
    if is_fake and not tag.startswith("fake"):
        raise SystemExit(f"the sources in {pod_out} are FAKE (reference-mesh stand-ins): tag must start with 'fake', got {tag!r}")
    P = int(max(1, (layer >= 0).sum(-1).max()))
    dst = root / f"wt_points_{tag}.npz"
    source = {"variants": [rep["bodies"][r]["variant"] for r in ROLES], "pod_out": str(pod_out), "fake": is_fake,
              "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "module": "dancecap.mono4d.wt_mamma"}
    np.savez_compressed(dst, xyz=xyz[:, :, :P], conf=conf[:, :, :P], layer=layer[:, :, :P], frame_conf=fconf, t=tg,
                        phone_frame=phone_frame, cam_center=cam_c, sigma_m=SIGMA_M, margin_m=MARGIN_M, scale_mode="window",
                        conf_visible=CONF_VISIBLE, conf_hidden=CONF_HIDDEN, dup_m=DUP_M, outlier_m=OUTLIER_M,
                        outlier_mode=outlier_mode, voxel_m=VOXEL_M, max_pts=MAX_PTS, fake=is_fake, source=json.dumps(source),
                        schema=SCHEMA)
    rep.update({"npz": str(dst), "tag": tag, "fake": is_fake, "P": P, "source": source,
                "camera_vs_mamma": camera_check(win, cam_c)})
    if ref_diag:
        rep["vs_reference (diagnostic only)"] = reference_check(dst)
    if term:
        rep["term_check (diagnostic only)"] = term_check(win, dst)
    write_report(rep, root / f"wt_points_{tag}")
    log(f"prior {win} -> {dst} (P={P}, fake={is_fake})")
    return rep


def camera_check(win: str, cam_c: np.ndarray) -> dict:
    """MAMMA's own camera of each grid frame (ma_cap, the one the 'window' scale is taken about) vs the prep track's centre
    at the WT frame the points were placed with."""
    prep = json.loads((take_work(win) / "mamma" / "prepare.json").read_text())
    seq = prep["sets"]["m06"]["seq"]
    E = np.load(take_work(win) / "mamma" / "ma_cap" / seq / "gt" / f"cam{CAM}.npz")["cam_ext"]
    Cm = -np.einsum("tji,tj->ti", E[:, :3, :3], E[:, :3, 3])
    d = np.linalg.norm(cam_c - Cm[:, None], axis=-1)
    d = d[np.isfinite(d)]
    return {"centre_diff_mm_max": round(1e3 * float(d.max()), 3) if len(d) else None,
            "centre_diff_mm_median": round(1e3 * float(np.median(d)), 3) if len(d) else None}


def load_prior(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["source"] = json.loads(str(d["source"]))
    return d


def reference_check(path: Path) -> dict:
    """Diagnostic only: the prior's points against the 8-phone reference surface (closed SMPL-X meshes, open3d unsigned
    distance): own dancer, nearest of both, and the share of points closer to the partner (wrong-body points). On the
    'perfect WT' stand-in: ~0 mm (float16 storage). The oracle window scale is term_check's converged s at the reference."""
    import open3d as o3d
    from . import wt_reference as R
    pr = load_prior(path)
    t, xyz, w = pr["t"], pr["xyz"], pr["conf"] * pr["frame_conf"][..., None]
    use = (pr["frame_conf"] > 0).any(1)
    V = R.role_verts(REF_WORK / "smplx", t[use])
    out = {}
    for b, role in enumerate(ROLES):
        own_d, any_d = [], []
        for j, g in enumerate(np.flatnonzero(use)):
            ok = w[g, b] > 0
            if not ok.any():
                continue
            p = xyz[g, b][ok].astype(np.float32)
            dd = {}
            for rr in ROLES:
                Vc, Fc = R.cap(np.asarray(V[rr][j], np.float64))
                sc = o3d.t.geometry.RaycastingScene()
                sc.add_triangles(o3d.core.Tensor(Vc.astype(np.float32)), o3d.core.Tensor(Fc.astype(np.uint32)))
                dd[rr] = sc.compute_distance(o3d.core.Tensor(p)).numpy()
            own_d.append(dd[role])
            any_d.append(np.minimum(dd["lead"], dd["follow"]))
        if not own_d:
            out[role] = {"points": 0}
            continue
        o, a = np.concatenate(own_d), np.concatenate(any_d)
        out[role] = {"points": int(len(o)), "own_mm_median": round(1e3 * float(np.median(o)), 2),
                     "own_mm_p90": round(1e3 * float(np.percentile(o, 90)), 2),
                     "own_mm_p99": round(1e3 * float(np.percentile(o, 99)), 2),
                     "own_within_2cm": round(float((o < 0.02).mean()), 4),
                     "nearest_body_mm_median": round(1e3 * float(np.median(a)), 2),
                     "closer_to_partner_share": round(float((a < o - 1e-4).mean()), 4)}
    return out


def _mono():
    """mamma-turing's optimization/utils/mono.py as a module (the term exactly as the pod runs it)."""
    import importlib.util
    from .. import env
    p = Path(env.mamma_root()) / "optimization" / "utils" / "mono.py"
    spec = importlib.util.spec_from_file_location("mamma_mono_wt", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def smplx_faces() -> np.ndarray:
    """The SMPL-X (locked head) triangles MAMMA's term uses for its point-to-surface correspondences (optimization.py self.faces)."""
    from ..avatar_texture import model_dir_for
    with np.load(Path(model_dir_for({"model": "smplx_locked_head"})) / "smplx" / "SMPLX_NEUTRAL.npz", allow_pickle=True) as m:
        return np.asarray(m["f"], np.int64)


def term_check(win: str, path: Path, fits: tuple[str, ...] = ("m06", "3db_w05"), iters: int = 40) -> dict:
    """Diagnostic only: wt_points_loss (weight 1) of the prior at the 8-phone reference meshes and at the existing one-camera
    fits of the window's derived take, with MAMMA's own cameras (ma_cap), both scale modes; 'window' iterates the refresh
    (nearest vertex <-> scale) to convergence. A prior that helps should cost less at the reference than at the fits."""
    import torch
    from . import wt_reference as R
    mono = _mono()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pr = load_prior(path)
    t = pr["t"]
    prep = json.loads((take_work(win) / "mamma" / "prepare.json").read_text())
    seq = prep["sets"]["m06"]["seq"]
    E = torch.tensor(np.load(take_work(win) / "mamma" / "ma_cap" / seq / "gt" / f"cam{CAM}.npz")["cam_ext"], dtype=torch.float32,
                     device=dev)
    faces = smplx_faces()
    dirs = {"reference": REF_WORK / "smplx", **{f: take_work(win) / "mamma" / "fits" / f / "smplx" for f in fits}}
    out = {}
    for name, d in dirs.items():
        if not (d / "lead.npz").exists():
            out[name] = None
            continue
        V = R.role_verts(d, t)
        row = {}
        for b, role in enumerate(ROLES):
            vt = torch.tensor(V[role], dtype=torch.float32, device=dev)
            pts = torch.tensor(pr["xyz"][:, b], device=dev)
            cf = torch.tensor(pr["conf"][:, b], device=dev)
            fc = torch.tensor(pr["frame_conf"][:, b], device=dev)
            res = {}
            for mode in ("window", "none"):
                c, s = None, 1.0
                for _ in range(iters if mode == "window" else 1):
                    c = mono.wt_correspond(vt, pts, cf, fc, mode, E, s_prev=s, faces=faces)
                    if abs(c["s"] - s) < 1e-5:
                        break
                    s = c["s"]
                loss = float(mono.wt_points_loss(vt, pts, cf, fc, 1.0, SIGMA_M, MARGIN_M, mode, corr=c, extr=E))
                st = mono.wt_fit_stats(vt, pts, cf, fc, c, MARGIN_M, SIGMA_M, E, mode)
                res[mode] = {"loss": round(loss, 5), "s": round(float(c["s"]), 4), **st}
            row[role] = res
        out[name] = row
    return out


def write_report(rep: dict, stem: Path) -> None:
    stem.with_suffix(".json").write_text(json.dumps(rep, indent=1, default=str), newline="\n")
    lines = [f"# World Tracing points for MAMMA, window {rep['window']} ({rep['take']}, tag {rep['tag']})", "",
             f"npz `{rep['npz']}`; fake = {rep['fake']}; P = {rep['P']}; sources {rep['source']['variants']} from "
             f"`{rep['pod_out']}`", "",
             f"sigma {SIGMA_M} m, margin {MARGIN_M} m, conf layer 0 {CONF_VISIBLE} / hidden {CONF_HIDDEN}, dup < {DUP_M} m merged, "
             f"outliers > {OUTLIER_M} m ({rep['outlier_mode']}) dropped, voxel {VOXEL_M} m, <= {MAX_PTS} points per frame per body",
             ""]
    rows = []
    for role, b in rep["bodies"].items():
        rows.append({"body": role, "variant": b["variant"], "frames w>0": b["frames_with_weight"],
                     "pts/frame": b["points_per_frame_median"], "dup share": b["duplicate_share"],
                     "outlier share": b["outlier_share"], "3d rule would drop": b["outlier_share_by_rule"]["3d"],
                     "cam not ok": ",".join(map(str, b["camera_not_ok_phone_frames"])),
                     "layers": b["final_layer_histogram"]})
    lines += [_md_table(rows, list(rows[0])), "", f"camera vs MAMMA's: {rep['camera_vs_mamma']}", ""]
    vr = rep.get("vs_reference (diagnostic only)")
    if vr:
        rows = [{"body": r, **v} for r, v in vr.items()]
        lines += ["## Points vs the 8-phone reference surface (diagnostic only)", "", _md_table(rows, list(rows[0])), ""]
    tc = rep.get("term_check (diagnostic only)")
    if tc:
        rows = []
        for mesh, row in tc.items():
            if row is None:
                continue
            for role, res in row.items():
                for mode, v in res.items():
                    rows.append({"meshes": mesh, "body": role, "scale": mode, **v})
        lines += ["## wt_points_loss (w 1) at existing meshes (diagnostic only)", "", _md_table(rows, list(rows[0])), ""]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", newline="\n")


# ------------------------------------------------------------------------------------------------ configs


def recipe_config(base: dict, prior: float | None, wt: str | None, smoke: bool = False) -> dict:
    """The take's base ma3d config + pose_prior_loss (weight prior) and / or wt_points_loss (weight 1) in all four stages."""
    cfg = copy.deepcopy(base)
    for run in F.PRIOR_RUNS:
        losses = cfg["optim"][run]["losses"]
        if prior is not None:
            losses["pose_prior_loss"] = {"weight": float(prior)}
        if wt is not None:
            losses["wt_points_loss"] = {"weight": float(WT_W)}
        if smoke:
            cfg["optim"][run]["num_iters"] = 2
    return cfg


def configs(prior_tag: str = f"s{SEED}") -> dict:
    """ma3d_config_<tag>.yaml + prepare.json sets for every (window, tag) of the pre-registration, plus wt_smoke on A; the
    replicate sets <tag>_r<k> of the decision recipes name their first run's yaml (no second file)."""
    import yaml
    rep = {}
    for win in WINDOWS:
        root = take_work(win) / "mamma"
        prep = json.loads((root / "prepare.json").read_text())
        base_name = prep["config"]
        base = yaml.safe_load((root / base_name).read_text())
        todo = [(t, False) for t in run_tags(win)] + ([(SMOKE, True)] if win == "A" else [])
        rep[win] = {"take": WINDOWS[win]["take"], "sets": {}}
        for tag, smoke in todo:
            recipe, k = ("wt1", 1) if smoke else recipe_of(tag)
            rec = TAGS[recipe]
            what = " + ".join(x for x in ((f"pose_prior_loss w {rec['prior']:g}" if rec["prior"] is not None else ""),
                                          (f"wt_points_loss w {WT_W:g} (scale {rec['wt']})" if rec["wt"] else "")) if x)
            fn = f"ma3d_config_{SMOKE}.yaml" if smoke else config_name(tag)
            if k == 1:      # a replicate (k > 1) runs this very file, written for its first run just before
                cfg = recipe_config(base, rec["prior"], rec["wt"], smoke)
                (root / fn).write_text(f"# dancecap mono4d.wt_mamma: {base_name} + {what} in {', '.join(F.PRIOR_RUNS)}"
                                       f"{' (SMOKE: 2 iterations a stage)' if smoke else ''} (generated, do not edit)\n"
                                       + yaml.safe_dump(cfg, sort_keys=False), newline="\n")
            s = {**{kk: v for kk, v in prep["sets"]["m06"].items() if kk != "config"}, "config": fn,
                 "recipe": rec["role"] if not smoke else "smoke of wt1",
                 "candidate": None if smoke else cand_name(win, tag)}
            if not smoke and (win, recipe) in DECISION:
                s["replicate"] = {"run": k, "of": REPLICATES, "recipe": recipe}
            if rec["prior"] is not None:
                s["pose_prior"] = {"weight": float(rec["prior"]), "npz": F.PRIOR_NPZ.name}
            if rec["wt"] is not None:
                s["wt_points"] = {"weight": WT_W, "npz": prior_path(win, prior_tag).name, "scale": rec["wt"]}
            prep["sets"][tag] = s
            rep[win]["sets"][tag] = {"config": fn, "losses_added": what, "candidate": s["candidate"],
                                     **({"replicate_of": recipe} if k > 1 else {})}
        # the control must be the 3db_w05 recipe exactly
        p05 = root / "ma3d_config_3db_w05.yaml"
        if p05.exists():
            same = yaml.safe_load(p05.read_text()) == recipe_config(base, PRIOR_W, None)
            rep[win]["c3db_equals_3db_w05_yaml"] = bool(same)
            if not same:
                log(f"WARNING window {win}: c3db differs from the take's ma3d_config_3db_w05.yaml")
        (root / "prepare.json").write_text(json.dumps(prep, indent=1))
        log(f"configs window {win} ({WINDOWS[win]['take']}): sets {list(rep[win]['sets'])}, c3db == 3db_w05 yaml: "
            f"{rep[win].get('c3db_equals_3db_w05_yaml')}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "configs.json").write_text(json.dumps(rep, indent=1), newline="\n")
    return rep


# ------------------------------------------------------------------------------------------------ pod job


def fit_cmd(win: str, tag: str, prior_tag: str = f"s{SEED}") -> str:
    """Shell for one fit: every MAMMA_* variable this job uses unset, then the recipe's own exported (bash -c per command). A
    replicate (<tag>_r<k>) gets exactly its first run's environment; only --tag differs."""
    rec = TAGS["wt1"] if tag == SMOKE else TAGS[recipe_of(tag)[0]]
    pw = f"{POD_WS}/dancecap/work/{WINDOWS[win]['take']}/mamma"
    env = {"MAMMA_MONO_INIT": f"{pw}/mono_init.npz", "MAMMA_STATURE": f"{pw}/stature.json"}
    if rec["prior"] is not None:
        env["MAMMA_POSE_PRIOR"] = f"{pw}/{F.PRIOR_NPZ.name}"
    if rec["wt"] is not None:
        env["MAMMA_WT_POINTS"] = f"{pw}/{prior_path(win, prior_tag).name}"
        env["MAMMA_WT_POINTS_SCALE"] = rec["wt"]
    unset = "MAMMA_POSE_PRIOR MAMMA_POSE_PRIOR_INIT MAMMA_WT_POINTS MAMMA_WT_POINTS_SCALE MAMMA_WT_POINTS_SIGMA " \
            "MAMMA_WT_POINTS_MARGIN MAMMA_WT_POINTS_CORR MAMMA_FACING_HINT MAMMA_INIT_BETAS MAMMA_FREEZE_BETAS"
    return (f"unset {unset}; export " + " ".join(f"{k}={v}" for k, v in env.items())
            + f"; python -m dancecap mamma fit {WINDOWS[win]['take']} --tag {tag}")


def kill_guard(name: str, need_min: float) -> str:
    """Shell prefix of an optional fit: exit 75 (skipped; an optional command's failure is reported and the job goes on) when
    the pod's kill switch leaves less than need_min minutes. The switch deletes the pod before anything is packed, so a fit
    that could not end in time must not start: the session then brings back the fits before it. No kill-switch file
    (another provider): no guard."""
    s = int(round(need_min * 60))
    return (f"k=$(cat {KILL_AT} 2>/dev/null | tr -dc 0-9); if [ -n \"$k\" ]; then left=$(( k - $(date +%s) )); "
            f"if [ $left -lt {s} ]; then echo \"[wt_mamma] {name} SKIPPED: $(( left / 60 )) min left before the pod's kill "
            f"switch, {need_min:g} min needed (its timeout + pack)\"; exit 75; fi; fi; ")


def job_minutes(n_fits: int) -> float:
    """The job's max_minutes: every fit (the smoke counted as one) at FIT_EST_MIN + the job's setup + a margin. The runner adds
    bootstrap, upload, download and its own margin for the pod's kill switch (remote_jobs.estimate_minutes)."""
    return float(round(n_fits * FIT_EST_MIN + JOB_SETUP_MIN + JOB_MARGIN_MIN))


def job_name(win: str, tag: str) -> str:
    return f"fit_{tag}{WINDOWS[win]['suffix']}"


def job_spec(prior_tag: str = f"s{SEED}", max_minutes: float | None = None, fit_timeout: int = FIT_TIMEOUT_MIN) -> dict:
    """The pod job as a dict; no checks, nothing written (job() checks the configs and the prior, then writes it). Reads each
    derived take's prepare.json for its sequence name only."""
    inputs, outputs, verify = [], [], []
    for win in WINDOWS:
        w = f"dancecap/work/{WINDOWS[win]['take']}/mamma"
        seq = json.loads((take_work(win) / "mamma" / "prepare.json").read_text())["sets"]["m06"]["seq"]
        tags = run_tags(win) + ([SMOKE] if win == "A" else [])
        cfgs = list(dict.fromkeys(f"ma3d_config_{SMOKE}.yaml" if t == SMOKE else config_name(t) for t in tags))
        inputs += [f"{w}/prepare.json", f"{w}/mono_init.npz", f"{w}/stature.json", f"{w}/{F.PRIOR_NPZ.name}",
                   f"{w}/{prior_path(win, prior_tag).name}"] + [f"{w}/{c}" for c in cfgs] \
            + [f"{w}/ma_2d/{seq}/", f"{w}/ma_cap/{seq}/"]
        outputs += [f"{w}/fits/{t}/" for t in tags] + [f"{w}/logs/ma_3d_{t}.log" for t in tags]
        # the job is complete when every run the decision needs (both rules) came back; wt1raw / wtonly are reported only
        verify += [f"{w}/fits/{t}/{f}" for t in run_tags(win) if (win, recipe_of(t)[0]) in DECISION
                   for f in ("fit.json", "smplx/lead.npz", "smplx/follow.npz")]
    cmds = [{"name": "fit_wt_smoke", "cmd": fit_cmd("A", SMOKE, prior_tag), "timeout_min": SMOKE_TIMEOUT_MIN}]
    cmds += [{"name": job_name(win, tag), "cmd": kill_guard(job_name(win, tag), fit_timeout + KILL_RESERVE_MIN)
              + fit_cmd(win, tag, prior_tag), "timeout_min": fit_timeout, "optional": True} for win, tag in ORDER]
    mm = job_minutes(len(cmds)) if max_minutes is None else float(max_minutes)
    return {"schema": "dancecap.pod_job/1", "name": "wt_mamma", "take": WINDOWS["A"]["take"], "max_minutes": mm,
            "min_vram_gb": MIN_VRAM_GB, "needs": ["mamma"], "inputs": inputs,
            "env": {"DANCECAP_POD": "1", "PYOPENGL_PLATFORM": "egl", "MAMMA_MONO": "1"},
            "cwd": "dancecap",
            "exclude": ["dancecap/work/runpod/pywheels", "dancecap/work/runpod/wheelhouse",
                        "mamma/data/body_models/smplx_locked_head/smplx/SMPLX_MALE.npz",
                        "mamma/data/body_models/smplx_locked_head/smplx/SMPLX_FEMALE.npz"],
            "setup": ["for g in MALE FEMALE; do ln -sf SMPLX_NEUTRAL.npz "
                      f"{POD_WS}/mamma/data/body_models/smplx_locked_head/smplx/SMPLX_$g.npz; done; "
                      "nvidia-smi --query-gpu=name,memory.total --format=csv"],
            "commands": cmds, "outputs": outputs, "verify": verify,
            "after_download": ["python -m dancecap.mono4d.wt_mamma import --session <sid>",
                               "python -m dancecap.mono4d.wt_mamma decide"],
            "notes": ["docs/WORLD_TRACING.md 2.2 (pre-registered): World Tracing points as a MAMMA_MONO term (wt_points_loss, "
                      "mamma-turing utils/mono.py) on the one-phone derived takes; A = 58-62 s (larissa_kadu_38_mono06), "
                      "B = 44-48 s (larissa_kadu_38_mono06_w44)",
                      "tags: c3db = 3db_w05 re-run (control), wt1 = c3db + wt_points_loss w 1 scale window (primary), "
                      "wt1raw = scale none, wtonly = fit B + WT (no SAM 3D Body prior); B: c3db, wt1",
                      f"2.2 addendum (written before any pose fit): c3db and wt1 run {REPLICATES} times on both windows; run 1 "
                      "keeps the pre-registered tag, runs k > 1 are <tag>_r<k> (own fits/ folder, ma_3d log and candidate; the "
                      "first run's yaml and environment, only --tag differs); decide applies the rule to the first runs (a) "
                      "and to the medians over the runs (b)",
                      f"fits run ONE AFTER ANOTHER (never side by side on one GPU): {SMOKE} (wt1 with 2 iterations a stage, "
                      "crash check, not optional), round 1 of the four decision fits, round 2, round 3, then wt1raw and "
                      f"wtonly; each fit optional, {fit_timeout} min timeout, and started only if the pod's kill switch "
                      f"leaves {fit_timeout + KILL_RESERVE_MIN:g} min",
                      f"max_minutes {mm:g} = {len(cmds)} fits x {FIT_EST_MIN:g} min (RTX 4090: 530-555 s a fit, "
                      f"20261020-101002-batch) + {JOB_SETUP_MIN:g} setup + {JOB_MARGIN_MIN:g} margin; min_vram_gb "
                      f"{MIN_VRAM_GB} = the GPU ladder from the RTX 4090",
                      "inputs: World Tracing r91b outputs (CC BY-NC-ND 4.0) reduced to <= 2048 world points per frame per "
                      "dancer; no multi-view data except phone 06's camera track and sync, as for fit B"]}


def job(prior_tag: str = f"s{SEED}", max_minutes: float | None = None, fit_timeout: int = FIT_TIMEOUT_MIN) -> Path:
    """Check that configs() wrote every set (replicates included) and that the prior exists and is real, then write job_spec."""
    for win in WINDOWS:
        prep = json.loads((take_work(win) / "mamma" / "prepare.json").read_text())
        need = {t: config_name(t) for t in run_tags(win)} | ({SMOKE: f"ma3d_config_{SMOKE}.yaml"} if win == "A" else {})
        if any((prep["sets"].get(t) or {}).get("config") != c for t, c in need.items()):
            raise SystemExit("run `python -m dancecap.mono4d.wt_mamma configs` first (the replicate sets <tag>_r<k> too)")
        p = prior_path(win, prior_tag)
        if not p.exists():
            raise SystemExit(f"{p} does not exist (python -m dancecap.mono4d.wt_mamma prior, from the REAL per-dancer World "
                             "Tracing runs): the job's upload needs it")
        with np.load(p, allow_pickle=False) as z:
            if bool(z["fake"]):
                raise SystemExit(f"{p} is built from the FAKE stand-ins: rebuild it from the real pod_out")
    d = job_spec(prior_tag, max_minutes, fit_timeout)
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    p = JOB_DIR / "pod_job.json"
    p.write_text(json.dumps(d, indent=1), newline="\n")
    log(f"pod job -> {p} ({len(d['commands'])} commands, max {d['max_minutes']:g} min, min_vram_gb {d['min_vram_gb']})")
    return p


# ------------------------------------------------------------------------------------------------ import + decide


@contextlib.contextmanager
def _fitb_take(win: str):
    """cand_fitb.import_fit reads fits from its module-level WORK (window A's take): point it at the window's take."""
    old = F.WORK
    F.WORK = take_work(win)
    try:
        yield
    finally:
        F.WORK = old


_WT_LOG = re.compile(r"^\[mono\] WT body (\d+) refresh (\d+) \(outer iteration (\d+)\): scale (\w+) s=([\d.]+), (.*)$")


def wt_log_summary(log_path: Path) -> dict:
    """The last '[mono] WT body ...' line per body of an ma_3d log: final scale and fit stats (refreshes, outer iterations)."""
    if not log_path.exists():
        return {}
    out = {}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _WT_LOG.match(line.strip())
        if m:
            out[int(m.group(1))] = {"refresh": int(m.group(2)), "outer_iteration": int(m.group(3)), "scale": m.group(4),
                                    "s": float(m.group(5)), "stats": m.group(6)}
    return {ROLES[b] if b < len(ROLES) else str(b): v for b, v in out.items()}


def wt_term_check(wlog: dict, expected_scale: str | None) -> dict:
    """Did the World Tracing term run as the recipe says? wlog = wt_log_summary of the fit's ma_3d log. wt1 and wt1raw share one
    yaml (the scale comes from MAMMA_WT_POINTS_SCALE), so a WT recipe's log must show its scale AND the pre-registered surface
    correspondences for BOTH bodies; the control's log must show no WT line. decide() refuses a test whose fits fail this
    (review 2026-12-20: it was a warning only, so a WT recipe that ran without its term would have been scored as World Tracing).
    Also flags a final 'window' scale sitting at the clamp."""
    seen = sorted({v["scale"] for v in wlog.values()})
    corr = sorted({(re.search(r"'corr': '(\w+)'", v["stats"]) or [None, "vertex"])[1] for v in wlog.values()})
    ok = (seen == [expected_scale] and set(wlog) == set(ROLES) and corr == ["surface"]) if expected_scale else not wlog
    at_clamp = sorted(r for r, v in wlog.items() if v["scale"] == "window" and min(abs(v["s"] - x) for x in WT_SCALE_RANGE) < 1e-3)
    return {"expected_scale": expected_scale, "logged_scales": seen, "logged_correspondences": corr,
            "bodies_logged": sorted(wlog), "scale_at_clamp": at_clamp, "ok": bool(ok)}


def import_fits(sid: str | None = None, score: bool = True, prior_tag: str = f"s{SEED}") -> dict:
    """Every run that exists (first runs and replicates, run_tags) -> its own candidate, scored on its window. candidates.score
    writes the candidate's score.json only (no leaderboard here); the replicate candidates do appear in a later
    `mono4d leaderboard`, which scores every candidate of the take."""
    from . import candidates as C
    out = {}
    for win in WINDOWS:
        for tag in run_tags(win):
            name = cand_name(win, tag)
            d = take_work(win) / "mamma" / "fits" / tag
            if not (d / "fit.json").exists():
                log(f"{win}/{tag}: no fit ({d}) - {name} not imported")
                out[name] = {"missing": str(d)}
                continue
            recipe, k = recipe_of(tag)
            rec = TAGS[recipe]
            pj = take_work(win) / "mamma" / f"wt_points_{prior_tag}.json"
            wlog = wt_log_summary(take_work(win) / "mamma" / "logs" / f"ma_3d_{tag}.log")
            chk = wt_term_check(wlog, rec["wt"])
            seen, corr, term_ok, at_clamp = chk["logged_scales"], chk["logged_correspondences"], chk["ok"], chk["scale_at_clamp"]
            if rec["wt"] and not term_ok:
                log(f"WARNING {win}/{tag}: the ma_3d log shows WT scale {seen or 'none logged'} / correspondences {corr} for bodies "
                    f"{sorted(wlog)}, the recipe says {rec['wt']!r} / ['surface'] for both: decide() will not use this fit")
            if not rec["wt"] and wlog:
                log(f"WARNING {win}/{tag}: the control's ma_3d log has World Tracing lines: decide() will not use this fit")
            if at_clamp:
                log(f"WARNING {win}/{tag}: the final WT window scale of {at_clamp} sits at the clamp {WT_SCALE_RANGE}: World "
                    "Tracing's scale is off by more than the clamp allows (see the prior report's focal ratio)")
            extra = {"method": "MAMMA ma_3d single-camera mode (MAMMA_MONO=1) on phone 06 alone"
                               + (f" + SAM 3D Body pose prior (pose_prior_loss w {rec['prior']:g})" if rec["prior"] else "")
                               + (f" + World Tracing points (wt_points_loss w {WT_W:g}, scale {rec['wt']})" if rec["wt"] else ""),
                     "version": F._mamma_version() + "; dancecap mamma_dyn MA3D_MONO_OVERRIDES + mono4d.wt_mamma configs",
                     "variant": tag, "recipe": recipe, "recipe_role": rec["role"], "pre_registered": True,
                     "replicate": k, "replicates": REPLICATES if (win, recipe) in DECISION else 1,
                     "replicate_note": ("run 1 = the pre-registered fit" if k == 1 else
                                        "a replicate of run 1 (2.2 addendum, written before any pose fit): same yaml and "
                                        "environment, own folder / log / candidate"), "window_id": win,
                     "window": list(WINDOWS[win]["window"]), "take": WINDOWS[win]["take"],
                     "inputs": "fit B's inputs (ma_2d 512 landmarks of phone 06, camera track 06, ankle-ray pelvis start, the "
                               "owner's statures)" + (" + SAM 3D Body per-frame SMPL-X of phone 06" if rec["prior"] else "")
                               + (" + World Tracing r91b layered points of phone 06 (per-dancer runs)" if rec["wt"] else ""),
                     "wt_points": ({"npz": f"wt_points_{prior_tag}.npz", "scale": rec["wt"], "sigma_m": SIGMA_M,
                                    "margin_m": MARGIN_M, "report": str(pj) if pj.exists() else None,
                                    "final_scale_from_log": wlog, "scale_as_logged_matches": seen == [rec["wt"]],
                                    "scale_at_clamp": at_clamp}
                                   if rec["wt"] else None),
                     "wt_term_check": chk}
            with _fitb_take(win):
                F.import_fit(tag, name, sid, extra)
            out[name] = C.score(REF, name, WINDOWS[win]["window"])["roles"] if score else {}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "import.json").write_text(json.dumps(out, indent=1, default=str), newline="\n")
    return out


def _metrics(name: str) -> dict | None:
    """One scored candidate: per-body medians, the criteria (mean over lead / follow of each median), the log check and the
    final WT scale per body (from the import's meta); None when it was never scored."""
    from . import candidates as C
    p = C.cand_dir(REF, name) / "score.json"
    if not p.exists():
        return None
    sc = json.loads(p.read_text())
    roles = sc["roles"]
    meta = sc.get("meta") or {}
    med = lambda r, m: (roles.get(r, {}).get(m) or {}).get("median")  # noqa: E731
    row = {"name": name, "wt_term_ok": (meta.get("wt_term_check") or {}).get("ok")}
    for m, key in (("pa22_mm", "pa22"), ("pelvis_mm", "pelvis"), ("accel_rr", "accel"), ("rr_mm", "rr"), ("limb_deg", "limb")):
        v = [med(r, m) for r in ROLES]
        row.update({f"{key}_{r}": x for r, x in zip(ROLES, v)})
        row[key] = float(np.mean(v)) if all(x is not None for x in v) else None
    fs = (meta.get("wt_points") or {}).get("final_scale_from_log") or {}
    row.update({f"wt_s_{r}": (fs.get(r) or {}).get("s") for r in ROLES})
    return row


CRITERIA = ("pa22", "pelvis", "accel")     # the rule's three criteria (each = the mean of the lead and follow medians)
RUN_KEYS = ("pa22_lead", "pa22_follow", "pa22", "pelvis_lead", "pelvis_follow", "pelvis", "accel_lead", "accel_follow",
            "accel", "wt_s_lead", "wt_s_follow")


def rule(cand: dict | None, ctrl: dict | None) -> dict:
    """The pre-registered test of one window: mean PA22 lower, mean pelvis not worse by > 5 mm, mean accel_rr <= 1.2 x."""
    if cand is None or ctrl is None or any(cand.get(k) is None or ctrl.get(k) is None for k in CRITERIA):
        return {"complete": False, "pass": None}
    bad = [r["name"] for r in (cand, ctrl) if r.get("wt_term_ok") is False]
    if bad:     # import's log check failed: a WT recipe without its term (or a control with it) is not the pre-registered test
        return {"complete": False, "pass": None, "invalid_fits": bad}
    checks = {"pa22_lower": cand["pa22"] < ctrl["pa22"],
              "pelvis_not_worse_5mm": cand["pelvis"] - ctrl["pelvis"] <= RULE["pelvis_worse_mm_max"],
              "accel_within_1.2x": cand["accel"] <= RULE["accel_ratio_max"] * ctrl["accel"]}
    return {"complete": True, "pass": all(checks.values()), **checks,
            "d_pa22_mm": cand["pa22"] - ctrl["pa22"], "d_pelvis_mm": cand["pelvis"] - ctrl["pelvis"],
            "accel_ratio": cand["accel"] / ctrl["accel"] if ctrl["accel"] else None}


def _scored(r: dict | None) -> bool:
    return r is not None and all(r.get(k) is not None for k in CRITERIA)


def median_row(runs: list[dict], name: str = "") -> dict | None:
    """Per-criterion medians over runs: each run's criterion value as rule (a) reads it (the mean of its lead / follow medians),
    then the median over the runs, criterion by criterion (the per-body columns likewise, for the report)."""
    if not runs:
        return None
    out = {"name": name or f"median of {len(runs)} runs", "n_runs": len(runs)}
    for k in RUN_KEYS:
        v = [r[k] for r in runs if r.get(k) is not None]
        out[k] = float(np.median(v)) if v else None
    return out


def spread(runs: list[dict]) -> dict:
    """Run-to-run spread of every criterion of one recipe: n, min, max, max - min, median (None where no run has it)."""
    out = {}
    for k in RUN_KEYS:
        v = [float(r[k]) for r in runs if r.get(k) is not None]
        out[k] = ({"n": len(v), "min": min(v), "max": max(v), "range": max(v) - min(v), "median": float(np.median(v))}
                  if v else {"n": 0, "min": None, "max": None, "range": None, "median": None})
    return out


def rule_b(cand_runs: list[dict | None], ctrl_runs: list[dict | None], need: int = REPLICATES) -> dict:
    """Rule (b) of the 2.2 addendum for one window: the pre-registered test on the per-criterion medians over the runs of each
    recipe. A pass or fail needs `need` scored runs of both recipes; a run whose ma_3d log check failed makes (b) INCOMPLETE
    (re-run it), fewer runs too (the medians over the runs there are are reported, never judged)."""
    invalid = [r["name"] for r in list(cand_runs) + list(ctrl_runs) if r is not None and r.get("wt_term_ok") is False]
    cv = [r for r in cand_runs if _scored(r) and r.get("wt_term_ok") is not False]
    kv = [r for r in ctrl_runs if _scored(r) and r.get("wt_term_ok") is not False]
    mc, mk = median_row(cv, "wt1 median"), median_row(kv, "c3db median")
    base = {"runs": {"wt1": len(cv), "c3db": len(kv), "need": need}, "wt1_median": mc, "c3db_median": mk}
    if invalid:
        return {"complete": False, "pass": None, "invalid_fits": invalid, **base}
    if len(cv) < need or len(kv) < need:
        return {"complete": False, "pass": None, **base}
    return {**rule(mc, mk), **base}


def _verdict(tests: dict[str, dict], what: str) -> dict:
    """PASS / FAIL / INCOMPLETE of one rule over both windows. A window that is complete and fails decides FAIL (the rule needs
    both); otherwise any incomplete window -> INCOMPLETE (with the invalid runs or the run counts)."""
    failed = [w for w, t in tests.items() if t.get("complete") and not t.get("pass")]
    if failed:
        return {"status": "FAIL", "text": f"{what}: wt1 does NOT pass on window(s) {', '.join(failed)}"}
    invalid = sorted({n for t in tests.values() for n in t.get("invalid_fits", [])})
    if invalid:
        return {"status": "INCOMPLETE", "text": f"{what}: INCOMPLETE, the import's log check failed for {invalid} (a World "
                                                "Tracing recipe without its term, or a control with it): re-run those fits"}
    todo = [w for w, t in tests.items() if not t.get("complete")]
    if todo:
        counts = "; ".join(f"window {w}: wt1 {t['runs']['wt1']}/{t['runs']['need']}, c3db {t['runs']['c3db']}/"
                           f"{t['runs']['need']} runs" for w, t in tests.items() if "runs" in t)
        return {"status": "INCOMPLETE", "text": f"{what}: INCOMPLETE, wt1 and c3db must be scored on both windows"
                                                + (f" ({counts})" if counts else f" (missing: window(s) {', '.join(todo)})")}
    return {"status": "PASS", "text": f"{what}: wt1 passes on both windows"}


def decide() -> dict:
    runs, rows, ctx_rows = {}, [], []
    for win in WINDOWS:
        for tag in run_tags(win):
            recipe, k = recipe_of(tag)
            r = _metrics(cand_name(win, tag))
            row = {"window": win, "recipe": recipe, "run": k, "tag": tag, **(r or {"name": cand_name(win, tag), "missing": True})}
            runs[(win, tag)] = r
            rows.append(row)
        for name in ["mamma_mono06" + WINDOWS[win]["suffix"], "mamma_mono06_3db_w05" + WINDOWS[win]["suffix"]]:
            r = _metrics(name)
            if r is not None:
                ctx_rows.append({"window": win, **r})
    first = {w: runs[(w, "c3db")] for w in WINDOWS}
    tests_a = {w: {t: rule(runs[(w, t)], first[w]) for t in tags_for(w) if t != "c3db"} for w in WINDOWS}
    reps = {(w, t): [runs[(w, rep_tag(t, k))] for k in range(1, REPLICATES + 1)] for w, t in DECISION}
    tests_b = {w: {"wt1": rule_b(reps[(w, "wt1")], reps[(w, "c3db")])} for w in WINDOWS}
    va = _verdict({w: tests_a[w]["wt1"] for w in WINDOWS}, "(a) first runs")
    vb = _verdict({w: tests_b[w]["wt1"] for w in WINDOWS}, f"(b) medians of {REPLICATES} runs")
    if va["status"] == vb["status"] == "PASS":
        final = "PASS"
        verdict = ("PASS: wt1 passes rule (a) and rule (b) on both windows: World Tracing + SAM 3D Body prior becomes the "
                   "default one-phone recipe")
    elif "FAIL" in (va["status"], vb["status"]):
        final = "KEEP CURRENT"
        verdict = (f"KEEP CURRENT: {'; '.join(v['text'] for v in (va, vb) if v['status'] == 'FAIL')}: the current recipe "
                   "(fit B + SAM 3D Body prior w 0.5) stays primary")
    else:
        final = "INCOMPLETE"
        verdict = "INCOMPLETE: " + "; ".join(v["text"] for v in (va, vb) if v["status"] != "PASS")
    spreads = {f"{w}/{t}": {"window": w, "recipe": t,
                            **spread([r for r in reps[(w, t)] if _scored(r) and r.get("wt_term_ok") is not False])}
               for w, t in DECISION}
    rep = {"rule": "docs/WORLD_TRACING.md 2.2: wt1 vs c3db on both windows: mean of lead/follow PA-MPJPE-22 medians lower, "
                   "mean pelvis median not worse by > 5 mm, mean accel_rr median <= 1.2 x control",
           "addendum": f"applied twice: (a) to the first run of each recipe (as pre-registered), (b) to the per-criterion "
                       f"medians over the {REPLICATES} runs (each run's criterion as in (a), median over the runs; all "
                       f"{REPLICATES} runs needed); wt1 becomes the default only if both pass",
           "verdict": verdict, "final": final, "verdict_a": va, "verdict_b": vb,
           "tests_a": tests_a, "tests_b": tests_b, "spread": spreads, "runs": rows, "context": ctx_rows,
           "tests": tests_a}       # 'tests': the first-run tests under their earlier key
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "decision.json").write_text(json.dumps(rep, indent=1, default=str), newline="\n")
    (OUT / "decision.md").write_text(decision_md(rep), newline="\n")
    log(verdict)
    return rep


def decision_md(rep: dict) -> str:
    def f(v, sign=False):
        return "" if v is None else (f"{v:+.1f}" if sign else (f"{v:.1f}" if abs(v) >= 10 else f"{v:.3g}"))

    def mm(s):          # min - max (range) of one spread entry
        return "" if not s or s.get("n", 0) == 0 else f"{f(s['min'])} - {f(s['max'])} ({f(s['range'])})"

    lines = ["# World Tracing in MAMMA_MONO: pre-registered decision", "", rep["rule"], "", f"Addendum: {rep['addendum']}", "",
             f"**{rep['verdict']}**", "", f"- {rep['verdict_a']['text']} -> {rep['verdict_a']['status']}",
             f"- {rep['verdict_b']['text']} -> {rep['verdict_b']['status']}", "", "## Every run", "",
             _md_table(rep["runs"], ["window", "recipe", "run", "name", "pa22_lead", "pa22_follow", "pa22", "pelvis",
                                     "accel", "wt_s_lead", "wt_s_follow", "wt_term_ok", "missing"]), "",
             "(mm; accel_rr in mm/frame^2; pa22 / pelvis / accel = the mean of the lead and follow medians, the criteria; "
             "wt_s_* = the final World Tracing window scale per body from the run's ma_3d log; wt_term_ok = the import's log "
             "check, False = refused)", "", "## Rule (a): the first runs", "",
             "| window | tag | complete | pass | d PA22 mm | d pelvis mm | accel ratio |", "|---|---|---|---|---|---|---|"]
    for win, tt in rep["tests_a"].items():
        for tag, r in tt.items():
            lines.append(f"| {win} | {tag}{'' if tag == 'wt1' else ' (reported only)'} | {r['complete']} | {r['pass']} | "
                         f"{f(r.get('d_pa22_mm'), True)} | {f(r.get('d_pelvis_mm'), True)} | "
                         f"{'' if r.get('accel_ratio') is None else format(r['accel_ratio'], '.2f')} |")
    lines += ["", f"## Rule (b): per-criterion medians over the runs (all {REPLICATES} needed)", "",
              "| window | runs wt1 / c3db | complete | pass | wt1 PA22 | c3db PA22 | d PA22 mm | wt1 pelvis | c3db pelvis | "
              "d pelvis mm | wt1 accel | c3db accel | accel ratio |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for win, tt in rep["tests_b"].items():
        r = tt["wt1"]
        mc, mk, n = r.get("wt1_median") or {}, r.get("c3db_median") or {}, r["runs"]
        lines.append(f"| {win} | {n['wt1']}/{n['need']} / {n['c3db']}/{n['need']} | {r['complete']} | {r['pass']} | "
                     f"{f(mc.get('pa22'))} | {f(mk.get('pa22'))} | {f(r.get('d_pa22_mm'), True)} | {f(mc.get('pelvis'))} | "
                     f"{f(mk.get('pelvis'))} | {f(r.get('d_pelvis_mm'), True)} | {f(mc.get('accel'))} | {f(mk.get('accel'))} | "
                     f"{'' if r.get('accel_ratio') is None else format(r['accel_ratio'], '.2f')} |")
    lines += ["", "(an incomplete row shows the medians over the runs there are; it is never judged)", "",
              "## Run-to-run spread per recipe (min - max (max - min) over the valid runs)", "",
              "| window | recipe | runs | PA22 | PA22 lead | PA22 follow | pelvis | accel | WT s lead | WT s follow |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for s in rep["spread"].values():
        lines.append(f"| {s['window']} | {s['recipe']} | {s['pa22']['n']} | {mm(s['pa22'])} | {mm(s['pa22_lead'])} | "
                     f"{mm(s['pa22_follow'])} | {mm(s['pelvis'])} | {mm(s['accel'])} | {mm(s['wt_s_lead'])} | "
                     f"{mm(s['wt_s_follow'])} |")
    if rep["context"]:
        lines += ["", "## Context (not part of the rule)", "", "fit B (mamma_mono06*) and the historical 3db_w05 run:", "",
                  _md_table(rep["context"], ["window", "name", "pa22", "pa22_lead", "pa22_follow", "pelvis", "accel", "rr",
                                             "limb"])]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.mono4d.wt_mamma", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prior")
    a.add_argument("--pod-out", type=Path, default=WT.POD_OUT, help="World Tracing pod outputs (default: the real pod_out)")
    a.add_argument("--windows", default=",".join(WINDOWS))
    a.add_argument("--tag", default=None, help="default s42 (real) / fake (the reference-mesh stand-ins)")
    a.add_argument("--no-ref", action="store_true", help="skip the diagnostic reference check")
    a.add_argument("--no-term", action="store_true", help="skip the diagnostic term check")
    a.add_argument("--outlier-mode", choices=OUTLIER_MODES, default=OUTLIER_MODE)
    a = sub.add_parser("configs")
    a.add_argument("--prior-tag", default=f"s{SEED}")
    a = sub.add_parser("job")
    a.add_argument("--prior-tag", default=f"s{SEED}")
    a.add_argument("--max-minutes", type=float, default=None,
                   help=f"default: {1 + len(ORDER)} fits x {FIT_EST_MIN:g} min + {JOB_SETUP_MIN:g} setup + {JOB_MARGIN_MIN:g} margin")
    a.add_argument("--fit-timeout", type=int, default=FIT_TIMEOUT_MIN)
    a = sub.add_parser("import")
    a.add_argument("--session")
    a.add_argument("--prior-tag", default=f"s{SEED}")
    a.add_argument("--no-score", action="store_true")
    sub.add_parser("decide")
    args = ap.parse_args(argv)
    if args.cmd == "prior":
        res = {w: build_prior(w, args.pod_out, args.tag, ref_diag=not args.no_ref, term=not args.no_term,
                              outlier_mode=args.outlier_mode)
               for w in args.windows.split(",")}
        print(json.dumps({w: {"npz": r["npz"], "fake": r["fake"], "bodies": {k: {kk: v[kk] for kk in (
            "frames_with_weight", "points_per_frame_median", "duplicate_share")} for k, v in r["bodies"].items()}}
            for w, r in res.items()}, indent=1))
    elif args.cmd == "configs":
        print(json.dumps(configs(args.prior_tag), indent=1))
    elif args.cmd == "job":
        print(job(args.prior_tag, args.max_minutes, args.fit_timeout))
    elif args.cmd == "import":
        print(json.dumps(import_fits(args.session, not args.no_score, args.prior_tag), indent=1, default=str))
    elif args.cmd == "decide":
        print(decide()["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
