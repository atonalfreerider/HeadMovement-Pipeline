r"""World Tracing 4D Gaussian splat ("wt_4dgs", 2026-12-20) and its evaluation in the appearance harness, as
pre-registered in docs/WORLD_TRACING.md section 2.3.

World Tracing (WT, World Labs, CC BY-NC-ND 4.0; mono4d/cand_worldtracing.py) gives, per phone-06 frame of a 4-s window and
per 504-grid pixel of its crop, up to L = 6 camera-space points along the pixel's ray (layer 0 visible, deeper layers the
successive hidden intersections). This module turns them into a per-frame 3D Gaussian splat in the WORLD frame and
renders it with ONE renderer (mono4d/splat_render.py, a PyTorch 3DGS rasteriser: gsplat does not compile here) at the
appearance benchmark's views, next to the methods already scored there.

BUILD (per variant, default A_couple_s42; `--pod-out` picks the real pod output or the "perfect WT" stand-in
pod_out_fake/ made from the reference meshes - same format, same commands):
    points      every valid WT point of every layer, moved to our camera (WTResult.phone_xyz: WT depth kept, re-cast on
                our ray of the same grid pixel) and to the world by phone 06's track (WTResult.world_xyz)
    padding     a point that is non-finite or nearer than MIN_Z_M = 0.1 m to phone 06 (a zero-filled layer) is invalid
                before anything else (counted "near_or_nonfinite"); after the merge, a point > 2.5 m behind its
                frame's median layer-0 depth is dropped too ("far_behind_layer0"; the couple is < ~2 m deep, so only a
                far-depth padding or the room can be there; a warning above 1 % of the points)
    duplicates  per pixel, a deeper layer within 1 cm (|dz|) of the last KEPT surface of that pixel, or of the pixel's
                previous valid layer (consecutive layers: a noisy repeat chain merges as a whole), is the same surface
                repeated (real WT may pad rays with fewer intersections by repeating the last one): dropped. Deeper
                layers in FRONT of the previous one are kept and counted ("inverted")
    flyers      a point with fewer than 3 other points of its frame within max(2 cm, 4 pixel footprints) is an
                isolated flyer (WT edge flyers between surfaces) and dropped; counted per frame
    size        one ISOTROPIC Gaussian per point, sigma = 0.65 x the pixel footprint p = z / f504 (metres per grid
                pixel at the point's depth, f504 = phone 06's focal length on the 504 grid). Why 0.65: neighbours of a
                layer are p apart; with opacity 0.95 a midpoint between two neighbours (0.77 sigma) gets 0.71 from each
                (0.91 composited) and the centre of four (1.09 sigma) 0.53 from each (0.95): a fronto-parallel layer
                tiles without holes from phone 06, while the blur (FWHM 1.5 p) stays near one pixel. Surfaces seen at
                grazing angles from phone 06 are sampled sparsely along the ray and show gaps from the side: that is
                WT's sampling, not hidden by a bigger kernel
    opacity     0.95 (stored as its logit in the PLY)
    role        layer 0: the SAM 2.1 role of its pixel (the variant's per-dancer alpha at 504 exactly as WT got them,
                input/<win>/alpha_{lead,follow}); a pixel in both masks is decided like a hidden point. Hidden layers:
                (1) the role of the nearest SMPL-X vertex of the one-phone fit's two meshes when within 6 cm (the same
                lookup that gives the canon colour; it labels a partner fully hidden behind the other dancer, which no
                mask can); (2) otherwise the pixel's role, switched to the other dancer when the point lies > 0.35 m
                behind the pixel's layer 0 AND the other dancer's mask is within 5 grid pixels (a partner just behind
                the edge). Single-dancer variants: every point is that dancer
    colour      layer 0 always from the input pixel: the FULL-RES phone-06 frame (not the 504 model input) box-filtered
                over one grid pixel and sampled bilinearly at the pixel's full-frame position (cand_worldtracing.
                grid_to_full). Hidden layers:
                  copy    the colour of the same pixel's layer 0 (what a 2.5D model would show)
                  canon   PRIMARY: per SMPL-X vertex of the one-phone CURRENT BEST fit (fit B + SAM 3D Body prior w 0.5,
                          work/larissa_kadu_38_mono06/mamma/fits/3db_w05/smplx; _mono06_w44 for window B) a colour
                          accumulated over the whole window from layer-0 points (each point -> the nearest vertex of its
                          own dancer's mesh within 4 cm; per frame the mean of the points per vertex; per vertex the
                          MEDIAN over frames; frames with ok=False skipped); a hidden point takes the colour of its
                          nearest vertex (both meshes, within 6 cm) when that vertex was ever seen, else falls back to
                          copy
    matching    WT's metric scale is kept for the splat ('raw', pre-registered). The point <-> mesh matching of canon
    gauge       and of the role rule (1) uses the scale s that puts the most layer-0 points within 4 cm of their own
                dancer's fit mesh (points scaled along phone 06's rays; s = 1 unless it matches more points), so a WT
                scale error does not silently turn canon into copy. The mesh is the ONE-PHONE fit's (no reference
                data): the gauge is not an oracle. s is reported; `--scale fit` also applies it to the splat geometry
                (method id suffix _sfit; post-result variant, see below). On the fake stand-in (reference geometry)
                s = 1.0075 with the first range (the stored fake builds), 1.0071 with the widened grid: the
                one-phone fit's own depth bias. Real A_couple_s42: s = 2.1905 (38 % of layer-0 points matched;
                0 at s = 1; half-maximum 2.05-2.35; the 8-phone oracle s* of wt_geometry is 2.1395).
                RANGE, widened after the first real result (2026-12-20; a post-result change of the search, not of
                any pre-registered rule): the first real WT output (A_couple_s42) is 2.14x too near (median depth
                1.75 m; the 8-phone oracle scale of wt_geometry is s* = 2.1395), far outside the first range 0.80-1.25,
                which leaves s = 1 with 0 layer-0 points matched (canon = copy, role rule 1 never applies). Now
                0.30-3.50: a LOG-spaced coarse
                grid (neighbours 1.5 % apart: a point at 3.5 m then lies <= 2.6 cm along its ray from the best grid
                scale, inside the 4 cm window) then 0.25 % log steps over +- one coarse step around the coarse best;
                the selection rule is unchanged (argmax of the matched fraction, s = 1 unless it matches more; a run
                of equal maxima - a saturated plateau - now resolves to its middle, not its low end). The
                gauge reports the coarse curve, its peak, the fraction at s = 1, the half-maximum width, what the first
                range (0.80-1.25, its 0.02 / 0.0025 linear grid) would have chosen, and at_edge = the coarse best on an
                end of the range (logged as a WARNING: the true scale may lie outside)
                `--scale fit` pre-scales every point along its ray BEFORE the metric thresholds (padding, duplicate
                merge 1 cm, far guard, flyers, footprint, role jump), so they are real centimetres there too; the gauge
                itself is always fitted on the unscaled points (the same s in the raw and the fit build)
    ok frames   phone-06 frames 917, 918, 951, 952 (ok = False in its track) are exported but flagged, skipped by the
                canon accumulation and never picked for a view
EXPORT: work/<take>/mono4d/worldtracing/4dgs/<variant>_<mode>/frame_<i:06d>.ply (3DGS PLY: x y z, f_dc_0..2 = (rgb -
0.5) / C0 with SH C0 = 0.28209479177387814, opacity logit, scale_0..2 log, rot_0..3 = identity wxyz; i = phone-06 frame
index), extras.npz (per point role 1 lead / 2 follow and layer, per-frame offsets) and manifest.json (times on the
reference clock, frames, counts, parameters, gauge, licence). Fake input -> 4dgs_fake/ (and method ids *_fake), so a
stand-in can never be mistaken for World Tracing. Licence: WT outputs are CC BY-NC-ND derived data: they stay in work/.

RENDER (method ids wt_4dgs_canon / wt_4dgs_copy; + _<variant> for a non-default variant, + _sfit, + _fake):
    views.json      the appearance benchmark's 18 views (6 instants x phones 03, 02, 06; each with its own photo time and
                    camera); the WT frame nearest in time (ok frames only) is rendered at the view's camera, native size
                    -> compare/renders/<method>/<view_id>.png (RGBA, straight alpha, transparent background),
                    roles/<view_id>.png (uint8 0 none / 1 lead / 2 follow = argmax of the rendered role features where
                    alpha > 0.5), manifest.json (schema dancecap.mono4d.appearance_compare.renders/1; per view dt, the
                    WT frame, seen_by_this: phone 06 is WT's input phone)
    views_ext.json  the EXTENDED held-out set (`views-ext`): phones 01, 04, 05, 07 at the same 6 instants (cameras from
                    mamma_dyn.load_tracks at the frame nearest each instant; real frames + SAM masks), same schema as
                    views.json (views.json is not modified) -> compare/renders_ext/<method>/...
LHM++ (`lhmpp`): the LHM++ avatars of the benchmark (compare/lhmpp/pod_out/gs/<role>_lhmpp_<1|8>phone_cano.ply: LHM++'s
    canonical A-pose, shaped by the reference betas[:10]; the pod exported NO skinning weights for them) are skinned here
    approximately (jl_splatav's rule: weights = inverse-distance blend of the 8 nearest A-posed SMPL-X vertices' LBS
    weights, all 55 joints kept; un-posed to the shaped zero pose; posed by plain LBS = LHM++'s own rule, SPLAT_AVATAR_
    FORMAT.md sections 7-8, with G_0 = [R_root | pelvis]) and rendered with splat_render. VALIDATION: posed with the
    pod's own pose parameters (compare/lhmpp/input/poses.json) at the 18 views and compared with the stored pod renders
    (compare/renders/lhmpp_1phone/*.png): PSNR inside the alpha (> 30 dB = equivalent for evaluation) and the posed
    centres against LHM++'s own posed scene (scene_lhmpp_1phone_tt_i1.ply). Then
        lhmpp_1phone_mono   the same 1-phone avatars posed by the ONE-PHONE current-best fit (3db_w05) at every view's
                            time (joint rotations + pelvis of the fit on the avatar's own skeleton) - the pre-registered
                            one-phone end-to-end comparator - at the 18 views and the extended views
        lhmpp_1phone / lhmpp_8phone at the extended views, posed by the 8-phone reference (oracle rows)
    Caveat: the avatars' SHAPE is the 8-phone reference's betas[:10] (LHM++ shape mode 'ref'); only a pod rebuild could
    give them the one-phone shape.
MESH METHODS at the extended views (`mesh-ext`): the current avatar and both hybrids through their own renderers
    (appearance_avatar_ags.AvatarRenderer, appearance_hybrid.make_renderer; the reference pose, as on views.json). AGS is
    not re-rendered (its renderer is gsplat + its own take's world and colour transforms).
SCORE (`score --spec views|views_ext`): appearance_compose's exact per-dancer metrics (dancer_splats.evaluate.
    _crop_scores: crop = real-mask box + 10 %, inside the real mask, render over black, *_cc after the least-squares colour
    fit; IoU / coverage of the rendered role vs the real mask) WITH LPIPS (AlexNet, lpips 0.1.4) computed locally for
    every method that has renders, the held-out status per method and view from appearance_compose.Ctx.status ->
    compare/wt_scores_<spec>.json/.md; `table` -> compare/wt_4dgs_scores.md/.json (held-out medians on both specs +
    the pre-registered decision inputs). The Jev defect gate (judge.PRESETS["real"], paid) is `jev`, run on purpose only
    (logs requests, input tokens and cost; compare/wt_jev.json).

    python -m dancecap.mono4d.wt_4dgs build  [--variant A_couple_s42] [--pod-out DIR] [--modes canon,copy] [--scale raw]
    python -m dancecap.mono4d.wt_4dgs views-ext                         # compare/views_ext.json
    python -m dancecap.mono4d.wt_4dgs render [--variant ..] [--pod-out DIR] [--modes ..] [--specs views,views_ext]
    python -m dancecap.mono4d.wt_4dgs lhmpp  [--steps validate,mono,ext]
    python -m dancecap.mono4d.wt_4dgs mesh-ext [--methods avatar,hybrid_mesh,hybrid_mesh_shell]
    python -m dancecap.mono4d.wt_4dgs score --spec views|views_ext [--methods ...]
    python -m dancecap.mono4d.wt_4dgs table
    python -m dancecap.mono4d.wt_4dgs sheet --spec views|views_ext          # compare/wt_4dgs_sheet_<spec>.jpg
    python -m dancecap.mono4d.wt_4dgs jev --methods wt_4dgs_canon,lhmpp_1phone_mono     # PAID (TypeSafe, cents)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from ..take import PACKAGE_ROOT
from . import cand_worldtracing as WT
from . import splat_render as SR

TAKE = WT.TAKE
WORK = WT.WORK
CMP = WORK / "mono4d" / "compare"
OUT_REAL = WT.OUT / "4dgs"
OUT_FAKE = WT.OUT / "4dgs_fake"
POD_OUT_FAKE = WT.OUT / "pod_out_fake"
LHM_DIR = WT.OUT / "lhmpp_local"
MONO_FITS = {"A": PACKAGE_ROOT / "work" / f"{TAKE}_mono06" / "mamma" / "fits" / "3db_w05" / "smplx",
             "B": PACKAGE_ROOT / "work" / f"{TAKE}_mono06_w44" / "mamma" / "fits" / "3db_w05" / "smplx"}
SCHEMA = "dancecap.mono4d.wt_4dgs/1"
RENDER_SCHEMA = "dancecap.mono4d.appearance_compare.renders/1"
DEFAULT_VARIANT = "A_couple_s42"
MODES = ("canon", "copy")
ROLES = ("lead", "follow")
ROLE_ID = {"lead": 1, "follow": 2}
K_SIGMA = 0.65
OPACITY = 0.95
DEDUP_M = 0.01
MIN_Z_M = 0.1                    # a WT point nearer than this to phone 06 (or non-finite) is padding, not a surface
FAR_BEHIND_M, FAR_WARN_FRAC = 2.5, 0.01    # points > 2.5 m behind the frame's median layer-0 depth: not a dancer
FLYER_MIN_NB, FLYER_R_MIN, FLYER_FOOT = 3, 0.02, 4.0
ROLE_JUMP_M, ROLE_ADJ_PX = 0.35, 5
CANON_R_ACC, CANON_R_HIDDEN = 0.04, 0.06
GAUGE_RANGE = (0.30, 3.50)       # widened after the first real result (s* = 2.14): see the module doc, matching gauge
GAUGE_COARSE_STEP = 0.015        # log-spaced coarse grid: neighbours 1.5 % apart
GAUGE_FINE_STEP = 0.0025         # fine: 0.25 % (log) steps over +- one coarse step around the coarse best
GAUGE_RANGE_V1 = (0.80, 1.25)    # the first (pre-result) range and its linear 0.02 / 0.0025 grid: reported as a diagnostic
EXT_CAMS = ("01", "04", "05", "07")
MAX_DT_S = 0.02                  # a view needs a WT frame within 20 ms (phone 06 is 30 fps: <= 16.7 ms when inside)
SPLAT_SETTINGS = {"renderer": "dancecap.mono4d.splat_render (PyTorch 3DGS forward, gsplat 'classic' conventions)",
                  "eps2d": SR.EPS2D, "near": SR.NEAR, "extent_sigma": SR.EXTENT, "alpha_max": SR.ALPHA_MAX,
                  "alpha_min": SR.ALPHA_MIN, "t_min": SR.T_MIN, "camera_model": "pinhole (the real phone's k1 ignored)",
                  "principal_point": "pixel centres at integers (CONTRACTS)",
                  "format": "RGBA PNG, straight alpha, transparent background"}
LICENCE = (WT.LICENCE + " The 4D splats, renders and scores derived from World Tracing outputs are CC BY-NC-ND derived "
           "data: they stay local (git-ignored work/), never shipped or committed.")


def log(msg: str) -> None:
    print(f"[wt_4dgs] {msg}", flush=True)


def _rel(p: Path) -> str:
    from .appearance_compare import _rel as rel
    return rel(Path(p))


def _md5(p: Path) -> str:
    import hashlib
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ naming


def is_fake(pod_out: Path) -> bool:
    """A pod_out folder holds the stand-in when its npz meta says so (checked on load); the folder name is a hint."""
    return Path(pod_out).resolve() == POD_OUT_FAKE.resolve() or "fake" in Path(pod_out).name


def tag(variant: str, mode: str, fake: bool, scale: str = "raw") -> str:
    return f"{variant}_{mode}" + ("_sfit" if scale == "fit" else "")


def method_id(mode: str, variant: str = DEFAULT_VARIANT, fake: bool = False, scale: str = "raw") -> str:
    m = f"wt_4dgs_{mode}"
    if variant != DEFAULT_VARIANT:
        m += f"_{variant}"
    if scale == "fit":
        m += "_sfit"
    return m + ("_fake" if fake else "")


def build_dir(variant: str, mode: str, fake: bool, scale: str = "raw") -> Path:
    return (OUT_FAKE if fake else OUT_REAL) / tag(variant, mode, fake, scale)


# ------------------------------------------------------------------------------------------------ build helpers


def dedup_layers(z: np.ndarray, valid: np.ndarray, tol: float = DEDUP_M) -> tuple[np.ndarray, dict]:
    """z, valid (L, H, W): drop a layer value within tol of the pixel's last KEPT surface OR of the pixel's previous
    valid layer (front to back). The second test (review 2026-12-20) makes a NOISY repeat chain (a padded ray whose
    repeats random-walk by a few mm per layer) merge as a whole instead of leaving a near-duplicate every time the walk
    drifts tol away from the kept surface; exact repeats merge either way.
    -> keep (L, H, W) bool, stats {merged per layer, inverted per layer}."""
    L = z.shape[0]
    keep = np.zeros_like(valid)
    keep[0] = valid[0]
    last = np.where(valid[0], z[0], np.nan)
    prev = last.copy()
    merged, inverted = [0] * L, [0] * L
    with np.errstate(invalid="ignore"):
        for l in range(1, L):
            v = valid[l]
            has = np.isfinite(last)
            near_last = np.abs(np.where(has, z[l] - last, np.inf)) < tol
            hp = np.isfinite(prev)
            near_prev = np.abs(np.where(hp, z[l] - prev, np.inf)) < tol
            dup = v & has & (near_last | near_prev)
            inv = v & has & ~dup & (z[l] < last)
            keep[l] = v & ~dup
            merged[l] = int(dup.sum())
            inverted[l] = int(inv.sum())
            last = np.where(keep[l], z[l], last)
            prev = np.where(v, z[l], prev)
    return keep, {"merged": merged, "inverted": inverted}


def padding_points(P: np.ndarray, min_z: float = MIN_Z_M) -> np.ndarray:
    """(M, 3) phone-06 camera points -> True where the point cannot be a surface: non-finite or z < min_z."""
    P = np.asarray(P)
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(P).all(1) | ~(P[:, 2] >= min_z)


def far_points(z: np.ndarray, layer: np.ndarray, behind: float = FAR_BEHIND_M) -> np.ndarray:
    """True where a point's camera depth is more than `behind` beyond the median depth of the frame's layer-0 points
    (none when the frame has no layer-0 point)."""
    z = np.asarray(z)
    l0 = np.asarray(layer) == 0
    if not l0.any():
        return np.zeros(len(z), bool)
    return z > np.median(z[l0]) + behind


def flyer_mask(P: np.ndarray, foot: np.ndarray, min_nb: int = FLYER_MIN_NB, r_min: float = FLYER_R_MIN,
               k_foot: float = FLYER_FOOT) -> np.ndarray:
    """True where a point has fewer than min_nb other points within max(r_min, k_foot * footprint)."""
    from scipy.spatial import cKDTree
    if len(P) == 0:
        return np.zeros(0, bool)
    tree = cKDTree(P)
    r = np.maximum(r_min, k_foot * foot)
    cnt = tree.query_ball_point(P, r, return_length=True) - 1
    return cnt < min_nb


def sample_full(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, s: float) -> np.ndarray:
    """img (H, W, 3) float -> colours at full-frame positions (pixel centres at integers): box filter of ~one grid
    pixel (s full-res pixels) then bilinear. cv2.blur anchors a k x k box at k // 2, so an EVEN box's output at x is
    centred on x - 0.5: it is sampled at x + 0.5 to stay centred on the requested position (review fix 2026-12-20;
    window A has s = 887 / 504 = 1.76 -> k = 2, which shifted every colour by half a full-res pixel up-left)."""
    k = int(round(s))
    src = cv2.blur(img, (k, k)) if k >= 2 else img
    off = 0.5 if (k >= 2 and k % 2 == 0) else 0.0
    n = len(xs)
    if n == 0:
        return np.zeros((0, 3), np.float32)
    w = 1024                                   # cv2.remap needs map sides < 32767: lay the points out as rows
    pad = (-n) % w
    mx = np.pad(np.asarray(xs, np.float32) + off, (0, pad)).reshape(-1, w)
    my = np.pad(np.asarray(ys, np.float32) + off, (0, pad)).reshape(-1, w)
    out = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, 3)[:n]


def role_map(win: str, frame: int, who: str) -> np.ndarray:
    """(504, 504) int8: 0 none, 1 lead, 2 follow, 3 both - from the per-dancer alpha WT's input was made with."""
    if who in ROLES:
        a = cv2.imread(str(WT.INPUT / win / f"alpha_{who}" / f"{frame:06d}.png"), cv2.IMREAD_GRAYSCALE) > 127
        return (a * ROLE_ID[who]).astype(np.int8)
    la = cv2.imread(str(WT.INPUT / win / "alpha_lead" / f"{frame:06d}.png"), cv2.IMREAD_GRAYSCALE)
    fo = cv2.imread(str(WT.INPUT / win / "alpha_follow" / f"{frame:06d}.png"), cv2.IMREAD_GRAYSCALE)
    if la is None or fo is None:
        raise FileNotFoundError(f"alpha_lead / alpha_follow of frame {frame} in {WT.INPUT / win}")
    la, fo = la > 127, fo > 127
    return (la.astype(np.int8) + 2 * fo.astype(np.int8)).astype(np.int8)


def mask_role_rule(pix_role: np.ndarray, z: np.ndarray, z0: np.ndarray, other_near: np.ndarray,
                   jump: float = ROLE_JUMP_M) -> np.ndarray:
    """Hidden points without a mesh vertex within reach: inherit the pixel's role (1 / 2; 0 or 3 -> 1), switched to the
    other dancer when > jump behind the pixel's layer 0 and the other dancer's mask is adjacent (other_near)."""
    r = np.where((pix_role == 1) | (pix_role == 2), pix_role, 1).astype(np.int8)
    sw = np.isfinite(z0) & ((z - z0) > jump) & other_near
    return np.where(sw, 3 - r, r).astype(np.int8)


def _trees(V: dict, n: int):
    from scipy.spatial import cKDTree
    return {r: cKDTree(V[r][n]) for r in V}


def gauge_grid(lo: float, hi: float, step: float) -> np.ndarray:
    """Log-spaced scales from lo to hi (both included), neighbours at most `step` (relative) apart."""
    n = int(math.ceil(math.log(hi / lo) / math.log1p(step) - 1e-9)) + 1
    return np.geomspace(lo, hi, max(n, 2))


def _argmax_mid(vals: np.ndarray) -> int:
    """Index of the maximum; on a run of equal maxima (a saturated plateau: every point within the 4 cm window over
    +- ~1 % of scale) the middle of the first run, not its low end (which would bias s low by up to ~1 %)."""
    i0 = int(np.argmax(vals))
    i1 = i0
    while i1 + 1 < len(vals) and vals[i1 + 1] == vals[i0]:
        i1 += 1
    return (i0 + i1) // 2


def _gauge_search(frac, lo: float, hi: float, log_grid: bool = True) -> dict:
    """The selection rule on [lo, hi]: argmax of frac over the coarse grid, then over a fine grid within one coarse
    step of the coarse best (ties: the middle of the plateau). log_grid False = the first version's linear 0.02 /
    0.0025 grid and its first-maximum tie rule (reproduces what the first range would have chosen)."""
    amax = _argmax_mid if log_grid else (lambda x: int(np.argmax(x)))
    if log_grid:
        grid = gauge_grid(lo, hi, GAUGE_COARSE_STEP)
    else:
        grid = np.arange(lo, hi + 1e-9, 0.02)
    sc = np.array([frac(s) for s in grid])
    i = amax(sc)
    b = float(grid[i])
    if log_grid:
        a, z = max(lo, b / (1 + GAUGE_COARSE_STEP)), min(hi, b * (1 + GAUGE_COARSE_STEP))
        fine = gauge_grid(a, z, GAUGE_FINE_STEP) if z > a else np.array([b])
    else:
        fine = np.arange(max(lo, b - 0.02), min(hi, b + 0.02) + 1e-9, 0.0025)
    sf = np.array([frac(s) for s in fine])
    j = amax(sf)
    if sc[i] > sf[j]:            # the fine grid need not contain the coarse best itself
        s_best, f_best = b, float(sc[i])
    else:
        s_best, f_best = float(fine[j]), float(sf[j])
    peak = float(sc.max())
    # at_edge: the coarse best is an end of the range while something matches there (the true scale may lie outside)
    at_edge = bool(peak > 0 and i in (0, len(grid) - 1))
    half = None
    if peak > 0:
        k0 = k1 = i
        while k0 > 0 and sc[k0 - 1] >= 0.5 * peak:
            k0 -= 1
        while k1 < len(grid) - 1 and sc[k1 + 1] >= 0.5 * peak:
            k1 += 1
        half = [round(float(grid[k0]), 4), round(float(grid[k1]), 4)]
    return {"grid": grid, "curve": sc, "s": s_best, "frac": f_best, "coarse_best": b, "at_edge": at_edge,
            "half_max": half}


def fit_gauge(frames: list[dict], V: dict, R: np.ndarray, tv: np.ndarray, every: int = 8, per_frame: int = 4000,
              seed: int = 0, srange: tuple[float, float] = GAUGE_RANGE) -> dict:
    """Scale s along phone 06's rays maximising the fraction of layer-0 points within CANON_R_ACC of their own
    dancer's fit mesh: log-spaced coarse grid over srange (GAUGE_COARSE_STEP), then GAUGE_FINE_STEP around the best;
    s = 1 unless it matches more points. Also reports the coarse curve, its peak, the fraction at 1, the half-maximum
    interval, at_edge (WARNING logged by build) and what the first range GAUGE_RANGE_V1 (linear grid) would choose."""
    rng = np.random.default_rng(seed)
    samp = []
    for n, f in enumerate(frames):
        if f is None or n % every or not f["ok"]:
            continue
        sel = np.nonzero((f["layer"] == 0) & ((f["role0"] == 1) | (f["role0"] == 2)))[0]
        if len(sel) == 0:
            continue
        sel = rng.choice(sel, min(per_frame, len(sel)), replace=False)
        samp.append((n, f["P_ph"][sel].astype(np.float64), f["role0"][sel]))
    if not samp:
        return {"s": 1.0, "frac_at_1": None, "frac_at_s": None, "at_edge": False, "range": list(srange),
                "note": "no layer-0 points to match"}
    trees = {n: _trees(V, n) for n, _, _ in samp}

    def frac(s: float) -> float:
        hit = tot = 0
        for n, P, rr in samp:
            X = (s * P - tv[n]) @ R[n]          # world = R^T (x - t)
            for rid, r in ((1, "lead"), (2, "follow")):
                if r not in trees[n]:
                    continue
                m = rr == rid
                if m.any():
                    d, _ = trees[n][r].query(X[m], k=1, distance_upper_bound=CANON_R_ACC)
                    hit += int(np.isfinite(d).sum())
                    tot += int(m.sum())
        return hit / max(tot, 1)

    def pick(res: dict, f1: float) -> tuple[float, float]:
        return (1.0, f1) if res["frac"] <= f1 + 1e-9 else (res["s"], res["frac"])

    f1 = frac(1.0)
    mres = _gauge_search(frac, srange[0], srange[1], log_grid=True)
    s, fs = pick(mres, f1)
    v1 = _gauge_search(frac, GAUGE_RANGE_V1[0], GAUGE_RANGE_V1[1], log_grid=False)
    s1, fs1 = pick(v1, f1)
    return {"s": round(s, 4), "frac_at_1": round(f1, 4), "frac_at_s": round(fs, 4),
            "peak": {"s": round(mres["s"], 4), "frac": round(mres["frac"], 4),
                     "coarse_best": round(mres["coarse_best"], 4)},
            "at_edge": mres["at_edge"], "half_max_interval": mres["half_max"],
            "frames_used": len(samp), "points_used": int(sum(len(P) for _, P, _ in samp)), "range": list(srange),
            "grid": {"coarse": f"log, {GAUGE_COARSE_STEP:g} relative, {len(mres['grid'])} scales",
                     "fine": f"log, {GAUGE_FINE_STEP:g} relative, +- one coarse step"},
            "first_range_diagnostic": {"range": list(GAUGE_RANGE_V1), "grid": "linear 0.02 then 0.0025",
                                       "s": round(s1, 4), "frac_at_s": round(fs1, 4),
                                       "coarse_best": round(v1["coarse_best"], 4), "at_edge": v1["at_edge"]},
            "curve": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(mres["grid"], mres["curve"])]}


def gauge_summary(g: dict) -> str:
    """One log line of a gauge (no curve)."""
    if g.get("frac_at_s") is None:
        return f"s {g['s']} ({g.get('note')})"
    v1 = g.get("first_range_diagnostic") or {}
    return (f"s {g['s']} (matched {g['frac_at_s']}, at s = 1 {g['frac_at_1']}; peak {g['peak']}; half-max "
            f"{g['half_max_interval']}; range {g['range']}, at_edge {g['at_edge']}; first range {v1.get('range')} "
            f"would give s {v1.get('s')} matched {v1.get('frac_at_s')})")


# ------------------------------------------------------------------------------------------------ build


def build(variant: str = DEFAULT_VARIANT, pod_out: Path = WT.POD_OUT, modes=MODES, fit_dir: Path | None = None,
          scale: str = "raw", export_ply: bool = True) -> dict:
    t0 = time.time()
    from .. import mamma_dyn as md
    from . import wt_reference as WR
    from scipy.spatial import cKDTree
    if not (Path(pod_out) / f"wt_{variant}.npz").exists():
        raise SystemExit(f"no World Tracing output {_rel(Path(pod_out) / f'wt_{variant}.npz')} (the pod job writes it; "
                         f"`--pod-out {_rel(WT.OUT / 'pod_out_fake')}` builds the reference stand-in)")
    r = WT.load(variant, pod_out=Path(pod_out), with_rgb=False)
    fake = bool(r.meta.get("fake")) or is_fake(pod_out)
    win, who = r.win, r.who
    prep = r.meta["prep"]
    crop = prep["crop"]
    N, L, H, W = r.mask.shape
    fit_dir = Path(fit_dir) if fit_dir else MONO_FITS[win]
    log(f"{variant}: {N} frames x {L} layers, {len(r.xyz)} points, fake={fake}, fit {fit_dir}")
    P_ph_all = r.phone_xyz()
    nn, ll, vv, uu = r.pixel_uv()
    offs = np.searchsorted(nn, np.arange(N + 1))
    tr = md.load_tracks(WORK, cams=[WT.CAM])[WT.CAM]
    f504 = r.K504[:, 0, 0]
    use_roles = list(ROLES) if who == "couple" else [who]
    V = WR.role_verts(fit_dir, r.t_ref)
    V = {k: V[k] for k in use_roles}
    log(f"fit meshes {list(V)} at {N} times ({time.time() - t0:.0f} s)")

    # ---- pass 1: per frame geometry, dedup, flyers, layer-0 roles and colours (points pre-scaled by s_pre along
    # phone 06's rays; 1 = WT's metric scale)
    s_full = crop["side"] / crop["size"]

    def geometry_pass(s_pre: float) -> tuple[list, dict]:
        frames: list[dict | None] = []
        dd_stats = {"merged": np.zeros(L, int), "inverted": np.zeros(L, int), "flyers": 0, "near_or_nonfinite": 0,
                    "far_behind_layer0": 0, "points_in": int(len(r.xyz))}
        for n in range(N):
            sl = slice(offs[n], offs[n + 1])
            l, v, u = ll[sl], vv[sl], uu[sl]
            P = s_pre * P_ph_all[sl].astype(np.float64)
            if len(P) == 0:
                frames.append(None)
                continue
            # padding guard (review 2026-12-20): a point that is not finite or not in front of phone 06 by MIN_Z_M is
            # not a surface (e.g. zero-filled layers): invalid BEFORE the duplicate merge, so it cannot become a
            # pixel's "last kept surface" either
            bad = padding_points(P)
            valid_n = r.mask[n]
            if bad.any():
                valid_n = valid_n.copy()
                valid_n[l[bad], v[bad], u[bad]] = False
                dd_stats["near_or_nonfinite"] += int(bad.sum())
            zd = np.full((L, H, W), np.nan, np.float32)
            zd[l[~bad], v[~bad], u[~bad]] = P[~bad, 2]
            keep_d, st = dedup_layers(zd, valid_n)
            dd_stats["merged"] += st["merged"]
            dd_stats["inverted"] += st["inverted"]
            k = keep_d[l, v, u]
            l, v, u, P = l[k], v[k], u[k], P[k]
            # far guard (review 2026-12-20): the couple is < ~2 m deep, so a point > FAR_BEHIND_M behind the frame's
            # median layer-0 depth is no dancer surface - a far-depth padding of missing layers (or the room) would
            # pass both the merge and the flyer test (checked on a padded stand-in) and become metre-sized Gaussians:
            # dropped + counted
            far = far_points(P[:, 2], l)
            if far.any():
                dd_stats["far_behind_layer0"] += int(far.sum())
                l, v, u, P = l[~far], v[~far], u[~far], P[~far]
            foot = P[:, 2] / f504[n]
            Xw = (P - r.tvec[n]) @ r.R[n]
            fly = flyer_mask(Xw, foot)
            dd_stats["flyers"] += int(fly.sum())
            l, v, u, P, foot = l[~fly], v[~fly], u[~fly], P[~fly], foot[~fly]
            frame = int(r.frames[n])
            rm = role_map(win, frame, who)
            img = cv2.imread(str(tr.files[frame]), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(tr.files[frame])
            img = img[:, :, ::-1].astype(np.float32) / 255.0
            xs, ys = WT.grid_to_full(u.astype(np.float64), v.astype(np.float64), crop)
            col = sample_full(img, xs, ys, s_full)
            z0 = zd[0][v, u]
            other = np.zeros((H, W), bool)
            if who == "couple":
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ROLE_ADJ_PX + 1, 2 * ROLE_ADJ_PX + 1))
                near = {rid: cv2.dilate(((rm == rid) | (rm == 3)).astype(np.uint8), ker) > 0 for rid in (1, 2)}
                pr = rm[v, u]
                other = np.where(pr == 2, near[1][v, u], near[2][v, u])
            frames.append({"n": n, "frame": frame, "ok": bool(r.ok[n]), "layer": l.astype(np.uint8), "v": v,
                           "u": u, "P_ph": P.astype(np.float32), "foot": foot.astype(np.float32), "z0": z0,
                           "role0": rm[v, u], "other_near": other if who == "couple" else np.zeros(len(v), bool),
                           "copy": col.astype(np.float32)})
            if n % 20 == 0:
                log(f"frame {n + 1}/{N} (phone-06 {frame}, points x {s_pre:g}): {len(P)} points kept "
                    f"({time.time() - t0:.0f} s)")

        if dd_stats["far_behind_layer0"] > FAR_WARN_FRAC * max(dd_stats["points_in"], 1):
            log(f"WARNING: {dd_stats['far_behind_layer0']} of {dd_stats['points_in']} points were > {FAR_BEHIND_M} m "
                f"behind their frame's median layer-0 depth (dropped): World Tracing seems to pad missing layers with "
                f"a far depth - check the per-layer depths before trusting the build")
        return frames, dd_stats

    # ---- matching gauge (canon + role rule 1); geometry scale
    frames, dd_stats = geometry_pass(1.0)
    gauge = fit_gauge(frames, V, r.R, r.tvec)          # always on the unscaled points: the same s for raw and fit
    s_match = gauge["s"]
    log(f"matching gauge {gauge_summary(gauge)}")
    if gauge.get("at_edge"):
        log(f"WARNING: the matching gauge's best scale {gauge['peak']['coarse_best']} is on the edge of its range "
            f"{gauge['range']}: the true scale may lie outside - canon colours, role rule (1) and --scale fit are not "
            f"trustworthy")
    if scale == "fit":
        # post-result variant: the geometry takes s BEFORE the metric thresholds (dedup / far guard / flyers /
        # footprint / role jump in real centimetres); the points are then already at the matching scale
        frames = None
        frames, dd_stats = geometry_pass(s_match)
        s_geom = s_match
    else:
        s_geom = 1.0
    s_rel = s_match / s_geom           # matching scale relative to the stored (possibly pre-scaled) points
    log(f"geometry scale {s_geom} (points pre-scaled before the thresholds: {scale == 'fit'})")

    # ---- canon: per-vertex colours from layer-0 points (own dancer's mesh, 4 cm), median over frames
    nv = {rk: V[rk].shape[1] for rk in V}
    acc = {rk: np.full((N, nv[rk], 3), np.nan, np.float32) for rk in V}
    canon_stats = {"layer0_points": 0, "layer0_matched": 0}
    for f in frames:
        if f is None or not f["ok"]:
            continue
        n = f["n"]
        Xm = (s_rel * f["P_ph"].astype(np.float64) - r.tvec[n]) @ r.R[n]
        tr_n = _trees(V, n)
        l0 = f["layer"] == 0
        for rk in V:
            rid = ROLE_ID[rk]
            sel = np.nonzero(l0 & ((f["role0"] == rid) if who == "couple" else True))[0]
            canon_stats["layer0_points"] += len(sel)
            if not len(sel):
                continue
            d, vi = tr_n[rk].query(Xm[sel], k=1, distance_upper_bound=CANON_R_ACC)
            ok = np.isfinite(d)
            canon_stats["layer0_matched"] += int(ok.sum())
            if not ok.any():
                continue
            vi, cc = vi[ok], f["copy"][sel[ok]]
            cnt = np.bincount(vi, minlength=nv[rk])
            sums = np.stack([np.bincount(vi, cc[:, c], minlength=nv[rk]) for c in range(3)], 1)
            seen = cnt > 0
            acc[rk][n, seen] = (sums[seen] / cnt[seen, None]).astype(np.float32)
    canon_col, canon_seen = {}, {}
    for rk in V:
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                canon_col[rk] = np.nanmedian(acc[rk], axis=0)
        canon_seen[rk] = np.isfinite(acc[rk][..., 0]).sum(0)
    canon_stats.update({f"{rk}_vertices_seen": int((canon_seen[rk] > 0).sum()) for rk in V})
    canon_stats.update({f"{rk}_vertices": int(nv[rk]) for rk in V})

    # ---- pass 2: roles and colours of every point; per-frame arrays
    role_stats = {"layer0_lead": 0, "layer0_follow": 0, "layer0_ambiguous": 0, "hidden_mesh_rule": 0,
                  "hidden_mask_rule": 0, "hidden_switched_by_mask_rule": 0}
    col_stats = {"hidden": 0, "hidden_canon": 0, "hidden_copy_fallback": 0}
    out_frames = []
    for f in frames:
        if f is None:
            out_frames.append(None)
            continue
        n = f["n"]
        Xm = (s_rel * f["P_ph"].astype(np.float64) - r.tvec[n]) @ r.R[n]
        Xg = (f["P_ph"].astype(np.float64) - r.tvec[n]) @ r.R[n]     # already x s_geom
        layer = f["layer"]
        role = np.zeros(len(layer), np.int8)
        canon = f["copy"].copy()
        if who == "couple":
            tr_n = _trees(V, n)
            l0 = layer == 0
            pr = f["role0"]
            clear0 = l0 & ((pr == 1) | (pr == 2))
            role[clear0] = pr[clear0]
            role_stats["layer0_lead"] += int((clear0 & (pr == 1)).sum())
            role_stats["layer0_follow"] += int((clear0 & (pr == 2)).sum())
            need = np.nonzero(~clear0)[0]           # hidden points + ambiguous layer-0 points
            role_stats["layer0_ambiguous"] += int((l0 & ~clear0).sum())
            if len(need):
                best_d = np.full(len(need), np.inf)
                best_r = np.zeros(len(need), np.int8)
                best_v = np.zeros(len(need), np.int64)
                for rk in V:
                    d, vi = tr_n[rk].query(Xm[need], k=1, distance_upper_bound=CANON_R_HIDDEN)
                    b = d < best_d
                    best_d[b], best_r[b], best_v[b] = d[b], ROLE_ID[rk], vi[b]
                hit = np.isfinite(best_d)
                role[need[hit]] = best_r[hit]
                mr = mask_role_rule(pr[need[~hit]], f["P_ph"][need[~hit], 2], f["z0"][need[~hit]],
                                    f["other_near"][need[~hit]])
                role[need[~hit]] = mr
                hid = layer[need] > 0
                role_stats["hidden_mesh_rule"] += int((hit & hid).sum())
                role_stats["hidden_mask_rule"] += int((~hit & hid).sum())
                inh = np.where((pr[need[~hit]] == 1) | (pr[need[~hit]] == 2), pr[need[~hit]], 1)
                role_stats["hidden_switched_by_mask_rule"] += int(((mr != inh) & hid[~hit]).sum())
                # canon colour of hidden points
                hv = hid & hit
                for rk in V:
                    rid = ROLE_ID[rk]
                    m = hv & (best_r == rid)
                    if not m.any():
                        continue
                    vi = best_v[m]
                    ok = canon_seen[rk][vi] > 0
                    idx = need[m][ok]
                    canon[idx] = canon_col[rk][vi[ok]]
                    col_stats["hidden_canon"] += int(ok.sum())
        else:
            rk = who
            role[:] = ROLE_ID[rk]
            hid = np.nonzero(layer > 0)[0]
            if len(hid):
                tr_n = _trees(V, n)
                d, vi = tr_n[rk].query(Xm[hid], k=1, distance_upper_bound=CANON_R_HIDDEN)
                ok = np.isfinite(d)
                ok[ok] = canon_seen[rk][vi[ok]] > 0
                canon[hid[ok]] = canon_col[rk][vi[ok]]
                col_stats["hidden_canon"] += int(ok.sum())
        nh = int((layer > 0).sum())
        col_stats["hidden"] += nh
        sigma = K_SIGMA * f["foot"]          # footprint of the (pre-scaled) depth
        out_frames.append({"frame": f["frame"], "ok": f["ok"], "xyz": Xg.astype(np.float32), "sigma": sigma,
                           "role": role, "layer": layer, "copy": f["copy"], "canon": canon})
    col_stats["hidden_copy_fallback"] = col_stats["hidden"] - col_stats["hidden_canon"]

    # ---- export
    t_exp = time.time()
    counts = [0 if f is None else int(len(f["xyz"])) for f in out_frames]
    per_layer = np.zeros(L, int)
    for f in out_frames:
        if f is not None:
            per_layer += np.bincount(f["layer"], minlength=L)
    base = {"schema": SCHEMA, "take": TAKE, "cam": WT.CAM, "variant": variant, "window": WT.WINDOWS[win],
            "who": who, "seed": r.seed, "fake": fake, "pod_out": _rel(Path(pod_out)),
            "pod_meta": {k: v for k, v in r.meta.items() if k != "prep"},
            "frames": [int(x) for x in r.frames], "t_ref": [round(float(x), 6) for x in r.t_ref],
            "ok": [bool(x) for x in r.ok], "points_per_frame": counts,
            "points_per_layer_total": per_layer.tolist(), "fit_dir": _rel(fit_dir),
            "params": {"k_sigma": K_SIGMA, "opacity": OPACITY, "dedup_m": DEDUP_M, "min_z_m": MIN_Z_M,
                       "far_behind_layer0_m": FAR_BEHIND_M,
                       "flyer": {"min_neighbours": FLYER_MIN_NB, "r_min_m": FLYER_R_MIN, "k_footprint": FLYER_FOOT},
                       "role_rule": {"mesh_radius_m": CANON_R_HIDDEN, "jump_m": ROLE_JUMP_M, "adjacent_px": ROLE_ADJ_PX},
                       "canon": {"accumulate_radius_m": CANON_R_ACC, "hidden_radius_m": CANON_R_HIDDEN,
                                 "per_vertex": "median over frames of the per-frame mean"},
                       "scale": scale, "geometry_scale": s_geom,
                       "geometry_prescaled_before_thresholds": scale == "fit"},
            "gauge": gauge, "dedup": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in dd_stats.items()},
            "roles": role_stats, "canon_stats": canon_stats, "colour_stats": col_stats,
            "sigma_mm_median": round(float(np.median(np.concatenate([f["sigma"] for f in out_frames if f is not None])))
                                     * 1e3, 2),
            "ply": "frame_<i:06d>.ply, i = phone-06 frame index; standard 3DGS PLY (x y z, f_dc_0..2, opacity logit, "
                   "scale_0..2 log, rot_0..3 identity wxyz), colour = 0.5 + C0 f_dc, C0 = 0.28209479177387814",
            "extras": "extras.npz: role (1 lead / 2 follow), layer (WT layer index), offsets (per-frame start)",
            "licence": LICENCE, "code": "dancecap/dancecap/mono4d/wt_4dgs.py"}
    res = {}
    for mode in modes:
        d = build_dir(variant, mode, fake, scale)
        d.mkdir(parents=True, exist_ok=True)
        if export_ply:
            for f in out_frames:
                if f is None:
                    continue
                SR.write_ply(d / f"frame_{f['frame']:06d}.ply", f["xyz"], f[mode], np.full(len(f["xyz"]), OPACITY),
                             f["sigma"])
        offs_out = np.cumsum([0] + counts)
        np.savez_compressed(d / "extras.npz", offsets=offs_out, frames=np.asarray(r.frames),
                            role=np.concatenate([f["role"] for f in out_frames if f is not None]),
                            layer=np.concatenate([f["layer"] for f in out_frames if f is not None]))
        man = {**base, "mode": mode, "method_id": method_id(mode, variant, fake, scale),
               "colour": ("layer 0 from the full-res input pixel; hidden layers from the per-vertex colours accumulated "
                          "on the one-phone fit (fallback: copy)" if mode == "canon" else
                          "every layer takes its pixel's layer-0 colour (full-res input pixel)"),
               "seconds": {"total": round(time.time() - t0, 1), "export": round(time.time() - t_exp, 1)}}
        (d / "manifest.json").write_text(json.dumps(man, indent=1), newline="\n")
        res[mode] = {"dir": _rel(d), "points_total": int(sum(counts))}
        log(f"{mode}: {d} ({sum(counts)} Gaussians over {sum(c > 0 for c in counts)} frames)")
    log(f"build done in {time.time() - t0:.0f} s: roles {role_stats}; colours {col_stats}; dedup {base['dedup']}")
    return {"variant": variant, "fake": fake, "gauge": gauge, "out": res, "roles": role_stats, "colours": col_stats,
            "canon": canon_stats, "dedup": base["dedup"], "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------ loading a build


class Splat4D:
    """A built per-frame splat sequence (PLY folder + extras + manifest)."""

    def __init__(self, d: Path):
        self.dir = Path(d)
        self.man = json.loads((self.dir / "manifest.json").read_text())
        with np.load(self.dir / "extras.npz") as z:
            self.offsets, self.role, self.layer = z["offsets"], z["role"], z["layer"]
            self.ex_frames = z["frames"]
        self.frames = np.asarray(self.man["frames"])
        self.t = np.asarray(self.man["t_ref"])
        self.ok = np.asarray(self.man["ok"], bool)
        self.counts = np.asarray(self.man["points_per_frame"])

    def nearest(self, t: float) -> tuple[int, float]:
        """Index of the ok frame (with points) nearest to t, and dt = t_frame - t (s)."""
        cand = np.nonzero(self.ok & (self.counts > 0))[0]
        n = int(cand[np.argmin(np.abs(self.t[cand] - t))])
        return n, float(self.t[n] - t)

    def frame(self, n: int) -> dict:
        g = SR.read_ply(self.dir / f"frame_{int(self.frames[n]):06d}.ply")
        a, b = int(self.offsets[n]), int(self.offsets[n + 1])
        if b - a != len(g["means"]):
            raise ValueError(f"{self.dir}: extras count {b - a} != PLY count {len(g['means'])} for frame {self.frames[n]}")
        return {"means": g["means"], "rgb": g["rgb"], "opacity": g["opacity"], "sigma": g["scales"][:, 0],
                "role": self.role[a:b], "layer": self.layer[a:b]}


# ------------------------------------------------------------------------------------------------ views / specs


def spec_path(spec: str) -> Path:
    return CMP / ("views.json" if spec == "views" else "views_ext.json")


def render_root(spec: str) -> Path:
    return CMP / ("renders" if spec == "views" else "renders_ext")


def load_spec(spec: str) -> dict:
    return json.loads(spec_path(spec).read_text())


def build_ext_views(cams=EXT_CAMS, other: str = "larissa_kadu") -> Path:
    """views_ext.json: phones `cams` at views.json's 6 instants, same schema as views.json real_views (lk = None)."""
    from .. import mamma_dyn as md
    from .appearance_compare import (PID, SCHEMA as SPEC_SCHEMA, Fit, _cam_rec, frames_meta, mask_stats,
                                     nearest_frame, seen_by, seen_by_index)
    base = load_spec("views")
    tracks = md.load_tracks(WORK, cams=list(cams))
    fits = {r: Fit(WORK / "smplx" / f"{r}.npz") for r in ROLES}
    idx = seen_by_index(TAKE, other)
    refs = json.loads((CMP / "lhmpp" / "input" / "refs.json").read_text())
    real = []
    for x in base["instants"]:
        for c in cams:
            tr = tracks[c]
            i = nearest_frame(tr, x["t"])
            st = mask_stats(WORK, tr, i, fits, float(tr.t[i]))
            fm = frames_meta(WORK, c)
            rec = {"id": f"{x['id']}_c{c}", "instant": x["id"], "cam": c, "kind": "ext_heldout", "frame": int(i),
                   "file": _rel(Path(tr.files[i])), "t": round(float(tr.t[i]), 5),
                   "t_raw": round(float(fm["frames"][i]["t"]), 5), "dt_ms": round(1e3 * (tr.t[i] - x["t"]), 1),
                   "ok": bool(tr.ok[i]), **_cam_rec(tr.K[i], tr.R[i], tr.tvec[i], tr.width, tr.height, tr.k1[i]),
                   "crop": st["crop"], "union_box": st["union_box"],
                   "masks": {r: _rel(WORK / "dancers" / c / "masks" / f"mask_{i:04d}_{PID[r]}.png") for r in ROLES},
                   "mask_stats": st["roles"], "both_well": st["both_well"], "seen_by": seen_by(idx, c, i, None),
                   "lk": None, "lhmpp_seen_by_this": {v: lhmpp_seen(refs, v, c, int(i), float(tr.t[i]))
                                                      for v in ("lhmpp_1phone", "lhmpp_8phone")}}
            real.append(rec)
    out = {"schema": SPEC_SCHEMA, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "take": TAKE,
           "code": "dancecap/dancecap/mono4d/wt_4dgs.py views-ext",
           "goal": "extended held-out set for the World Tracing 4DGS benchmark (WORLD_TRACING.md 2.3): phones "
                   f"{', '.join(cams)} at views.json's 6 instants; views.json is unchanged",
           "conventions": base["conventions"], "reference_fit": base.get("reference_fit"),
           "base_spec": {"file": _rel(spec_path("views")), "created": base.get("created")},
           "instants": base["instants"], "phones": {c: base["phones"].get(c) for c in cams}, "real_views": real,
           "notes": ["frame = the phone's canonical frame nearest each instant (mamma_dyn.load_tracks, sync-corrected "
                     "clock); t = that frame's reference time (the time to pose the bodies at)",
                     "seen_by: appearance_compare.seen_by (lk = None: AGS's cross-take frame is not mapped; AGS is not "
                     "rendered on this set)",
                     "lhmpp_seen_by_this: the LHM++ variants' input crops (compare/lhmpp/input/refs.json) on this phone"]}
    p = spec_path("views_ext")
    p.write_text(json.dumps(out, indent=1), newline="\n")
    bad = [v["id"] for v in real if not v["ok"]]
    log(f"wrote {p}: {len(real)} views ({', '.join(cams)} x {len(base['instants'])}); not-ok frames {bad}; "
        f"both dancers well in {sum(v['both_well'] for v in real)}")
    return p


def lhmpp_seen(refs: dict, variant: str, cam: str, i: int, t: float) -> dict:
    """seen_by_this of an LHM++ variant for (cam, frame), in the stored manifests' format."""
    ex, near = [], None
    for role in ROLES:
        for f in refs.get(variant, {}).get(role, {}).get("frames", []):
            if f["cam"] != cam:
                continue
            if int(f["i"]) == i:
                ex.append(role)
            dt = abs(float(f["t"]) - t)
            near = dt if near is None else min(near, dt)
    return {"phone_used": near is not None, "exact_frame_input_for": ex,
            "nearest_input_frame_same_phone_s": None if near is None else round(near, 3)}


def wt_seen(view: dict, frames: np.ndarray) -> dict:
    """seen_by_this of a WT method (input phone 06; an exact input frame when the view's frame is in the window)."""
    on = view["cam"] == WT.CAM
    return {"phone_used": on, "exact_frame_input_for": (["wt_window"] if on and int(view["frame"]) in set(frames.tolist())
                                                        else []),
            "nearest_input_frame_same_phone_s": (0.0 if on and int(view["frame"]) in set(frames.tolist()) else None)}


# ------------------------------------------------------------------------------------------------ render output


def write_role_png(path: Path, roles: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), roles.astype(np.uint8))


def write_lhm_role_png(path: Path, feat: np.ndarray, alpha: np.ndarray) -> None:
    """LHM++ role convention (compose Ctx.role_masks): R lead weight, G follow weight, B alpha, 0-255."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = np.stack([alpha, feat[..., 1], feat[..., 0]], -1)          # BGR
    cv2.imwrite(str(path), np.round(np.clip(im, 0, 1) * 255).astype(np.uint8))


def roles_from_features(feat: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return np.where(alpha > 0.5, 1 + feat.argmax(-1), 0).astype(np.uint8)


def placement(alpha: np.ndarray, roles: np.ndarray, view: dict) -> dict | None:
    from .appearance_compare import read_mask
    H, W = alpha.shape
    ms = {r: read_mask(WORK, view["cam"], int(view["frame"]), r, (H, W)) for r in ROLES}
    if any(m is None for m in ms.values()):
        return None
    iou = lambda a, b: round(float((a & b).sum() / max((a | b).sum(), 1)), 3)  # noqa: E731
    al = alpha > 0.5
    return {"iou_union": iou(al, ms["lead"] | ms["follow"]), "iou_lead": iou(roles == 1, ms["lead"]),
            "iou_follow": iou(roles == 2, ms["follow"]), "mask_px": int((ms["lead"] | ms["follow"]).sum()),
            "render_px": int(al.sum())}


def _gpu_lock(label: str):
    import contextlib
    try:
        import torch
        if torch.cuda.is_available():
            from ..gpu import exclusive
            return exclusive(label)
    except Exception:  # noqa: BLE001
        pass
    return contextlib.nullcontext()


def render_wt(variant: str = DEFAULT_VARIANT, pod_out: Path = WT.POD_OUT, modes=MODES, specs=("views", "views_ext"),
              scale: str = "raw", device: str | None = None) -> dict:
    """Render a built WT splat sequence at every real view of the given specs (nearest ok frame in time)."""
    fake = is_fake(pod_out)
    res = {}
    with _gpu_lock("wt_4dgs render"):
        for mode in modes:
            d = build_dir(variant, mode, fake, scale)
            if not (d / "manifest.json").exists():
                raise SystemExit(f"{d} has no build: run `wt_4dgs build --variant {variant} --pod-out {pod_out}` first")
            S4 = Splat4D(d)
            fake = bool(S4.man.get("fake"))
            m = method_id(mode, variant, fake, scale)
            for spec in specs:
                sp = load_spec(spec)
                out = render_root(spec) / m
                out.mkdir(parents=True, exist_ok=True)
                files, views, t0 = [], {}, time.time()
                cache: dict = {}
                skipped = []
                for v in sp["real_views"]:
                    n, dt = S4.nearest(float(v["t"]))
                    if abs(dt) > MAX_DT_S:          # e.g. a window-B build has no frame at the spec's instants
                        skipped.append({"id": v["id"], "dt_ms": round(1e3 * dt, 1)})
                        # a render left by an earlier run would be scored as this build's (score reads every PNG)
                        for p in (out / f"{v['id']}.png", out / "roles" / f"{v['id']}.png"):
                            p.unlink(missing_ok=True)
                        continue
                    if n not in cache:
                        cache.clear()
                        cache[n] = S4.frame(n)
                    g = cache[n]
                    feat = np.eye(2, dtype=np.float32)[np.clip(g["role"].astype(int) - 1, 0, 1)]
                    rr = SR.render(g["means"], g["rgb"], g["opacity"], np.asarray(v["K"]), np.asarray(v["R"]),
                                   np.asarray(v["tvec"]), int(v["W"]), int(v["H"]), scales=g["sigma"],
                                   features=feat, device=device)
                    a = rr["alpha"]
                    roles = roles_from_features(rr["features"], a)
                    SR.write_rgba(out / f"{v['id']}.png", SR.straight(rr["rgb"], a), a)
                    write_role_png(out / "roles" / f"{v['id']}.png", roles)
                    sb = wt_seen(v, S4.frames)
                    files.append({"id": v["id"], "file": f"{v['id']}.png", "roles": f"roles/{v['id']}.png",
                                  "cam": v["cam"], "frame": int(v["frame"]), "t": v["t"], "seen_by_this": sb})
                    views[v["id"]] = {"group": "real", "file": f"{v['id']}.png", "W": int(v["W"]), "H": int(v["H"]),
                                      "t": v["t"], "wt_frame": int(S4.frames[n]), "wt_t": round(float(S4.t[n]), 6),
                                      "dt_ms": round(1e3 * dt, 2), "gaussians": int(len(g["means"])),
                                      "seconds": rr["stats"]["seconds"], "coverage_px": int((a > 0.5).sum()),
                                      "placement_vs_sam_masks": placement(a, roles, v)}
                if not views:
                    log(f"{m} @ {spec}: no view within {MAX_DT_S * 1e3:.0f} ms of a WT frame (window "
                        f"{S4.man.get('window')}): nothing rendered")
                    continue
                pl = [x["placement_vs_sam_masks"] for x in views.values() if x["placement_vs_sam_masks"]]
                man = {"schema": RENDER_SCHEMA, "method": m, "take": TAKE, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "code": "dancecap/dancecap/mono4d/wt_4dgs.py", "spec": _rel(spec_path(spec)),
                       "skipped_no_frame_within_dt": skipped,
                       "spec_created": sp.get("created"),
                       "what": (f"World Tracing 4D Gaussian splat ({'FAKE stand-in from the reference meshes' if fake else 'r91b'}"
                                f", variant {variant}, colour mode {mode}): one isotropic Gaussian per WT point, "
                                f"per frame, world frame by phone 06's track"),
                       "build": _rel(d), "variant": variant, "mode": mode, "fake": fake, "scale": scale,
                       "pose": "none: per-frame geometry of the WT frame nearest the view's photo time (dt per view)",
                       "render": SPLAT_SETTINGS,
                       "conventions": {"image": "RGBA PNG, straight colour, transparent background; roles/<id>.png 0 "
                                                "none, 1 lead, 2 follow (argmax of the rendered role one-hot where alpha "
                                                "> 0.5)"},
                       "files": {"real": files}, "views": views,
                       "placement_summary": {k: round(float(np.median([p[k] for p in pl])), 3)
                                             for k in ("iou_union", "iou_lead", "iou_follow")} if pl else None,
                       "dt_ms_max": round(max(abs(x["dt_ms"]) for x in views.values()), 2),
                       "seconds": round(time.time() - t0, 1), "licence": LICENCE,
                       "caveats": ["phone 06 is WT's input phone: its views are input frames (seen_by_this)",
                                   "hidden-layer colours are not predicted by WT (canon / copy rules in wt_4dgs.py)"]}
                (out / "manifest.json").write_text(json.dumps(man, indent=1), newline="\n")
                res[f"{m}/{spec}"] = {"views": len(files), "placement_median": man["placement_summary"],
                                      "dt_ms_max": man["dt_ms_max"], "seconds": man["seconds"]}
                log(f"{m} @ {spec}: {len(files)} views in {man['seconds']} s, placement {man['placement_summary']}, "
                    f"max |dt| {man['dt_ms_max']} ms")
    return res


# ------------------------------------------------------------------------------------------------ LHM++ local posing


def smplx_model():
    from .jl_splatav import Smplx
    return Smplx()


def full_pose_from(p: dict) -> np.ndarray:
    """(55, 3) axis-angle from either poses.json keys or smplx-npz / interp_params keys."""
    g = lambda *ks: next(np.asarray(p[k], float) for k in ks if k in p)  # noqa: E731
    fp = np.zeros((55, 3))
    fp[0] = g("root_pose", "global_orient").reshape(3)
    fp[1:22] = g("body_pose").reshape(21, 3)
    fp[22] = g("jaw_pose").reshape(3)
    fp[23] = g("leye_pose").reshape(3)
    fp[24] = g("reye_pose").reshape(3)
    fp[25:40] = g("lhand_pose", "left_hand_pose").reshape(15, 3)
    fp[40:55] = g("rhand_pose", "right_hand_pose").reshape(15, 3)
    return fp


def lhm_avatar(variant: str, role: str, model=None, cache: bool = True) -> dict:
    """LHM++ canonical PLY -> approximately skinned avatar in the shaped zero pose (cached under lhmpp_local/)."""
    from .appearance_hybrid import LHMPP_CANO_POSE
    from .jl_splatav import knn
    cp = LHM_DIR / f"{role}_{variant}.npz"
    ply = CMP / "lhmpp" / "pod_out" / "gs" / f"{role}_{variant}_cano.ply"
    pod = json.loads((CMP / "lhmpp" / "pod_out" / "lhmpp_compare_pod.json").read_text())
    betas = np.asarray(pod["variants"][variant][role]["betas_used"], float)
    if cache and cp.exists():
        with np.load(cp) as z:
            d = {k: z[k] for k in z.files}
        if str(d.get("ply_md5")) == _md5(ply):
            return d
    model = model or smplx_model()
    g = SR.read_ply(ply)
    xc = g["means"]
    v_rest, J = model.shaped(betas)
    pc = np.zeros((55, 3))
    for j, aa in LHMPP_CANO_POSE.items():
        pc[j] = aa
    Sc = model.skin_mats(model.fk(J, pc), J)
    Mv = np.einsum("vk,kab->vab", model.weights, Sc)
    v_c = np.einsum("vab,vb->va", Mv[:, :3, :3], v_rest) + Mv[:, :3, 3]
    d, idx = knn(xc, v_c, 8)
    wd = 1.0 / np.maximum(d, 2e-3) ** 2
    wd /= wd.sum(1, keepdims=True)
    Wg = np.einsum("nk,nkj->nj", wd, model.weights[idx])                        # (N, 55), all joints
    Mc = np.einsum("nj,jab->nab", Wg, Sc)
    Minv = np.linalg.inv(Mc)
    x0 = np.einsum("nab,nb->na", Minv[:, :3, :3], xc) + Minv[:, :3, 3]
    Rc = SR.quat_to_rotmat(g["quats"])
    R0 = _orth(Minv[:, :3, :3]) @ Rc
    out = {"x0": x0, "R0": R0, "W": Wg.astype(np.float32), "J": J, "betas": betas, "scales": g["scales"],
           "opacity": g["opacity"], "rgb": np.clip(g["rgb"], 0, None), "d_surf": d[:, 0],
           "ply_md5": np.asarray(_md5(ply))}
    LHM_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cp, **out)
    return out


def _orth(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    D = np.ones(M.shape[:-1])
    D[..., -1] = np.sign(np.linalg.det(U @ Vt))
    return (U * D[..., None, :]) @ Vt


def lhm_pose(av: dict, full_pose: np.ndarray, pelvis: np.ndarray, model) -> dict:
    """Plain LBS of the zero-pose avatar: G_0 = [R_root | pelvis] (= LHM++'s trans = pelvis - J0_rest)."""
    J = av["J"]
    G = model.fk(J, full_pose, np.asarray(pelvis, float) - J[0])
    S = model.skin_mats(G, J)
    M = np.einsum("nj,jab->nab", av["W"].astype(np.float64), S[:, :3, :])
    x = np.einsum("nab,nb->na", M[:, :, :3], av["x0"]) + M[:, :, 3]
    Rp = _orth(M[:, :, :3]) @ av["R0"]
    return {"means": x, "R": Rp}


def lhm_scene(avs: dict, poses: dict, model) -> dict:
    """Both dancers posed -> renderer inputs (full covariances, role one-hot)."""
    means, covs, rgb, op, feat = [], [], [], [], []
    for k, r in enumerate(ROLES):
        av = avs[r]
        fp, pel = poses[r]
        p = lhm_pose(av, fp, pel, model)
        Ms = p["R"] * av["scales"][:, None, :]
        covs.append(Ms @ Ms.transpose(0, 2, 1))
        means.append(p["means"])
        rgb.append(av["rgb"])
        op.append(av["opacity"])
        f = np.zeros((len(p["means"]), 2), np.float32)
        f[:, k] = 1
        feat.append(f)
    return {"means": np.concatenate(means), "covs": np.concatenate(covs), "rgb": np.concatenate(rgb),
            "opacity": np.concatenate(op), "features": np.concatenate(feat)}


def _render_scene(sc: dict, cam: dict, device=None, **kw) -> dict:
    return SR.render(sc["means"], sc["rgb"], sc["opacity"], np.asarray(cam["K"]), np.asarray(cam["R"]),
                     np.asarray(cam["tvec"]), int(cam["W"]), int(cam["H"]), covs=sc["covs"], features=sc["features"],
                     device=device, **kw)


def _psnr_inside(a_rgb, a_al, b_rgb, b_al) -> dict:
    sel = (a_al > 0.5) | (b_al > 0.5)
    pa, pb = a_rgb * a_al[..., None], b_rgb * b_al[..., None]
    mse = float(((pa - pb) ** 2)[sel].mean()) if sel.any() else float("nan")
    ia, ib = a_al > 0.5, b_al > 0.5
    return {"psnr_inside_alpha_db": round(-10 * math.log10(max(mse, 1e-10)), 2), "px": int(sel.sum()),
            "alpha_mae": round(float(np.abs(a_al - b_al).mean()), 5),
            "alpha_iou": round(float((ia & ib).sum() / max((ia | ib).sum(), 1)), 4)}


def _load_rgba(p: Path):
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] != 4:
        return None
    return im[:, :, 2::-1].astype(np.float32) / 255.0, im[:, :, 3].astype(np.float32) / 255.0


def mono_pose_source(win: str = "A") -> dict:
    out = {}
    for r in ROLES:
        with np.load(MONO_FITS[win] / f"{r}.npz", allow_pickle=True) as z:
            out[r] = {k: z[k] for k in z.files}
    return out


def ref_pose_source() -> dict:
    out = {}
    for r in ROLES:
        with np.load(WORK / "smplx" / f"{r}.npz", allow_pickle=True) as z:
            out[r] = {k: z[k] for k in z.files}
    return out


def poses_at(src: dict, t: float, tol_s: float = 0.04) -> dict:
    """{role: (full_pose (55,3), pelvis (3,))} of an SMPL-X result at time t (per-joint slerp, cand_lhmpp.interp_params)."""
    from .cand_lhmpp import interp_params
    out = {}
    for r in ROLES:
        T = np.asarray(src[r]["t"], float)
        if t < T[0] - tol_s or t > T[-1] + tol_s:
            raise ValueError(f"t {t:.4f} outside the fit's {T[0]:.3f}..{T[-1]:.3f} s")
        p = interp_params(src[r], float(t))
        out[r] = (full_pose_from(p), np.asarray(p["joints"][0], float))
    return out


def lhmpp_validate(device=None, log_every: int = 6) -> dict:
    """Re-render lhmpp_1phone at the 18 views with the pod's own poses; compare with the stored pod renders."""
    model = smplx_model()
    avs = {r: lhm_avatar("lhmpp_1phone", r, model) for r in ROLES}
    poses = json.loads((CMP / "lhmpp" / "input" / "poses.json").read_text())
    pk = {r: {f["key"]: f for f in poses[r]["frames"]} for r in ROLES}
    spec = load_spec("views")
    rows, t0 = [], time.time()
    out_dir = LHM_DIR / "validate"
    out_dir.mkdir(parents=True, exist_ok=True)
    # interp_params vs the pod's pose keys (same function, same fit: must agree)
    ref = ref_pose_source()
    pose_check = []
    for v in spec["real_views"]:
        p_ref = poses_at(ref, float(v["t"]))
        for r in ROLES:
            f = pk[r][f"real_{v['id']}"]
            pose_check.append(max(float(np.abs(full_pose_from(f) - p_ref[r][0]).max()),
                                  float(np.abs(np.asarray(f["pelvis"]) - p_ref[r][1]).max())))
    settings = {"harness": {}, "gsplat_like": {"extent": 3.33, "alpha_max": 0.999}}
    for k, v in enumerate(spec["real_views"]):
        stored = _load_rgba(CMP / "renders" / "lhmpp_1phone" / f"{v['id']}.png")
        ps = {r: (full_pose_from(pk[r][f"real_{v['id']}"]), np.asarray(pk[r][f"real_{v['id']}"]["pelvis"], float))
              for r in ROLES}
        sc = lhm_scene(avs, ps, model)
        row = {"view": v["id"], "cam": v["cam"]}
        for name, kw in settings.items():
            rr = _render_scene(sc, v, device, **kw)
            a = rr["alpha"]
            rgb = SR.straight(rr["rgb"], a)
            if name == "harness":
                SR.write_rgba(out_dir / f"{v['id']}.png", rgb, a)
                row["seconds"] = rr["stats"]["seconds"]
            # the stored PNG is 8-bit: quantise ours the same way before comparing
            q = lambda x: np.round(np.clip(x, 0, 1) * 255) / 255  # noqa: E731
            row[name] = _psnr_inside(q(rgb), q(a), stored[0], stored[1]) if stored else None
        rows.append(row)
        if k % log_every == 0:
            log(f"validate {v['id']}: {row['harness']} ({time.time() - t0:.0f} s)")
    # posed centres vs LHM++'s own posed scene at tt_i1
    scene = SR.read_ply(CMP / "lhmpp" / "pod_out" / "gs" / "scene_lhmpp_1phone_tt_i1.ply")
    cen = {}
    off = 0
    for r in ROLES:
        f = pk[r]["tt_i1"]
        p = lhm_pose(avs[r], full_pose_from(f), np.asarray(f["pelvis"], float), model)
        n = len(p["means"])
        e = np.linalg.norm(p["means"] - scene["means"][off:off + n], axis=1) * 1e3
        far = avs[r]["d_surf"] > 0.03
        cen[r] = {"median_mm": round(float(np.median(e)), 2), "p95_mm": round(float(np.percentile(e, 95)), 2),
                  "p99_mm": round(float(np.percentile(e, 99)), 2), "max_mm": round(float(e.max()), 1),
                  "far_from_body_gt_3cm": {"count": int(far.sum()),
                                           "median_mm": round(float(np.median(e[far])), 2) if far.any() else None}}
        off += n
    summ = {}
    for name in settings:
        vals = [r_[name]["psnr_inside_alpha_db"] for r_ in rows if r_.get(name)]
        summ[name] = {"psnr_inside_alpha_db_median": round(float(np.median(vals)), 2),
                      "psnr_inside_alpha_db_min": round(float(np.min(vals)), 2),
                      "alpha_iou_median": round(float(np.median([r_[name]["alpha_iou"] for r_ in rows if r_.get(name)])), 4),
                      "views_over_30db": int(sum(x > 30 for x in vals)), "views": len(vals)}
    res = {"what": "lhmpp_1phone re-rendered locally (approximate LBS weights from the canonical PLY + splat_render) with "
                   "the pod's own pose parameters, vs the stored pod renders (LHM++ animate_gs_model + gsplat 1.4)",
           "criterion": "> 30 dB PSNR inside the alpha (premultiplied RGB, pixels where either alpha > 0.5) = "
                        "equivalent for evaluation",
           "settings": {"harness": "splat_render defaults (3 sigma, alpha <= 0.99)",
                        "gsplat_like": "extent 3.33 sigma, alpha <= 0.999 (gsplat 1.5's opacity-aware bound / clamp)"},
           "summary": summ, "pose_interp_vs_pod_max_abs": round(float(max(pose_check)), 6),
           "posed_centres_vs_lhmpp_scene_tt_i1": cen, "rows": rows,
           "equivalent": bool(summ["harness"]["psnr_inside_alpha_db_median"] > 30),
           "renders": _rel(out_dir), "seconds": round(time.time() - t0, 1)}
    (LHM_DIR / "validate.json").write_text(json.dumps(res, indent=1), newline="\n")
    log(f"validation: {summ}; centres vs LHM++ scene {cen}")
    return res


def lhmpp_render(method: str, spec: str, pose: str, variant: str, device=None) -> dict:
    """Render LHM++ avatars posed by `pose` ('ref' | 'mono') at every real view of `spec` -> renders(_ext)/<method>/."""
    model = smplx_model()
    avs = {r: lhm_avatar(variant, r, model) for r in ROLES}
    src = ref_pose_source() if pose == "ref" else mono_pose_source("A")
    sp = load_spec(spec)
    out = render_root(spec) / method
    out.mkdir(parents=True, exist_ok=True)
    refs = json.loads((CMP / "lhmpp" / "input" / "refs.json").read_text())
    stored = {}
    sm = CMP / "renders" / variant / "manifest.json"
    if sm.exists():
        stored = {x["id"]: x["seen_by_this"] for x in json.loads(sm.read_text())["files"]["real"]}
    files, views, t0 = [], {}, time.time()
    for v in sp["real_views"]:
        ps = poses_at(src, float(v["t"]))
        sc = lhm_scene(avs, ps, model)
        rr = _render_scene(sc, v, device)
        a = rr["alpha"]
        SR.write_rgba(out / f"{v['id']}.png", SR.straight(rr["rgb"], a), a)
        write_lhm_role_png(out / "role" / f"{v['id']}.png", rr["features"], a)
        roles = roles_from_features(rr["features"], a)
        write_role_png(out / "roles" / f"{v['id']}.png", roles)
        sb = stored.get(v["id"]) or lhmpp_seen(refs, variant, v["cam"], int(v["frame"]), float(v["t"]))
        files.append({"id": v["id"], "file": f"{v['id']}.png", "role": f"role/{v['id']}.png",
                      "roles": f"roles/{v['id']}.png", "cam": v["cam"], "frame": int(v["frame"]), "t": v["t"],
                      "seen_by_this": sb})
        views[v["id"]] = {"group": "real", "W": int(v["W"]), "H": int(v["H"]), "t": v["t"],
                          "seconds": rr["stats"]["seconds"], "coverage_px": int((a > 0.5).sum()),
                          "placement_vs_sam_masks": placement(a, roles, v)}
    pl = [x["placement_vs_sam_masks"] for x in views.values() if x["placement_vs_sam_masks"]]
    val = LHM_DIR / "validate.json"
    man = {"schema": RENDER_SCHEMA, "method": method, "renderer": "splat_render", "take": TAKE,
           "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "code": "dancecap/dancecap/mono4d/wt_4dgs.py lhmpp",
           "spec": _rel(spec_path(spec)), "spec_created": sp.get("created"),
           "what": f"LHM++ avatars of {variant} (compare/lhmpp/pod_out/gs/<role>_{variant}_cano.ply) posed locally by "
                   "plain LBS with approximate weights (8-NN blend of the A-posed SMPL-X vertex weights) and rendered "
                   "with splat_render",
           "pose": ("ONE-PHONE current-best fit (fit B + SAM 3D Body prior w 0.5): " + _rel(MONO_FITS["A"]) if pose == "mono"
                    else "8-phone reference fit work/larissa_kadu_38/smplx (oracle)") +
                   "; per-joint slerp at each view's time; the avatar's own skeleton (reference betas[:10]) with "
                   "G_0 = [R_root | pelvis of the fit]",
           "render": SPLAT_SETTINGS, "validation": _rel(val) if val.exists() else None,
           "conventions": {"image": "RGBA PNG straight alpha; role/<id>.png LHM++ convention (R lead, G follow, B alpha "
                                    "weights 0-255, what appearance_compose reads for lhmpp*); roles/<id>.png uint8 0/1/2"},
           "files": {"real": files}, "views": views,
           "placement_summary": {k: round(float(np.median([p[k] for p in pl])), 3)
                                 for k in ("iou_union", "iou_lead", "iou_follow")} if pl else None,
           "seconds": round(time.time() - t0, 1),
           "caveats": ["the avatars' shape is the 8-phone reference's betas[:10] (LHM++ shape mode ref)",
                       "approximate skinning weights: hair / loose clothes far from the body follow the nearest body "
                       "vertices (LHM++ samples its diffused voxel field)"]}
    (out / "manifest.json").write_text(json.dumps(man, indent=1), newline="\n")
    log(f"{method} @ {spec}: {len(files)} views in {man['seconds']} s, placement {man['placement_summary']}")
    return {"views": len(files), "placement": man["placement_summary"], "seconds": man["seconds"]}


def lhmpp(steps=("validate", "mono", "ext"), device=None) -> dict:
    res = {}
    with _gpu_lock("wt_4dgs lhmpp"):
        if "validate" in steps:
            v = lhmpp_validate(device)
            res["validate"] = {"summary": v["summary"], "equivalent": v["equivalent"],
                               "centres": v["posed_centres_vs_lhmpp_scene_tt_i1"]}
        if "mono" in steps:
            for spec in ("views", "views_ext"):
                if spec_path(spec).exists():
                    res[f"lhmpp_1phone_mono/{spec}"] = lhmpp_render("lhmpp_1phone_mono", spec, "mono", "lhmpp_1phone",
                                                                    device)
        if "ext" in steps and spec_path("views_ext").exists():
            for variant in ("lhmpp_1phone", "lhmpp_8phone"):
                res[f"{variant}/views_ext"] = lhmpp_render(variant, "views_ext", "ref", variant, device)
    return res


# ------------------------------------------------------------------------------------------------ mesh methods (ext)


def avatar_capture() -> str:
    """The avatar renderer's capture folder. The shipped albedos export/04_LarissaKaduDemo/<role>_albedo.png were removed
    after the 2026-10-19 renders; avatar/<role>_albedo_face.png are the same files (md5 checked against the stored
    avatar manifest's inputs) -> a small capture folder that points at them (symlinks; capture.json copied)."""
    from .appearance_avatar_ags import CAPTURE
    exp = WORK / "export" / CAPTURE
    cap = json.loads((exp / "capture.json").read_text())
    if all((exp / cap["smplx_albedo"][r]).exists() for r in ROLES):
        return CAPTURE
    want = {Path(i["file"]).name: i["md5"] for i in
            json.loads((CMP / "renders" / "avatar" / "manifest.json").read_text()).get("inputs", [])}
    shim = WT.OUT / "avatar_capture"
    shim.mkdir(parents=True, exist_ok=True)
    for r in ROLES:
        src = WORK / "avatar" / f"{r}_albedo_face.png"
        name = cap["smplx_albedo"][r]
        if _md5(src) != want.get(name):
            raise SystemExit(f"{src} is not the albedo the stored avatar renders used ({name} md5 {want.get(name)})")
        for s, dst in ((src, shim / name), (exp / cap["smplx_skin"][r], shim / cap["smplx_skin"][r])):
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to(s.resolve())
    (shim / "capture.json").write_text(json.dumps(cap, indent=1), newline="\n")
    return str(shim)            # absolute: AvatarRenderer joins work/export/<capture> (an absolute path wins)


def mesh_ext(methods=("avatar", "hybrid_mesh", "hybrid_mesh_shell"), device: str = "cuda", ss: int = 2) -> dict:
    """The current avatar and the hybrids at the extended views, through their own renderers (reference pose)."""
    from .appearance_avatar_ags import AvatarRenderer, write_rgba, write_roles
    from .appearance_hybrid import hybrid_dir, make_renderer
    sp = load_spec("views_ext")
    res = {}
    with _gpu_lock("wt_4dgs mesh-ext"):
        for m in methods:
            if m != "avatar":
                need = [(hybrid_dir(TAKE) / "shell" if m == "hybrid_mesh_shell" else hybrid_dir(TAKE)) / f"{r}_albedo.png"
                        for r in ROLES]
                miss = [_rel(p) for p in need if not p.exists()]
                if miss:
                    res[m] = {"skipped": f"its baked albedos are gone ({', '.join(miss)}); re-baking needs gsplat "
                                         "(appearance_hybrid.bake renders the canonical splats with it)"}
                    log(f"{m}: skipped - {res[m]['skipped']}")
                    continue
            R = AvatarRenderer(TAKE, device, ss, capture=avatar_capture()) if m == "avatar" else \
                make_renderer(m, TAKE, device, ss)
            out = render_root("views_ext") / m
            out.mkdir(parents=True, exist_ok=True)
            views, t0 = {}, time.time()
            for v in sp["real_views"]:
                job = {"cam": {k: (np.asarray(v[k]) if k in ("K", "R", "tvec") else v[k]) for k in ("K", "R", "tvec", "W", "H")},
                       "t": float(v["t"])}
                rgb, alpha, roles, info = R.render(job)
                write_rgba(out / f"{v['id']}.png", rgb, alpha)
                write_roles(out / "roles" / f"{v['id']}.png", roles)
                views[v["id"]] = {"group": "real", "file": f"{v['id']}.png", "W": int(v["W"]), "H": int(v["H"]),
                                  "t": v["t"], **info, "meta": {"seen_by": v["seen_by"]},
                                  "placement_vs_sam_masks": placement(alpha, roles, v)}
            desc = R.describe() if hasattr(R, "describe") else {}
            man = {"schema": RENDER_SCHEMA, "method": m, "take": TAKE, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "code": "dancecap/dancecap/mono4d/wt_4dgs.py mesh-ext (renderers of appearance_avatar_ags / "
                           "appearance_hybrid)", "spec": _rel(spec_path("views_ext")), "spec_created": sp.get("created"),
                   **{k: desc[k] for k in ("what", "caption", "pose", "antialiasing") if k in desc},
                   "views": views, "seconds": round(time.time() - t0, 1)}
            (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str), newline="\n")
            res[m] = {"views": len(views), "seconds": man["seconds"]}
            log(f"{m} @ views_ext: {len(views)} views in {man['seconds']} s")
    return res


# ------------------------------------------------------------------------------------------------ scoring


WT_METHODS = ("wt_4dgs_canon", "wt_4dgs_copy")
BAR = "lhmpp_1phone_mono"          # the pre-registered bar: LHM++ 1-phone posed by the best one-phone fit
ORACLE = "lhmpp_1phone"            # LHM++ 1-phone posed by the 8-phone reference: an oracle row, never the bar


def decision_role(m: str) -> str:
    """Which row of the decision block decides (WORLD_TRACING.md 2.3: wt_4dgs with canon colours, primary variant,
    WT's metric scale = method_id('canon')); every other row is labelled as not the decision."""
    if m.endswith("_fake"):
        return "FAKE stand-in (not World Tracing)"
    if m == method_id("canon"):
        return "DECISION (pre-registered: canon, WT metric scale)"
    if m.endswith("_sfit"):
        return ("post-result diagnostic (geometry x the non-oracle gauge fitted to the one-phone fit): not the "
                "decision")
    if m == method_id("copy"):
        return "pre-registered secondary colour mode (copy): not the decision"
    return "other variant: not the decision"


def score_methods(spec: str) -> list[str]:
    from .appearance_compose import ORDER
    root = render_root(spec)
    found = sorted(p.name for p in root.iterdir() if (p / "manifest.json").exists()) if root.exists() else []
    return list(dict.fromkeys([m for m in ORDER if m in found] + [m for m in found if m not in ORDER]))


def _ctx(spec: str):
    """appearance_compose.Ctx pointed at a spec (views.json or views_ext.json) and its render root."""
    from . import appearance_compose as AC
    ctx = AC.Ctx(TAKE)
    if spec != "views":
        sp = load_spec(spec)
        ctx.spec = sp
        ctx.real = {v["id"]: v for v in sp["real_views"]}
        ctx.root = render_root(spec)
    found = score_methods(spec)
    ctx.man = {m: (json.loads((ctx.root / m / "manifest.json").read_text())
                   if (ctx.root / m / "manifest.json").exists() else None) for m in set(found) | set(AC.ORDER)}
    lh = {}
    for m, man in ctx.man.items():
        if man and (m.startswith("lhmpp") or m.startswith("wt_")):
            lh[m] = {r["id"]: r["seen_by_this"] for r in (man.get("files") or {}).get("real", []) if "seen_by_this" in r}
    if spec != "views":
        for v in ctx.spec["real_views"]:
            for var, sb in (v.get("lhmpp_seen_by_this") or {}).items():
                lh.setdefault(var, {}).setdefault(v["id"], sb)
    ctx.lh_seen = lh
    return ctx


def status_of(ctx, m: str, vid: str) -> tuple[int, str]:
    from . import appearance_compose as AC
    if m in AC.ORDER and not m.endswith("_fake"):
        return ctx.status(m, vid)
    # methods not registered in appearance_compose (fake / extra variants): the manifest's seen_by_this
    s = ctx.lh_seen.get(m, {}).get(vid)
    if s is None:
        return 1, "unknown"
    if s["exact_frame_input_for"]:
        return 2, f"input frame ({'/'.join(s['exact_frame_input_for'])})"
    if s["phone_used"]:
        return 1, "phone used"
    return 0, "held out"


def score(spec: str = "views", methods: list[str] | None = None, device: str | None = None) -> dict:
    """Per (view, dancer, method) rows with LPIPS, exactly appearance_compose's crops / masks / function."""
    import torch
    from ..dancer_splats.evaluate import _crop_scores, _lpips
    from .appearance_compare import read_mask
    from .appearance_compose import load_rgba
    from .cand_lhmpp import _crop_box
    from importlib.metadata import version
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ctx = _ctx(spec)
    methods = methods or score_methods(spec)
    t0 = time.time()
    rows = []
    with _gpu_lock(f"wt_4dgs score {spec}") if device == "cuda" else _null():
        net = _lpips(device)
        if net is None:
            raise SystemExit("lpips is not importable")
        for v in ctx.spec["real_views"]:
            ph = ctx.photo(v["file"]).astype(np.float32) / 255.0
            H, W = ph.shape[:2]
            masks = {r: read_mask(WORK, v["cam"], v["frame"], r, (H, W)) for r in ROLES}
            union = None
            for r in ROLES:
                if masks[r] is not None:
                    union = masks[r] if union is None else (union | masks[r])
            for m in methods:
                ra = load_rgba(ctx.root / m / f"{v['id']}.png")
                if ra is None or ra[0].shape[:2] != (H, W):
                    rows.append({"view": v["id"], "cam": v["cam"], "method": m, "missing": True})
                    continue
                rgb, a = ra
                pred = rgb * a[..., None]
                own = ctx.role_masks(m, v["id"], (H, W)) if m.startswith("lhmpp") or m in ctx.man else None
                if own is None:
                    im = cv2.imread(str(ctx.root / m / "roles" / f"{v['id']}.png"), cv2.IMREAD_UNCHANGED)
                    own = None if im is None or im.shape[:2] != (H, W) else {"lead": im == 1, "follow": im == 2}
                lvl, why = status_of(ctx, m, v["id"])
                ui = None
                if union is not None:
                    al = a > 0.5
                    ui = float((al & union).sum() / max((al | union).sum(), 1))
                for r in ROLES:
                    mk = masks[r]
                    if mk is None or mk.sum() < 50:
                        continue
                    x0, y0, x1, y1 = _crop_box(mk)
                    s = _crop_scores(pred[y0:y1, x0:x1], ph[y0:y1, x0:x1], mk[y0:y1, x0:x1], net, device)
                    row = {"view": v["id"], "cam": v["cam"], "instant": v["instant"], "role": r, "method": m,
                           "crop": [int(x0), int(y0), int(x1), int(y1)], "status": lvl, "status_text": why,
                           "both_well": v["both_well"], "frame_ok": v.get("ok", True), "union_iou": ui,
                           **{k: (None if s.get(k) is None else float(s[k])) for k in s}}
                    if own is not None:
                        o = own[r]
                        row["iou"] = float((o & mk).sum() / max((o | mk).sum(), 1))
                        row["coverage"] = float((o & mk).sum() / mk.sum())
                    rows.append(row)
            log(f"score {spec} {v['id']} ({time.time() - t0:.0f} s)")
    ok = [r for r in rows if not r.get("missing")]
    keys = ("psnr", "psnr_cc", "ssim", "ssim_cc", "lpips", "lpips_cc", "iou", "coverage", "union_iou")
    sets = {"heldout_for_this_method": lambda r: r["status"] == 0, "all": lambda r: True}
    if spec == "views":
        sets["cam03"] = lambda r: r["cam"] == "03"
        sets["cam02"] = lambda r: r["cam"] == "02"
    summ = {}
    for m in methods:
        summ[m] = {}
        for sn, f in sets.items():
            rr = [r for r in ok if r["method"] == m and f(r)]
            summ[m][sn] = {"n": len(rr), "views": len({r["view"] for r in rr}),
                           **{k: _med([r.get(k) for r in rr]) for k in keys}}
    out = {"schema": "dancecap.mono4d.wt_4dgs.score/1", "spec": _rel(spec_path(spec)), "render_root": _rel(ctx.root),
           "how": ("appearance_compose._compute_metrics's rows (dancer_splats.evaluate._crop_scores: crop = "
                   "cand_lhmpp._crop_box(real mask), inside the real mask, render RGB x alpha over black, *_cc after "
                   "the least-squares colour fit; iou / coverage of the rendered role vs the real mask) + LPIPS (AlexNet) "
                   "computed locally; summary = median over dancer-views"),
           "lpips_version": version("lpips"), "torch": torch.__version__, "device": device,
           "methods": methods, "summary_median": summ,
           "missing": [r for r in rows if r.get("missing")], "rows": rows, "seconds": round(time.time() - t0, 1)}
    if spec == "views":
        out["check_vs_existing"] = check_vs_existing(rows)
    p = CMP / f"wt_scores_{spec}.json"
    p.write_text(json.dumps(out, indent=1, default=float), newline="\n")
    (CMP / f"wt_scores_{spec}.md").write_text(score_md(out, sets), encoding="utf-8")
    log(f"{p}: {len(ok)} rows, {len(out['missing'])} missing ({time.time() - t0:.0f} s)")
    return out


def _null():
    import contextlib
    return contextlib.nullcontext()


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.median(xs)), 4) if xs else None


def check_vs_existing(rows: list[dict]) -> dict:
    """Our local rows vs metrics.json (PSNR) and the LPIPS pod (lpips_all/pod_out/lpips_all.json) for the old methods."""
    out = {}
    mp, lp = CMP / "metrics.json", CMP / "lpips_all" / "pod_out" / "lpips_all.json"
    loc = {(r["view"], r["role"], r["method"]): r for r in rows if not r.get("missing")}
    if mp.exists():
        d = [abs(loc[k]["psnr"] - r["psnr"]) for r in json.loads(mp.read_text())["rows"] if not r.get("missing")
             for k in [(r["view"], r["role"], r["method"])] if k in loc and r.get("psnr") is not None]
        out["metrics_json_psnr_abs_diff_max"] = round(max(d), 5) if d else None
        out["metrics_json_rows_matched"] = len(d)
    if lp.exists():
        dl, dlc = [], []
        for r in json.loads(lp.read_text())["rows"]:
            q = loc.get((r["view"], r["role"], r["method"]))
            if q is None or q.get("lpips") is None:
                continue
            dl.append(abs(q["lpips"] - r["lpips"]))
            dlc.append(abs(q["lpips_cc"] - r["lpips_cc"]))
        out["lpips_pod_rows_matched"] = len(dl)
        out["lpips_abs_diff_max"] = round(max(dl), 5) if dl else None
        out["lpips_abs_diff_median"] = round(float(np.median(dl)), 6) if dl else None
        out["lpips_cc_abs_diff_max"] = round(max(dlc), 5) if dlc else None
    return out


def _f(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def score_md(out: dict, sets: dict) -> str:
    lines = [f"Scores on `{out['spec']}` (renders `{out['render_root']}`), medians over dancer-views; LPIPS AlexNet "
             f"(lpips {out['lpips_version']}, local {out['device']}).", "",
             "| view set | method | dancer-views | PSNR | PSNR cc | SSIM cc | LPIPS | LPIPS cc | IoU | coverage |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for sn in sets:
        for m in out["methods"]:
            s = out["summary_median"][m][sn]
            if not s["n"]:
                continue
            lines.append(f"| {sn} | {m} | {s['n']} | {_f(s['psnr'])} | {_f(s['psnr_cc'])} | {_f(s['ssim_cc'], 3)} | "
                         f"{_f(s['lpips'], 3)} | {_f(s['lpips_cc'], 3)} | {_f(s['iou'], 3)} | {_f(s['coverage'], 3)} |")
    if out.get("check_vs_existing"):
        lines += ["", f"Check against the stored numbers: {json.dumps(out['check_vs_existing'])}"]
    return "\n".join(lines) + "\n"


def jev_gate(m: str, path: Path | None = None) -> dict:
    """The Jev defect gate of method m from compare/wt_jev.json (written by `jev`): {"ok": True/False/None, ...}.
    ok is None when Jev was not run on m, or when the Jev file is older than one of m's render manifests (stale: the
    renders changed after they were judged)."""
    path = path or (CMP / "wt_jev.json")
    if not path.exists():
        return {"ok": None, "note": "not run (paid): `python -m dancecap.mono4d.wt_4dgs jev`"}
    v = (json.loads(path.read_text()).get("views") or {}).get(m)
    if v is None:
        return {"ok": None, "note": f"{_rel(path)} has no verdict for {m}"}
    newer = [_rel(p) for spec in ("views", "views_ext") for p in [render_root(spec) / m / "manifest.json"]
             if p.exists() and p.stat().st_mtime > path.stat().st_mtime]
    if newer:
        return {"ok": None, "note": f"stale: {', '.join(newer)} newer than {_rel(path)}; re-run `jev`"}
    return {"ok": bool(v.get("ok")), "judged": v.get("judged"), "bad": v.get("bad"), "bad_frac": v.get("bad_frac"),
            "errors": v.get("errors"), "source": _rel(path)}


def table(wt_ids: list[str] | None = None) -> dict:
    """The pre-registered comparison: held-out medians on both specs; decision inputs for WORLD_TRACING.md 2.3."""
    res = {}
    for spec in ("views", "views_ext"):
        p = CMP / f"wt_scores_{spec}.json"
        if p.exists():
            res[spec] = json.loads(p.read_text())
    if not res:
        raise SystemExit("run `wt_4dgs score --spec views` (and views_ext) first")
    # the "both" set: rows held out for BOTH the WT method and the bar (same views and dancers)
    combined_rows = [r for s in res.values() for r in s["rows"] if not r.get("missing")]
    wt_ids = wt_ids or sorted({r["method"] for r in combined_rows if r["method"].startswith("wt_4dgs")})
    keys = ("psnr", "psnr_cc", "ssim_cc", "lpips", "lpips_cc", "iou", "coverage")
    held = {}
    for m in sorted({r["method"] for r in combined_rows}):
        held[m] = {}
        for spec, s in res.items():
            rr = [r for r in s["rows"] if not r.get("missing") and r["method"] == m and r["status"] == 0]
            held[m][spec] = {"n": len(rr), **{k: _med([r.get(k) for r in rr]) for k in keys}}
        rr = [r for r in combined_rows if r["method"] == m and r["status"] == 0]
        held[m]["both_specs"] = {"n": len(rr), **{k: _med([r.get(k) for r in rr]) for k in keys}}
    # every scored dancer-view, seen or not (the existing methods' rows on the original spec: the avatar and LHM++
    # 8-phone have no held-out view there)
    allv = {}
    for m in sorted({r["method"] for r in combined_rows}):
        allv[m] = {}
        for spec, s in res.items():
            rr = [r for r in s["rows"] if not r.get("missing") and r["method"] == m]
            if rr:
                allv[m][spec] = {"n": len(rr), "held_out_n": sum(r["status"] == 0 for r in rr),
                                 **{k: _med([r.get(k) for r in rr]) for k in keys}}
    decision = {}
    for w in wt_ids:
        idx_w = {(r["view"], r["role"]): r for r in combined_rows if r["method"] == w and r["status"] == 0}
        idx_b = {(r["view"], r["role"]): r for r in combined_rows if r["method"] == BAR and r["status"] == 0}
        common = sorted(set(idx_w) & set(idx_b))
        if not common:
            decision[w] = {"note": f"no dancer-view held out for both {w} and {BAR}"}
            continue
        mw = {k: _med([idx_w[c].get(k) for c in common]) for k in ("lpips_cc", "psnr_cc")}
        mb = {k: _med([idx_b[c].get(k) for c in common]) for k in ("lpips_cc", "psnr_cc")}
        beats = (mw["lpips_cc"] is not None and mb["lpips_cc"] is not None and mw["lpips_cc"] < mb["lpips_cc"]
                 and mw["psnr_cc"] is not None and mb["psnr_cc"] is not None and mw["psnr_cc"] > mb["psnr_cc"])
        gate = jev_gate(w)
        if w.endswith("_fake"):
            verdict = "FAKE stand-in: not a World Tracing result"
        elif not beats:
            verdict = "does not beat the bar: the current LHM++ splats stay primary"
        elif gate.get("ok") is True:
            verdict = "PRIMARY: beats the bar on LPIPS cc and PSNR cc and passes the Jev defect gate"
        elif gate.get("ok") is False:
            verdict = "fails the Jev defect gate: the current LHM++ splats stay primary"
        else:
            verdict = "pixel part passed; primary only if the Jev defect gate passes too"
        # the oracle row (LHM++ 1-phone posed by the 8-phone reference) on the same dancer-views: reported, never the bar
        idx_o = {(r["view"], r["role"]): r for r in combined_rows if r["method"] == ORACLE and r["status"] == 0}
        co = [c for c in common if c in idx_o]
        mo = {"n": len(co), **{k: _med([idx_o[c].get(k) for c in co]) for k in ("lpips_cc", "psnr_cc")}}
        decision[w] = {"bar": BAR, "role": decision_role(w), "common_dancer_views": len(common), "wt": mw,
                       "bar_values": mb, "beats_bar_on_lpips_cc_and_psnr_cc": bool(beats), "jev_defect_gate": gate,
                       "fake_input": w.endswith("_fake"), "verdict": verdict, "oracle": ORACLE, "oracle_values": mo}
    out = {"schema": "dancecap.mono4d.wt_4dgs.table/1", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "rule": "WORLD_TRACING.md 2.3: wt_4dgs becomes the primary 4D splat if, on the views held out for both "
                   "methods, it beats LHM++ 1-phone posed by the best one-phone fit on both the colour-corrected LPIPS "
                   "and PSNR medians, and passes the Jev defect gate; LHM++ posed by the 8-phone reference is an oracle",
           "heldout_median": held, "all_median": allv, "decision": decision,
           "sources": {spec: _rel(CMP / f"wt_scores_{spec}.json") for spec in res}}
    (CMP / "wt_4dgs_scores.json").write_text(json.dumps(out, indent=1), newline="\n")
    lines = ["# World Tracing 4DGS vs the appearance benchmark (held-out views)", "",
             "Medians over dancer-views held out for each method (status 0). `views` = the 18 spec views (held out = "
             "phones 02 / 03 for one-phone methods), `views_ext` = phones 01, 04, 05, 07 at the same 6 instants.", "",
             "| method | spec | dancer-views | PSNR | PSNR cc | SSIM cc | LPIPS | LPIPS cc | IoU | coverage |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m, d in held.items():
        for spec, s in d.items():
            if s["n"]:
                lines.append(f"| {m} | {spec} | {s['n']} | {_f(s['psnr'])} | {_f(s['psnr_cc'])} | {_f(s['ssim_cc'], 3)} | "
                             f"{_f(s['lpips'], 3)} | {_f(s['lpips_cc'], 3)} | {_f(s['iou'], 3)} | {_f(s['coverage'], 3)} |")
    lines += ["", "## All scored dancer-views (seen ones included; for reference only)", "",
              "| method | spec | dancer-views | of which held out | PSNR | PSNR cc | SSIM cc | LPIPS | LPIPS cc | IoU | "
              "coverage |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, d in allv.items():
        for spec, s in d.items():
            lines.append(f"| {m} | {spec} | {s['n']} | {s['held_out_n']} | {_f(s['psnr'])} | {_f(s['psnr_cc'])} | "
                         f"{_f(s['ssim_cc'], 3)} | {_f(s['lpips'], 3)} | {_f(s['lpips_cc'], 3)} | {_f(s['iou'], 3)} | "
                         f"{_f(s['coverage'], 3)} |")
    lines += ["", "## Decision inputs (pre-registered rule, WORLD_TRACING.md 2.3)", "",
              f"Only the row marked DECISION ({method_id('canon')}: canon colours, WT's own metric scale) decides; "
              "every other row applies the same comparison to a variant and is NOT the decision. Medians over the "
              f"dancer-views held out for both the method and the bar {BAR}; oracle = {ORACLE} (8-phone pose) on the "
              "same dancer-views, never the bar.", "",
              "| method | role | common dancer-views | LPIPS cc | bar LPIPS cc | PSNR cc | bar PSNR cc | beats bar on both "
              "| Jev bad / judged | Jev gate | oracle LPIPS cc | oracle PSNR cc | verdict |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for w, d in decision.items():
        if "wt" not in d:
            lines.append(f"| {w} | {decision_role(w)} | 0 | - | - | - | - | - | - | - | - | - | {d.get('note')} |")
            continue
        g, o = d["jev_defect_gate"], d["oracle_values"]
        jv = "-" if g.get("ok") is None else f"{g.get('bad')} / {g.get('judged')}"
        jo = {True: "pass", False: "FAIL", None: "not run / stale"}[g.get("ok")]
        lines.append(f"| {w} | {d['role']} | {d['common_dancer_views']} | {_f(d['wt']['lpips_cc'], 4)} | "
                     f"{_f(d['bar_values']['lpips_cc'], 4)} | {_f(d['wt']['psnr_cc'])} | {_f(d['bar_values']['psnr_cc'])} | "
                     f"{'yes' if d['beats_bar_on_lpips_cc_and_psnr_cc'] else 'no'} | {jv} | {jo} | "
                     f"{_f(o['lpips_cc'], 4)} | {_f(o['psnr_cc'])} | {d['verdict']} |")
    lines += [""]
    for w, d in decision.items():
        lines.append(f"- **{w}**: {json.dumps(d)}")
    (CMP / "wt_4dgs_scores.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote {CMP / 'wt_4dgs_scores.md'}; decision {json.dumps(decision)}")
    return out


# ------------------------------------------------------------------------------------------------ side-by-side sheet


def sheet(spec: str = "views", methods: list[str] | None = None, tile_h: int = 300, width: int = 1920) -> Path:
    """Rows = the spec's real views, columns = the real photo + methods, the view's crop, renders on grey; each tile
    tagged with its held-out status -> compare/wt_4dgs_sheet_<spec>.jpg (<= 1920 px wide)."""
    from .appearance_compose import load_rgba, over
    ctx = _ctx(spec)
    if methods is None:
        found = score_methods(spec)
        methods = [m for m in found if m.startswith("wt_4dgs")] + [m for m in (BAR, "lhmpp_1phone") if m in found]
    rows = []
    for v in ctx.spec["real_views"]:
        x0, y0, x1, y1 = v["crop"]
        ph = ctx.photo(v["file"])[y0:y1, x0:x1]
        tw = max(1, int(round(ph.shape[1] * tile_h / ph.shape[0])))
        tiles = [(cv2.resize(ph, (tw, tile_h), interpolation=cv2.INTER_AREA), f"{v['id']} real", (40, 40, 40))]
        for m in methods:
            ra = load_rgba(ctx.root / m / f"{v['id']}.png")
            if ra is None:
                tiles.append((np.full((tile_h, tw, 3), 70, np.uint8), f"{m}: missing", (90, 20, 20)))
                continue
            lvl, why = status_of(ctx, m, v["id"])
            col = {0: (30, 140, 55), 1: (205, 125, 0), 2: (185, 35, 35)}[lvl]
            tiles.append((cv2.resize(over(ra)[y0:y1, x0:x1], (tw, tile_h), interpolation=cv2.INTER_AREA), f"{m} | {why}", col))
        row = []
        for im, txt, col in tiles:
            im = np.ascontiguousarray(im)
            cv2.rectangle(im, (0, 0), (im.shape[1] - 1, 16), col, -1)
            cv2.putText(im, txt[:60], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            row.append(im)
        rows.append(np.concatenate(row, 1))
    Wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, Wmax - r.shape[1]), (0, 0)), constant_values=22) for r in rows]
    img = np.concatenate(rows, 0)
    if img.shape[1] > width:
        img = cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)
    p = CMP / f"wt_4dgs_sheet_{spec}.jpg"
    cv2.imwrite(str(p), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    log(f"wrote {p} ({img.shape[1]} x {img.shape[0]}; columns real + {methods})")
    return p


# ------------------------------------------------------------------------------------------------ Jev (paid)


def jev(methods: list[str], specs=("views", "views_ext"), workers: int = 4) -> dict:
    """The Jev defect gate (judge.PRESETS['real']) on the held-out renders composited on grey, with the real photo as
    reference. PAID TypeSafe API: run only on purpose."""
    from . import judge
    from .appearance_compose import over, load_rgba
    frames = {}
    tmp = CMP / "wt_jev_inputs"
    for spec in specs:
        if not spec_path(spec).exists():
            continue
        ctx = _ctx(spec)
        for m in methods:
            for v in ctx.spec["real_views"]:
                if status_of(ctx, m, v["id"])[0] != 0:
                    continue
                ra = load_rgba(ctx.root / m / f"{v['id']}.png")
                if ra is None:
                    continue
                p = tmp / m / f"{v['id']}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), over(ra)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                frames.setdefault(m, []).append({"t": v["t"], "path": str(p), "reference": str(PACKAGE_ROOT / v["file"])})
    from .appearance_jev import USD_PER_TOKEN
    log(f"Jev ({judge.MODEL}, PAID): {sum(len(v) for v in frames.values())} held-out renders of "
        f"{', '.join(f'{m} {len(v)}' for m, v in frames.items())}")
    t0 = time.time()
    res = judge.judge_views(frames, workers=workers, th=judge.PRESETS["real"])
    res["requests"] = sum(len(v) for v in frames.values())
    res["cost_usd"] = round(res["input_tokens"] * USD_PER_TOKEN, 5)
    res["price"] = f"input tokens only, ${USD_PER_TOKEN * 1e6:.3f} per million (appearance_jev.USD_PER_TOKEN)"
    res["seconds"] = round(time.time() - t0, 1)
    (CMP / "wt_jev.json").write_text(json.dumps(res, indent=1), newline="\n")
    log(json.dumps({m: {k: v[k] for k in ("judged", "errors", "bad", "bad_frac", "ok")} for m, v in res["views"].items()}))
    log(f"Jev: {res['requests']} requests, {res['input_tokens']} input tokens, ${res['cost_usd']:.5f} "
        f"({res['seconds']} s) -> {CMP / 'wt_jev.json'}")
    return res


# ------------------------------------------------------------------------------------------------ CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.mono4d.wt_4dgs")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(a, modes=True):
        a.add_argument("--variant", default=DEFAULT_VARIANT)
        a.add_argument("--pod-out", default=str(WT.POD_OUT), help="WT pod output folder (pod_out_fake for the stand-in)")
        a.add_argument("--scale", choices=("raw", "fit"), default="raw")
        if modes:
            a.add_argument("--modes", default=",".join(MODES))
    a = sub.add_parser("build")
    common(a)
    a.add_argument("--fit-dir", default=None)
    a.add_argument("--no-ply", action="store_true")
    sub.add_parser("views-ext")
    a = sub.add_parser("render")
    common(a)
    a.add_argument("--specs", default="views,views_ext")
    a.add_argument("--device", default=None)
    a = sub.add_parser("lhmpp")
    a.add_argument("--steps", default="validate,mono,ext")
    a.add_argument("--device", default=None)
    a = sub.add_parser("mesh-ext")
    a.add_argument("--methods", default="avatar,hybrid_mesh,hybrid_mesh_shell")
    a = sub.add_parser("score")
    a.add_argument("--spec", choices=("views", "views_ext"), default="views")
    a.add_argument("--methods", default=None)
    a.add_argument("--device", default=None)
    a = sub.add_parser("table")
    a.add_argument("--wt", default=None, help="WT method ids for the decision block (default: every wt_4dgs* scored)")
    a = sub.add_parser("sheet")
    a.add_argument("--spec", choices=("views", "views_ext"), default="views")
    a.add_argument("--methods", default=None)
    a = sub.add_parser("jev")
    a.add_argument("--methods", default="wt_4dgs_canon,lhmpp_1phone_mono")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        r = build(args.variant, Path(args.pod_out), args.modes.split(","), args.fit_dir, args.scale, not args.no_ply)
        r["gauge"] = {k: v for k, v in r["gauge"].items() if k != "curve"}     # the curve is in manifest.json
        print(json.dumps(r, indent=1, default=str))
    elif args.cmd == "views-ext":
        build_ext_views()
    elif args.cmd == "render":
        print(json.dumps(render_wt(args.variant, Path(args.pod_out), args.modes.split(","), args.specs.split(","),
                                   args.scale, args.device), indent=1))
    elif args.cmd == "lhmpp":
        print(json.dumps(lhmpp(args.steps.split(","), args.device), indent=1, default=str))
    elif args.cmd == "mesh-ext":
        print(json.dumps(mesh_ext(args.methods.split(",")), indent=1))
    elif args.cmd == "score":
        score(args.spec, args.methods.split(",") if args.methods else None, args.device)
    elif args.cmd == "table":
        table(args.wt.split(",") if args.wt else None)
    elif args.cmd == "sheet":
        sheet(args.spec, args.methods.split(",") if args.methods else None)
    elif args.cmd == "jev":
        jev(args.methods.split(","))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
