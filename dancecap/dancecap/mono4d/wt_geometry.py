r"""World Tracing geometry benchmark (docs/WORLD_TRACING.md section 2.1, pre-registered; no decision rides on it).

What is compared. For every frame of a World Tracing variant (default `A_couple_s42`, phone 06, 504 x 504 grid of the
window's crop) the reference = the 8-phone MAMMA SMPL-X fit (work/larissa_kadu_38/smplx), both dancers as closed meshes
(wt_reference.cap: eyeballs dropped, mouth capped), ray-cast through the SAME grid pixels with the frame's K504 / R / tvec
(every intersection, front to back, per dancer). The baselines are meshes too, so they go through the identical ray
casting and their "layers" are their own hits: fit B (`m06`), the current best one-camera pose fit B + SAM 3D Body prior
w 0.5 (`3db_w05`), the same with w 2 (`3db`), all from the derived one-phone takes (window A: larissa_kadu_38_mono06,
window B: larissa_kadu_38_mono06_w44), and SAM 3D Body itself (candidate `sam3d_body` = pod_out/smplx_mask255.npz: per
frame SMPL-X 2020 neutral, 10 betas + 10 expression, flat hands, in phone 06's camera frame on the raw clock; posed here,
moved to the reference clock with candidates.frame_to_ref and to the world with phone 06's track at its own frame; window
A only - it was never run on B). Every time match is by time within 5 ms, never by index.

Pixels. Evaluation pixels of a method = the variant's SAM alpha on the grid (prep's alpha_<who> png: the union of both
dancers for a couple variant) AND the reference has >= 1 hit AND the method's layer 0 is valid. `coverage` = evaluation
pixels / (alpha AND reference hit), so a method that leaves pixels empty is not rewarded silently. Phone-06 frames whose
registration flag is off (A: 917, 918, 951, 952) are excluded for every method.

Layers. WT's layers are taken in predicted order; consecutive valid layers of a pixel closer than 1 cm to the last kept
one are merged as duplicates (real WT may repeat its last surface when a ray has fewer intersections than 6), the result
is the pixel's "distinct" layers. In the released code (wt.inference with use_gt_mask, as wt_pod runs it) the validity of
EVERY layer is the input alpha, so real WT has all 6 layers at every alpha pixel; only its per-layer edge-flyer filter
(wt.postproc, applied after the layer chaining) removes some, which can leave a deeper layer valid under an invalid one.
A pixel without layer 0 is not evaluated (it lowers `coverage`); gaps deeper down are compacted. The same merge rule is
applied to the baselines' hits (capped at 6 like WT). Reference hits are used as cast (1 mm de-dup of the same mesh,
wt_reference.layered_hits' rule).

Metrics (mm unless noted; pooled pixel medians over the window for pixel metrics, medians over frames for frame metrics):
 1. layer 0: |z0 - z0_ref| median / p90, signed median (clothing puts a real surface in front of the unclothed reference,
    so negative = nearer), raw; after ONE oracle scale per window s* = median(z0_ref / z0) (diagnostic; s* reported); after
    a per-frame oracle scale (median ratio of the frame). Also on the COMMON pixels (`layer0_common`: every method and
    the reference have layer 0 there, frames where every method has a result): real WT's edge-flyer filter drops layer
    0 exactly where it is worst, so each method's own-pixel number alone would not compare like with like.
 2. per-dancer along-ray depth: per frame and dancer, median z0 over that dancer's pixels (reference role of the first
    hit AND the dancer's SAM mask; >= 50 pixels) minus the same median of z0_ref; median |.| over frames, raw and at s*.
    `med_abs_mm_pxdiff`: the literal reading of 2.1 (per frame the median over the pixels of z0 - z0_ref), secondary.
 3. couple depth gap: |(follow - lead) - (follow - lead)_ref| of the per-dancer medians, per frame, median.
 4. first hidden surface: pixels whose first two reference hits are on the same dancer (the body's back, at least 1 cm
    behind the front - thinner cannot be two distinct layers by the merge rule) and with >= 2 distinct layers:
    |z1 - z1_ref| median and the thickness error |(z1 - z0) - (z1 - z0)_ref| median; `frac_with_layer` = the share of
    the eligible pixels where the method has that 2nd distinct layer at all.
 5. occluded-partner recall, as pre-registered: pixels whose ray first hits the LEAD and later enters the FOLLOW:
    fraction where a distinct layer ("a WT layer", any) lies within 5 cm (also 10 cm) of the follow's entry depth.
    Diagnostics: the reverse order (lead behind follow), both pooled (`any_order`), hidden layers only (layer >= 1:
    where the follow touches a thin part of the lead, < 1 cm behind the visible surface, its entry is merged into layer
    0, so even a perfect WT misses there), and the `unambiguous` subset where the follow's entry is > 5 cm from every
    other reference hit of the pixel (in a close embrace the lead's back is within 5 cm of the follow's front, so a
    layer on the lead's back alone would count as "found"); spurious = fraction of distinct layers >= 1 (all
    evaluation pixels) within 5 cm of no reference hit of the pixel (the precision side).
 6. layer count: distinct layers vs the reference hit count capped at 6 - fraction equal and the confusion table; the
    same against the reference merged by the 1 cm rule as a secondary column.
 7. chamfer in the world (frames: every `--chamfer-step`-th evaluated frame): accuracy = true point-to-triangle distance
    (open3d RaycastingScene.compute_distance) of every distinct point of the method (WT: all its points of the frame;
    meshes: their hits inside the alpha) to the union of both closed reference meshes - median, p90, % < 3 cm;
    completeness = fraction of `--n-surf` reference surface samples (area-uniform on both closed meshes, fixed seed) within
    3 cm of a method point, split into samples visible from phone 06 (first hit of the ray from the camera centre, 5 mm
    tolerance) and hidden ones.

 8. POST-RESULT DIAGNOSTIC (added 2026-12-20 AFTER the first real result, A_couple_s42, showed WT's metric scale off by
    s* = 2.14; not pre-registered, no rule rides on it, the raw rows above stay the headline). Metrics 1-7 at raw scale
    say nothing about WT's scale-free geometry, so WT is ALSO scored as two extra pseudo-methods, "WT <v> @s_fit" and
    "WT <v> @s*": every WT point moved along its ray of phone 06 about the camera centre, depth multiplied by s (world:
    X' = C + s (X - C)), then the SAME pipeline - the 1 cm duplicate merge runs AFTER the scaling, chamfer uses the same
    surface samples. Both are listed next to the raw row in every table.
    s_fit = NON-ORACLE per-window gauge against the current best ONE-PHONE fit (`--gauge 3db_w05`, its meshes ray-cast
        through the same grid pixels): s_fit = median over the pooled pixels of the window of z0_gauge / z0_WT, on the
        alpha pixels where WT's layer 0 is valid and the gauge mesh has a hit. It is s*'s own rule with the one-phone fit
        in place of the reference (so s_fit / s* is the gauge's own depth bias plus the pixel-set difference, and the
        perfect-WT stand-in gets s_fit = 1 / 3db_w05's bias), it pools pixels like s* (a frame with a larger couple
        weighs more, like every pooled pixel metric here), and its function (fit_gauge_scale) never receives the
        reference: no reference hit, mask or mesh selects its pixels. The median over frames of the per-frame medians is
        reported beside it as a robustness check.
    s* = the existing per-window oracle scale (computed once more before the loop, by oracle_scale, so the scaled pass
        can use it; identical to metric 1's s*, checked in the report): ORACLE, diagnostic only.
    Scale spread: p10 / p50 / p90 / min / max of the per-frame oracle scale and of the per-frame s_fit ratio, their
    ratio (the gauge's per-frame bias seen through WT's pixels) and correlation, medians per 16-frame block of the WT
    clip (WT's window stride), and layer 0 after a per-frame s_fit (the non-oracle analogue of `@s_frame`).

The fake WT (wt_reference fake: layers = reference hits inside the alpha, float16) must score ~0 everywhere (layer 0 below
2 mm, s* = 1, recall 1, accuracy ~0) and get s_fit ~ 1; tests/test_wt_geometry.py checks that.

Outputs: <out>/metrics.json, metrics.md (one row per method in each table) and sheet.jpg (3 frames, one of them the
embrace frame = most lead vertices within 3 cm of the follow's: per-layer depth maps 0-3 of reference / WT / 3db_w05 on
one colour scale + the layer-0 error map). Default <out> = mono4d/worldtracing/geometry/<variant>/, or .../geometry/_fake/
<variant>/ when the npz is a fake (its meta says so), so a stand-in never sits where the real result belongs.

    python -m dancecap.mono4d.wt_geometry run --variant A_couple_s42 [--pod-out DIR] [--frames-step N]
        [--chamfer-step 4] [--n-surf 20000] [--baselines m06,3db_w05,3db,sam3d_body|none] [--out DIR] [--no-sheet]
        [--gauge 3db_w05|none] [--no-scaled]
    python -m dancecap.mono4d.wt_geometry compare --variants A_couple_s42,A_couple_s43,B_couple_s42 [--pod-out DIR]
        [--root DIR] [--out DIR]      # one table over variants + seed-to-seed layer-0 difference of same-window seeds
                                      # (raw, and after aligning the two seeds' scales: post-result diagnostic)
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..take import PACKAGE_ROOT
from . import cand_worldtracing as WT
from . import wt_reference as WR

TAKE, CAM = WT.TAKE, WT.CAM
ROLES = WR.ROLES
GEOM = WT.OUT / "geometry"
L_WT = 6                  # WT's layer count; baselines' hits are capped at the same number
DUP_M = 0.01              # consecutive layers of a pixel closer than this are one surface
PARTNER_TOL_M = (0.05, 0.10)
CHAMFER_TOL_M = 0.03
VIS_TOL_M = 5e-3          # a surface sample is visible when the camera ray's first hit is within this of it
N_SURF = 20000
CHAMFER_STEP = 4
MIN_ROLE_PX = 50
DT_TOL = 5e-3
REF_LMAX = 8
FIT_ROOTS = {"A": PACKAGE_ROOT / "work" / f"{TAKE}_mono06" / "mamma" / "fits",
             "B": PACKAGE_ROOT / "work" / f"{TAKE}_mono06_w44" / "mamma" / "fits"}
FIT_BASELINES = {"m06": ("fitB_m06", "fit B (m06)"),
                 "3db_w05": ("fitB_3db_w05", "fit B + SAM 3D Body prior w 0.5 (current best)"),
                 "3db": ("fitB_3db", "fit B + SAM 3D Body prior w 2")}
SAM3DB_NPZ = WT.WORK / "mono4d" / "sam3d_body" / "pod_out" / "smplx_mask255.npz"
DEFAULT_BASELINES = ("m06", "3db_w05", "3db", "sam3d_body")
SHEET_BASELINE = "fitB_3db_w05"
GAUGE = "3db_w05"         # the non-oracle scale gauge of the post-result diagnostic (metric 8): a one-phone fit
SCALE_KEYS = ("s_fit", "s*")
BLOCK = 16                # WT long-video window stride (frames): the scale-spread blocks


def log(msg: str) -> None:
    print(f"[wt_geometry] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ layers + ray casting


def distinct_layers(z: np.ndarray, dup: float = DUP_M) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z (P, L) per-pixel layer depths in layer order (inf / NaN = invalid) -> (zd (P, L) the distinct layers compacted to
    the front, inf-padded; nd (P,) their count; keep (P, L) which input layers were kept). A valid layer closer than `dup`
    to the last kept layer of its pixel is a duplicate of it (also across invalid gaps)."""
    z = np.asarray(z, np.float64)
    P, L = z.shape
    zd = np.full((P, L), np.inf)
    nd = np.zeros(P, np.int64)
    keep = np.zeros((P, L), bool)
    last = np.full(P, np.nan)
    rows = np.arange(P)
    for l in range(L):
        zl = z[:, l]
        with np.errstate(invalid="ignore"):
            k = np.isfinite(zl) & ~(np.abs(zl - last) < dup)
        zd[rows[k], nd[k]] = zl[k]
        nd[k] += 1
        keep[k, l] = True
        last = np.where(k, zl, last)
    return zd, nd, keep


def build_scene(verts_by_role: dict[str, np.ndarray]):
    """Closed meshes of the given dancers in one open3d RaycastingScene -> (scene, lut geometry id -> role index,
    {role: (V, F)} of the closed meshes)."""
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    gid, meshes = {}, {}
    for r, V in verts_by_role.items():
        Vc, Fc = WR.cap(np.asarray(V, np.float64))
        g = scene.add_triangles(o3d.core.Tensor(Vc.astype(np.float32)), o3d.core.Tensor(Fc.astype(np.uint32)))
        gid[int(g)] = ROLES.index(r)
        meshes[r] = (Vc, Fc)
    lut = np.full(max(gid) + 2 if gid else 1, -1, np.int8)
    for g, ri in gid.items():
        lut[g] = ri
    return scene, lut, meshes


def pixel_dirs(K: np.ndarray, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Camera-frame directions K^-1 [u, v, 1] (z = 1) of grid pixels (centres at integers)."""
    return np.stack([u, v, np.ones(len(u))], 1).astype(np.float64) @ np.linalg.inv(K).T


def cast_pixels(scene, lut: np.ndarray, K: np.ndarray, R: np.ndarray, tvec: np.ndarray, v: np.ndarray, u: np.ndarray,
                lmax: int = REF_LMAX, dedup_m: float = 1e-3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """wt_reference.layered_hits restricted to a pixel list (same rays, same 1 mm same-mesh de-dup, same sort): z (P, lmax)
    camera depth (inf = none), role (P, lmax) int8 (-1 = none), n (P,) hit count before the lmax cap."""
    import open3d as o3d
    P = len(v)
    z = np.full((P, lmax), np.inf, np.float32)
    role = np.full((P, lmax), -1, np.int8)
    if P == 0:
        return z, role, np.zeros(0, np.int64)
    C = -R.T @ tvec
    d_cam = pixel_dirs(K, v, u)
    d_cam /= np.linalg.norm(d_cam, axis=1, keepdims=True)
    d_w, dz = d_cam @ R, d_cam[:, 2]
    rays = np.concatenate([np.broadcast_to(C, d_w.shape), d_w], 1).astype(np.float32)
    res = scene.list_intersections(o3d.core.Tensor(rays))
    t_hit = res["t_hit"].numpy()
    g = res["geometry_ids"].numpy()
    ray_ids = res["ray_ids"].numpy().astype(np.int64)
    n = np.zeros(P, np.int64)
    if len(t_hit):
        zz = t_hit * dz[ray_ids]
        order = np.lexsort((zz, ray_ids))
        ray_ids, zz, g = ray_ids[order], zz[order], g[order]
        keep = np.ones(len(zz), bool)
        same = ray_ids[1:] == ray_ids[:-1]
        keep[1:] = ~(same & (np.abs(np.diff(zz)) < dedup_m) & (g[1:] == g[:-1]))
        ray_ids, zz, g = ray_ids[keep], zz[keep], g[keep]
        start = np.searchsorted(ray_ids, np.arange(P))
        rank = np.arange(len(ray_ids)) - start[ray_ids]
        ok = rank < lmax
        z[ray_ids[ok], rank[ok]] = zz[ok]
        role[ray_ids[ok], rank[ok]] = lut[np.clip(g[ok].astype(np.int64), 0, len(lut) - 1)]
        n = np.bincount(ray_ids, minlength=P)
    return z, role, n


def first_role_entry(z: np.ndarray, role: np.ndarray, who: np.ndarray) -> np.ndarray:
    """Depth of the first hit of role `who` (P,) along each pixel's sorted hits (inf = never)."""
    return np.where(role == who[:, None], z, np.inf).min(1)


def sample_surface(meshes: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """Area-uniform samples (n, 3) on the union of closed meshes {role: (V, F)}."""
    tris = np.concatenate([V[F] for V, F in meshes.values()], 0)
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    k = rng.choice(len(tris), size=n, p=area / area.sum())
    a, b = rng.random(n), rng.random(n)
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    t = tris[k]
    return t[:, 0] + a[:, None] * (t[:, 1] - t[:, 0]) + b[:, None] * (t[:, 2] - t[:, 0])


def scale_about(X: np.ndarray, C: np.ndarray, s: float) -> np.ndarray:
    """World points moved along their rays from the camera centre C: X' = C + s (X - C), i.e. camera depth x s."""
    return C + s * (np.asarray(X, np.float64) - C)


def robust_scale(num: list, den: list, fid: list) -> dict:
    """The scale rule of s* (metric 1) for any target: s = median over the pooled pixels of num / den (num = target depth,
    den = WT depth, both layer 0); also the per-frame medians and the median of those."""
    if not num:
        return {"s": None, "px": 0, "frames": 0, "frame": {}, "frames_median": None}
    q = np.concatenate(num) / np.concatenate(den)
    f = np.concatenate(fid)
    frame = {int(k): _med(q[f == k]) for k in np.unique(f)}
    return {"s": _med(q), "px": int(len(q)), "frames": len(frame), "frame": frame,
            "frames_median": _med(list(frame.values()))}


def visible_from(scene, C: np.ndarray, pts: np.ndarray, tol: float = VIS_TOL_M) -> np.ndarray:
    """Which surface points are the first hit of the ray from C (the camera centre) through them."""
    import open3d as o3d
    d = pts - C
    dist = np.linalg.norm(d, axis=1)
    rays = np.concatenate([np.broadcast_to(C, d.shape), d / dist[:, None]], 1).astype(np.float32)
    t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    return t_hit >= dist - tol


# ------------------------------------------------------------------------------------------------ methods (meshes)


@dataclass
class MeshMethod:
    name: str
    label: str
    verts: dict                  # {role: (N, V, 3)} world, aligned with the WT frames (zeros where not valid)
    valid: np.ndarray            # (N,) a mesh within DT_TOL of the frame time
    info: dict = field(default_factory=dict)


def _align(t_src: np.ndarray, t: np.ndarray, tol: float = DT_TOL) -> tuple[np.ndarray, np.ndarray]:
    t_src = np.asarray(t_src, float)
    k = np.abs(t_src[None, :] - np.asarray(t, float)[:, None]).argmin(1)
    return k, np.abs(t_src[k] - t) <= tol


def smplx_dir_method(name: str, label: str, smplx_dir: Path, t: np.ndarray, roles=ROLES) -> MeshMethod:
    """An SMPL-X result folder (<dir>/{lead,follow}.npz) posed at the WT frame times (nearest grid instant within 5 ms)."""
    valid = np.ones(len(t), bool)
    for r in ROLES:
        with np.load(Path(smplx_dir) / f"{r}.npz", allow_pickle=True) as z:
            valid &= _align(z["t"], t)[1]
    V = WR.role_verts(Path(smplx_dir), np.asarray(t)[valid]) if valid.any() else {}
    verts = {}
    for r in roles:
        a = np.zeros((len(t), 10475, 3), np.float32)
        if valid.any():
            a[valid] = V[r]
        verts[r] = a
    return MeshMethod(name, label, verts, valid, {"source": str(smplx_dir), "frames_valid": int(valid.sum())})


def sam3db_method(t: np.ndarray, src: Path = SAM3DB_NPZ, roles=ROLES) -> MeshMethod:
    """SAM 3D Body (converted SMPL-X, camera frame of phone 06, raw clock) -> world meshes at the WT frame times."""
    import smplx
    import torch
    from .. import mamma_dyn as md
    from ..take import WORKSPACE
    from . import candidates as C
    z = np.load(src, allow_pickle=True)
    fi = np.asarray(z["frame_i"], int)
    t_ref = C.frame_to_ref(TAKE, CAM, np.asarray(z["t"], float))      # rows carry phone 06's raw frames.json times
    tr = md.load_tracks(WT.WORK, cams=[CAM])[CAM]                     # sync-corrected clock
    clock_err = float(np.abs(tr.t[fi] - t_ref).max())
    if clock_err > 1e-6:
        raise SystemExit(f"{src}: frame times on the reference clock differ from the track's by {clock_err:.2e} s")
    k, valid = _align(t_ref, t)
    F = len(fi)
    m = smplx.SMPLX(model_path=str(WORKSPACE / "smplx" / "SMPLX_NEUTRAL.npz"), gender="neutral", num_betas=10,
                    num_expression_coeffs=10, use_pca=False, flat_hand_mean=True, batch_size=F)
    f = lambda key: torch.as_tensor(np.asarray(z[key], np.float32))  # noqa: E731
    verts, checks = {}, {"clock_max_err_s": clock_err}
    for r in roles:
        with torch.no_grad():
            o = m(betas=f(f"{r}_smplx_betas"), global_orient=f(f"{r}_smplx_global_orient"),
                  body_pose=f(f"{r}_smplx_body_pose"), left_hand_pose=f(f"{r}_smplx_left_hand_pose"),
                  right_hand_pose=f(f"{r}_smplx_right_hand_pose"), expression=f(f"{r}_smplx_expression"),
                  transl=f(f"{r}_smplx_transl"))
        Vc = o.vertices.numpy().astype(np.float64)
        Jc = o.joints.numpy()[:, :55].astype(np.float64)
        Jz = np.asarray(z[f"{r}_joints"], float)
        checks[f"{r}_fk_vs_joints_mm_max_body22"] = round(1e3 * float(np.abs(Jc[:, :22] - Jz[:, :22]).max()), 3)
        checks[f"{r}_fk_vs_joints_mm_max_55"] = round(1e3 * float(np.abs(Jc - Jz).max()), 3)
        Vw = C.to_world(Vc, tr.R[fi], tr.tvec[fi])
        a = np.zeros((len(t), Vw.shape[1], 3), np.float32)
        a[valid] = Vw[k[valid]]
        verts[r] = a
    if max(checks[f"{r}_fk_vs_joints_mm_max_body22"] for r in roles) > 5.0:
        log(f"WARNING sam3d_body: posed SMPL-X joints differ from the file's by {checks} - check the model flags")
    return MeshMethod("sam3d_body", "SAM 3D Body (mask255, per frame)", verts, valid,
                      {"source": str(src), "frames_valid": int(valid.sum()), "checks": checks,
                       "model": "SMPL-X 2020 neutral, 10 betas + 10 expression per frame, flat hands; camera -> world "
                                "by phone 06's track at the 3DB frame; t = frame_to_ref(raw)"})


def load_baselines(win: str, t: np.ndarray, keys=DEFAULT_BASELINES, roles=ROLES) -> tuple[list[MeshMethod], dict]:
    out, skipped = [], {}
    for key in keys:
        if key == "sam3d_body":
            if not SAM3DB_NPZ.exists():
                skipped[key] = f"{SAM3DB_NPZ} missing"
                continue
            mm = sam3db_method(t, roles=roles)
            if not mm.valid.any():
                skipped[key] = (f"no SAM 3D Body frame within {DT_TOL * 1e3:.0f} ms of window {win} (it was run on "
                                f"58-62 s only)")
                continue
            out.append(mm)
            continue
        if key not in FIT_BASELINES:
            raise SystemExit(f"unknown baseline {key!r} (known: {', '.join(list(FIT_BASELINES) + ['sam3d_body'])})")
        name, label = FIT_BASELINES[key]
        d = FIT_ROOTS[win] / key / "smplx"
        if not all((d / f"{r}.npz").exists() for r in ROLES):
            skipped[key] = f"{d} missing"
            continue
        mm = smplx_dir_method(name, label, d, t, roles)
        if not mm.valid.any():
            skipped[key] = f"{d}: no grid instant within {DT_TOL * 1e3:.0f} ms of window {win}"
            continue
        out.append(mm)
    for k, why in skipped.items():
        log(f"baseline {k} skipped: {why}")
    return out, skipped


# ------------------------------------------------------------------------------------------------ accumulation


def _new_acc() -> dict:
    return {"z0m": [], "z0r": [], "fid": [], "n_ev": 0, "n_base": 0, "dancer": [], "h1_dz": [], "h1_th": [],
            "h1_thm": [], "h1_thr": [],
            "h1_elig": 0, "p_ok": {tol: [] for tol in PARTNER_TOL_M}, "p_ok_deep": [], "p_A": [], "p_unamb": [],
            "sp_n": 0, "sp_tot": 0,
            "conf": np.zeros((7, 7), np.int64), "conf_merged": np.zeros((7, 7), np.int64), "nonmono": 0,
            "ch_d": [], "ch_in": [], "ch_vis": [], "ch_npts": [], "frames": [], "common_e": [], "common_frames": 0}


def accumulate(acc: dict, n: int, zr: np.ndarray, rr: np.ndarray, nr: np.ndarray, zm: np.ndarray,
               sam_role: dict, roles=ROLES) -> dict:
    """One frame of one method on the alpha pixels. zr / rr / nr: reference hits (P, lmax) / roles / counts; zm (P, L_WT)
    the method's layers in layer order (inf = invalid); sam_role {role: (P,) bool}. Returns the frame's distinct layers."""
    zd, nd, keep = distinct_layers(zm)
    base = nr >= 1
    ev = base & np.isfinite(zm[:, 0])
    acc["n_base"] += int(base.sum())
    acc["n_ev"] += int(ev.sum())
    acc["frames"].append(n)
    if not ev.any():
        return {"zd": zd, "nd": nd, "keep": keep, "ev": ev}
    z0m, z0r = zm[ev, 0].astype(np.float64), zr[ev, 0].astype(np.float64)
    acc["z0m"].append(z0m)
    acc["z0r"].append(z0r)
    acc["fid"].append(np.full(len(z0m), n, np.int32))
    # 2 / 3 per dancer
    for r in roles:
        ri = ROLES.index(r)
        sel = ev & (rr[:, 0] == ri) & sam_role[r]
        if sel.sum() >= MIN_ROLE_PX:
            acc["dancer"].append((n, r, float(np.median(zm[sel, 0])), float(np.median(zr[sel, 0])), int(sel.sum()),
                                  float(np.median(zm[sel, 0].astype(np.float64) - zr[sel, 0]))))
    # 4 first hidden surface (the same dancer's back)
    with np.errstate(invalid="ignore"):
        h1e = ev & (nr >= 2) & (rr[:, 1] == rr[:, 0]) & (zr[:, 1] - zr[:, 0] >= DUP_M)
    h1 = h1e & (nd >= 2)
    acc["h1_elig"] += int(h1e.sum())
    if h1.any():
        acc["h1_dz"].append(zd[h1, 1] - zr[h1, 1])
        acc["h1_th"].append((zd[h1, 1] - zd[h1, 0]) - (zr[h1, 1] - zr[h1, 0]))
        acc["h1_thm"].append(zd[h1, 1] - zd[h1, 0])               # the thickness itself (metric 8's reading)
        acc["h1_thr"].append((zr[h1, 1] - zr[h1, 0]).astype(np.float64))
    # 5 occluded partner: first hit on A, later the entry of B (the pre-registered number is A = lead, B = follow;
    # summarise() reports the other order and both pooled as diagnostics)
    if len(roles) == 2:
        A = rr[:, 0].astype(np.int64)
        zB = first_role_entry(zr, rr, np.where(A >= 0, 1 - A, -2))
        pp = ev & np.isfinite(zB)
        if pp.any():
            # "is there a WT layer within 5 cm of the follow's entry depth" (2.1, as written: any distinct layer, so
            # where the follow touches a thin part of the lead - entry < 1 cm behind the visible surface, merged into
            # layer 0 - the visible layer counts); the hidden-layers-only reading is kept as a diagnostic
            with np.errstate(invalid="ignore"):
                dist = np.abs(zd[pp] - zB[pp, None])
            for tol in PARTNER_TOL_M:
                acc["p_ok"][tol].append((dist <= tol).any(1))
            acc["p_ok_deep"].append((dist[:, 1:] <= PARTNER_TOL_M[0]).any(1))
            acc["p_A"].append(A[pp])
            # unambiguous: B's entry is > 5 cm from every OTHER reference hit of the pixel (in a close embrace the lead's
            # back is within 5 cm of the follow's front, so a layer on the lead's back alone would count as "found")
            with np.errstate(invalid="ignore"):
                dref = np.sort(np.abs(zr[pp].astype(np.float64) - zB[pp, None]), axis=1)
            second = dref[:, 1] if dref.shape[1] > 1 else np.full(len(dref), np.inf)
            acc["p_unamb"].append(~(second <= PARTNER_TOL_M[0]))
    # spurious deeper layers: within 5 cm of no reference hit of the pixel
    deep = zd[ev, 1:]
    fin = np.isfinite(deep)
    if fin.any():
        with np.errstate(invalid="ignore"):
            dmin = np.abs(deep[:, :, None] - zr[ev][:, None, :]).min(2)
        acc["sp_tot"] += int(fin.sum())
        acc["sp_n"] += int((fin & ~(dmin <= PARTNER_TOL_M[0])).sum())
    # 6 layer counts
    cr = np.minimum(nr[ev], L_WT)
    cm = np.minimum(nd[ev], L_WT)
    np.add.at(acc["conf"], (cr, cm), 1)
    _, nrm, _ = distinct_layers(zr[ev])
    np.add.at(acc["conf_merged"], (np.minimum(nrm, L_WT), cm), 1)
    with np.errstate(invalid="ignore"):
        dd = np.diff(zd[ev], axis=1)
    acc["nonmono"] += int((np.isfinite(dd) & (dd < 0)).any(1).sum())
    return {"zd": zd, "nd": nd, "keep": keep, "ev": ev}


def accumulate_chamfer(acc: dict, pts: np.ndarray, ref_scene, samples: np.ndarray, vis: np.ndarray) -> None:
    import open3d as o3d
    from scipy.spatial import cKDTree
    pts = np.asarray(pts, np.float64)
    pts = pts[np.isfinite(pts).all(1)]
    acc["ch_npts"].append(len(pts))
    acc["ch_vis"].append(vis)
    if not len(pts):
        acc["ch_in"].append(np.zeros(len(samples), bool))
        return
    acc["ch_d"].append(ref_scene.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy().astype(np.float64))
    d, _ = cKDTree(pts).query(samples, k=1, distance_upper_bound=CHAMFER_TOL_M * 1.001)
    acc["ch_in"].append(d <= CHAMFER_TOL_M)


# ------------------------------------------------------------------------------------------------ summaries


def _r(x, nd: int = 1):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _med(x) -> float:
    x = np.asarray(x, float)
    return float(np.median(x)) if x.size else float("nan")


def _pct(x, q) -> float:
    x = np.asarray(x, float)
    return float(np.percentile(x, q)) if x.size else float("nan")


def summarise(acc: dict, roles=ROLES) -> dict:
    mm = 1e3
    out = {"frames": len(acc["frames"]), "px": acc["n_ev"],
           "coverage": _r(acc["n_ev"] / acc["n_base"], 4) if acc["n_base"] else None}
    if not acc["z0m"]:
        return out
    z0m, z0r, fid = (np.concatenate(acc[k]) for k in ("z0m", "z0r", "fid"))
    e = z0m - z0r
    s_star = _med(z0r / z0m)
    es = s_star * z0m - z0r
    sf = np.ones_like(z0m)
    s_frames = {}
    for f in np.unique(fid):
        k = fid == f
        s_frames[int(f)] = _med(z0r[k] / z0m[k])
        sf[k] = s_frames[int(f)]
    ef = sf * z0m - z0r
    sv = np.array(list(s_frames.values()))
    out["layer0"] = {"med_mm": _r(mm * _med(np.abs(e))), "p90_mm": _r(mm * _pct(np.abs(e), 90)),
                     "signed_med_mm": _r(mm * _med(e)), "s_star": _r(s_star, 4),
                     "med_mm_sstar": _r(mm * _med(np.abs(es))), "p90_mm_sstar": _r(mm * _pct(np.abs(es), 90)),
                     "signed_med_mm_sstar": _r(mm * _med(es)),
                     "med_mm_sframe": _r(mm * _med(np.abs(ef))), "p90_mm_sframe": _r(mm * _pct(np.abs(ef), 90)),
                     "s_frame_median": _r(_med(sv), 4), "s_frame_p10_p90": [_r(_pct(sv, 10), 4), _r(_pct(sv, 90), 4)]}
    if acc["common_e"]:
        ec = np.concatenate(acc["common_e"])
        out["layer0_common"] = {"frames": acc["common_frames"], "px": int(len(ec)), "med_mm": _r(mm * _med(np.abs(ec))),
                                "p90_mm": _r(mm * _pct(np.abs(ec), 90)), "signed_med_mm": _r(mm * _med(ec))}
    # 2 / 3
    D = acc["dancer"]
    out["dancer"] = {}
    per = {r: {n: (dm, dr) for n, rr, dm, dr, *_ in D if rr == r} for r in roles}
    per_px = {r: {n: dd for n, rr, _, _, _, dd in D if rr == r} for r in roles}
    for r in roles:
        if not per[r]:
            out["dancer"][r] = {"frames": 0}
            continue
        dm = np.array([v[0] for v in per[r].values()])
        dr = np.array([v[1] for v in per[r].values()])
        dd = np.array(list(per_px[r].values()))
        out["dancer"][r] = {"frames": len(dm), "med_abs_mm": _r(mm * _med(np.abs(dm - dr))),
                            "signed_med_mm": _r(mm * _med(dm - dr)),
                            "med_abs_mm_sstar": _r(mm * _med(np.abs(s_star * dm - dr))),
                            # the literal reading of 2.1 ("median over the dancer's pixels" of the per-pixel error);
                            # the headline above is the difference of the two medians (the pelvis-depth analogue)
                            "med_abs_mm_pxdiff": _r(mm * _med(np.abs(dd)))}
    if len(roles) == 2:
        both = sorted(set(per["lead"]) & set(per["follow"]))
        if both:
            gm = np.array([per["follow"][n][0] - per["lead"][n][0] for n in both])
            gr = np.array([per["follow"][n][1] - per["lead"][n][1] for n in both])
            out["gap"] = {"frames": len(both), "med_mm": _r(mm * _med(np.abs(gm - gr))),
                          "med_mm_sstar": _r(mm * _med(np.abs(s_star * gm - gr))), "signed_med_mm": _r(mm * _med(gm - gr))}
        else:
            out["gap"] = {"frames": 0}
    # 4
    if acc["h1_dz"]:
        dz, th = np.concatenate(acc["h1_dz"]), np.concatenate(acc["h1_th"])
        out["hidden1"] = {"px": int(len(dz)), "depth_med_mm": _r(mm * _med(np.abs(dz))),
                          "depth_signed_med_mm": _r(mm * _med(dz)), "thick_med_mm": _r(mm * _med(np.abs(th))),
                          "thick_signed_med_mm": _r(mm * _med(th)),
                          "eligible_px": acc["h1_elig"], "frac_with_layer": _r(len(dz) / acc["h1_elig"], 4)}
        if acc["h1_thm"]:     # post-result diagnostic: the medians themselves (same pixels), method and reference
            out["hidden1"]["thick_method_med_mm"] = _r(mm * _med(np.concatenate(acc["h1_thm"])))
            out["hidden1"]["thick_ref_med_mm"] = _r(mm * _med(np.concatenate(acc["h1_thr"])))
    else:
        out["hidden1"] = {"px": 0, "eligible_px": acc["h1_elig"], "frac_with_layer": 0.0 if acc["h1_elig"] else None}
    # 5: the headline (px, recall_5cm, recall_10cm) is the pre-registered direction: the ray hits the LEAD first and
    # later enters the FOLLOW; the reverse order, both pooled and the unambiguous subset are diagnostics
    if acc["p_A"]:
        A = np.concatenate(acc["p_A"])
        ok = {tol: np.concatenate(acc["p_ok"][tol]) for tol in PARTNER_TOL_M}
        ua = np.concatenate(acc["p_unamb"])
        okd = np.concatenate(acc["p_ok_deep"])

        def rec(k):
            return {"px": int(k.sum()), **{f"recall_{int(round(tol * 100))}cm": _r(ok[tol][k].mean(), 4)
                                           if k.any() else None for tol in ok}}
        fbl = A == ROLES.index("lead")
        out["partner"] = {**rec(fbl), "definition": "ray hits the lead first, then enters the follow; any distinct "
                                                    "layer within 5 / 10 cm of the follow's entry (pre-registered)",
                          "follow_behind_lead": rec(fbl), "lead_behind_follow": rec(A == ROLES.index("follow")),
                          "any_order": rec(np.ones(len(A), bool)), "follow_behind_lead_unambiguous": rec(fbl & ua),
                          "any_order_unambiguous": rec(ua),
                          "follow_behind_lead_hidden_layers_only_5cm": _r(okd[fbl].mean(), 4) if fbl.any() else None}
    else:
        out["partner"] = {"px": 0}
    out["spurious"] = {"deep_layers": acc["sp_tot"],
                       "frac_5cm": _r(acc["sp_n"] / acc["sp_tot"], 4) if acc["sp_tot"] else None}
    # 6
    C6, Cm = acc["conf"], acc["conf_merged"]
    tot = C6.sum()
    out["layers"] = {"eq_frac": _r(np.trace(C6) / tot, 4) if tot else None,
                     "eq_frac_ref_merged": _r(np.trace(Cm) / Cm.sum(), 4) if Cm.sum() else None,
                     "mean_distinct": _r((C6.sum(0) * np.arange(7)).sum() / tot, 3) if tot else None,
                     "mean_ref": _r((C6.sum(1) * np.arange(7)).sum() / tot, 3) if tot else None,
                     "non_monotone_frac": _r(acc["nonmono"] / acc["n_ev"], 4) if acc["n_ev"] else None,
                     "confusion_ref_rows_method_cols_0to6": C6.tolist()}
    # 7
    if acc["ch_vis"]:
        d = np.concatenate(acc["ch_d"]) if acc["ch_d"] else np.zeros(0)
        cin, vis = np.concatenate(acc["ch_in"]), np.concatenate(acc["ch_vis"])
        out["chamfer"] = {"frames": len(acc["ch_vis"]), "points_med": int(np.median(acc["ch_npts"])),
                          "acc_med_mm": _r(mm * _med(d)), "acc_p90_mm": _r(mm * _pct(d, 90)),
                          "acc_lt3cm": _r((d < CHAMFER_TOL_M).mean(), 4) if d.size else None,
                          "comp_3cm": _r(cin.mean(), 4), "comp_visible": _r(cin[vis].mean(), 4) if vis.any() else None,
                          "comp_hidden": _r(cin[~vis].mean(), 4) if (~vis).any() else None,
                          "visible_frac_of_samples": _r(vis.mean(), 4)}
    # per frame (for later analysis)
    pf = []
    for f in np.unique(fid):
        k = fid == f
        row = {"i": int(f), "l0_med_mm": _r(mm * _med(np.abs(e[k]))), "l0_signed_mm": _r(mm * _med(e[k])),
               "s_frame": _r(s_frames[int(f)], 4)}
        for r in roles:
            if int(f) in per[r]:
                dm, dr = per[r][int(f)]
                row[f"{r}_mm"] = _r(mm * (dm - dr))
        pf.append(row)
    out["per_frame"] = pf
    return out


# ------------------------------------------------------------------------------------------------ the run


def _read_alpha(win: str, who: str, frame: int) -> np.ndarray:
    import cv2
    p = WT.INPUT / win / f"alpha_{who}" / f"{int(frame):06d}.png"
    a = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if a is None:
        raise FileNotFoundError(p)
    return a > 127


def embrace_frame(verts: dict, idx: list[int]) -> tuple[int, dict]:
    """The frame (of idx) with the most lead vertices within 3 cm of the follow's vertices."""
    from scipy.spatial import cKDTree
    cnt = {}
    for n in idx:
        d, _ = cKDTree(verts["follow"][n]).query(verts["lead"][n], k=1, distance_upper_bound=0.03)
        cnt[n] = int(np.isfinite(d).sum())
    return max(cnt, key=cnt.get), cnt


def _wt_offsets(wt: WT.WTResult) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(wt.mask.reshape(len(wt.mask), -1).sum(1))])


def _wt_index(wt: WT.WTResult, off: np.ndarray, n: int, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """(P, L) index of each pixel's WT point per layer into wt.xyz (-1 = layer not valid there)."""
    msk = wt.mask[n]
    I = np.full(msk.shape, -1, np.int64)
    I[msk] = np.arange(off[n], off[n + 1])
    return I[:, v, u].T


def fit_gauge_scale(wt: WT.WTResult, gauge: MeshMethod, idx: list[int], roles=ROLES) -> dict:
    """NON-ORACLE scale of WT (metric 8 s_fit) against a one-phone fit's meshes: robust_scale (s*'s rule) of the gauge's
    layer-0 depth over WT's, on the alpha pixels where WT's layer 0 is valid and the gauge mesh has a hit, frames of idx
    where the gauge has a mesh. Never receives the reference (no reference hit or mesh selects anything)."""
    off = _wt_offsets(wt)
    z_all = wt.phone_xyz()[:, 2]
    num, den, fid = [], [], []
    for n in idx:
        if not gauge.valid[n]:
            continue
        va, ua = np.nonzero(_read_alpha(wt.win, wt.who, wt.frames[n]))
        I0 = _wt_index(wt, off, n, va, ua)[:, 0]
        z0w = np.where(I0 >= 0, z_all[np.maximum(I0, 0)], np.inf).astype(np.float64)
        sc, lut, _ = build_scene({r: gauge.verts[r][n] for r in roles})
        zg = cast_pixels(sc, lut, wt.K504[n], wt.R[n], wt.tvec[n], va, ua, lmax=1)[0][:, 0].astype(np.float64)
        k = np.isfinite(z0w) & np.isfinite(zg)
        if k.any():
            num.append(zg[k])
            den.append(z0w[k])
            fid.append(np.full(int(k.sum()), int(wt.frames[n]), np.int32))
    return {**robust_scale(num, den, fid), "gauge": gauge.name}


def oracle_scale(wt: WT.WTResult, ref_verts: dict, idx: list[int], roles=ROLES) -> dict:
    """ORACLE s* (metric 1's: pooled median of z0_ref / z0_WT over WT's evaluation pixels = alpha AND reference hit AND WT
    layer 0) before the main loop, so the scaled pass can use it; also returns the pixels' depths (z0m, z0r, fid) for
    the per-frame-gauge diagnostic."""
    off = _wt_offsets(wt)
    z_all = wt.phone_xyz()[:, 2]
    num, den, fid = [], [], []
    for n in idx:
        va, ua = np.nonzero(_read_alpha(wt.win, wt.who, wt.frames[n]))
        I0 = _wt_index(wt, off, n, va, ua)[:, 0]
        z0w = np.where(I0 >= 0, z_all[np.maximum(I0, 0)], np.inf)
        sc, lut, _ = build_scene({r: ref_verts[r][n] for r in roles})
        zr, _, nr = cast_pixels(sc, lut, wt.K504[n], wt.R[n], wt.tvec[n], va, ua, lmax=1)
        ev = (nr >= 1) & np.isfinite(z0w)
        if ev.any():
            num.append(zr[ev, 0].astype(np.float64))
            den.append(z0w[ev].astype(np.float64))
            fid.append(np.full(int(ev.sum()), int(wt.frames[n]), np.int32))
    res = robust_scale(num, den, fid)
    res["depths"] = (np.concatenate(den), np.concatenate(num), np.concatenate(fid)) if num else None
    return res


def _spread(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not x.size:
        return {"n": 0}
    return {"n": int(x.size), "p10": _r(_pct(x, 10), 4), "p50": _r(_med(x), 4), "p90": _r(_pct(x, 90), 4),
            "min": _r(x.min(), 4), "max": _r(x.max(), 4),
            "p90_minus_p10_over_p50": _r((_pct(x, 90) - _pct(x, 10)) / _med(x), 4)}


def _corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return _r(float(np.corrcoef(a, b)[0, 1]), 3)


def scale_diagnostics(wt: WT.WTResult, idx: list[int], fit: dict | None, orc: dict, gauge_key: str | None) -> dict:
    """Metric 8's scale block: the two window scales, the per-frame spread, block medians, layer 0 after a per-frame
    s_fit gauge. fit = fit_gauge_scale(...) or None (no gauge), orc = oracle_scale(...)."""
    mm = 1e3
    fno = [int(wt.frames[n]) for n in idx]
    fs = orc["frame"]
    ff = fit["frame"] if fit else {}
    both = [f for f in fno if f in fs and f in ff]
    out = {"what": "POST-RESULT DIAGNOSTIC (not pre-registered; added after the first real result showed WT's metric "
                   "scale off by ~2.1x): WT also scored after one scale per window applied about phone 06's camera "
                   "centre (points along their rays, depth x s), duplicate merge after scaling",
           "s_star": {"value": _r(orc["s"], 4), "px": orc["px"], "frames": orc["frames"],
                      "frames_median": _r(orc["frames_median"], 4), "oracle": True,
                      "rule": "median over the pooled evaluation pixels (alpha AND reference hit AND WT layer 0) of "
                              "z0_ref / z0_WT (metric 1's s*)"},
           "s_fit": None if not fit or fit["s"] is None else
           {"value": _r(fit["s"], 4), "px": fit["px"], "frames": fit["frames"],
            "frames_median": _r(fit["frames_median"], 4), "oracle": False, "gauge": gauge_key,
            "gauge_method": fit["gauge"],
            "rule": f"median over the pooled pixels (alpha AND WT layer 0 AND gauge {gauge_key} hit; the reference is "
                    f"not used) of z0_gauge / z0_WT: s*'s rule with the one-phone fit {gauge_key} in place of the "
                    "reference"},
           "per_frame_spread": {"s_star_frame": _spread(fs[f] for f in fno if f in fs),
                                "s_fit_frame": _spread(ff[f] for f in fno if f in ff),
                                "s_fit_over_s_star_frame": _spread(ff[f] / fs[f] for f in both),
                                "corr_s_fit_s_star_frame": _corr([ff[f] for f in both], [fs[f] for f in both])},
           "per_frame": [{"frame": f, "s_star": _r(fs.get(f), 4), "s_fit": _r(ff.get(f), 4)} for f in fno]}
    # 16-frame blocks of the WT clip (by position in the clip, not-ok frames included in the numbering)
    blocks = []
    pos = {int(wt.frames[n]): n for n in range(len(wt.frames))}
    for b0 in range(0, len(wt.frames), BLOCK):
        fr = [f for f in fno if b0 <= pos[f] < b0 + BLOCK]
        blocks.append({"clip_frames": [b0, min(b0 + BLOCK, len(wt.frames)) - 1],
                       "s_star": _r(_med([fs[f] for f in fr if f in fs]), 4),
                       "s_fit": _r(_med([ff[f] for f in fr if f in ff]), 4) if ff else None})
    out["blocks16"] = blocks
    if orc.get("depths") is not None and ff:
        z0m, z0r, fid = orc["depths"]
        sfr = np.array([ff.get(int(f), np.nan) for f in fid])
        k = np.isfinite(sfr)
        e = sfr[k] * z0m[k] - z0r[k]
        out["l0_at_s_fit_frame"] = {"px": int(k.sum()), "med_mm": _r(mm * _med(np.abs(e))),
                                    "p90_mm": _r(mm * _pct(np.abs(e), 90)), "signed_med_mm": _r(mm * _med(e)),
                                    "what": "layer 0 after a per-frame s_fit (non-oracle per-frame gauge), WT's "
                                            "evaluation pixels of the frames where the gauge has a mesh"}
    return out


def evaluate(wt: WT.WTResult, baselines: list[MeshMethod], ref_verts: dict, idx: list[int], chamfer_idx: list[int],
             n_surf: int = N_SURF, sheet_idx: list[int] | None = None, seed: int = 0,
             scales: dict | None = None) -> dict:
    """Metrics of WT + every baseline over frames idx (indices into wt). scales {key: s} (metric 8, post-result
    diagnostic) adds the pseudo-methods "WT <variant> @<key>": WT with every depth x s about the camera centre, scored
    by the same pipeline (merge after scaling). Returns {"methods": {name: summary}, "sheet": dense layer stacks of the
    sheet frames, "role_xcheck": ...}."""
    roles = ROLES if wt.who == "couple" else (wt.who,)
    S = wt.mask.shape[-1]
    wt_name = f"WT {wt.variant}"
    scales = {k: float(s) for k, s in (scales or {}).items() if s is not None and np.isfinite(s)}
    sc_name = {k: f"{wt_name} @{k}" for k in scales}
    names = [wt_name] + list(sc_name.values()) + [b.name for b in baselines]
    accs = {k: _new_acc() for k in names}
    off = _wt_offsets(wt)
    z_all = wt.phone_xyz()[:, 2]                                   # float32: real WT may hold ~25 M points a window
    world_all = wt.world_xyz() if chamfer_idx else None
    xchk = [0, 0]
    Lw = wt.mask.shape[1]
    wl = {"valid": np.zeros(Lw, np.int64), "dup": np.zeros(Lw, np.int64), "pts": 0, "pts_out": 0}
    wl_sc = {k: np.zeros(Lw, np.int64) for k in scales}
    sheet = {}
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for j, n in enumerate(idx):
        K, R, tv = wt.K504[n], wt.R[n], wt.tvec[n]
        C = -R.T @ tv
        alpha = _read_alpha(wt.win, wt.who, wt.frames[n])
        msk = wt.mask[n]
        wt_px = msk.any(0)
        v, u = np.nonzero(alpha | wt_px)
        in_alpha = alpha[v, u]
        va, ua = v[in_alpha], u[in_alpha]
        sam_role = {r: _read_alpha(wt.win, r, wt.frames[n])[va, ua] for r in roles}
        ref_scene, ref_lut, ref_meshes = build_scene({r: ref_verts[r][n] for r in roles})
        zr, rr, nr = cast_pixels(ref_scene, ref_lut, K, R, tv, va, ua)
        if len(roles) == 2:
            one = sam_role["lead"] ^ sam_role["follow"]
            b = one & (nr >= 1)
            xchk[0] += int((b & (rr[:, 0] == np.where(sam_role["lead"], 0, 1))).sum())
            xchk[1] += int(b.sum())
        do_ch = n in chamfer_idx
        if do_ch:
            samples = sample_surface(ref_meshes, n_surf, rng)
            vis = visible_from(ref_scene, C, samples)
        # WT layers on the pixel list (all WT pixels, alpha or not; metrics 1-6 read the alpha ones)
        Ip = _wt_index(wt, off, n, v, u)                            # (P, L)
        zw = np.where(Ip >= 0, z_all[np.maximum(Ip, 0)], np.inf)
        fr = {"ref": zr}
        name = wt_name
        res = accumulate(accs[name], int(wt.frames[n]), zr, rr, nr, zw[in_alpha][:, :L_WT], sam_role, roles)
        fr[name] = res
        # how WT fills its layers (the open question: does it repeat the last surface?), on the evaluated pixels
        val = np.isfinite(zw[in_alpha][:, :L_WT])[res["ev"]]
        wl["valid"][:val.shape[1]] += val.sum(0)
        wl["dup"][:val.shape[1]] += (val & ~res["keep"][res["ev"]]).sum(0)
        wl["pts"] += int(msk.sum())
        wl["pts_out"] += int(msk[:, ~alpha].sum())
        if do_ch:
            _, _, keep_all = distinct_layers(zw)
            accumulate_chamfer(accs[name], world_all[Ip[keep_all]], ref_scene, samples, vis)
        # metric 8 (post-result diagnostic): WT x s about the camera centre, merged AFTER the scaling, same samples
        for k, s in scales.items():
            zs = zw.astype(np.float64) * s
            res_s = accumulate(accs[sc_name[k]], int(wt.frames[n]), zr, rr, nr, zs[in_alpha][:, :L_WT], sam_role, roles)
            fr[sc_name[k]] = res_s
            wl_sc[k][:val.shape[1]] += (val & ~res_s["keep"][res_s["ev"]]).sum(0)
            if do_ch:
                _, _, keep_s = distinct_layers(zs)
                accumulate_chamfer(accs[sc_name[k]], scale_about(world_all[Ip[keep_s]], C, s), ref_scene, samples,
                                   vis)
        for bm in baselines:
            if not bm.valid[n]:
                continue
            sc, lut, _ = build_scene({r: bm.verts[r][n] for r in roles})
            zb, _, _ = cast_pixels(sc, lut, K, R, tv, va, ua)
            zb = zb[:, :L_WT]
            res = accumulate(accs[bm.name], int(wt.frames[n]), zr, rr, nr, zb, sam_role, roles)
            fr[bm.name] = res
            if do_ch:
                kk = np.isfinite(res["zd"])
                pi, li = np.nonzero(kk)
                Xc = pixel_dirs(K, va[pi], ua[pi]) * res["zd"][pi, li][:, None]
                accumulate_chamfer(accs[bm.name], (Xc - tv) @ R, ref_scene, samples, vis)
        # Layer 0 on the SAME pixels for every method (frames where every method has a mesh / prediction): real WT's
        # edge-flyer filter drops layer 0 exactly where its depth is worst, so its own-pixel numbers can look better
        # than those of a mesh that covers every alpha pixel; this row compares like with like.
        if all(bm.valid[n] for bm in baselines):
            common = np.logical_and.reduce([fr[k]["ev"] for k in names])
            for k in names:
                accs[k]["common_frames"] += 1
                if common.any():
                    accs[k]["common_e"].append(fr[k]["zd"][common, 0] - zr[common, 0].astype(np.float64))
        if sheet_idx and n in sheet_idx:
            # rows under the reference: WT raw, WT x each diagnostic scale (metric 8), the sheet baseline
            stacks = [("WT", fr[name]["zd"][:, :4].astype(np.float32), fr[name]["ev"])]
            stacks += [(f"WT x {k} {s:.4f}", fr[sc_name[k]]["zd"][:, :4].astype(np.float32), fr[sc_name[k]]["ev"])
                       for k, s in scales.items()]
            if SHEET_BASELINE in fr:
                stacks.append((SHEET_BASELINE, fr[SHEET_BASELINE]["zd"][:, :4].astype(np.float32),
                               fr[SHEET_BASELINE]["ev"]))
            sheet[n] = {"va": va, "ua": ua, "S": S, "ref": zr[:, :4].astype(np.float32), "stacks": stacks}
        el = time.time() - t0
        log(f"frame {j + 1}/{len(idx)} (phone-06 frame {int(wt.frames[n])}{', chamfer' if do_ch else ''}) "
            f"{el:.0f} s, eta {el / (j + 1) * (len(idx) - j - 1):.0f} s")
    methods = {k: summarise(a, roles) for k, a in accs.items()}
    wt_layers = {"valid_px_per_layer": wl["valid"].tolist(),
                 "duplicate_frac_per_layer": [_r(d / v, 4) if v else None for d, v in zip(wl["dup"], wl["valid"])],
                 "points_outside_alpha_frac": _r(wl["pts_out"] / wl["pts"], 5) if wl["pts"] else None,
                 "what": "evaluated pixels: how many have each raw WT layer valid, and the fraction of those merged "
                         "as a duplicate (< 1 cm from the last kept layer); WT points of any layer outside the alpha"}
    if scales:
        wt_layers["duplicate_frac_per_layer_after_scale"] = {
            k: [_r(d / v, 4) if v else None for d, v in zip(wl_sc[k], wl["valid"])] for k in scales}
    return {"methods": methods, "sheet": sheet, "wt_layers": wt_layers, "scaled_names": sc_name,
            "role_xcheck": {"agree_frac": _r(xchk[0] / xchk[1], 4) if xchk[1] else None, "px": xchk[1],
                            "what": "reference role of the first hit vs the SAM role mask, on alpha pixels inside "
                                    "exactly one dancer's SAM mask"}}


def contact_sheet(wt: WT.WTResult, sheet: dict, path: Path, embrace: int | None) -> dict | None:
    import cv2
    if not sheet:
        return None
    S = next(iter(sheet.values()))["S"]
    allz = np.concatenate([np.ravel(s["ref"][np.isfinite(s["ref"])]) for s in sheet.values()])
    if not allz.size:
        return None
    lo, hi = float(np.percentile(allz, 1)), float(np.percentile(allz, 99))
    hi = max(hi, lo + 0.1)
    E = 0.10
    # one crop for every tile: the bounding box of the pixels shown, with a margin
    vs = np.concatenate([s["va"] for s in sheet.values()])
    us = np.concatenate([s["ua"] for s in sheet.values()])
    m = 8
    y0, y1 = max(0, vs.min() - m), min(S, vs.max() + m + 1)
    x0, x1 = max(0, us.min() - m), min(S, us.max() + m + 1)
    th = 300
    tw = int(round(th * (x1 - x0) / (y1 - y0)))

    def depth_img(va, ua, z):
        img = np.full((S, S, 3), 255, np.uint8)
        k = np.isfinite(z)
        if k.any():
            q = np.clip((z[k] - lo) / (hi - lo), 0, 1)
            col = cv2.applyColorMap((q * 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
            img[va[k], ua[k]] = col
        return img

    def err_img(va, ua, e):
        img = np.full((S, S, 3), 235, np.uint8)             # light grey outside the alpha (0 error is white)
        img[va, ua] = 150                                   # alpha pixels without an evaluated layer 0: dark grey
        k = np.isfinite(e)
        if k.any():
            q = np.clip((e[k] / E + 1) / 2, 0, 1)
            # blue (method nearer) - white - red (method farther); BGR
            a = np.abs(2 * q - 1)
            b = np.where(q < 0.5, 255, 255 * (1 - a))
            r = np.where(q > 0.5, 255, 255 * (1 - a))
            g = 255 * (1 - a)
            img[va[k], ua[k]] = np.stack([b, g, r], 1).astype(np.uint8)
        return img

    def tile(img, text):
        t = cv2.resize(img[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_NEAREST)
        cv2.putText(t, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        return t

    rows = []
    for n in sorted(sheet):
        s = sheet[n]
        va, ua = s["va"], s["ua"]
        fno = int(wt.frames[n])
        tag = f"frame {fno}{' EMBRACE' if n == embrace else ''}"
        rgb = wt.rgb[n][:, :, ::-1].copy() if wt.rgb is not None else np.full((S, S, 3), 128, np.uint8)
        for label, z, ev in [("reference", s["ref"], None)] + list(s["stacks"]):
            is_ref = ev is None
            row = [tile(rgb if is_ref else np.full((S, S, 3), 255, np.uint8), tag if is_ref else label)]
            if not is_ref and " x " in label:
                cv2.putText(row[0], "post-result diagnostic", (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1,
                            cv2.LINE_AA)
                cv2.putText(row[0], "ORACLE scale" if "s*" in label else "non-oracle scale (one-phone fit)", (4, 54),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            short = " ".join(label.split(" ")[:3]) if " x " in label else label          # "WT x s_fit"
            row += [tile(depth_img(va, ua, z[:, l]), f"{short} L{l}") for l in range(4)]
            if is_ref:
                leg = np.full((S, S, 3), 255, np.uint8)
                row.append(tile(leg, f"depth {lo:.2f}-{hi:.2f} m turbo"))
                cv2.putText(row[-1], f"err +-{E * 100:.0f} cm: blue nearer", (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (0, 0, 0), 1, cv2.LINE_AA)
                cv2.putText(row[-1], "layers: distinct (<1 cm merged)", (4, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (0, 0, 0), 1, cv2.LINE_AA)
            else:
                with np.errstate(invalid="ignore"):
                    e = np.where(ev, z[:, 0] - s["ref"][:, 0], np.nan)
                row.append(tile(err_img(va, ua, e), f"{short} L0 - ref"))
            rows.append(np.concatenate(row, 1))
    img = np.concatenate(rows, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {"depth_range_m": [round(lo, 3), round(hi, 3)], "err_range_m": E, "frames": [int(wt.frames[n]) for n in sorted(sheet)]}


def _fmt(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_md(rep: dict, path: Path) -> None:
    M = rep["methods"]
    g = lambda m, *ks: _dig(M[m], ks)  # noqa: E731
    L = [f"# World Tracing geometry benchmark: {rep['variant']}{' (FAKE: perfect-WT stand-in)' if rep['fake'] else ''}",
         "",
         f"Pre-registered in docs/WORLD_TRACING.md 2.1 (module doc of mono4d/wt_geometry.py has every definition). "
         f"Window {rep['window']} ({rep['window_s'][0]:g}-{rep['window_s'][1]:g} s), phone 06, WT 504 grid; reference = "
         f"8-phone MAMMA fit ray-cast on the same pixels. {rep['frames_evaluated']} frames evaluated "
         f"(phone-06 frames {rep['frames_excluded_not_ok']} excluded: registration not ok), chamfer on "
         f"{len(rep['chamfer_frames'])} frames, {rep['params']['n_surf']} surface samples per frame. "
         f"WT npz: `{rep['pod_out']}`.", "",
         f"Reference first-hit role vs SAM role masks: {_fmt(rep['role_xcheck']['agree_frac'], 3)} agree "
         f"({rep['role_xcheck']['px']} px).", "",
         f"WT meta: {json.dumps(rep['wt_meta'])}. Raw WT layers on the evaluated pixels: valid "
         f"{rep['wt_layers']['valid_px_per_layer']}, merged as duplicates {rep['wt_layers']['duplicate_frac_per_layer']}; "
         f"points outside the alpha {rep['wt_layers']['points_outside_alpha_frac']}.", ""]
    if rep["baselines_skipped"]:
        L += ["Baselines skipped: " + "; ".join(f"`{k}`: {v}" for k, v in rep["baselines_skipped"].items()), ""]
    sd = rep.get("scale_diag")
    if sd and sd.get("applied"):
        L += ["Rows `WT ... x s_fit` / `WT ... x s*` are a **post-result diagnostic** (metric 8, added after the first "
              "real result, not pre-registered; no rule rides on them): WT with every depth multiplied by one scale per "
              "window about phone 06's camera centre, then the same pipeline (1 cm merge after scaling). s_fit is "
              "non-oracle (fitted to the one-phone fit, never to the reference), s* is the oracle. The raw WT row is "
              "the headline. Details in the last section.", ""]
    L += ["## Depth along the rays of phone 06 (mm)", "",
          "| method | frames | coverage | L0 med | L0 p90 | L0 signed | L0 med, common px | s* | L0 med @s* "
          "| L0 med @s_frame | lead | follow | lead @s* | follow @s* | gap | gap @s* | lead (px diff) | follow (px diff) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in M:
        L.append(f"| {rep['labels'].get(m, m)} | {g(m, 'frames')} | {_fmt(g(m, 'coverage'), 3)} | "
                 f"{_fmt(g(m, 'layer0', 'med_mm'))} | {_fmt(g(m, 'layer0', 'p90_mm'))} | "
                 f"{_fmt(g(m, 'layer0', 'signed_med_mm'))} | {_fmt(g(m, 'layer0_common', 'med_mm'))} | "
                 f"{_fmt(g(m, 'layer0', 's_star'), 4)} | "
                 f"{_fmt(g(m, 'layer0', 'med_mm_sstar'))} | {_fmt(g(m, 'layer0', 'med_mm_sframe'))} | "
                 f"{_fmt(g(m, 'dancer', 'lead', 'med_abs_mm'))} | {_fmt(g(m, 'dancer', 'follow', 'med_abs_mm'))} | "
                 f"{_fmt(g(m, 'dancer', 'lead', 'med_abs_mm_sstar'))} | "
                 f"{_fmt(g(m, 'dancer', 'follow', 'med_abs_mm_sstar'))} | {_fmt(g(m, 'gap', 'med_mm'))} | "
                 f"{_fmt(g(m, 'gap', 'med_mm_sstar'))} | {_fmt(g(m, 'dancer', 'lead', 'med_abs_mm_pxdiff'))} | "
                 f"{_fmt(g(m, 'dancer', 'follow', 'med_abs_mm_pxdiff'))} |")
    cpx = next((M[m]["layer0_common"]["px"] for m in M if "layer0_common" in M[m]), None)
    L += ["", "L0 = layer 0 (visible surface) |z - z_ref| pooled over pixels; signed < 0 = nearer than the unclothed "
          "reference; common px = the pixels where every method (and the reference) has layer 0, on the frames where "
          f"every method has a result ({_fmt(cpx)} px; real WT's edge-flyer filter removes its worst layer-0 pixels from "
          "its own pixel set); s* = one oracle scale per window (diagnostic); lead / follow = per-frame along-ray error "
          "of the dancer's median depth (method median minus reference median over the same pixels), median |.| over "
          "frames; px diff = the per-frame median of the per-pixel error instead; gap = couple depth-gap error.", "",
          "## Hidden layers", "",
          "| method | hidden-1 px | with 2nd layer | hidden-1 depth | thickness | thickness signed | partner px | "
          "partner recall 5 cm | 10 cm | unambiguous 5 cm | hidden layers only 5 cm | lead behind follow 5 cm | "
          "any order 5 cm | spurious deep 5 cm | layer count = ref | = ref merged | mean distinct | mean ref | "
          "non-monotone |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in M:
        L.append(f"| {rep['labels'].get(m, m)} | {_fmt(g(m, 'hidden1', 'px'))} | "
                 f"{_fmt(g(m, 'hidden1', 'frac_with_layer'), 3)} | "
                 f"{_fmt(g(m, 'hidden1', 'depth_med_mm'))} | {_fmt(g(m, 'hidden1', 'thick_med_mm'))} | "
                 f"{_fmt(g(m, 'hidden1', 'thick_signed_med_mm'))} | {_fmt(g(m, 'partner', 'px'))} | "
                 f"{_fmt(g(m, 'partner', 'recall_5cm'), 3)} | {_fmt(g(m, 'partner', 'recall_10cm'), 3)} | "
                 f"{_fmt(g(m, 'partner', 'follow_behind_lead_unambiguous', 'recall_5cm'), 3)} | "
                 f"{_fmt(g(m, 'partner', 'follow_behind_lead_hidden_layers_only_5cm'), 3)} | "
                 f"{_fmt(g(m, 'partner', 'lead_behind_follow', 'recall_5cm'), 3)} | "
                 f"{_fmt(g(m, 'partner', 'any_order', 'recall_5cm'), 3)} | "
                 f"{_fmt(g(m, 'spurious', 'frac_5cm'), 3)} | {_fmt(g(m, 'layers', 'eq_frac'), 3)} | "
                 f"{_fmt(g(m, 'layers', 'eq_frac_ref_merged'), 3)} | {_fmt(g(m, 'layers', 'mean_distinct'), 2)} | "
                 f"{_fmt(g(m, 'layers', 'mean_ref'), 2)} | {_fmt(g(m, 'layers', 'non_monotone_frac'), 3)} |")
    L += ["", "hidden-1 = the same dancer's back (reference hits 1 and 2 on one dancer, >= 1 cm apart; the depth errors "
          "are on the pixels where the method has >= 2 distinct layers, 'with 2nd layer' = that fraction of the eligible "
          "pixels), mm; partner recall (pre-registered) = where the ray hits the LEAD first and later enters the FOLLOW, "
          "any distinct layer within 5 / 10 cm of the follow's entry depth; unambiguous = the same on the pixels "
          "where the follow's entry is > 5 cm from every other reference hit (in a close embrace the lead's back alone "
          "would otherwise count); hidden layers only = a distinct layer >= 1 must match (a far-off layer 0 cannot count; "
          "where the follow touches a thin part of the lead the entry merges into layer 0 and even a perfect WT misses); "
          "lead behind follow / any order = the reverse order and both pooled (diagnostics); "
          "spurious = distinct deeper layers within 5 cm of no reference hit; layer count = distinct layers vs "
          "reference hits (capped at 6).", ""]
    wt_name = next((m for m in M if m.startswith("WT ")), None)
    conf = g(wt_name, "layers", "confusion_ref_rows_method_cols_0to6") if wt_name else None
    if conf:
        L += [f"Layer-count confusion of {rep['labels'].get(wt_name, wt_name)} (rows: reference hits, capped at 6; "
              "columns: distinct WT layers; pixel counts):", "",
              "| ref hits / WT layers | 1 | 2 | 3 | 4 | 5 | 6 |", "|---|---|---|---|---|---|---|"]
        L += [f"| {i} | " + " | ".join(str(conf[i][j]) for j in range(1, 7)) + " |" for i in range(1, 7)]
        L.append("")
    L += [
          "## Chamfer in the world (3 cm)", "",
          "| method | frames | points / frame | accuracy med mm | p90 mm | % < 3 cm | completeness | visible | hidden |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in M:
        L.append(f"| {rep['labels'].get(m, m)} | {_fmt(g(m, 'chamfer', 'frames'))} | "
                 f"{_fmt(g(m, 'chamfer', 'points_med'))} | {_fmt(g(m, 'chamfer', 'acc_med_mm'))} | "
                 f"{_fmt(g(m, 'chamfer', 'acc_p90_mm'))} | {_pc(g(m, 'chamfer', 'acc_lt3cm'))} | "
                 f"{_pc(g(m, 'chamfer', 'comp_3cm'))} | {_pc(g(m, 'chamfer', 'comp_visible'))} | "
                 f"{_pc(g(m, 'chamfer', 'comp_hidden'))} |")
    vf = next((M[m]["chamfer"]["visible_frac_of_samples"] for m in M if "chamfer" in M[m]), None)
    L += ["", f"Visible = reference samples that are the first hit from phone 06 ({_pc(vf)} of the samples). "
          "Mesh baselines contribute their hits inside the alpha only, like WT.", ""]
    if rep.get("sheet"):
        L += [f"Contact sheet `sheet.jpg`: frames {rep['sheet']['frames']} (embrace {rep['embrace_frame']}), depth "
              f"{rep['sheet']['depth_range_m'][0]}-{rep['sheet']['depth_range_m'][1]} m on one turbo scale, layer-0 "
              f"error +-{rep['sheet']['err_range_m'] * 100:.0f} cm (blue = nearer than the reference).", ""]
    for m, info in rep.get("baseline_info", {}).items():
        if info.get("checks"):
            L.append(f"{m} checks: {json.dumps(info['checks'])}")
    if sd:
        L += [""] + scale_md(rep)
    L.append(f"\nRun time {rep['seconds']:.0f} s.")
    path.write_text("\n".join(L) + "\n", newline="\n")


def scale_md(rep: dict) -> list[str]:
    """Metric 8's section of metrics.md."""
    sd, wt_layers, M = rep["scale_diag"], rep["wt_layers"], rep["methods"]
    L = ["## Post-result diagnostic: WT at a fitted scale (metric 8, not pre-registered)", "",
         "Added 2026-12-20 after the first real result (WT's metric scale off by ~2.1x), so that the hidden-layer and "
         "chamfer numbers, which the pre-registration measures at WT's raw scale, also say something about WT's "
         "scale-free geometry. No decision rides on these rows; the raw WT row stays the headline.", ""]
    f, s = sd.get("s_fit"), sd["s_star"]
    if f:
        L.append(f"- **s_fit = {_fmt(f['value'], 4)}** (non-oracle): {f['rule']}. {f['px']} px over {f['frames']} "
                 f"frames; median of the per-frame medians {_fmt(f['frames_median'], 4)}.")
    else:
        L.append(f"- s_fit: not computed ({sd.get('s_fit_skipped', 'no gauge')}).")
    L.append(f"- **s* = {_fmt(s['value'], 4)}** (ORACLE): {s['rule']}. {s['px']} px over {s['frames']} frames; median "
             f"of the per-frame medians {_fmt(s['frames_median'], 4)}; equal to metric 1's s*: "
             f"{s.get('equals_metric1_s_star')}.")
    L += ["- In the tables, a scaled row's `s*` column is the oracle scale LEFT after its scale (1 for `x s*`), and its "
          "`L0 med @s*` equals the raw row's; `lead @s*` / `follow @s*` / `gap @s*` of the raw row equal `lead` / "
          "`follow` / `gap` of the `x s*` row.", ""]
    ps = sd["per_frame_spread"]
    L += ["Per-frame scale spread (one value per evaluated frame):", "",
          "| per-frame scale | frames | p10 | p50 | p90 | min | max | (p90 - p10) / p50 |", "|---|---|---|---|---|---|---|---|"]
    for key, lab in (("s_star_frame", "oracle s* of the frame (vs reference)"),
                     ("s_fit_frame", "s_fit ratio of the frame (vs gauge, non-oracle)"),
                     ("s_fit_over_s_star_frame", "s_fit / s* of the frame (the gauge's bias through WT's pixels)")):
        q = ps[key]
        L.append(f"| {lab} | {q.get('n', 0)} | {_fmt(q.get('p10'), 4)} | {_fmt(q.get('p50'), 4)} | "
                 f"{_fmt(q.get('p90'), 4)} | {_fmt(q.get('min'), 4)} | {_fmt(q.get('max'), 4)} | "
                 f"{_fmt(q.get('p90_minus_p10_over_p50'), 4)} |")
    L += ["", f"Correlation of the per-frame s_fit and s* over frames: {_fmt(ps.get('corr_s_fit_s_star_frame'), 3)}."]
    g = sd.get("gauge_own_oracle_scale")
    if g:
        L.append(f"The gauge's own oracle scale against the reference (its baseline row): s* {_fmt(g['s_star'], 4)}, "
                 f"per frame median {_fmt(g['s_frame_median'], 4)}, p10-p90 {g['s_frame_p10_p90']}.")
    l0f, l0o = sd.get("l0_at_s_fit_frame"), sd.get("l0_at_s_star_frame")
    if l0f or l0o:
        L.append(f"Layer 0 after a PER-FRAME scale (mm, median / p90 |error|): non-oracle per-frame s_fit "
                 f"{_fmt(_dig(l0f, ['med_mm']))} / {_fmt(_dig(l0f, ['p90_mm']))} (signed {_fmt(_dig(l0f, ['signed_med_mm']))}); "
                 f"oracle per-frame s* {_fmt(_dig(l0o, ['med_mm']))} / {_fmt(_dig(l0o, ['p90_mm']))}.")
    L += ["", "Medians of the per-frame scales per 16-frame block of the WT clip (WT's long-video window stride; clip "
          "positions, the excluded frames count in the numbering):", "",
          "| clip frames | " + " | ".join(f"{b['clip_frames'][0]}-{b['clip_frames'][1]}" for b in sd["blocks16"]) + " |",
          "|---|" + "---|" * len(sd["blocks16"]),
          "| s* | " + " | ".join(_fmt(b["s_star"], 4) for b in sd["blocks16"]) + " |"]
    if any(b.get("s_fit") is not None for b in sd["blocks16"]):
        L.append("| s_fit | " + " | ".join(_fmt(b["s_fit"], 4) for b in sd["blocks16"]) + " |")
    da = wt_layers.get("duplicate_frac_per_layer_after_scale")
    if da:
        L += ["", f"Raw WT layers merged as duplicates (< 1 cm) at raw scale {wt_layers['duplicate_frac_per_layer']}; "
              "after the scaling: " + "; ".join(f"{k} {v}" for k, v in da.items()) + "."]
    # a single scale multiplies the front-to-back relief too: show the body thickness itself (hidden-1 pixels)
    th = [(m, _dig(M[m], ["hidden1"])) for m in M if _dig(M[m], ["hidden1", "thick_method_med_mm"]) is not None]
    if th:
        L += ["", "Body thickness on the hidden-1 pixels (front surface to the same dancer's back; median mm over each "
              "method's own hidden-1 pixels; the error columns of the hidden-layer table are medians of the per-pixel "
              "differences, so they need not equal the difference of these medians):", "",
              "| method | thickness, method | thickness, reference | thickness error signed | thickness abs error |",
              "|---|---|---|---|---|"]
        for m, h in th:
            L.append(f"| {rep['labels'].get(m, m)} | {_fmt(h['thick_method_med_mm'])} | {_fmt(h['thick_ref_med_mm'])} | "
                     f"{_fmt(h.get('thick_signed_med_mm'))} | {_fmt(h.get('thick_med_mm'))} |")
    return L


def _dig(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _pc(x):
    return "-" if x is None else f"{100 * x:.1f}"


def default_out(variant: str, fake: bool) -> Path:
    return (GEOM / "_fake" / variant) if fake else (GEOM / variant)


def _baseline_name(key: str) -> str:
    return FIT_BASELINES[key][0] if key in FIT_BASELINES else key


def scaled_labels(variant: str, applied: dict, gauge_key: str | None, fake: bool) -> dict:
    lab = {}
    for name, a in applied.items():
        tag = "ORACLE" if a["oracle"] else f"non-oracle, gauge {gauge_key}"
        lab[name] = f"WT {variant}{' (fake)' if fake else ''} x {a['key']} {a['scale']:.4f} [post-result diagnostic, {tag}]"
    return lab


def run(variant: str = "A_couple_s42", pod_out: Path = WT.POD_OUT, frames_step: int = 1,
        chamfer_step: int = CHAMFER_STEP, n_surf: int = N_SURF, out: Path | None = None,
        baselines=DEFAULT_BASELINES, sheet: bool = True, wt: WT.WTResult | None = None,
        gauge: str | None = GAUGE, scaled: bool = True) -> dict:
    """gauge = the one-phone fit (a baseline key) the non-oracle scale s_fit is fitted against; scaled = add metric 8's
    post-result diagnostic rows (WT x s_fit, WT x s*)."""
    t_start = time.time()
    if wt is None and not (Path(pod_out) / f"wt_{variant}.npz").exists():
        raise SystemExit(f"{Path(pod_out) / f'wt_{variant}.npz'} does not exist (the pod has not delivered it yet?); "
                         f"the perfect-WT stand-in runs with --pod-out {WR.POD_OUT_FAKE}")
    wt = wt or WT.load(variant, pod_out=Path(pod_out), with_rgb=sheet)
    fake = bool(wt.meta.get("fake"))
    out = Path(out) if out else default_out(wt.variant, fake)
    roles = ROLES if wt.who == "couple" else (wt.who,)
    ok_idx = [n for n in range(len(wt.frames)) if wt.ok[n]]
    idx = ok_idx[::max(1, frames_step)]
    ch_idx = idx[::max(1, chamfer_step)] if chamfer_step > 0 else []
    log(f"{wt.variant}{' (FAKE)' if fake else ''}: {len(wt.frames)} frames, {len(ok_idx)} ok, evaluating {len(idx)}, "
        f"chamfer on {len(ch_idx)}; pod_out {pod_out}")
    ref_verts = WR.role_verts(WT.WORK / "smplx", wt.t_ref)
    bl, skipped = load_baselines(wt.win, wt.t_ref, baselines, roles) if baselines else ([], {})
    emb, emb_cnt = embrace_frame(ref_verts, idx)
    sheet_idx = None
    if sheet and len(idx) >= 1:
        cand = sorted({idx[len(idx) // 6], idx[len(idx) // 2], idx[(5 * len(idx)) // 6]})
        if emb not in cand:
            cand[int(np.argmin([abs(c - emb) for c in cand]))] = emb
        sheet_idx = sorted(set(cand))
    # metric 8 (post-result diagnostic): the non-oracle gauge s_fit (never sees the reference) and the oracle s*
    scale_diag, scales, applied, gauge_skip = None, {}, {}, None
    if scaled:
        gmm = None
        if gauge:
            gmm = next((b for b in bl if b.name == _baseline_name(gauge)), None)
            if gmm is None:
                gl, gs = load_baselines(wt.win, wt.t_ref, (gauge,), roles)
                gmm = gl[0] if gl else None
                gauge_skip = gs.get(gauge)
        t1 = time.time()
        fit = fit_gauge_scale(wt, gmm, idx, roles) if gmm is not None else None
        orc = oracle_scale(wt, ref_verts, idx, roles)
        scale_diag = scale_diagnostics(wt, idx, fit, orc, gauge if gmm is not None else None)
        if gauge and gmm is None:
            scale_diag["s_fit_skipped"] = gauge_skip or f"gauge {gauge} not available"
        for key, val in (("s_fit", fit["s"] if fit else None), ("s*", orc["s"])):
            if val is not None and np.isfinite(val):
                scales[key] = float(val)
                applied[f"WT {wt.variant} @{key}"] = {"key": key, "scale": round(float(val), 6),
                                                      "oracle": key == "s*"}
        scale_diag["applied"] = applied
        log(f"scale gauges ({time.time() - t1:.0f} s): s_fit {scale_diag['s_fit'] and scale_diag['s_fit']['value']} "
            f"(non-oracle, gauge {gauge if gmm is not None else 'none'}), s* {scale_diag['s_star']['value']} (oracle)")
    res = evaluate(wt, bl, ref_verts, idx, ch_idx, n_surf, sheet_idx, scales=scales)
    labels = {f"WT {wt.variant}": f"WT {wt.variant}{' (fake)' if fake else ''}",
              **scaled_labels(wt.variant, applied, gauge, fake), **{b.name: b.label for b in bl}}
    if scale_diag is not None:
        m_orc = res["methods"][f"WT {wt.variant}"].get("layer0", {})
        # the pre-pass s* must be metric 1's s* (same pixels, same rule)
        scale_diag["s_star"]["equals_metric1_s_star"] = (m_orc.get("s_star") == scale_diag["s_star"]["value"])
        scale_diag["l0_at_s_star_frame"] = {"med_mm": m_orc.get("med_mm_sframe"), "p90_mm": m_orc.get("p90_mm_sframe")}
        gname = scale_diag["s_fit"]["gauge_method"] if scale_diag.get("s_fit") else None
        if gname and gname in res["methods"]:
            gl0 = res["methods"][gname].get("layer0", {})
            scale_diag["gauge_own_oracle_scale"] = {
                "s_star": gl0.get("s_star"), "s_frame_median": gl0.get("s_frame_median"),
                "s_frame_p10_p90": gl0.get("s_frame_p10_p90"), "signed_med_mm": gl0.get("signed_med_mm"),
                "what": "the gauge fit's own oracle scale against the reference (its depth bias), from its baseline row"}
    rep = {"schema": "dancecap.mono4d.worldtracing.geometry/1", "variant": wt.variant, "fake": fake,
           "pod_out": str(pod_out), "window": wt.win, "window_s": list(WT.WINDOWS[wt.win]), "who": wt.who,
           "frames_evaluated": len(idx), "frames_excluded_not_ok": [int(f) for f in wt.frames[~wt.ok]],
           "chamfer_frames": [int(wt.frames[n]) for n in ch_idx], "embrace_frame": int(wt.frames[emb]),
           "embrace_contacts": int(emb_cnt[emb]),
           "params": {"frames_step": frames_step, "chamfer_step": chamfer_step, "n_surf": n_surf, "dup_m": DUP_M,
                      "partner_tol_m": list(PARTNER_TOL_M), "chamfer_tol_m": CHAMFER_TOL_M, "vis_tol_m": VIS_TOL_M,
                      "min_role_px": MIN_ROLE_PX, "dt_tol_s": DT_TOL, "layers": L_WT},
           "wt_meta": {**{k: wt.meta.get(k) for k in ("config", "seed", "window_scale", "fake",
                                                       "intrinsics_fit_p95_px_max")},
                       # WT's own focal (frame 0's, ray gauge) vs phone 06's on the same grid: depth z is kept as WT
                       # predicts it, so a focal mismatch shows up as a depth / scale error, not as a pixel shift
                       "f_wt_px": _r(float(wt.K_wt[0, 0, 0]), 1), "f_504_px": _r(float(wt.K504[0, 0, 0]), 1)},
           "role_xcheck": res["role_xcheck"], "wt_layers": res["wt_layers"], "labels": labels,
           "methods": res["methods"], "scale_diag": scale_diag,
           "baselines_skipped": skipped, "baseline_info": {b.name: b.info for b in bl}}
    out.mkdir(parents=True, exist_ok=True)
    if sheet:
        rep["sheet"] = contact_sheet(wt, res["sheet"], out / "sheet.jpg", emb)
    rep["seconds"] = round(time.time() - t_start, 1)
    (out / "metrics.json").write_text(json.dumps(rep, indent=1), newline="\n")
    write_md(rep, out / "metrics.md")
    for m, s in rep["methods"].items():
        log(f"{labels.get(m, m)}: L0 med {_dig(s, ['layer0', 'med_mm'])} mm, s* {_dig(s, ['layer0', 's_star'])}, partner recall "
            f"{_dig(s, ['partner', 'recall_5cm'])}, acc {_dig(s, ['chamfer', 'acc_med_mm'])} mm, comp "
            f"{_dig(s, ['chamfer', 'comp_3cm'])}")
    log(f"wrote {out}/metrics.json, metrics.md{', sheet.jpg' if sheet else ''} in {rep['seconds']:.0f} s")
    return rep


# ------------------------------------------------------------------------------------------------ compare


def seed_diff(a: WT.WTResult, b: WT.WTResult) -> dict:
    """Layer-0 depth difference of two WT runs of the same window and alpha (frames matched by time within 5 ms, ok frames,
    pixels where both have layer 0), and how often their distinct layer counts agree."""
    k, valid = _align(b.t_ref, a.t_ref)
    d_all, eq, tot = [], 0, 0
    pa, pb = [], []
    za, zb = a.phone_xyz()[:, 2], b.phone_xyz()[:, 2]
    offa = np.concatenate([[0], np.cumsum(a.mask.reshape(len(a.mask), -1).sum(1))])
    offb = np.concatenate([[0], np.cumsum(b.mask.reshape(len(b.mask), -1).sum(1))])
    for n in range(len(a.frames)):
        if not (valid[n] and a.ok[n] and b.ok[k[n]]):
            continue
        m = k[n]
        Za = np.full(a.mask[n].shape, np.inf)
        Za[a.mask[n]] = za[offa[n]:offa[n + 1]]
        Zb = np.full(b.mask[m].shape, np.inf)
        Zb[b.mask[m]] = zb[offb[m]:offb[m + 1]]
        both = np.isfinite(Za[0]) & np.isfinite(Zb[0])
        if not both.any():
            continue
        d_all.append(np.abs(Za[0][both] - Zb[0][both]))
        pa.append(Za[0][both].astype(np.float64))
        pb.append(Zb[0][both].astype(np.float64))
        _, na, _ = distinct_layers(Za[:, both].T)
        _, nb, _ = distinct_layers(Zb[:, both].T)
        eq += int((na == nb).sum())
        tot += int(both.sum())
    d = np.concatenate(d_all) if d_all else np.zeros(0)
    out = {"a": a.variant, "b": b.variant, "px": int(len(d)), "l0_med_mm": _r(1e3 * _med(d)),
           "l0_p90_mm": _r(1e3 * _pct(d, 90)), "distinct_count_eq_frac": _r(eq / tot, 4) if tot else None}
    # post-result diagnostic (metric 8): the seeds may differ in metric scale as well; b x (median za / zb) about the
    # camera centre, then the same layer-0 difference = the scale-free seed-to-seed variation
    if pa:
        za0, zb0 = np.concatenate(pa), np.concatenate(pb)
        ratio = _med(za0 / zb0)
        da = np.abs(za0 - ratio * zb0)
        out.update({"scale_a_over_b": _r(ratio, 4), "l0_med_mm_scale_aligned": _r(1e3 * _med(da)),
                    "l0_p90_mm_scale_aligned": _r(1e3 * _pct(da, 90))})
    return out


def compare(variants: list[str], pod_out: Path | None = None, root: Path = GEOM, out: Path | None = None) -> dict:
    """pod_out None = the npz folder each metrics.json was computed from (so `--root .../_fake` pairs the fake npz)."""
    out = Path(out) if out else Path(root)
    reps = {}
    for v in variants:
        p = Path(root) / v / "metrics.json"
        if not p.exists():
            log(f"{p} missing: run `python -m dancecap.mono4d.wt_geometry run --variant {v}` first")
            continue
        reps[v] = json.loads(p.read_text())
    groups = {}
    for v in reps:
        win, who, seed = WT.parse_variant(v)
        groups.setdefault((win, who), []).append(v)
    seeds = []
    for (win, who), vs in groups.items():
        if len(vs) < 2:
            continue
        loaded = {v: WT.load(v, pod_out=Path(pod_out or reps[v].get("pod_out") or WT.POD_OUT), with_rgb=False)
                  for v in vs}
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                seeds.append(seed_diff(loaded[vs[i]], loaded[vs[j]]))
    rows = []
    seen_base = set()
    for v, rep in reps.items():
        # a baseline's numbers depend on the window AND the alpha (couple / lead / follow pixels and reference meshes):
        # one row per (window, who, baseline), never a couple-alpha row standing in for a lead-only variant
        who = rep.get("who") or WT.parse_variant(v)[1]
        for m, s in rep["methods"].items():
            is_wt = m.startswith("WT ")
            if not is_wt and (rep["window"], who, m) in seen_base:
                continue
            if not is_wt:
                seen_base.add((rep["window"], who, m))
            sd = rep.get("scale_diag") or {}
            ap = (sd.get("applied") or {}).get(m)
            rows.append({"variant": v, "window": rep["window"], "method": rep["labels"].get(m, m), "fake": rep["fake"],
                         # metric 8 (post-result diagnostic): the scale a scaled WT row applied; the window's
                         # non-oracle s_fit on the raw WT row
                         "x_scale": ap["scale"] if ap else None,
                         "s_fit": _dig(sd, ["s_fit", "value"]) if m == f"WT {v}" else None,
                         "l0_med_mm": _dig(s, ["layer0", "med_mm"]), "l0_signed_mm": _dig(s, ["layer0", "signed_med_mm"]),
                         "s_star": _dig(s, ["layer0", "s_star"]), "l0_med_sstar_mm": _dig(s, ["layer0", "med_mm_sstar"]),
                         "lead_mm": _dig(s, ["dancer", "lead", "med_abs_mm"]),
                         "follow_mm": _dig(s, ["dancer", "follow", "med_abs_mm"]), "gap_mm": _dig(s, ["gap", "med_mm"]),
                         "hid1_mm": _dig(s, ["hidden1", "depth_med_mm"]), "thick_mm": _dig(s, ["hidden1", "thick_med_mm"]),
                         "l0_common_mm": _dig(s, ["layer0_common", "med_mm"]),
                         "recall5": _dig(s, ["partner", "recall_5cm"]),
                         "recall5_unamb": _dig(s, ["partner", "follow_behind_lead_unambiguous", "recall_5cm"]),
                         "recall5_any": _dig(s, ["partner", "any_order", "recall_5cm"]),
                         "spurious5": _dig(s, ["spurious", "frac_5cm"]),
                         "layer_eq": _dig(s, ["layers", "eq_frac"]), "acc_mm": _dig(s, ["chamfer", "acc_med_mm"]),
                         "comp": _dig(s, ["chamfer", "comp_3cm"]), "comp_hidden": _dig(s, ["chamfer", "comp_hidden"])})
    res = {"schema": "dancecap.mono4d.worldtracing.geometry_compare/1", "variants": list(reps), "rows": rows,
           "seed_to_seed": seeds, "pod_out": str(pod_out), "root": str(root)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.json").write_text(json.dumps(res, indent=1), newline="\n")
    cols = ["window", "variant", "method", "l0_med_mm", "l0_signed_mm", "l0_common_mm", "s_star", "s_fit", "x_scale",
            "l0_med_sstar_mm", "lead_mm", "follow_mm", "gap_mm", "hid1_mm", "thick_mm", "recall5", "recall5_unamb",
            "recall5_any", "spurious5", "layer_eq", "acc_mm", "comp", "comp_hidden"]
    L = ["# World Tracing geometry: variants compared", "",
         "mm unless noted; definitions in mono4d/wt_geometry.py. Baseline rows appear once per window and alpha (couple / "
         "lead / follow); recall5 = the pre-registered occluded-partner recall (follow behind the lead), recall5_any = "
         "either dancer behind the other (on window A phone 06 mostly sees the lead behind the follow). Rows with an "
         "x_scale are the post-result diagnostic (metric 8: WT x s_fit, non-oracle, or x s*, ORACLE; not "
         "pre-registered); s_fit = the window's non-oracle gauge scale, on the raw WT row.", "",
         "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        L.append("| " + " | ".join(_fmt(r[c], 4 if c in ("x_scale", "s_star", "s_fit", "recall5", "recall5_unamb",
                                                          "recall5_any", "spurious5", "layer_eq", "comp",
                                                          "comp_hidden") else 1) for c in cols) + " |")
    if seeds:
        L += ["", "## Seed to seed (same window and alpha)", "", "| a | b | px | layer-0 diff med mm | p90 mm | "
              "distinct count equal | scale a / b | layer-0 diff med mm, scale-aligned | p90 mm, scale-aligned |",
              "|---|---|---|---|---|---|---|---|---|"]
        for s in seeds:
            L.append(f"| {s['a']} | {s['b']} | {s['px']} | {_fmt(s['l0_med_mm'])} | {_fmt(s['l0_p90_mm'])} | "
                     f"{_fmt(s['distinct_count_eq_frac'], 3)} | {_fmt(s.get('scale_a_over_b'), 4)} | "
                     f"{_fmt(s.get('l0_med_mm_scale_aligned'))} | {_fmt(s.get('l0_p90_mm_scale_aligned'))} |")
        L += ["", "Scale-aligned = b multiplied by the pooled median of z0_a / z0_b about the camera centre (post-result "
              "diagnostic: the seeds' scale-free difference)."]
    elif any(len(v) > 1 for v in groups.values()):
        L += ["", "Seed to seed: no overlapping valid pixels."]
    (out / "compare.md").write_text("\n".join(L) + "\n", newline="\n")
    log(f"wrote {out}/compare.json, compare.md ({len(rows)} rows, {len(seeds)} seed pairs)")
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m dancecap.mono4d.wt_geometry")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--variant", default="A_couple_s42")
    a.add_argument("--pod-out", type=Path, default=WT.POD_OUT)
    a.add_argument("--frames-step", type=int, default=1)
    a.add_argument("--chamfer-step", type=int, default=CHAMFER_STEP, help="every N-th evaluated frame (0 = no chamfer)")
    a.add_argument("--n-surf", type=int, default=N_SURF)
    a.add_argument("--baselines", default=",".join(DEFAULT_BASELINES), help="comma list or 'none'")
    a.add_argument("--out", type=Path)
    a.add_argument("--no-sheet", action="store_true")
    a.add_argument("--gauge", default=GAUGE, help="one-phone fit (baseline key) the non-oracle s_fit is fitted against, "
                                                  "or 'none' (metric 8, post-result diagnostic)")
    a.add_argument("--no-scaled", action="store_true", help="skip metric 8 (the WT x s_fit / x s* rows)")
    a = sub.add_parser("compare")
    a.add_argument("--variants", default="A_couple_s42,A_couple_s43,B_couple_s42")
    a.add_argument("--pod-out", type=Path, default=None,
                   help="npz folder for the seed-to-seed pairs (default: the one each metrics.json was computed from)")
    a.add_argument("--root", type=Path, default=GEOM, help="folder holding <variant>/metrics.json")
    a.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        bl = () if args.baselines.strip().lower() in ("", "none") else tuple(args.baselines.split(","))
        gauge = None if args.gauge.strip().lower() in ("", "none") else args.gauge.strip()
        run(args.variant, args.pod_out, args.frames_step, args.chamfer_step, args.n_surf, args.out, bl, not args.no_sheet,
            gauge=gauge, scaled=not args.no_scaled)
    elif args.cmd == "compare":
        compare(args.variants.split(","), args.pod_out, args.root, args.out)


if __name__ == "__main__":
    main()
