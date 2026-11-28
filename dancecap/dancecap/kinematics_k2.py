"""K2: Joint Multi-Frame 2D-Reprojection + Dual-Avatar Kinematics & Contact Optimizer.

Unifies multi-view / monocular 2D camera reprojection with dual-avatar physical kinematics in ONE
differentiable PyTorch GPU trajectory solve over both dancers (`lead` + `follow`) across all `T` frames:

  1. Exact 2D Geman-McClure reprojection (body + boosted feet + boosted arms) across 1, 2, or N cameras
     — works natively on both monocular (1-cam) and sparse 2-cam / multi-cam captures.
  2. Pivot-free loaded-sole floor grounding (`y = 0` on stance, hard no-sink barrier on all frames) +
     multi-step horizontal zero-slip (`k = 1, 2, 4` frames on the loaded contact patch centroid,
     1.5 Hz slow-path speed-gated, yaw pivot free).
  3. Joint dual-avatar partner contact coupling (`hand-to-hand`, `hand-on-shoulder`, `hand-on-scapula`,
     `hand-on-back`) balanced directly against 2D camera evidence.
  4. Vectorized GPU segment-segment capsule non-penetration barriers on hands/forearms vs partner
     torso/head/arms and self-torso/forearm — pelvis & torso endpoints are detached so close-embrace
     partners are NEVER pushed apart.
  5. Soft anatomical joint limits (no backward knee hyperextension, bounded wrist/ankle bend) +
     2nd-difference temporal smoothness (zero whips/jitter).

CLI:
    python -m dancecap.kinematics_k2 <take> [--src smplx] [--dst smplx_k2] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation as Rot

from . import physics_body as pb
from . import pose_refine as pr
from .common import runs_of
from .take import PACKAGE_ROOT

ROLES = ("lead", "follow")
PIDX = {"lead": 0, "follow": 1}
FEET = ("left", "right")
LEGJ = [1, 2, 4, 5, 7, 8]
ARMJ = [13, 14, 16, 17, 18, 19, 20, 21]
ANCHOR_FEET = [7, 8, 10, 11]
KNEE_LOCAL_IDX = (2, 3)  # positions of joints 4, 5 inside LEGJ

# Pure-NumPy partner hold pairs (zero dependency on mujoco/mink so K2 runs inside every cloud GPU venv)
PARTNER_HOLD_SPECS = (
    ("lead", "l_palm", "follow", "r_palm", "hand_hand"),
    ("lead", "r_palm", "follow", "l_palm", "hand_hand"),
    ("lead", "r_palm", "follow", "l_scapula", "hand_body"),
    ("lead", "r_palm", "follow", "upper_back", "hand_body"),
    ("lead", "r_palm", "follow", "mid_back", "hand_body"),
    ("lead", "r_palm", "follow", "l_shoulder_top", "hand_body"),
    ("follow", "l_palm", "lead", "r_shoulder_top", "hand_body"),
    ("follow", "l_palm", "lead", "r_scapula", "hand_body"),
    ("follow", "l_palm", "lead", "upper_back", "hand_body"),
)


@dataclass
class K2Config:
    """Hyperparameters governing K2 joint 2D + dual-avatar trajectory optimization."""
    iters: int = 320
    lr_root: float = 1.2e-3
    lr_leg: float = 5.0e-3
    lr_arm: float = 6.0e-3
    # Pre-filtering (match pose_refine defaults when starting from raw `smplx`)
    prefilter: bool = True
    root_hz: float = 5.0
    rot_hz: float = 8.0
    # 2D reprojection weights (auto-adapted when n_cams == 1 unless overridden)
    sigma_px: float = 10.0
    w_feet: float = 1.2
    w_arms_2d: float = 0.6
    # Floor grounding & multi-step pivot-free contact slip
    w_floor: float = 1.0
    floor_mm: float = 5.0
    w_pen: float = 2.0
    pen_mm: float = 3.0
    w_contact: float = 0.55
    contact_lags: tuple[int, ...] = (1, 2, 4)
    contact_v: tuple[float, float] = (0.05, 0.25)
    contact_hz: float = 1.5
    contact_scale_mm: float = 3.0
    # 1-cam (monocular) adaptive profile: protect 2D feet accuracy while still cutting slip & collisions
    mono_w_feet: float = 2.5
    mono_w_contact: float = 0.22
    mono_w_anchor: float = 1.5
    mono_anchor_mm: float = 8.0
    # Horizontal ankle/foot anchor to filtered visual input
    w_anchor: float = 1.0
    anchor_mm: float = 10.0
    # Dual-avatar partner contacts (hand-to-hand, hand-on-shoulder, hand-on-back)
    enable_partner_contacts: bool = True
    w_hand_hand: float = 1.2
    w_hand_body: float = 0.9
    partner_scale_mm: float = 18.0
    hand_hand_thresh_m: float = 0.14
    hand_body_thresh_m: float = 0.095
    hand_body_margin_m: float = 0.012
    contact_min_run: int = 5
    contact_max_rel_v: float = 0.65
    ramp_frames: int = 4
    # Differentiable capsule non-penetration barriers (arms/hands only; torso detached!)
    enable_collisions: bool = True
    w_coll: float = 6.0
    coll_margin_m: float = 0.005
    coll_scale_m: float = 0.012
    # Anatomical limits, temporal smoothness, and pose prior
    enable_anatomical_unwrap: bool = True
    max_spine_vert_twist_deg: float = 22.0
    max_spine_total_twist_deg: float = 56.0
    max_spine_vert_swing_deg: float = 38.0
    max_neck_twist_deg: float = 58.0
    max_neck_swing_deg: float = 52.0
    w_limit: float = 1.0
    w_smooth_leg: float = 1.0
    w_smooth_arm: float = 1.2
    w_prior_leg: float = 1.0
    w_prior_arm: float = 0.8
    prior_leg_rad: float = 0.15
    prior_arm_rad: float = 0.28
    # Camera-less fallback (e.g. unit tests or synthetic fits without ma_2d)
    allow_no_cameras: bool = False
    # Recompute exact SMPL-X per-frame quality fields
    requality: bool = True


# ------------------------------------------------------------------------------------------------ GPU segment-segment distance

def seg_seg_dist_sq(p1, q1, p2, q2):
    """Exact differentiable squared Euclidean distance between batches of 3D line segments (p1, q1) and (p2, q2).

    Inputs have shape (..., 3). Handles degenerate / parallel segments cleanly without NaN gradients.
    """
    import torch
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = (d1 * d1).sum(dim=-1)
    e = (d2 * d2).sum(dim=-1)
    f = (d2 * r).sum(dim=-1)
    c = (d1 * r).sum(dim=-1)
    b = (d1 * d2).sum(dim=-1)

    denom = a * e - b * b
    eps = 1e-8

    # General non-parallel case
    s_gen = torch.where(denom > eps, (b * f - c * e) / denom.clamp_min(eps), torch.zeros_like(denom))
    s = s_gen.clamp(0.0, 1.0)
    # Handle degenerate a <= eps -> s = 0
    s = torch.where(a <= eps, torch.zeros_like(s), s)

    # Compute t for clamped s
    t_nom = b * s + f
    t_raw = torch.where(e > eps, t_nom / e.clamp_min(eps), torch.zeros_like(e))

    # Re-clamp s if t fell outside [0, 1]
    t = t_raw.clamp(0.0, 1.0)
    s_t0 = (-c / a.clamp_min(eps)).clamp(0.0, 1.0)
    s_t1 = ((b - c) / a.clamp_min(eps)).clamp(0.0, 1.0)
    s = torch.where(t_raw < 0.0, s_t0, torch.where(t_raw > 1.0, s_t1, s))
    s = torch.where(a <= eps, torch.zeros_like(s), s)
    t = torch.where(e <= eps, torch.zeros_like(t), t)

    c1 = p1 + s[..., None] * d1
    c2 = p2 + t[..., None] * d2
    diff = c1 - c2
    return (diff * diff).sum(dim=-1)


# ------------------------------------------------------------------------------------------------ camera loader (ma_cap + fallback)

def _find_parent_camera_dir(work: Path) -> Path | None:
    """Locate calibrated `cameras/` directory for a take or its parent chunk take (e.g. carlos_aline_cag0000 -> carlos_aline)."""
    if (work / "cameras").is_dir():
        return work / "cameras"
    # Strip chunk suffix like _cag0000, _jlg0000, _g0000
    parts = work.name.split("_")
    for k in range(len(parts) - 1, 0, -1):
        cand = work.parent / "_".join(parts[:k]) / "cameras"
        if cand.is_dir():
            return cand
    return None


def load_take_cameras(work: Path, tz: np.ndarray) -> tuple[list[str], list[dict]]:
    """Load per-frame camera intrinsics, extrinsics, and 2D landmarks for all active cameras of `work`.

    Supports both full `mamma/ma_cap/<seq>/gt/cam*.npz` takes AND chunked takes whose `ma_cap` was
    pruned (reconstructing per-frame K, R, tvec from `cameras/<id>_world.npz` or `cameras/<id>.npz`).
    """
    T = len(tz)
    seq = pr.grid_seq(work)
    gt_dir = work / "mamma" / "ma_cap" / seq / "gt"
    lm_dir = work / "mamma" / "ma_2d" / seq
    if not lm_dir.is_dir():
        raise FileNotFoundError(f"Missing ma_2d directory: {lm_dir}")

    cam_names: list[str] = []
    cam_records: list[dict] = []

    if gt_dir.is_dir() and list(gt_dir.glob("cam*.npz")):
        for f in sorted(gt_dir.glob("cam*.npz")):
            l_path = lm_dir / f.name
            if not l_path.exists():
                continue
            g, l = np.load(f), np.load(l_path)
            if "t" in g.files:
                tg = np.asarray(g["t"], float)
                if len(tg) < T or not np.allclose(tg[:T], tz, atol=1e-4):
                    raise ValueError(f"{f}: grid t does not match fit t")
            E = np.asarray(g["cam_ext"], float)[:T]
            K = np.asarray(g["cam_int"], float)[:T]
            obs = np.asarray(l["landmarks"], float)[:T, :, :, :2]
            vis = (np.asarray(l["visibilities"], float)[:T] > 0.5) & (np.abs(obs).sum(-1) > 0)
            if not vis.any():
                continue
            cam_names.append(f.stem[3:])
            cam_records.append({
                "name": f.stem[3:],
                "K": K, "R": E[:, :3, :3], "tvec": E[:, :3, 3],
                "obs": obs, "vis": vis,
            })
        return cam_names, cam_records

    # Fallback: align `cameras/<cid>_world.npz` or `<cid>.npz` onto `tz`
    cam_dir = _find_parent_camera_dir(work)
    if cam_dir is None:
        raise FileNotFoundError(f"Neither {gt_dir} nor calibrated cameras/ found for {work.name}")

    for l_path in sorted(lm_dir.glob("cam*.npz")):
        cid = l_path.stem[3:]
        c_path = cam_dir / f"{cid}_world.npz"
        if not c_path.exists():
            c_path = cam_dir / f"{cid}.npz"
        if not c_path.exists():
            continue
        c = np.load(c_path)
        l = np.load(l_path)
        tc = np.asarray(c["t"], float)
        idx = np.searchsorted(tc, tz)
        idx = np.clip(idx, 0, len(tc) - 1)
        prev = np.clip(idx - 1, 0, len(tc) - 1)
        idx = np.where(np.abs(tc[prev] - tz) < np.abs(tc[idx] - tz), prev, idx)
        K = np.asarray(c["K"], float)[idx]
        R = np.asarray(c["R"], float)[idx]
        tvec = np.asarray(c["tvec"], float)[idx]
        obs = np.asarray(l["landmarks"], float)[:T, :, :, :2]
        vis = (np.asarray(l["visibilities"], float)[:T] > 0.5) & (np.abs(obs).sum(-1) > 0)
        if not vis.any():
            continue
        cam_names.append(cid)
        cam_records.append({
            "name": cid, "K": K, "R": R, "tvec": tvec, "obs": obs, "vis": vis,
        })
    return cam_names, cam_records


# ------------------------------------------------------------------------------------------------ fitted capsules & sites

def _fit_limb_capsule(body: pb.BodyModel, j_a: int, j_b: int, frac_a: float, frac_b: float,
                      dom_joints: tuple[int, ...], default_r: float = 0.040,
                      pct: float = 38.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a conservative capsule in parent-joint `j_a`'s local rest frame along segment lerp(j_a, j_b)."""
    ja, jb = body.j_rest[j_a], body.j_rest[j_b]
    pa = ja + frac_a * (jb - ja)
    pb_ = ja + frac_b * (jb - ja)
    dom = body.weights.argmax(1)
    pts = body.v_rest[np.isin(dom, dom_joints)]
    if len(pts) < 10:
        r = default_r
    else:
        ab = pb_ - pa
        l2 = float(ab @ ab)
        t = np.clip(((pts - pa) @ ab) / max(l2, 1e-12), 0.0, 1.0)
        proj = pa + t[:, None] * ab
        d = np.linalg.norm(pts - proj, axis=1)
        r = float(np.clip(np.percentile(d, pct), 0.016, 0.12))
    return pa - ja, pb_ - ja, r


def _fit_torso_capsule(body: pb.BodyModel, j: int, dom_joints: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, float]:
    """Conservative horizontal lateral capsule spanning the torso/head slice in joint `j`'s local rest frame."""
    jc = body.j_rest[j]
    dom = body.weights.argmax(1)
    pts = body.v_rest[np.isin(dom, dom_joints)]
    if len(pts) < 15:
        return np.array([-0.05, 0.0, 0.0]), np.array([0.05, 0.0, 0.0]), 0.08
    loc = pts - jc
    y_mid = float(np.median(loc[:, 1]))
    z_mid = float(np.median(loc[:, 2]))
    z_half = float(np.percentile(np.abs(loc[:, 2] - z_mid), 70))
    x_span = float(np.percentile(np.abs(loc[:, 0]), 78))
    r = float(np.clip(z_half, 0.050, 0.125))
    hx = max(0.01, x_span - r * 0.85)
    return np.array([-hx, y_mid, z_mid]), np.array([hx, y_mid, z_mid]), r


def _fit_hand_capsule(body: pb.BodyModel, side: str) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Palm capsule + palm center site in wrist local rest frame."""
    wj = 20 if side == "left" else 21
    f_joints = tuple(range(25, 40)) if side == "left" else tuple(range(40, 55))
    dom = body.weights.argmax(1)
    pts = body.v_rest[np.isin(dom, (wj,) + f_joints)]
    jw = body.j_rest[wj]
    if len(pts) < 10:
        dx = 0.08 if side == "left" else -0.08
        return np.array([dx * 0.15, 0.0, 0.0]), np.array([dx, 0.0, 0.0]), 0.024, np.array([dx * 0.6, -0.015, 0.0])
    loc = pts - jw
    sign = 1.0 if side == "left" else -1.0
    xs = loc[:, 0] * sign
    x0 = float(np.percentile(xs, 18)) * sign
    x1 = float(np.percentile(xs, 72)) * sign
    ym = float(np.median(loc[:, 1]))
    zm = float(np.median(loc[:, 2]))
    r = float(np.clip(np.percentile(np.abs(loc[:, 1] - ym), 65), 0.015, 0.032))
    palm_site = np.array([0.55 * (x0 + x1), ym - r * 0.8, zm])
    return np.array([x0, ym, zm]), np.array([x1, ym, zm]), r, palm_site


def _surface_site_on_joint(body: pb.BodyModel, j: int, dom_joints: tuple[int, ...],
                           direction: np.ndarray, x_sign: float = 0.0) -> np.ndarray:
    """Find a surface anchor point in joint `j`'s local rest frame in a target direction."""
    jc = body.j_rest[j]
    dom = body.weights.argmax(1)
    pts = body.v_rest[np.isin(dom, dom_joints)]
    if len(pts) < 10:
        return direction * 0.10
    loc = pts - jc
    if x_sign > 0:
        sel = loc[:, 0] >= 0.02
        if sel.sum() >= 10:
            loc = loc[sel]
    elif x_sign < 0:
        sel = loc[:, 0] <= -0.02
        if sel.sum() >= 10:
            loc = loc[sel]
    d = direction / max(float(np.linalg.norm(direction)), 1e-9)
    proj = loc @ d
    top = loc[proj >= np.percentile(proj, 92)]
    return top.mean(0)


def _build_body_capsules_and_sites(body: pb.BodyModel) -> tuple[dict[str, list[dict]], dict[str, tuple[int, np.ndarray]]]:
    """Fit exact shaped SMPL-X capsule segments and partner contact sites in joint-local rest frames."""
    groups: dict[str, list[dict]] = {}
    sites: dict[str, tuple[int, np.ndarray]] = {}

    def add_cap(group: str, j: int, a: np.ndarray, b: np.ndarray, r: float):
        groups.setdefault(group, []).append({
            "joint": j, "a": np.asarray(a, float), "b": np.asarray(b, float), "r": float(r),
        })

    for j in (0, 3, 6, 9):
        a, b, r = _fit_torso_capsule(body, j, (j,))
        add_cap("torso", j, a, b, r)
    # Head
    a, b, r = _fit_torso_capsule(body, 15, (15, 22, 23, 24))
    add_cap("head", 15, a, b, r)
    # Upper arms
    for j, ej, side in ((16, 18, "l"), (17, 19, "r")):
        a, b, r = _fit_limb_capsule(body, j, ej, 0.14, 0.90, (j,), 0.042)
        add_cap(f"upper_arm_{side}", j, a, b, r)
        top = _surface_site_on_joint(body, j, (j, 13 if j == 16 else 14), np.array([0.0, 1.0, 0.0]))
        sites[f"{side}_shoulder_top"] = (j, top)
    # Forearms
    for j, wj, side in ((18, 20, "l"), (19, 21, "r")):
        a, b, r = _fit_limb_capsule(body, j, wj, 0.10, 0.90, (j,), 0.032)
        add_cap(f"forearm_{side}", j, a, b, r)
    # Hands + palms
    for j, side, full_s in ((20, "l", "left"), (21, "r", "right")):
        a, b, r, palm = _fit_hand_capsule(body, full_s)
        add_cap(f"hand_{side}", j, a, b, r)
        sites[f"{side}_palm"] = (j, palm)

    # Back / chest / scapula surface sites
    sites["upper_back"] = (9, _surface_site_on_joint(body, 9, (9, 6), np.array([0.0, 0.0, -1.0])))
    sites["l_scapula"] = (9, _surface_site_on_joint(body, 9, (9, 13), np.array([0.4, 0.2, -1.0]), x_sign=1.0))
    sites["r_scapula"] = (9, _surface_site_on_joint(body, 9, (9, 14), np.array([-0.4, 0.2, -1.0]), x_sign=-1.0))
    sites["chest"] = (9, _surface_site_on_joint(body, 9, (9, 6), np.array([0.0, 0.0, 1.0])))
    sites["mid_back"] = (6, _surface_site_on_joint(body, 6, (6, 3), np.array([0.0, 0.0, -1.0])))

    return groups, sites


def _detect_partner_holds(sm: dict[str, dict], bodies: dict[str, pb.BodyModel],
                          sites: dict[str, dict[str, tuple[int, np.ndarray]]],
                          cfg: K2Config) -> list[dict]:
    """Detect sustained partner contact holds (hand-to-hand, hand-on-shoulder, hand-on-back) directly via FK."""
    t = np.asarray(sm["lead"]["t"], float)
    T = len(t)
    dt = float(np.median(np.diff(t))) if T > 1 else 1.0 / 30.0

    # Forward kinematics once per role
    fk_res = {r: pr.fk(bodies[r], sm[r]) for r in ROLES}  # (R, p, J)
    spos: dict[tuple[str, str], np.ndarray] = {}
    smat: dict[tuple[str, str], np.ndarray] = {}
    for r in ROLES:
        R_r, _, J_r = fk_res[r]
        for sname, (j, loc) in sites[r].items():
            spos[(r, sname)] = J_r[:, j] + np.einsum("tij,j->ti", R_r[:, j], loc)
            smat[(r, sname)] = R_r[:, j]

    hand_best_dist: dict[tuple[str, str], np.ndarray] = {}
    raw_holds: list[dict] = []
    for (cr, ck, pr_, pk, kind) in PARTNER_HOLD_SPECS:
        c_key, r_key = (cr, ck), (pr_, pk)
        diff = spos[c_key] - spos[r_key]
        dist = np.linalg.norm(diff, axis=1)
        rel_v = np.linalg.norm(np.gradient(diff, dt, axis=0), axis=1) if T >= 3 else np.zeros(T)
        thresh = cfg.hand_hand_thresh_m if kind == "hand_hand" else cfg.hand_body_thresh_m
        active = (dist <= thresh) & (rel_v <= cfg.contact_max_rel_v)
        active = median_filter(active.astype(np.uint8), size=3, mode="nearest").astype(bool)
        if not active.any():
            continue
        raw_holds.append({
            "child_role": cr, "child_site": ck, "root_role": pr_, "root_site": pk,
            "kind": kind, "dist": dist, "active": active, "diff": diff, "smat_root": smat[r_key],
        })
        prev = hand_best_dist.get(c_key)
        hand_best_dist[c_key] = (np.minimum(prev, np.where(active, dist, np.inf))
                                 if prev is not None else np.where(active, dist, np.inf))

    plans: list[dict] = []
    for h in raw_holds:
        c_key = (h["child_role"], h["child_site"])
        win = h["active"] & (h["dist"] <= hand_best_dist[c_key] + 1e-6)
        runs = runs_of(win, cfg.contact_min_run)
        if not runs:
            continue
        w = pr.ramp_weights(T, runs, n=cfg.ramp_frames)
        rel_local = np.einsum("tji,tj->ti", h["smat_root"], h["diff"])
        target_local = rel_local.copy()
        for a, b in runs:
            seg = rel_local[a:b + 1]
            med = np.median(seg, axis=0)
            nrm = float(np.linalg.norm(med))
            if h["kind"] == "hand_hand":
                if nrm > 0.04:
                    med = med * (0.04 / nrm)
                target_local[a:b + 1] = 0.35 * seg + 0.65 * med[None, :]
            else:
                if nrm > 1e-6:
                    target_dist = min(nrm, cfg.hand_body_margin_m + 0.015)
                    med = med * (target_dist / nrm)
                target_local[a:b + 1] = 0.30 * seg + 0.70 * med[None, :]
        plans.append({
            "child_role": h["child_role"], "child_site": h["child_site"],
            "root_role": h["root_role"], "root_site": h["root_site"],
            "kind": h["kind"], "weight": w, "target_local": target_local,
            "runs": len(runs), "frames": int(sum(b - a + 1 for a, b in runs)),
        })
    return plans


# ------------------------------------------------------------------------------------------------ multi-step contact slip

def multi_step_contact_slip(s, pair_w, lags: tuple[int, ...] = (1, 2, 4),
                            patch_m: float = 0.01, scale_m: float = 0.003):
    """Pivot-free multi-step horizontal zero-slip on the loaded sole contact patch.

    Extends E2b's 1-step `contact_slip` to lags `k in (1, 2, 4)`:
      * Uses the same loaded patch vertices (within `patch_m` of lowest at frame `t`, mask detached)
        at frames `t` and `t + k`, holding ONLY the patch centroid XZ so pivots and rolls stay free.
      * Multi-step weight at lag `k` is the minimum of consecutive pair weights across `[t, t+k-1]`,
        so long-horizon locking ONLY activates during genuinely planted stances and releases cleanly
        at liftoff/touchdown.
    """
    import torch
    T = s.shape[0]
    y = s[..., 1].detach()
    m_all = (y <= y.min(-1, keepdim=True).values + patch_m).to(s.dtype)
    n_all = m_all.sum(-1, keepdim=True).clamp_min(1.0)

    total = torch.zeros((), device=s.device, dtype=s.dtype)
    lag_weights = {1: 1.0, 2: 0.55, 4: 0.35}
    w_sum = 0.0
    for k in lags:
        if T <= k:
            continue
        # Weight for lag k = min(pair_w[t : t+k])
        wk = pair_w[:T - k].clone()
        for off in range(1, k):
            wk = torch.minimum(wk, pair_w[off:T - k + off])
        denom = wk.sum()
        if float(denom) <= 1e-6:
            continue
        mk = m_all[:-k]
        nk = n_all[:-k]
        c0 = (mk[..., None] * s[:-k]).sum(1) / nk
        ck = (mk[..., None] * s[k:]).sum(1) / nk
        sc = scale_m * (k ** 0.5)
        d = (((ck - c0)[:, [0, 2]] / sc) ** 2).sum(-1)
        lw = lag_weights.get(k, 1.0 / k)
        total = total + lw * ((wk * d).sum() / denom.clamp_min(1e-6))
        w_sum += lw
    return total / max(w_sum, 1.0)


# ------------------------------------------------------------------------------------------------ anatomical spine unwrap & ROM

def _swing_twist_y_np(rotvecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized swing-twist decomposition around +Y for (T, 3) rotvecs.

    Returns (swing_quats_xyzw (T, 4), twist_deg (T,) in [-180, +180]).
    """
    q = Rot.from_rotvec(rotvecs).as_quat()  # (T, 4) xyzw
    neg = q[:, 3] < 0.0
    q = np.where(neg[:, None], -q, q)
    # Twist around Y keeps (0, qy, 0, qw)
    tw_q = np.zeros_like(q)
    tw_q[:, 1] = q[:, 1]
    tw_q[:, 3] = q[:, 3]
    nrm = np.linalg.norm(tw_q, axis=-1, keepdims=True)
    good = nrm[:, 0] > 1e-6
    tw_q = np.where(good[:, None], tw_q / np.maximum(nrm, 1e-6), np.array([0.0, 0.0, 0.0, 1.0]))
    neg_tw = tw_q[:, 3] < 0.0
    tw_q = np.where(neg_tw[:, None], -tw_q, tw_q)
    twist_deg = np.degrees(2.0 * np.arctan2(tw_q[:, 1], tw_q[:, 3]))
    # swing = q * inv(twist)
    swing_q = (Rot.from_quat(q) * Rot.from_quat(tw_q).inv()).as_quat()
    neg_sw = swing_q[:, 3] < 0.0
    swing_q = np.where(neg_sw[:, None], -swing_q, swing_q)
    return swing_q, twist_deg


def _clamp_quat_angle_np(q_xyzw: np.ndarray, max_deg: float) -> np.ndarray:
    """Clamp (T, 4) xyzw quaternions' geodesic angle from identity to max_deg."""
    rv = Rot.from_quat(q_xyzw).as_rotvec()
    ang = np.linalg.norm(rv, axis=-1, keepdims=True)
    max_rad = np.radians(max_deg)
    scale = np.where(ang > max_rad, max_rad / np.maximum(ang, 1e-8), 1.0)
    return Rot.from_rotvec(rv * scale).as_quat()


def _rot_y_deg(deg: np.ndarray) -> Rot:
    """Fast shape-safe rotation about +Y for 1D (T,) degree arrays."""
    rv = np.zeros((len(deg), 3), dtype=np.float64)
    rv[:, 1] = np.radians(deg)
    return Rot.from_rotvec(rv)


def unwrap_anatomical_pose(z: dict, cfg: K2Config | None = None) -> dict:
    """Unwrap impossible backwards-twisted MAMMA torsos into pelvis yaw & clamp neck/spine ROM.

    When monocular MAMMA flips a dancer's pelvis ~180 deg and twists spine1/2/3 by 120-400 deg
    to keep the chest facing the camera, this transfers the excess axial twist beyond
    `max_spine_total_twist_deg` down into `global_orient` (preserving upper-chest facing!)
    and clamps vertebral/neck twists and swings to anatomical limits.
    """
    cfg = cfg or K2Config()
    go = np.asarray(z["global_orient"], float).reshape(-1, 3).copy()
    bp = np.asarray(z["body_pose"], float).reshape(-1, 21, 3).copy()

    # Body-pose 0-based indices: spine1=2, spine2=5, spine3=8, neck=11
    sw1, tw1 = _swing_twist_y_np(bp[:, 2])
    sw2, tw2 = _swing_twist_y_np(bp[:, 5])
    sw3, tw3 = _swing_twist_y_np(bp[:, 8])
    total = tw1 + tw2 + tw3
    max_tot = cfg.max_spine_total_twist_deg
    max_v = cfg.max_spine_vert_twist_deg
    over = np.abs(total) > max_tot

    unwrapped_frames = int(over.sum())
    if unwrapped_frames > 0:
        target_tot = np.clip(total, -max_tot, max_tot)
        excess = ((total - target_tot + 180.0) % 360.0) - 180.0
        excess_deg = np.where(over, excess, 0.0)
        R_go = Rot.from_rotvec(go) * _rot_y_deg(excess_deg)
        go = R_go.as_rotvec()
        tw1 = np.where(over, np.clip(target_tot * 0.30, -max_v, max_v), np.clip(tw1, -max_v, max_v))
        tw2 = np.where(over, np.clip(target_tot * 0.35, -max_v, max_v), np.clip(tw2, -max_v, max_v))
        tw3 = np.where(over, np.clip(target_tot * 0.35, -max_v, max_v), np.clip(tw3, -max_v, max_v))
    else:
        tw1 = np.clip(tw1, -max_v, max_v)
        tw2 = np.clip(tw2, -max_v, max_v)
        tw3 = np.clip(tw3, -max_v, max_v)

    sw1 = _clamp_quat_angle_np(sw1, cfg.max_spine_vert_swing_deg + 2.0)
    sw2 = _clamp_quat_angle_np(sw2, cfg.max_spine_vert_swing_deg)
    sw3 = _clamp_quat_angle_np(sw3, cfg.max_spine_vert_swing_deg)
    bp[:, 2] = (Rot.from_quat(sw1) * _rot_y_deg(tw1)).as_rotvec()
    bp[:, 5] = (Rot.from_quat(sw2) * _rot_y_deg(tw2)).as_rotvec()
    bp[:, 8] = (Rot.from_quat(sw3) * _rot_y_deg(tw3)).as_rotvec()

    # Neck (body_pose index 11) swing-twist clamp
    sw_n, tw_n = _swing_twist_y_np(bp[:, 11])
    tw_n = np.clip(tw_n, -cfg.max_neck_twist_deg, cfg.max_neck_twist_deg)
    sw_n = _clamp_quat_angle_np(sw_n, cfg.max_neck_swing_deg)
    bp[:, 11] = (Rot.from_quat(sw_n) * _rot_y_deg(tw_n)).as_rotvec()

    z["global_orient"] = go.astype(z["global_orient"].dtype)
    z["body_pose"] = bp.reshape(len(go), 63).astype(z["body_pose"].dtype)
    return {"spine_unwrapped_frames": unwrapped_frames}


# ------------------------------------------------------------------------------------------------ core GPU joint optimizer

def _build_arm_collision_pair_specs(caps: dict[str, dict[str, list[dict]]]) -> list[tuple[tuple[str, dict, bool], tuple[str, dict, bool]]]:
    """Return list of `((roleA, capA, detachA), (roleB, capB, detachB))` for arm/hand non-penetration.

    Torso, head, and upper-arm endpoints are ALWAYS marked `detach=True` so collision gradients only
    move arms/hands and NEVER push partners' torsos apart in close embrace.
    """
    pairs: list[tuple[tuple[str, dict, bool], tuple[str, dict, bool]]] = []

    def add_group_pair(r1: str, g1s: tuple[str, ...], det1: bool,
                       r2: str, g2s: tuple[str, ...], det2: bool):
        for g1 in g1s:
            for c1 in caps[r1].get(g1, []):
                for g2 in g2s:
                    for c2 in caps[r2].get(g2, []):
                        pairs.append(((r1, c1, det1), (r2, c2, det2)))

    arms = ("hand_l", "hand_r", "forearm_l", "forearm_r")
    body = ("torso", "head", "upper_arm_l", "upper_arm_r")
    # Partner arm vs partner body (body detached -> zero partner push-apart!)
    add_group_pair("lead", arms, False, "follow", body, True)
    add_group_pair("follow", arms, False, "lead", body, True)
    # Partner hands vs partner forearms (both arms may yield)
    add_group_pair("lead", ("hand_l", "hand_r"), False, "follow", ("forearm_l", "forearm_r"), False)
    add_group_pair("follow", ("hand_l", "hand_r"), False, "lead", ("forearm_l", "forearm_r"), False)
    # Self hand vs self torso (torso detached) & opposite forearm
    for r in ROLES:
        add_group_pair(r, ("hand_l", "hand_r"), False, r, ("torso",), True)
        add_group_pair(r, ("hand_l",), False, r, ("forearm_r",), False)
        add_group_pair(r, ("hand_r",), False, r, ("forearm_l",), False)
    return pairs


def refine_dual_k2(
    sm: dict[str, dict],
    work: Path | None = None,
    cfg: K2Config | None = None,
    device: str = "cuda",
    log=print,
) -> tuple[dict[str, dict], dict]:
    """Run K2 Joint Multi-Frame 2D-Reprojection + Dual-Avatar Kinematics & Contact Optimization."""
    import torch
    from .mamma_dyn import _load_verts512, part_index

    cfg = cfg or K2Config()
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    t0 = time.time()

    # 1. Optional zero-phase pre-filter + stance/speed extraction (identical to pose_refine)
    work_sm: dict[str, dict] = {}
    stances: dict[str, dict] = {}
    auxs: dict[str, dict] = {}
    freps: dict[str, dict] = {}
    for r in ROLES:
        z = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in sm[r].items()}
        z.pop("smoothing", None)
        z.pop("stance", None)
        if cfg.enable_anatomical_unwrap:
            unwrap_anatomical_pose(z, cfg)
        aux: dict = {}
        if cfg.prefilter:
            zf, frep, st = pr.filter_and_contacts(z, "filter", cfg.root_hz, cfg.rot_hz, aux=aux)
        else:
            body_tmp = pb.load_body(z)
            t_arr = np.asarray(z["t"], float)
            idx_s = {f: body_tmp.sole_vertices(f, 0.02) for f in FEET}
            Rm, pm, _ = pr.fk(body_tmp, z)
            st, _ = pr.stance_mask(z, body_tmp, Rm, pm, idx_s, t_arr, aux)
            zf, frep = z, {"mode": "none", "stance_frac": {f: round(float(st[f].mean()), 3) for f in st}}
        work_sm[r] = zf
        stances[r] = st
        auxs[r] = aux
        freps[r] = frep

    tz = np.asarray(work_sm["lead"]["t"], float)
    T = len(tz)

    # 2. Load cameras & 2D landmarks
    cam_names: list[str] = []
    cam_records: list[dict] = []
    if work is not None:
        try:
            cam_names, cam_records = load_take_cameras(work, tz)
        except FileNotFoundError:
            if not cfg.allow_no_cameras:
                raise
    elif not cfg.allow_no_cameras:
        raise ValueError("work path required unless cfg.allow_no_cameras=True")

    n_cams = len(cam_records)
    is_mono = (n_cams == 1)

    # Camera-count adaptive weights (mono vs multi-cam)
    w_feet = cfg.mono_w_feet if is_mono else cfg.w_feet
    w_contact = cfg.mono_w_contact if is_mono else cfg.w_contact
    w_anchor = cfg.mono_w_anchor if is_mono else cfg.w_anchor
    anchor_mm = cfg.mono_anchor_mm if is_mono else cfg.anchor_mm

    # 3. Build bodies, LBS matrices, soles, capsules, and partner holds
    bodies = {r: pb.load_body(work_sm[r]) for r in ROLES}
    D = _load_verts512()
    V = D.shape[1]
    parts = part_index()
    f32 = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)

    feet_idx = {f: torch.tensor(parts[f"{f}_foot"], device=device) for f in FEET if f"{f}_foot" in parts}
    arm_part_keys = [k for k in ("left_arm", "right_arm", "left_hand", "right_hand") if k in parts]
    arm_idx = {k: torch.tensor(parts[k], device=device) for k in arm_part_keys}

    caps_np: dict[str, dict[str, list[dict]]] = {}
    sites_np: dict[str, dict[str, tuple[int, np.ndarray]]] = {}
    role_data: dict[str, dict] = {}
    for r in ROLES:
        body = bodies[r]
        W = body.weights
        Bw = f32(D @ W[:V])
        A165 = f32((D @ (W[:V, :, None] * body.v_rest[:V, None, :]).reshape(V, 165)).T.copy())
        sole = {f: (f32(W[i]), f32(body.v_rest[i])) for f in FEET for i in [body.sole_vertices(f, 0.02)]}
        Rl0 = pr._rodrigues(f32(pb.full_pose(work_sm[r])))
        tr0 = f32(np.asarray(work_sm[r]["transl"], float))
        caps_np[r], sites_np[r] = _build_body_capsules_and_sites(body)

        # Speed-gated stance weights (1.5 Hz slow path, identical to E2b)
        pair_w = {}
        for f in FEET:
            if cfg.contact_hz and T >= 30:
                cs = pr.path_speed(auxs[r]["loaded"][f], tz, cfg.contact_hz)
            else:
                cs = auxs[r]["speed"][f] if "speed" in auxs[r] else None
            pair_w[f] = f32(pr.contact_weights(stances[r][f], cs, cfg.contact_v))

        # Cameras for this role
        p = PIDX[r]
        cams_t = []
        for rec in cam_records:
            cams_t.append((
                f32(rec["K"]), f32(rec["R"]), f32(rec["tvec"]),
                f32(rec["obs"][:, p]), torch.tensor(rec["vis"][:, p], device=device),
            ))

        role_data[r] = {
            "body": body, "parents": body.parents, "Jrest": f32(body.j_rest),
            "Bw": Bw, "A165": A165, "sole": sole, "Rl0": Rl0, "tr0": tr0,
            "stance": {f: torch.tensor(stances[r][f], device=device) for f in FEET},
            "pair_w": pair_w, "cams": cams_t,
            "sites_t": {sn: (j, f32(loc)) for sn, (j, loc) in sites_np[r].items()},
        }

    # Partner holds & collision pairs
    partner_plans = (_detect_partner_holds(work_sm, bodies, sites_np, cfg)
                     if cfg.enable_partner_contacts else [])
    partner_plans_t = [
        {**hp, "weight_t": f32(hp["weight"]), "target_local_t": f32(hp["target_local"])}
        for hp in partner_plans
    ]

    coll_specs = _build_arm_collision_pair_specs(caps_np) if cfg.enable_collisions else []
    # Pre-tensorize collision pair descriptors
    coll_pairs_t = [
        (r1, c1["joint"], f32(c1["a"]), f32(c1["b"]), float(c1["r"]), det1,
         r2, c2["joint"], f32(c2["a"]), f32(c2["b"]), float(c2["r"]), det2)
        for ((r1, c1, det1), (r2, c2, det2)) in coll_specs
    ]

    # 4. Learnable trajectory parameters for BOTH dancers jointly
    dp_y = {r: torch.zeros((T, 1), device=device, requires_grad=True) for r in ROLES}
    dr_leg = {r: torch.zeros((T, len(LEGJ), 3), device=device, requires_grad=True) for r in ROLES}
    dr_arm = {r: torch.zeros((T, len(ARMJ), 3), device=device, requires_grad=True) for r in ROLES}
    zero_x = torch.zeros((T, 1), device=device)

    opt = torch.optim.Adam([
        {"params": [dp_y["lead"], dp_y["follow"]], "lr": cfg.lr_root},
        {"params": [dr_leg["lead"], dr_leg["follow"]], "lr": cfg.lr_leg},
        {"params": [dr_arm["lead"], dr_arm["follow"]], "lr": cfg.lr_arm},
    ])

    def forward_role(r: str):
        rd = role_data[r]
        Rl = rd["Rl0"].clone()
        Rl[:, LEGJ] = pr._rodrigues(dr_leg[r]) @ rd["Rl0"][:, LEGJ]
        Rl[:, ARMJ] = pr._rodrigues(dr_arm[r]) @ rd["Rl0"][:, ARMJ]
        J = rd["Jrest"]
        parents = rd["parents"]
        tr = rd["tr0"] + torch.cat([zero_x, dp_y[r], zero_x], dim=1)
        Rw: list = [None] * 55
        pj: list = [None] * 55
        for j in range(55):
            par = parents[j]
            if par < 0:
                Rw[j], pj[j] = Rl[:, j], J[j] + tr
            else:
                Rw[j] = Rw[par] @ Rl[:, j]
                pj[j] = pj[par] + (Rw[par] @ (J[j] - J[par]))
        R = torch.stack(Rw, 1)
        P = torch.stack(pj, 1)
        p_off = P - (R @ J[None, :, :, None])[..., 0]
        pts = (R.permute(0, 2, 1, 3).reshape(T, 3, 165) @ rd["A165"]).transpose(1, 2) + rd["Bw"] @ p_off
        R9 = R.reshape(T, 55, 9)
        sol = {f: ((Ws @ R9).reshape(T, -1, 3, 3) @ xs[None, :, :, None])[..., 0] + Ws @ p_off
               for f, (Ws, xs) in rd["sole"].items()}
        return pts, sol, Rl, P, R

    def data_term_role(r: str, pts):
        rd = role_data[r]
        tot = torch.zeros((), device=device)
        per_all, per_ft = [], []
        sig2 = cfg.sigma_px ** 2
        for K, Rc, tc, obs, vis in rd["cams"]:
            Xc = (Rc[:, None] @ pts[..., None])[..., 0] + tc[:, None]
            z = Xc[..., 2:3]
            uv = (K[:, None] @ Xc[..., None])[..., 0]
            r2 = ((uv[..., :2] / z.clamp_min(1e-3) - obs) ** 2).sum(-1)
            m = vis & (z[..., 0] > 0)
            gm = (r2 / (r2 + sig2)) * m
            n = m.sum(1)
            e = (gm.sum(1) / n.clamp_min(1))[n >= 3].mean() if bool((n >= 3).any()) else torch.zeros((), device=device)
            ef = torch.zeros((), device=device)
            for idx_f in feet_idx.values():
                nf = m[:, idx_f].sum(1)
                if bool((nf >= 3).any()):
                    ef = ef + (gm[:, idx_f].sum(1) / nf.clamp_min(1))[nf >= 3].mean()
            ea = torch.zeros((), device=device)
            if cfg.w_arms_2d and arm_idx:
                for idx_a in arm_idx.values():
                    na = m[:, idx_a].sum(1)
                    if bool((na >= 3).any()):
                        ea = ea + (gm[:, idx_a].sum(1) / na.clamp_min(1))[na >= 3].mean()
                ea = ea / max(len(arm_idx), 1)
            tot = tot + e + w_feet * ef + cfg.w_arms_2d * ea
            per_all.append(float(e))
            per_ft.append(float(ef))
        return tot, per_all, per_ft

    def measure_collisions(P_map, R_map):
        """Return (barrier_loss, min_clearance_mm, n_pen_frames) across all arm-capsule pairs."""
        if not coll_pairs_t:
            return torch.zeros((), device=device), 0.0, 0
        # Batch transform every pair into (T, N_pairs, 3)
        p1_l, q1_l, p2_l, q2_l, rsum_l = [], [], [], [], []
        for (r1, j1, a1, b1, rad1, det1, r2, j2, a2, b2, rad2, det2) in coll_pairs_t:
            R1 = R_map[r1][:, j1]
            P1 = P_map[r1][:, j1]
            if det1:
                R1, P1 = R1.detach(), P1.detach()
            R2 = R_map[r2][:, j2]
            P2 = P_map[r2][:, j2]
            if det2:
                R2, P2 = R2.detach(), P2.detach()
            p1_l.append(P1 + (R1 @ a1))
            q1_l.append(P1 + (R1 @ b1))
            p2_l.append(P2 + (R2 @ a2))
            q2_l.append(P2 + (R2 @ b2))
            rsum_l.append(rad1 + rad2)
        p1 = torch.stack(p1_l, dim=1)
        q1 = torch.stack(q1_l, dim=1)
        p2 = torch.stack(p2_l, dim=1)
        q2 = torch.stack(q2_l, dim=1)
        rsum = torch.tensor(rsum_l, dtype=torch.float32, device=device)[None, :]

        d_sq = seg_seg_dist_sq(p1, q1, p2, q2)
        d_signed = torch.sqrt(d_sq + 1e-10) - rsum  # (T, N_pairs)
        pen = torch.relu(cfg.coll_margin_m - d_signed)
        # Mean over penetrating entries weighted smoothly + global mean to preserve gradient magnitude
        e_coll = ((pen / cfg.coll_scale_m) ** 2).sum(dim=1).mean()
        with torch.no_grad():
            f_min = d_signed.min(dim=1).values
            min_mm = float(f_min.min().item() * 1e3)
            n_pen = int((f_min < -0.005).sum().item())
        return e_coll, min_mm, n_pen

    # Record initial references
    with torch.no_grad():
        init_P, init_R, A0, d0_map = {}, {}, {}, {}
        for r in ROLES:
            pts0, _, _, P0, R0 = forward_role(r)
            init_P[r], init_R[r] = P0, R0
            A0[r] = P0[:, ANCHOR_FEET][..., [0, 2]].clone()
            d0, per0, perf0 = data_term_role(r, pts0)
            d0_map[r] = (float(d0), per0, perf0)
        _, pre_coll_min_mm, pre_coll_pen_frames = measure_collisions(init_P, init_R)

    # Initial base knee X-flexion (for knee hyperextension barrier)
    base_knee_x = {}
    for r in ROLES:
        bp0 = np.asarray(work_sm[r]["body_pose"], float).reshape(T, 21, 3)
        base_knee_x[r] = f32(bp0[:, [3, 4], 0])  # joints 4, 5 -> indices 3, 4 in body_pose

    # 5. Joint multi-frame optimization loop
    hist = []
    for it in range(cfg.iters + 1):
        opt.zero_grad(set_to_none=True)
        pts_m, sol_m, Rl_m, P_m, R_m = {}, {}, {}, {}, {}
        e_data = torch.zeros((), device=device)
        e_floor = torch.zeros((), device=device)
        e_pen = torch.zeros((), device=device)
        e_contact = torch.zeros((), device=device)
        e_anchor = torch.zeros((), device=device)
        e_smooth = torch.zeros((), device=device)
        e_prior = torch.zeros((), device=device)
        e_limit = torch.zeros((), device=device)

        for r in ROLES:
            rd = role_data[r]
            pts, sol, Rl, P, R = forward_role(r)
            pts_m[r], sol_m[r], Rl_m[r], P_m[r], R_m[r] = pts, sol, Rl, P, R

            ed, _, _ = data_term_role(r, pts)
            e_data = e_data + ed

            # Floor grounding + hard no-sink + multi-step pivot-free contact slip
            for f, s in sol.items():
                y = pr.lowest(s[..., 1])
                if rd["stance"][f].any():
                    e_floor = e_floor + ((y[rd["stance"][f]] / (cfg.floor_mm / 1000.0)) ** 2).mean()
                e_pen = e_pen + ((torch.relu(-y) / (cfg.pen_mm / 1000.0)) ** 2).mean()
                if w_contact and float(rd["pair_w"][f].sum()) > 1e-6:
                    e_contact = e_contact + multi_step_contact_slip(
                        s, rd["pair_w"][f], lags=cfg.contact_lags, scale_m=cfg.contact_scale_mm / 1000.0,
                    )

            # Horizontal ankle/foot anchor
            if w_anchor:
                e_anchor = e_anchor + (((P[:, ANCHOR_FEET][..., [0, 2]] - A0[r]) / (anchor_mm / 1000.0)) ** 2).sum(-1).mean()

            # 2nd-difference temporal smoothness
            if T >= 3:
                a_p = dp_y[r][2:] - 2 * dp_y[r][1:-1] + dp_y[r][:-2]
                a_rl = dr_leg[r][2:] - 2 * dr_leg[r][1:-1] + dr_leg[r][:-2]
                a_ra = dr_arm[r][2:] - 2 * dr_arm[r][1:-1] + dr_arm[r][:-2]
                e_smooth = (e_smooth
                            + cfg.w_smooth_leg * (((a_p / 0.001) ** 2).sum(-1).mean()
                                                  + ((a_rl / 0.01) ** 2).sum(-1).mean())
                            + cfg.w_smooth_arm * ((a_ra / 0.012) ** 2).sum(-1).mean())

            # Pose delta prior
            e_prior = (e_prior
                       + cfg.w_prior_leg * ((dr_leg[r] / cfg.prior_leg_rad) ** 2).sum(-1).mean()
                       + cfg.w_prior_arm * ((dr_arm[r] / cfg.prior_arm_rad) ** 2).sum(-1).mean())

            # Anatomical joint limits: prevent backward knee hyperextension + extreme wrist folding
            if cfg.w_limit:
                knee_x = base_knee_x[r] + dr_leg[r][:, list(KNEE_LOCAL_IDX), 0]
                e_limit = e_limit + ((torch.relu(-0.04 - knee_x) / 0.08) ** 2).mean()
                # Bound wrist delta magnitude smoothly (< 0.45 rad)
                wrist_norm = torch.linalg.norm(dr_arm[r][:, [6, 7]], dim=-1)
                e_limit = e_limit + ((torch.relu(wrist_norm - 0.45) / 0.15) ** 2).mean()

        # Dual-avatar partner contact coupling (hand-to-hand, hand-on-shoulder, hand-on-back)
        e_partner = torch.zeros((), device=device)
        if partner_plans_t:
            sc_p = cfg.partner_scale_mm / 1000.0
            for hp in partner_plans_t:
                cr, cs = hp["child_role"], hp["child_site"]
                rr, rs = hp["root_role"], hp["root_site"]
                cj, cloc = role_data[cr]["sites_t"][cs]
                rj, rloc = role_data[rr]["sites_t"][rs]
                c_pos = P_m[cr][:, cj] + (R_m[cr][:, cj] @ cloc)
                R_root = R_m[rr][:, rj]
                P_root = P_m[rr][:, rj]
                # Detach torso/shoulder anchor for hand-body holds so partner torso doesn't shift
                if hp["kind"] != "hand_hand":
                    R_root, P_root = R_root.detach(), P_root.detach()
                r_pos = P_root + (R_root @ rloc)
                rel_local = torch.einsum("tji,tj->ti", R_root, c_pos - r_pos)
                err2 = (((rel_local - hp["target_local_t"]) / sc_p) ** 2).sum(-1)
                wt = hp["weight_t"]
                base_w = cfg.w_hand_hand if hp["kind"] == "hand_hand" else cfg.w_hand_body
                e_partner = e_partner + base_w * ((wt * err2).sum() / wt.sum().clamp_min(1.0))

        # Vectorized GPU arm-capsule non-penetration barrier
        e_coll, cur_min_mm, cur_pen_f = measure_collisions(P_m, R_m)

        loss = (
            e_data
            + cfg.w_floor * e_floor
            + cfg.w_pen * e_pen
            + w_contact * e_contact
            + w_anchor * e_anchor
            + e_partner
            + cfg.w_coll * e_coll
            + e_smooth
            + e_prior
            + cfg.w_limit * e_limit
        )
        loss.backward()
        opt.step()

        if it % 80 == 0 or it == cfg.iters:
            row = {
                "it": it, "loss": round(float(loss.detach()), 3), "data": round(float(e_data.detach()), 3),
                "floor": round(float(e_floor.detach()), 3), "pen": round(float(e_pen.detach()), 3),
                "contact": round(float(e_contact.detach()), 3), "partner": round(float(e_partner.detach()), 3),
                "coll": round(float(e_coll.detach()), 3), "coll_min_mm": round(cur_min_mm, 1),
                "coll_pen_f": cur_pen_f, "s": round(time.time() - t0, 1),
            }
            hist.append(row)
            if log:
                log(f"[kinematics_k2] {row}")

    # 6. Extract final SMPL-X dicts
    out_sm: dict[str, dict] = {}
    d1_map: dict[str, tuple] = {}
    with torch.inference_mode():
        final_P, final_R = {}, {}
        for r in ROLES:
            pts1, _, Rl1, P1, R1 = forward_role(r)
            final_P[r], final_R[r] = P1, R1
            d1, per1, perf1 = data_term_role(r, pts1)
            d1_map[r] = (float(d1), per1, perf1)

            z = dict(work_sm[r])
            dpn = torch.cat([zero_x, dp_y[r], zero_x], dim=1).detach().cpu().numpy().astype(np.float64)
            z["transl"] = np.asarray(work_sm[r]["transl"], float) + dpn
            bp = np.asarray(work_sm[r]["body_pose"], float).reshape(T, 21, 3).copy()
            Rln = Rl1.detach().cpu().numpy().astype(np.float64)
            for j in LEGJ + ARMJ:
                bp[:, j - 1] = Rot.from_matrix(Rln[:, j]).as_rotvec()
            z["body_pose"] = bp.reshape(T, 63)
            _, _, J2 = pr.fk(bodies[r], z)
            jo = np.asarray(work_sm[r]["joints"], float)
            z["joints"] = np.concatenate([J2, jo[:, 55:]], 1) if jo.shape[1] > 55 else J2
            z["stance"] = np.stack([stances[r]["left"], stances[r]["right"]], 1)
            if cfg.requality and work is not None and (work / "mamma" / "ma_cap").is_dir():
                try:
                    z = pr.requality(z, r, work)
                except Exception:  # noqa: BLE001
                    pass
            out_sm[r] = z
        _, post_coll_min_mm, post_coll_pen_frames = measure_collisions(final_P, final_R)

    elapsed = time.time() - t0
    report = {
        "tool": "dancecap.kinematics_k2",
        "frames": T,
        "cameras": cam_names,
        "n_cams": n_cams,
        "mono_profile": is_mono,
        "device": device,
        "elapsed_s": round(elapsed, 2),
        "ms_per_frame": round(1000.0 * elapsed / max(T, 1), 2),
        "effective_weights": {"w_feet": w_feet, "w_contact": w_contact, "w_anchor": w_anchor, "anchor_mm": anchor_mm},
        "filter": freps,
        "partner_holds": [
            {k: hp[k] for k in ("child_role", "child_site", "root_role", "root_site", "kind", "runs", "frames")}
            for hp in partner_plans
        ],
        "capsule_clearance": {
            "pre_min_mm": round(pre_coll_min_mm, 1),
            "post_min_mm": round(post_coll_min_mm, 1),
            "pre_pen_frames": pre_coll_pen_frames,
            "post_pen_frames": post_coll_pen_frames,
        },
        "data_term_before_after": {
            r: [round(d0_map[r][0], 4), round(d1_map[r][0], 4)] for r in ROLES
        },
        "history": hist,
        "config": asdict(cfg),
    }
    return out_sm, report


def run_take(take: str, src: str = "smplx", dst: str = "smplx_k2",
             cfg: K2Config | None = None, device: str = "cuda") -> tuple[Path, dict]:
    work = PACKAGE_ROOT / "work" / take
    src_dir = work / src
    dst_dir = work / dst
    sm = {r: {k: z[k] for k in z.files} for r in ROLES
          for z in [np.load(src_dir / f"{r}.npz", allow_pickle=True)]}
    out_sm, report = refine_dual_k2(sm, work=work, cfg=cfg, device=device)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for r in ROLES:
        out_sm[r]["smoothing"] = np.array(json.dumps({
            "source": f"work/{take}/{src}/{r}.npz",
            "tool": "dancecap.kinematics_k2",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_cams": report["n_cams"],
            "mono_profile": report["mono_profile"],
        }))
        np.savez_compressed(dst_dir / f"{r}.npz", **out_sm[r])
    (dst_dir / "kinematics_k2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Write lightweight pose_refine.json compatibility summary so legacy pipeline readers work seamlessly
    pr_compat = {
        r: {
            "source": f"work/{take}/{src}/{r}.npz",
            "mode": "k2_joint",
            "tool": "dancecap.kinematics_k2",
            "filter": report["filter"][r],
            "refine": {
                "iters": report["config"]["iters"],
                "n_cams": report["n_cams"],
                "mono_profile": report["mono_profile"],
                "device": report["device"],
                "data_term_before_after": report["data_term_before_after"][r],
                "capsule_clearance": report["capsule_clearance"],
            },
        }
        for r in ROLES
    }
    (dst_dir / "pose_refine.json").write_text(json.dumps(pr_compat, indent=1), encoding="utf-8")
    return dst_dir, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.kinematics_k2",
                                 description="K2 Joint Multi-Frame 2D + Dual-Avatar Kinematics Optimizer")
    ap.add_argument("take")
    ap.add_argument("--src", default="smplx")
    ap.add_argument("--dst", default="smplx_k2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iters", type=int, default=320)
    ap.add_argument("--root-hz", type=float, default=5.0)
    ap.add_argument("--rot-hz", type=float, default=8.0)
    ap.add_argument("--no-prefilter", action="store_true")
    ap.add_argument("--no-partner", action="store_true")
    ap.add_argument("--no-collisions", action="store_true")
    ap.add_argument("--no-quality", action="store_true")
    ap.add_argument("--no-fallback", action="store_true",
                    help="fail immediately instead of falling back to pose_refine on unexpected K2 errors")
    ap.add_argument("--w-contact", type=float, default=None)
    ap.add_argument("--w-feet", type=float, default=None)
    ap.add_argument("--w-coll", type=float, default=6.0)
    a = ap.parse_args(argv)

    cfg = K2Config(
        iters=a.iters,
        prefilter=not a.no_prefilter,
        root_hz=a.root_hz,
        rot_hz=a.rot_hz,
        enable_partner_contacts=not a.no_partner,
        enable_collisions=not a.no_collisions,
        requality=not a.no_quality,
        w_coll=a.w_coll,
    )
    if a.w_contact is not None:
        cfg.w_contact = a.w_contact
        cfg.mono_w_contact = a.w_contact
    if a.w_feet is not None:
        cfg.w_feet = a.w_feet
        cfg.mono_w_feet = a.w_feet

    try:
        dst_dir, rep = run_take(a.take, a.src, a.dst, cfg=cfg, device=a.device)
        print(f"[kinematics_k2] wrote {dst_dir} ({rep['frames']}f, {rep['n_cams']} cams, "
              f"{rep['elapsed_s']} s, coll pen frames {rep['capsule_clearance']['pre_pen_frames']} -> "
              f"{rep['capsule_clearance']['post_pen_frames']}, min {rep['capsule_clearance']['pre_min_mm']} -> "
              f"{rep['capsule_clearance']['post_min_mm']} mm)")
    except Exception as exc:  # noqa: BLE001
        if a.no_fallback:
            raise
        print(f"[kinematics_k2] WARNING: K2 failed ({exc}); falling back deterministically to pose_refine", flush=True)
        pr.run(a.take, src=a.src, dst=a.dst, mode="refine", device=a.device, quality=not a.no_quality)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
