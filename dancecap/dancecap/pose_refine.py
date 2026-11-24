"""Post-fit motion clean-up of a smplx-contract fit: temporal filter + floor contact, image-aware.

    python -m dancecap.pose_refine <take> [--src smplx] [--dst smplx_refined] [--mode refine]
                                   [--root-hz 5] [--rot-hz 8] [--w-floor 1] [--floor-mm 5] [--w-feet 1]
                                   [--w-slip 0] [--slip-max-v 0.15] [--w-contact 0] [--contact-v 0.05,0.25]
                                   [--contact-hz 0] [--contact-path loaded] [--contact-min-cams 0] [--w-anchor 1] [--anchor-mm 10] [--root-xz] [--iters 400] [--device cpu|cuda]

MAMMA has no floor term and fuses noisy per-frame evidence, so a fused fit floats / sinks its planted feet by a few cm
(slow per-dancer drift + pelvis-coupled wobble: scale/floor_diagnosis.json) and carries 4.5-12 Hz rigid root jitter.
This module writes a SEPARATE contract folder (default work/<take>/smplx_refined/; smplx/ is never touched) with the
same keys as the source plus 'smoothing' (json str: parameters, per-step magnitudes, energy history) and 'stance'
(T, 2) bool (left, right). Modes (each includes the steps before it in this list where marked):

  filter   1. zero-phase low-pass (Butterworth 2nd order, filtfilt) of the root translation at --root-hz and of every
              body / hand joint rotation (sign-continuous unit quaternions, renormalised) at --rot-hz. Default cutoffs
              sit at or above Winter's residual analysis on larissa_kadu_38 (root 3.5-4.5 Hz with 1-2.7 mm noise;
              wrists / head / ankles relative to the pelvis 6.5-8 Hz); 5 Hz keeps the 2.5 Hz eighth-note bounce at
              >= 94 %.
           2. stance per foot on the filtered motion: MAMMA's floor-contact score > 0.5 AND the sole within 30 mm of
              the lower foot AND the loaded sole point slower than 1.0 m/s horizontally (zouk stance feet pivot and
              slide: timing.TimingConfig.contact_vxz); 3-frame median, runs >= 3 frames.
  root     + 3. per-frame vertical offset = mean lowest-sole height of the stance feet, bridged linearly over frames
              without stance, low-passed (--vert-hz, default --root-hz), subtracted from the root height.
  ik       filter + 4. foot lock: in each stance run the sole-centre horizontal path is replaced by its 1.5 Hz low-pass
              (slow slides / pivots stay, frame-to-frame slip goes) and the lowest sole point is put on y = 0, applied
              as a rigid foot translation through analytic two-bone leg IK (hip + knee change, the ankle keeps its world
              orientation), ramped over 3 frames at the run ends.  root+ik = 3 then 4.
  refine   filter + a small MAP problem per dancer (torch): free per-frame root offset (vertical only unless
           --root-xz) and hip / knee / ankle rotation offsets (6 x 3, left-multiplied onto the local rotations);
           energy = 2D data + w_floor x stance lowest sole point / --floor-mm + penetration / 5 mm + w_slip x slip /
           3 mm + w_anchor x horizontal ankle / foot joint shift from the filtered input / --anchor-mm + second
           differences of the offsets (root / 1 mm, rotations / 0.01 rad) + offset prior (/ 0.15 rad).
           2D data, per camera: the per-frame mean Geman-McClure error (sigma 10 px) of MAMMA's 512 points vs the SAME
           ma_2d landmarks MAMMA fitted (per-frame cameras), PLUS w_feet x the same mean over each foot's own points
           (mamma_dyn.part_index: 44 + 44 of the 512), so the feet's evidence is not diluted 88:512 by the rest of
           the body. Slip: horizontal motion of the loaded sole point between consecutive stance frames, only where
           the filtered loaded point is slower than --slip-max-v (near-static feet; zouk stance feet pivot and slide,
           so pinning every stance frame drags the feet sideways); off by default (--w-slip 0).
           Contact (2026-11 test E2, off by default: --w-contact 0): the horizontal motion of each frame's contact
           patch (the sole vertices within 1 cm of the lowest, the same vertices in the next frame: pose_quality's
           contact point) / 3 mm, weighted per frame pair by stance x a soft speed gate (1 below --contact-v's first
           value, 0 above its second, m/s) on a foot speed: the loaded point's 6 Hz low-pass (the stance speed) by
           default; with --contact-hz a slower one (test E2b, 1.5 Hz: at 6 Hz the noise of a two- or one-phone fit
           shut the gate on most planted frames, E2), of the loaded point over the whole take (--contact-path
           loaded) or of the foot lock's path, the sole centre inside each stance run (--contact-path lock).
           Only the patch centroid is held, so pivots and heel-toe rolls stay free. --contact-min-cams N switches the
           term off for a fit whose grid set has fewer than N cameras (refine.contact_rule records the count).
           ADOPTED 2026-11-03 for fits from two or more phones (E2b): --w-contact 0.5 --contact-hz 1.5 (loaded)
           --contact-min-cams 2. The defaults below keep it off, so commands written before stay as they were;
           planner-built jobs get it from farm/chunks.refine_args (CONTACT), and a world's jobs only through its own
           recipe's 'contact' block (the sealed larissa_kadu_full world 612dfea3d607 has none).
           The weights are a TRADE-OFF, not a guarantee: the floor term is a hard pull and costs image agreement on the
           feet where the cameras put a planted foot above / below y = 0. Measure every variant with
           `python -m dancecap.pose_quality <take> --smplx-dir <dst>` (feet-only reprojection, joint displacement vs
           smplx/, slip on fixed frames) and compare them with `pose_quality <take> --variants ...`.
           First adopted run (smplx_refined, 2026-10-07; = --w-feet 0 --slip-max-v 0 --w-anchor 0 --root-xz): slip
           on every stance frame moved the stance ankles 27-35 mm sideways (median) and raised the feet-only
           reprojection 7.6 / 8.6 -> 9.0 / 9.6 px (lead / follow) - superseded. Re-tuned (2026-10-07, 'post' review;
           8 variants compared in work/<take>/quality/variants.json, review/pose_refine_variants.png): the DEFAULTS
           (= smplx_rf2_noslip, adopted for larissa_kadu_38's viewer) keep the stance ankles within 2.5 / 2.8 mm
           (median, p95 6.5 / 7.2) of the filtered fit horizontally, floats > 15 mm 22 / 29 % -> 0.6 / 1.5 %, sinks
           13 / 9 % -> 0, all-points reprojection 5.71 / 7.32 -> 6.05 / 7.42 px (cams 02 / 03 / 04 / 09 pay in every
           variant, 01 / 05 / 06 / 07 gain: the cameras disagree about foot height), feet-only 7.57 / 8.56 -> 7.43 /
           8.37 px (in-sample: the feet term fits the same landmarks). A whole-body vertical shift (mode root) costs
           +1.15 / +0.96 px; --w-feet 10 / 30 bend the legs further (leg-rotation offsets p95 11-16 deg) to fit the
           same feet landmarks in-sample and move the stance ankles 8-12 mm sideways.

Plain linear-blend skinning without pose correctives (as physics_body and the Unity skin); the 512 points are
pre-blended per joint (D @ W and D @ (W * v_rest)). Grid inputs: mamma/ma_cap/<seq>/gt/cam*.npz (cam_int, cam_ext
per frame) and mamma/ma_2d/<seq>/cam*.npz (landmarks, visibilities), seq = mamma/select.json's chosen set; the fit's
frame i is grid frame i (full-span fits only: Problem refuses a fit whose t differs from the grid's t).
Every mode recomputes the per-frame image-quality fields of the output (reproj_px, reproj_parts_px, quality,
quality_parts: mamma_dyn.reprojection_parts with smplx FK + correctives, as mamma_dyn.export_smplx) for the NEW motion;
contact / floor_contact (MAMMA's image-based contact scores), repaired, suspect and reproj_px_raw (MAMMA's pre-repair
residual) are the source fit's, carried unchanged (listed in 'smoothing').
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as Rot

from . import physics_body as pb
from .take import PACKAGE_ROOT

ROLES = ("lead", "follow")
PIDX = {"lead": 0, "follow": 1}
LEG = {"left": (1, 4, 7), "right": (2, 5, 8)}  # hip, knee, ankle (SMPL-X joint ids)
LEGJ = [1, 2, 4, 5, 7, 8]
ANCHOR = [7, 8, 10, 11]  # ankles + feet (horizontal anchor)
CONTACT_V = 1.0  # m/s
MODES = ("filter", "root", "ik", "root+ik", "refine")


# ------------------------------------------------------------------------------------------------ filter + stance

def lowpass(x: np.ndarray, fc: float, fs: float, axis: int = 0) -> np.ndarray:
    b, a = butter(2, fc / (fs / 2))
    return filtfilt(b, a, x, axis=axis, padtype="odd", padlen=min(27, x.shape[axis] - 1))


def filter_rotations(aa: np.ndarray, fc: float, fs: float) -> np.ndarray:
    """(T, 3) axis-angle -> low-passed (T, 3) via sign-continuous unit quaternions."""
    q = Rot.from_rotvec(aa).as_quat()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    qf = lowpass(q, fc, fs)
    qf /= np.linalg.norm(qf, axis=1, keepdims=True)
    return Rot.from_quat(qf).as_rotvec()


def runs_of(m: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def fk(body, z) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    R, p = pb.forward_kinematics(body, pb.full_pose(z), np.asarray(z["transl"], float))
    return R, p, np.einsum("tjab,jb->tja", R, body.j_rest) + p


def soles(body, R, p, idx) -> dict:
    return {f: pb.lbs_points(body, R, p, idx[f]) for f in ("left", "right")}


def path_speed(xz: np.ndarray, t: np.ndarray, hz: float) -> np.ndarray:
    """(T,) m/s: speed of a (T, 2) horizontal path after a zero-phase low-pass at hz."""
    fs = 1.0 / float(np.median(np.diff(t)))
    return np.linalg.norm(np.gradient(lowpass(xz, hz, fs), t, axis=0), axis=1)


def lock_speed(xz: np.ndarray, stance: np.ndarray, t: np.ndarray, hz: float) -> np.ndarray:
    """(T,) m/s of the foot lock's path (step 4): inside each stance run of 8+ frames the speed of the path's low-pass
    at hz; shorter runs are held still (0), as the foot lock holds them at their mean; 0 outside stance. A low-pass
    over the whole take would smear each swing into the planted frames beside it."""
    fs = 1.0 / float(np.median(np.diff(t)))
    v = np.zeros(len(t))
    for a, b in runs_of(np.asarray(stance, bool), 3):
        if b - a + 1 >= 8:
            v[a:b + 1] = np.linalg.norm(np.gradient(lowpass(xz[a:b + 1], hz, fs), t[a:b + 1], axis=0), axis=1)
    return v


def stance_mask(z, body, R, p, idx, t, aux: dict | None = None) -> tuple[dict, dict]:
    """Stance per foot (see the module doc, step 2). aux (optional) receives 'speed': {foot: (T,) m/s} of the
    6 Hz low-passed loaded sole point, 'loaded': {foot: (T, 2) its horizontal path before that low-pass} and
    'centre': {foot: (T, 2) the sole centre's horizontal path, the one the foot lock low-passes}."""
    from .physics import mamma_foot_contact
    sp_ = soles(body, R, p, idx)
    low = {f: sp_[f][..., 1].min(1) for f in sp_}
    lower = np.minimum(low["left"], low["right"])
    mc = mamma_foot_contact(z, body)
    st = {}
    for k, f in enumerate(("left", "right")):
        pts = sp_[f]
        w = (pts[..., 1] <= low[f][:, None] + 0.01).astype(float)  # loaded point: within 1 cm of the lowest
        cen = (pts * w[..., None]).sum(1) / w.sum(1)[:, None]
        v = path_speed(cen[:, [0, 2]], t, 6.0)
        if aux is not None:
            aux.setdefault("speed", {})[f] = v
            aux.setdefault("loaded", {})[f] = cen[:, [0, 2]]
            aux.setdefault("centre", {})[f] = pts.mean(1)[:, [0, 2]]
        con = (mc[:, k] > 0.5) if mc is not None else np.ones(len(t), bool)
        m = median_filter((con & (low[f] < lower + 0.03) & (v < CONTACT_V)).astype(np.uint8), size=3,
                          mode="nearest").astype(bool)
        keep = np.zeros_like(m)
        for a, b in runs_of(m, 3):
            keep[a:b + 1] = True
        st[f] = keep
    return st, low


def ramp_weights(T: int, runs: list[tuple[int, int]], n: int = 3) -> np.ndarray:
    w = np.zeros(T)
    for a, b in runs:
        w[a:b + 1] = 1.0
        for k in range(1, n + 1):
            r = 0.5 * (1 + np.cos(np.pi * k / (n + 1)))
            if a - k >= 0:
                w[a - k] = max(w[a - k], r)
            if b + k < T:
                w[b + k] = max(w[b + k], r)
    return w


def min_rot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(N,3,3) minimal rotations taking directions u to v."""
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    ax = np.cross(u, v)
    s = np.linalg.norm(ax, axis=-1, keepdims=True)
    ang = np.arctan2(s, np.sum(u * v, -1, keepdims=True))
    return Rot.from_rotvec(np.where(s > 1e-12, ax / np.maximum(s, 1e-12) * ang, 0.0)).as_matrix()


def leg_ik(body, z, R, J, foot: str, delta: np.ndarray, frames: np.ndarray) -> dict:
    """Move the ankle of `foot` by delta (F,3) on `frames` with hip + knee rotations; ankle world orientation kept.
    Writes z['body_pose'] in place."""
    h, k, a = LEG[foot]
    T = len(z["t"])
    H, K, A = J[frames, h], J[frames, k], J[frames, a]
    la, lb = np.linalg.norm(K - H, axis=1), np.linalg.norm(A - K, axis=1)
    At = A + delta
    c = np.linalg.norm(At - H, axis=1)
    cmin, cmax = np.abs(la - lb) + 1e-4, la + lb - 1e-4
    clamped = (c > cmax) | (c < cmin)
    c = np.clip(c, cmin, cmax)
    d = (At - H) / np.linalg.norm(At - H, axis=1, keepdims=True)
    At = H + c[:, None] * d
    pole = (K - H) - np.sum((K - H) * d, 1, keepdims=True) * d
    pn = np.linalg.norm(pole, axis=1, keepdims=True)
    fwd = R[frames, h][:, :, 2]
    pole = np.where(pn > 1e-4, pole / np.maximum(pn, 1e-12), fwd - np.sum(fwd * d, 1, keepdims=True) * d)
    pole /= np.linalg.norm(pole, axis=1, keepdims=True)
    al = np.arccos(np.clip((la ** 2 + c ** 2 - lb ** 2) / (2 * la * c), -1, 1))
    Kt = H + la[:, None] * (np.cos(al)[:, None] * d + np.sin(al)[:, None] * pole)
    Q1, Q2 = min_rot(K - H, Kt - H), min_rot(A - K, At - Kt)
    Rh2, Rk2 = Q1 @ R[frames, h], Q2 @ R[frames, k]
    loc = {h: np.swapaxes(R[frames, body.parents[h]], -1, -2) @ Rh2, k: np.swapaxes(Rh2, -1, -2) @ Rk2,
           a: np.swapaxes(Rk2, -1, -2) @ R[frames, a]}
    bp = np.asarray(z["body_pose"], float).reshape(T, 21, 3).copy()
    for j, m in loc.items():
        bp[frames, j - 1] = Rot.from_matrix(m).as_rotvec()
    z["body_pose"] = bp.reshape(T, 63)
    ang = lambda Q: np.degrees(np.linalg.norm(Rot.from_matrix(Q).as_rotvec(), axis=1))
    return {"frames": int(len(frames)), "clamped": int(clamped.sum()),
            "hip_change_deg_p95": round(float(np.percentile(ang(Q1), 95)), 2) if len(frames) else 0.0,
            "knee_change_deg_p95": round(float(np.percentile(ang(Q2), 95)), 2) if len(frames) else 0.0}


def filter_and_contacts(z: dict, mode: str, root_hz: float, rot_hz: float, vert_hz: float | None = None,
                        lock_hz: float = 1.5, aux: dict | None = None) -> tuple[dict, dict, dict]:
    """Modes filter / root / ik / root+ik (steps 1-4). -> (new npz dict, report, stance masks); aux: see stance_mask
    (speeds on the filtered motion)."""
    z = {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in z.items()}
    t = np.asarray(z["t"], float)
    T = len(t)
    fs = 1.0 / float(np.median(np.diff(t)))
    vert_hz = vert_hz or root_hz
    rep: dict = {"mode": mode, "root_hz": root_hz, "rot_hz": rot_hz}
    raw_tr = np.asarray(z["transl"], float).copy()
    z["transl"] = lowpass(raw_tr, root_hz, fs)
    z["global_orient"] = filter_rotations(np.asarray(z["global_orient"], float), rot_hz, fs)
    for key, n in (("body_pose", 21), ("left_hand_pose", 15), ("right_hand_pose", 15)):
        a = np.asarray(z[key], float).reshape(T, n, 3)
        z[key] = np.stack([filter_rotations(a[:, j], rot_hz, fs) for j in range(n)], 1).reshape(T, n * 3)
    rep["transl_change_mm_rms"] = round(float(1000 * np.sqrt(np.mean((z["transl"] - raw_tr) ** 2))), 2)
    body = pb.load_body(z)
    idx = {f: body.sole_vertices(f, 0.02) for f in ("left", "right")}
    R, p, J = fk(body, z)
    st, low = stance_mask(z, body, R, p, idx, t, aux)
    rep["stance_frac"] = {f: round(float(st[f].mean()), 3) for f in st}
    if "root" in mode:
        num = np.where(st["left"], low["left"], 0) + np.where(st["right"], low["right"], 0)
        cnt = st["left"].astype(int) + st["right"].astype(int)
        has = cnt > 0
        e = np.interp(t, t[has], num[has] / cnt[has])
        e = lowpass(e, vert_hz, fs)
        z["transl"] = z["transl"] - np.outer(e, [0.0, 1.0, 0.0])
        rep["vertical_offset_mm"] = {"vert_hz": vert_hz, "median": round(float(1000 * np.median(e)), 1),
                                     "p5": round(float(1000 * np.percentile(e, 5)), 1),
                                     "p95": round(float(1000 * np.percentile(e, 95)), 1),
                                     "no_stance_frames": int((~has).sum())}
        R, p, J = fk(body, z)
    if "ik" in mode:
        rep["ik"] = {}
        sp_ = soles(body, R, p, idx)
        for f in ("left", "right"):
            runs = runs_of(st[f], 3)
            delta = np.zeros((T, 3))
            lowf, cen = sp_[f][..., 1].min(1), sp_[f].mean(1)
            for a, b in runs:
                seg = cen[a:b + 1, [0, 2]]
                smv = lowpass(seg, lock_hz, fs) if len(seg) >= 8 else np.repeat(seg.mean(0, keepdims=True), len(seg), 0)
                delta[a:b + 1, 0], delta[a:b + 1, 2] = smv[:, 0] - seg[:, 0], smv[:, 1] - seg[:, 1]
                delta[a:b + 1, 1] = -lowf[a:b + 1]
            w = ramp_weights(T, runs, 3)
            filled = delta.copy()
            for a, b in runs:  # hold the run-end correction and fade it out over 3 frames
                for kk in range(1, 4):
                    if a - kk >= 0 and not st[f][a - kk]:
                        filled[a - kk] = delta[a]
                    if b + kk < T and not st[f][b + kk]:
                        filled[b + kk] = delta[b]
            delta = filled * w[:, None]
            frames = np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-5)
            rep["ik"][f] = leg_ik(body, z, R, J, f, delta[frames], frames)
            R, p, J = fk(body, z)
    jo = np.asarray(z["joints"], float)
    z["joints"] = np.concatenate([J, jo[:, 55:]], 1) if jo.shape[1] > 55 else J
    return z, rep, st


# ------------------------------------------------------------------------------------------------ image-aware refine

def _rodrigues(rv):
    import torch
    th = torch.linalg.norm(rv, dim=-1, keepdim=True).clamp_min(1e-12)
    k = rv / th
    K = torch.zeros(rv.shape[:-1] + (3, 3), dtype=rv.dtype, device=rv.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, dtype=rv.dtype, device=rv.device) + s * K + (1 - c) * (K @ K)


def grid_seq(work: Path) -> str:
    sel = json.loads((work / "mamma" / "select.json").read_text())
    return f"{work.name}_{sel['chosen']}"


def fit_cams(work: Path) -> int:
    """Phones of the fit: the chosen grid set's cameras (ma_cap/<seq>/gt/cam*.npz; global.npz is not one) whose ma_2d holds
    a visible landmark on some frame, Problem's own test. A camera masked out of the whole fit (recap_front mask /
    qa-mask zero ma_2d, never gt) is not a phone of it."""
    seq = grid_seq(work)
    n = 0
    for f in (work / "mamma" / "ma_cap" / seq / "gt").glob("cam*.npz"):
        lm = np.load(work / "mamma" / "ma_2d" / seq / f.name)
        n += bool(((lm["visibilities"] > 0.5) & (np.abs(lm["landmarks"][..., :2]).sum(-1) > 0)).any())
    return n


def contact_weight(w_contact: float, min_cams: int, cams: int | None) -> float:
    """The contact term's weight on a fit with `cams` cameras: w_contact, or 0 when min_cams is set and the fit has fewer
    (adopted 2026-11-03 for fits from two or more phones: test E2b failed its bar on one phone). Refuses 0 cameras."""
    if not w_contact or not min_cams:
        return w_contact
    if not cams:
        raise ValueError("--contact-min-cams: the fit's grid set has no cameras")
    return w_contact if cams >= min_cams else 0.0


class Problem:
    """Root + leg offsets of one dancer against the grid landmarks of every camera of the chosen fit set."""

    def __init__(self, z: dict, role: str, work: Path, stance: dict, device: str = "cpu"):
        import torch
        from .mamma_dyn import _load_verts512, part_index
        f32 = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
        self.torch, self.dev = torch, device
        body = pb.load_body(z)
        self.T = T = len(z["t"])
        parts = part_index()
        self.feet = {f: torch.tensor(parts[f"{f}_foot"], device=device) for f in ("left", "right")
                     if f"{f}_foot" in parts}
        D = _load_verts512()                                       # (512, V)
        V = D.shape[1]                                             # physics_body adds a mouth-cap centre vertex
        W = body.weights
        self.Bw = f32(D @ W[:V])                                   # (512, 55)
        self.A165 = f32((D @ (W[:V, :, None] * body.v_rest[:V, None, :]).reshape(V, 165)).T.copy())  # ((j,b),512)
        self.sole = {f: (f32(W[i]), f32(body.v_rest[i])) for f in ("left", "right")
                     for i in [body.sole_vertices(f, 0.02)]}
        self.parents = body.parents
        self.Jrest = f32(body.j_rest)
        self.Rl0 = _rodrigues(f32(pb.full_pose(z)))
        self.tr0 = f32(np.asarray(z["transl"], float))
        seq = grid_seq(work)
        gt, lm = work / "mamma" / "ma_cap" / seq / "gt", work / "mamma" / "ma_2d" / seq
        p = PIDX[role]
        self.cam_names, self.cams = [], []
        tz = np.asarray(z["t"], float)
        for f in sorted(gt.glob("cam*.npz")):
            g, l = np.load(f), np.load(lm / f.name)
            if "t" in g.files:  # the fit's frame i must be grid frame i (a partial / chunked fit is refused)
                tg = np.asarray(g["t"], float)
                if len(tg) < T or not np.allclose(tg[:T], tz, atol=1e-4):
                    raise ValueError(f"{f}: grid t ({len(tg)} frames from {tg[0]:.4f} s) does not match the fit's t "
                                     f"({T} frames from {tz[0]:.4f} s): pose_refine needs a full-span fit on this grid")
            E = np.asarray(g["cam_ext"], float)[:T]
            obs = l["landmarks"][:T, p, :, :2]
            vis = (l["visibilities"][:T, p] > 0.5) & (np.abs(obs).sum(-1) > 0)
            self.cam_names.append(f.stem[3:])
            self.cams.append((f32(np.asarray(g["cam_int"], float)[:T]), f32(E[:, :3, :3]), f32(E[:, :3, 3]),
                              f32(obs), torch.tensor(vis, device=device)))
        self.stance = {f: torch.tensor(stance[f], device=device) for f in stance}

    def forward(self, dp, dr):
        torch = self.torch
        Rl = self.Rl0.clone()
        Rl[:, LEGJ] = _rodrigues(dr) @ self.Rl0[:, LEGJ]
        T, J = self.T, self.Jrest
        Rw, pj = [None] * 55, [None] * 55
        tr = self.tr0 + dp
        for j in range(55):
            par = self.parents[j]
            if par < 0:
                Rw[j], pj[j] = Rl[:, j], J[j] + tr
            else:
                Rw[j] = Rw[par] @ Rl[:, j]
                pj[j] = pj[par] + (Rw[par] @ (J[j] - J[par]))
        R = torch.stack(Rw, 1)
        P = torch.stack(pj, 1)
        p = P - (R @ J[None, :, :, None])[..., 0]
        pts = (R.permute(0, 2, 1, 3).reshape(T, 3, 165) @ self.A165).transpose(1, 2) + self.Bw @ p
        R9 = R.reshape(T, 55, 9)
        soles_ = {f: ((Ws @ R9).reshape(T, -1, 3, 3) @ xs[None, :, :, None])[..., 0] + Ws @ p
                  for f, (Ws, xs) in self.sole.items()}
        return pts, soles_, Rl, P

    def data_term(self, pts, sigma: float = 10.0, w_feet: float = 0.0):
        """Sum over cameras of the mean (over frames with >= 3 visible points) per-frame mean GM error of all 512
        points, + w_feet x the same for each foot's own points. -> (total, per-camera all-points, per-camera feet)."""
        tot, per, per_f = 0.0, [], []
        for K, Rc, tc, obs, vis in self.cams:
            Xc = (Rc[:, None] @ pts[..., None])[..., 0] + tc[:, None]
            z = Xc[..., 2:3]
            uv = (K[:, None] @ Xc[..., None])[..., 0]
            r2 = ((uv[..., :2] / z.clamp_min(1e-3) - obs) ** 2).sum(-1)
            m = vis & (z[..., 0] > 0)
            gm = (r2 / (r2 + sigma ** 2)) * m
            n = m.sum(1)
            fr = gm.sum(1) / n.clamp_min(1)
            e = fr[n >= 3].mean() if bool((n >= 3).any()) else self.torch.zeros((), device=pts.device)
            ef = 0.0
            for idx in self.feet.values():
                nf = m[:, idx].sum(1)
                if (nf >= 3).any():
                    ef = ef + (gm[:, idx].sum(1) / nf.clamp_min(1))[nf >= 3].mean()
            tot = tot + e + (w_feet * ef if w_feet else 0.0)
            per.append(float(e))
            per_f.append(float(ef))
        return tot, per, per_f


def lowest(y):
    """Lowest sole point per frame (hard min: a sum-based soft-min sits tau * log(n near the bottom) BELOW the true
    minimum, which left the refined soles ~7 mm above the floor in the first larissa_kadu_38 run)."""
    return y.min(dim=-1).values


def contact_weights(stance: np.ndarray, speed: np.ndarray | None, contact_v: tuple[float, float]) -> np.ndarray:
    """(T-1,) weight of each consecutive frame pair for the contact term: stance in both frames, times a soft speed
    gate on the filtered loaded point (1 below contact_v[0] m/s, 0 above contact_v[1], linear between), the lower of
    the two frames. A planted foot is held fully; a slow glide only partly; a slide not at all."""
    st = np.asarray(stance, bool).astype(float)
    lo, hi = contact_v
    g = np.ones_like(st) if speed is None else np.clip((hi - np.asarray(speed, float)) / max(hi - lo, 1e-6), 0.0, 1.0)
    w = st * g
    return np.minimum(w[1:], w[:-1])


def contact_slip(s, w, patch_m: float = 0.01, scale_m: float = 0.003):
    """Weighted mean of the squared horizontal motion (/ scale_m) of each frame's contact patch from frame t to t+1:
    the sole vertices within patch_m of frame t's lowest one, the SAME vertices in both frames (pose_quality's contact
    point). Only the patch centroid is held, so a pivot about it stays free, and a heel-toe roll moves to a new patch
    instead of being held back. s: (T, n, 3) sole vertices (torch); w: (T-1,) pair weights (torch)."""
    y = s[..., 1].detach()
    m = (y[:-1] <= y[:-1].min(-1, keepdim=True).values + patch_m).to(s.dtype)
    n = m.sum(-1, keepdim=True).clamp_min(1.0)
    c0 = (m[..., None] * s[:-1]).sum(1) / n
    c1 = (m[..., None] * s[1:]).sum(1) / n
    d = (((c1 - c0)[:, [0, 2]] / scale_m) ** 2).sum(-1)
    return (w * d).sum() / w.sum().clamp_min(1e-6)


def refine_dancer(z: dict, role: str, work: Path, stance: dict, iters: int = 400, w_floor: float = 1.0,
                  device: str = "cpu", log=print, w_feet: float = 1.0, slip_max_v: float | None = 0.15,
                  w_slip: float = 0.0, floor_mm: float = 5.0, root_xz: bool = False,
                  speed: dict | None = None, w_anchor: float = 1.0, anchor_mm: float = 10.0,
                  w_contact: float = 0.0, contact_v: tuple[float, float] = (0.05, 0.25),
                  contact_speed: dict | None = None, contact_hz: float | None = None,
                  contact_path: str | None = None) -> tuple[dict, dict]:
    """speed: {foot: (T,) m/s} loaded-point speed of the filtered motion (stance_mask aux); with slip_max_v the slip
    term only acts between consecutive stance frames that are both slower than slip_max_v (None: every stance pair).
    w_anchor: horizontal anchor of the ankles and feet (joints 7, 8, 10, 11) to their filtered input positions, scale
    anchor_mm: the floor fix is vertical, so sideways foot motion needs the images' (or the slip term's) support.
    w_contact: the contact term (contact_slip, weights contact_weights(stance, speed, contact_v)), 2026-11 test E2;
    contact_speed: the gate's speed instead of speed (test E2b), low-passed at contact_hz along contact_path (both
    reported only)."""
    import torch
    prob = Problem(z, role, work, stance, device)
    T = prob.T
    dp = torch.zeros((T, 3 if root_xz else 1), device=device, requires_grad=True)
    dr = torch.zeros((T, len(LEGJ), 3), device=device, requires_grad=True)
    zero = torch.zeros((T, 1), device=device)
    root = (lambda: dp) if root_xz else (lambda: torch.cat([zero, dp, zero], 1))
    opt = torch.optim.Adam([{"params": [dp], "lr": 1e-3}, {"params": [dr], "lr": 5e-3}])
    both, pair_w = {}, {}
    for f in prob.stance:
        m = prob.stance[f]
        if slip_max_v is not None and speed is not None:
            m = m & torch.tensor(np.asarray(speed[f]) < slip_max_v, device=device)
        both[f] = m[1:] & m[:-1]
        if w_contact:
            cs = speed if contact_speed is None else contact_speed
            pair_w[f] = torch.tensor(contact_weights(stance[f], None if cs is None else cs[f], contact_v),
                                     dtype=torch.float32, device=device)
    with torch.no_grad():
        pts0, _, _, P0 = prob.forward(root(), dr)
        d0, per0, perf0 = prob.data_term(pts0, w_feet=w_feet)
        A0 = P0[:, ANCHOR][..., [0, 2]].clone()
    hist, t0 = [], time.time()
    for it in range(iters + 1):
        opt.zero_grad(set_to_none=True)
        pts, sol, _, P = prob.forward(root(), dr)
        e_data, _, _ = prob.data_term(pts, w_feet=w_feet)
        e_floor = e_pen = e_slip = e_contact = torch.zeros((), device=device)
        for f, s in sol.items():
            y = lowest(s[..., 1])
            if prob.stance[f].any():
                e_floor = e_floor + ((y[prob.stance[f]] / (floor_mm / 1000.0)) ** 2).mean()
            e_pen = e_pen + ((torch.relu(-y) / 0.005) ** 2).mean()
            if w_slip and both[f].any():
                w = torch.softmax(-s[..., 1] / 0.005, dim=-1)
                c = (w[..., None] * s).sum(1)[:, [0, 2]]
                e_slip = e_slip + (((c[1:] - c[:-1])[both[f]] / 0.003) ** 2).sum(-1).mean()
            if w_contact and bool(pair_w[f].sum() > 0):
                e_contact = e_contact + contact_slip(s, pair_w[f])
        a_p = dp[2:] - 2 * dp[1:-1] + dp[:-2]
        a_r = dr[2:] - 2 * dr[1:-1] + dr[:-2]
        e_smooth = ((a_p / 0.001) ** 2).sum(-1).mean() + ((a_r / 0.01) ** 2).sum(-1).mean()
        e_prior = ((dr / 0.15) ** 2).sum(-1).mean()
        e_anchor = (((P[:, ANCHOR][..., [0, 2]] - A0) / (anchor_mm / 1000.0)) ** 2).sum(-1).mean() if w_anchor             else torch.zeros((), device=device)
        loss = (e_data + w_floor * e_floor + e_pen + w_slip * e_slip + w_contact * e_contact + e_smooth + e_prior
                + w_anchor * e_anchor)
        loss.backward()
        opt.step()
        if it % 50 == 0 or it == iters:
            row = {"it": it, "loss": round(float(loss), 4), "data": round(float(e_data), 4),
                   "floor": round(float(e_floor), 4), "pen": round(float(e_pen), 4), "slip": round(float(e_slip), 4),
                   "contact": round(float(e_contact), 4),
                   "smooth": round(float(e_smooth), 4), "prior": round(float(e_prior), 4),
                   "anchor": round(float(e_anchor), 4), "s": round(time.time() - t0, 1)}
            hist.append(row)
            log(f"[pose_refine] {role} {row}")
    with torch.inference_mode():
        pts, _, Rl, _ = prob.forward(root(), dr)
        d1, per1, perf1 = prob.data_term(pts, w_feet=w_feet)
    out = dict(z)
    dpn = root().detach().cpu().numpy().astype(np.float64)
    drn = dr.detach().cpu().numpy().astype(np.float64)
    out["transl"] = np.asarray(z["transl"], float) + dpn
    bp = np.asarray(z["body_pose"], float).reshape(T, 21, 3).copy()
    Rln = Rl.detach().cpu().numpy().astype(np.float64)
    for j in LEGJ:
        bp[:, j - 1] = Rot.from_matrix(Rln[:, j]).as_rotvec()
    out["body_pose"] = bp.reshape(T, 63)
    body = pb.load_body(z)
    _, _, J2 = fk(body, out)
    jo = np.asarray(z["joints"], float)
    out["joints"] = np.concatenate([J2, jo[:, 55:]], 1) if jo.shape[1] > 55 else J2
    rep = {"iters": iters, "w_floor": w_floor, "floor_mm": floor_mm, "w_feet": w_feet, "w_slip": w_slip,
           "slip_max_v": slip_max_v, "root_xz": root_xz, "w_anchor": w_anchor, "anchor_mm": anchor_mm,
           "device": device, "history": hist,
           "slip_pairs": {f: int(both[f].sum()) for f in both},
           "w_contact": w_contact, "contact_v": list(contact_v), "contact_hz": contact_hz,
           "contact_path": contact_path if contact_hz else None,
           "contact_pair_weight": {f: round(float(pair_w[f].sum()), 1) for f in pair_w},
           "data_term_before_after": [round(float(d0), 4), round(float(d1), 4)],
           "data_per_cam_before_after": {c: [round(a, 4), round(b, 4)] for c, a, b in zip(prob.cam_names, per0, per1)},
           "feet_data_per_cam_before_after": {c: [round(a, 4), round(b, 4)]
                                              for c, a, b in zip(prob.cam_names, perf0, perf1)},
           "root_offset_mm": {"median_abs_y": round(float(1000 * np.median(np.abs(dpn[:, 1]))), 1),
                              "p95_norm": round(float(1000 * np.percentile(np.linalg.norm(dpn, axis=1), 95)), 1)},
           "leg_rot_offset_deg_p95": round(float(np.degrees(np.percentile(np.linalg.norm(drn, axis=-1), 95))), 2)}
    return out, rep


# ------------------------------------------------------------------------------------------------ per-frame quality

CARRIED = ("contact", "floor_contact", "repaired", "suspect", "reproj_px_raw")


def requality(z: dict, role: str, work: Path) -> dict:
    """Recompute reproj_px, reproj_parts_px, quality, quality_parts of a (modified) contract dict for its own motion,
    exactly as mamma_dyn.export_smplx does (smplx FK with correctives, MAMMA's 512 points vs the chosen grid set's
    landmarks, all cameras). Frames flagged 'repaired' (interpolated by export_smplx) keep quality <= 0.1."""
    from . import mamma_dyn as md
    T = len(z["t"])
    pose = np.concatenate([np.asarray(z[k], float).reshape(T, -1) for k in
                           ("global_orient", "body_pose", "jaw_pose", "leye_pose", "reye_pose", "left_hand_pose",
                            "right_hand_pose")], 1)
    verts, _ = md._forward(pose, np.asarray(z["transl"], float), np.asarray(z["betas"], float), True)
    pts = np.matmul(md._load_verts512(), verts)
    del verts
    seq = grid_seq(work)
    gt, lm = work / "mamma" / "ma_cap" / seq / "gt", work / "mamma" / "ma_2d" / seq
    cams = sorted(p.stem for p in gt.glob("cam*.npz"))
    parts = md.part_index()
    rp = md.reprojection_parts(pts, cams, gt, lm, PIDX[role], parts, slice(0, T))
    part_px = np.stack([rp[k] for k in md.PARTS], 1)
    core = np.stack([rp[k] for k in md.PARTS if "hand" not in k], 1)
    worst = np.nanmax(np.where(np.isfinite(core), core, -np.inf), 1)
    worst = np.where(np.isfinite(worst), np.maximum(worst, np.nan_to_num(rp["all"], nan=0.0)), rp["all"])
    quality = np.exp(-np.nan_to_num(worst, nan=1e3) / 10.0)
    if "repaired" in z:
        bad = np.asarray(z["repaired"], bool)
        quality[bad] = np.minimum(quality[bad], 0.1)
    out = dict(z)
    out.update(reproj_px=rp["all"], reproj_parts_px=part_px.astype(np.float32), parts=np.array(md.PARTS),
               quality=quality, quality_parts=np.exp(-np.nan_to_num(part_px, nan=1e3) / 10.0).astype(np.float32))
    return out


# ------------------------------------------------------------------------------------------------ run

def run(take: str, src: str = "smplx", dst: str = "smplx_refined", mode: str = "refine", root_hz: float = 5.0,
        rot_hz: float = 8.0, vert_hz: float | None = None, w_floor: float = 1.0, iters: int = 400,
        device: str = "cpu", w_feet: float = 1.0, slip_max_v: float | None = 0.15, w_slip: float = 0.0,
        floor_mm: float = 5.0, root_xz: bool = False, quality: bool = True, w_anchor: float = 1.0,
        anchor_mm: float = 10.0, w_contact: float = 0.0, contact_v: tuple[float, float] = (0.05, 0.25),
        contact_hz: float | None = None, contact_path: str = "loaded", contact_min_cams: int = 0) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    if dst in ("smplx", src):
        raise ValueError("pose_refine writes a separate folder (never smplx/ or the source)")
    work = PACKAGE_ROOT / "work" / take
    out = work / dst
    out.mkdir(parents=True, exist_ok=True)
    w_use, rule = w_contact, None
    if mode == "refine" and w_contact and contact_min_cams:  # the contact term only on fits from contact_min_cams+ cameras
        cams = fit_cams(work)
        w_use = contact_weight(w_contact, contact_min_cams, cams)
        rule = {"min_cams": contact_min_cams, "cams": cams, "w_contact_asked": w_contact, "applied": bool(w_use)}
        if not w_use:
            print(f"[pose_refine] contact term off: the fit's grid set has {cams} camera(s), fewer than {contact_min_cams}")
    summary = {}
    for r in ROLES:
        z = dict(np.load(work / src / f"{r}.npz", allow_pickle=True))
        z.pop("smoothing", None)
        z.pop("stance", None)
        aux: dict = {}
        zf, frep, st = filter_and_contacts(z, "filter" if mode == "refine" else mode, root_hz, rot_hz, vert_hz,
                                           aux=aux)
        meta = {"source": f"work/{take}/{src}/{r}.npz", "mode": mode, "filter": frep,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": "dancecap.pose_refine"}
        if mode == "refine":
            gate = None
            if contact_hz:  # the contact gate on a slower speed than the stance's 6 Hz one
                tz = np.asarray(zf["t"], float)
                gate = ({f: lock_speed(aux["centre"][f], st[f], tz, contact_hz) for f in st} if contact_path == "lock"
                        else {f: path_speed(aux["loaded"][f], tz, contact_hz) for f in st})
            zf, meta["refine"] = refine_dancer(zf, r, work, st, iters, w_floor, device, w_feet=w_feet,
                                               slip_max_v=slip_max_v, w_slip=w_slip, floor_mm=floor_mm,
                                               root_xz=root_xz, speed=aux.get("speed"), w_anchor=w_anchor,
                                               anchor_mm=anchor_mm, w_contact=w_use, contact_v=contact_v,
                                               contact_speed=gate, contact_hz=contact_hz, contact_path=contact_path)
            if rule:
                meta["refine"]["contact_rule"] = rule
        if quality:
            zf = requality(zf, r, work)
            meta["per_frame_quality"] = ("reproj_px, reproj_parts_px, quality, quality_parts recomputed for this "
                                         "motion (pose_refine.requality = mamma_dyn.export_smplx's definition)")
        else:
            for k in ("reproj_px", "reproj_parts_px", "quality", "quality_parts"):
                zf.pop(k, None)
            meta["per_frame_quality"] = "dropped (--no-quality): the source's values described another motion"
        meta["carried_from_source"] = [k for k in CARRIED if k in zf]
        zf["smoothing"] = np.array(json.dumps(meta))
        zf["stance"] = np.stack([st["left"], st["right"]], 1)
        np.savez_compressed(out / f"{r}.npz", **zf)
        summary[r] = meta
    (out / "pose_refine.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m dancecap.pose_refine", description=__doc__.split("\n")[0])
    ap.add_argument("take")
    ap.add_argument("--src", default="smplx")
    ap.add_argument("--dst", default="smplx_refined")
    ap.add_argument("--mode", default="refine", choices=MODES)
    ap.add_argument("--root-hz", type=float, default=5.0)
    ap.add_argument("--rot-hz", type=float, default=8.0)
    ap.add_argument("--vert-hz", type=float, default=None)
    ap.add_argument("--w-floor", type=float, default=1.0)
    ap.add_argument("--floor-mm", type=float, default=5.0, help="scale of the stance floor term (mm)")
    ap.add_argument("--w-feet", type=float, default=1.0,
                    help="weight of each foot's own 2D data term (0 = all 512 points only, the first run)")
    ap.add_argument("--w-slip", type=float, default=0.0,
                    help="slip term weight (0 = none: the adopted larissa_kadu_38 setting; 0.5 = variant rf2)")
    ap.add_argument("--slip-max-v", type=float, default=0.15,
                    help="slip term only where the filtered loaded sole point is slower than this (m/s); "
                         "<= 0: every stance frame (the first run)")
    ap.add_argument("--w-contact", type=float, default=0.0,
                    help="contact-patch term weight (0 = none; 2026-11 test E2 arm B)")
    ap.add_argument("--contact-v", default="0.05,0.25",
                    help="contact term speed gate 'full,zero' (m/s): full weight below, none above, linear between")
    ap.add_argument("--contact-hz", type=float, default=0.0,
                    help="contact gate speed: a foot path low-passed at this cutoff (Hz); 0 = the stance speed's 6 Hz "
                         "(test E2); 1.5 = the foot lock's cutoff (test E2b)")
    ap.add_argument("--contact-path", default="loaded", choices=("loaded", "lock"),
                    help="with --contact-hz: 'loaded' = the loaded sole point over the whole take; 'lock' = the foot "
                         "lock's path, the sole centre inside each stance run (runs under 8 frames held still)")
    ap.add_argument("--contact-min-cams", type=int, default=0,
                    help="contact term only when the fit's grid set has at least this many cameras (0 = always; the "
                         "adopted recipe, farm/chunks.CONTACT: 2, so one-phone fits stay without it)")
    ap.add_argument("--root-xz", action="store_true", help="free horizontal root offsets too (first run)")
    ap.add_argument("--w-anchor", type=float, default=1.0,
                    help="horizontal anchor of ankles + feet to the filtered input (0 = none, the first run)")
    ap.add_argument("--anchor-mm", type=float, default=10.0)
    ap.add_argument("--no-quality", action="store_true",
                    help="drop the per-frame quality fields instead of recomputing them (no smplx FK)")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    a = ap.parse_args(argv)
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
    s = run(a.take, a.src, a.dst, a.mode, a.root_hz, a.rot_hz, a.vert_hz, a.w_floor, a.iters, a.device,
            w_feet=a.w_feet, slip_max_v=a.slip_max_v if a.slip_max_v > 0 else None, w_slip=a.w_slip,
            floor_mm=a.floor_mm, root_xz=a.root_xz, quality=not a.no_quality, w_anchor=a.w_anchor,
            anchor_mm=a.anchor_mm, w_contact=a.w_contact,
            contact_v=tuple(float(x) for x in a.contact_v.split(",")), contact_hz=a.contact_hz or None,
            contact_path=a.contact_path, contact_min_cams=a.contact_min_cams)
    for r, m in s.items():
        brief = {k: v for k, v in m.get("refine", {}).items()
                 if k not in ("history", "data_per_cam_before_after", "feet_data_per_cam_before_after")}
        print(f"[pose_refine] {r}: filter {json.dumps(m['filter'])} refine {json.dumps(brief)}")


if __name__ == "__main__":
    main()
