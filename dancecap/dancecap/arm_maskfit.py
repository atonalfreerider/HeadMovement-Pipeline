"""Arms that the cameras do not see where the fit puts them: check, and repair against the SAM masks.

    python -m dancecap.arm_maskfit <take> check [--src smplx_k2fix] [--windows 57.5:65 84.3:88.4]
    python -m dancecap.arm_maskfit <take> fix   [--src smplx_k2fix] [--dst smplx_armfix] [--device cuda]

The owner's rule: an arm drawn in open floor, outside the segmentation, is wrong. Each fitted arm (upper arm + forearm,
8 points) is projected into every camera at the native frame nearest its time; the camera's evidence is the two
dancers' SAM masks (dancers/<cam>/masks/mask_{i:04d}_{pid:02d}.png). An arm point may lie in its own dancer's mask, or in
the partner's (the partner can hide it), never outside both: the distance to the union of the two masks beyond
tol = max(8 px, 3 % of the dancer's mask height) is "open space". An arm is OPEN in a camera when the median of its
points is open space; the check reports, per camera and role, the share of instants with an open arm, and the share
open in two or more cameras (that one is not a segmentation slip).

fix re-poses only the arms (shoulder: 3 DOF, elbow: a hinge on the dancer's own elbow axis + the fit's small residual,
clamped to 15 deg) by gradient descent over the whole take at once:
  open-space distance in every camera (the masks' distance transforms, sampled bilinearly)
  + COCO elbow / wrist detections that lie inside a dancer's mask (Geman-McClure)
  + a pull to the input pose + second-difference smoothness of elbow and wrist paths
  + elbow flexion kept in [0, 150] deg (no hyper-extension).
Collars, torso, legs, hands (relative to the wrist) and the root are untouched; joints are recomputed by SMPL-X forward
kinematics, so the export's FK check holds. Writes work/<take>/<dst>/{lead,follow}.npz (+ arm_fixed per frame) and
review/arm_mask_<src>.json; `check` on the result shows what is left.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import mamma_dyn as md

ROLES = ("lead", "follow")
SIDES = {"left": (13, 16, 18, 20), "right": (14, 17, 19, 21)}   # collar, shoulder, elbow, wrist (SMPL-X joints)
COCO = {"left": (7, 9), "right": (8, 10)}                        # elbow, wrist
FRAC = np.array([0.25, 0.5, 0.75, 1.0])
DS = 4                     # distance maps at 1/4 resolution
TOL_MIN, TOL_FRAC = 8.0, 0.03


# ------------------------------------------------------------------ SMPL-X forward kinematics (joints only, exact)
class Skel:
    def __init__(self, betas: np.ndarray):
        cand = sorted(md.SMPLX_MODELS.rglob("SMPLX_NEUTRAL.npz"))
        m = np.load(cand[0], allow_pickle=True)
        nb = len(betas)
        v = m["v_template"] + np.einsum("vcb,b->vc", m["shapedirs"][:, :, :nb], betas)
        self.J = m["J_regressor"] @ v                     # (55, 3) rest joints
        self.parent = m["kintree_table"][0].astype(int)
        self.parent[0] = -1

    def fk(self, z: dict) -> tuple[np.ndarray, np.ndarray]:
        """-> joints (T, 55, 3) world, global rotations (T, 55, 3, 3)"""
        T = len(z["transl"])
        rv = np.concatenate([z["global_orient"][:, None], z["body_pose"].reshape(T, 21, 3), z["jaw_pose"][:, None],
                             z["leye_pose"][:, None], z["reye_pose"][:, None], z["left_hand_pose"].reshape(T, 15, 3),
                             z["right_hand_pose"].reshape(T, 15, 3)], 1)
        if not bool(z.get("flat_hand_mean", True)):
            raise SystemExit("arm_maskfit: flat_hand_mean=False fits are not supported")
        L = Rot.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(T, 55, 3, 3)
        G = np.zeros_like(L)
        P = np.zeros((T, 55, 3))
        for k in range(55):
            p = self.parent[k]
            if p < 0:
                G[:, k] = L[:, k]
                P[:, k] = self.J[k]
            else:
                G[:, k] = G[:, p] @ L[:, k]
                P[:, k] = P[:, p] + np.einsum("tij,j->ti", G[:, p], self.J[k] - self.J[p])
        return P + z["transl"][:, None], G


# ------------------------------------------------------------------ cameras + mask distance maps
def _cams(work: Path, cams: list[str]) -> dict:
    sim = json.loads((work / "cameras" / "world_from_sfm.json").read_text())
    s, Rw, tw = float(sim["s"]), np.asarray(sim["R"], float), np.asarray(sim["t"], float)
    offs = md.read_sync_offsets(work)
    out = {}
    for c in cams:
        z = np.load(work / "cameras" / f"{c}.npz")
        fr = json.loads((work / "frames" / c / "frames.json").read_text())
        R = np.asarray(z["R"], float)
        # world -> camera: Xc = R (Rw^T (X - tw) / s) + tvec = (R Rw^T / s) X + (tvec - R Rw^T tw / s)
        Rwc = R @ Rw.T / s
        out[c] = {"t": md.apply_offset(np.asarray(z["t"], float), offs.get(c)), "K": np.asarray(z["K"], float),
                  "k1": np.asarray(z["dist"], float)[:, 0], "A": Rwc, "b": np.asarray(z["tvec"], float) - np.einsum("tij,j->ti", Rwc, tw),
                  "ok": np.asarray(z["ok"], bool), "w": int(fr["width"]), "h": int(fr["height"]),
                  "mask_t": md.apply_offset(np.array([f["t"] for f in fr["frames"]], float), offs.get(c))}
    return out


def _maps_for(work: Path, cam: str, i: int, w: int, h: int):
    """(union_dt, lead_dt, follow_dt) uint8 at 1/DS (distance in 1/DS px, cap 255), mask heights (2,), seen (2,)"""
    ws, hs = w // DS, h // DS
    ms, hts, seen = [], np.zeros(2, np.float32), np.zeros(2, bool)
    for p in (1, 2):
        m = cv2.imread(str(work / "dancers" / cam / "masks" / f"mask_{i:04d}_{p:02d}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            m = np.zeros((h, w), np.uint8)
        if m.any():
            ys = np.flatnonzero(m.any(1))
            hts[p - 1] = ys[-1] - ys[0] + 1
            seen[p - 1] = True
        ms.append(cv2.resize(m, (ws, hs), interpolation=cv2.INTER_AREA) > 96)
    def dt(mask):
        if not mask.any():
            return np.full((hs, ws), 255, np.uint8)
        return np.minimum(cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3), 255).astype(np.uint8)
    return np.stack([dt(ms[0] | ms[1]), dt(ms[0]), dt(ms[1])]), hts, seen


def build_maps(work: Path, cams: dict, tb: np.ndarray, workers: int = 12) -> dict:
    """per camera: native frame index per body frame (-1 none), the distance maps (Tb, 3, h/DS, w/DS), tol (Tb, 2) px, seen"""
    out = {}
    for c, cd in cams.items():
        mt = cd["mask_t"]
        j = np.clip(np.searchsorted(mt, tb), 1, len(mt) - 1)
        j = np.where(np.abs(mt[j - 1] - tb) < np.abs(mt[j] - tb), j - 1, j)
        idx = np.where(np.abs(mt[j] - tb) <= 0.6 / 30, j, -1)
        ws, hs = cd["w"] // DS, cd["h"] // DS
        maps = np.full((len(tb), 3, hs, ws), 255, np.uint8)
        tol = np.full((len(tb), 2), TOL_MIN, np.float32)
        seen = np.zeros((len(tb), 2), bool)

        def one(k):
            if idx[k] < 0:
                return
            m, hts, sn = _maps_for(work, c, int(idx[k]), cd["w"], cd["h"])
            maps[k] = m
            tol[k] = np.maximum(TOL_MIN, TOL_FRAC * hts)
            seen[k] = sn
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, range(len(tb))))
        out[c] = {"idx": idx, "maps": maps, "tol": tol, "seen": seen}
        print(f"[armfit] cam {c}: distance maps for {int((idx >= 0).sum())} of {len(tb)} instants", flush=True)
    return out


def _cam_index(cd: dict, tb: np.ndarray) -> np.ndarray:
    t = cd["t"]
    j = np.clip(np.searchsorted(t, tb), 1, len(t) - 1)
    return np.where(np.abs(t[j - 1] - tb) < np.abs(t[j] - tb), j - 1, j)


def arm_points(P: np.ndarray, side: str) -> np.ndarray:
    _, s, e, w = SIDES[side]
    S, E, W = P[:, s], P[:, e], P[:, w]
    up = S[:, None] + FRAC[None, :, None] * (E - S)[:, None]
    lo = E[:, None] + FRAC[None, :, None] * (W - E)[:, None]
    return np.concatenate([up, lo], 1)      # (T, 8, 3)


def _project_np(cd, ci, X):
    """X (T, n, 3) world -> uv (T, n, 2) px, in front (T, n)"""
    Xc = np.einsum("tij,tnj->tni", cd["A"][ci], X) + cd["b"][ci][:, None]
    z = Xc[..., 2]
    x, y = Xc[..., 0] / np.where(z > 0, z, 1), Xc[..., 1] / np.where(z > 0, z, 1)
    d = 1 + cd["k1"][ci][:, None] * (x * x + y * y)
    K = cd["K"][ci]
    return np.stack([K[:, 0, 0, None] * x * d + K[:, 0, 2, None], K[:, 1, 1, None] * y * d + K[:, 1, 2, None]], -1), z > 0.05


def _sample_np(maps, ch, uv):
    """nearest sample of (T, 3, h, w) maps channel ch at full-res uv (T, n, 2) -> distance in full-res px (T, n)"""
    T, _, h, w = maps.shape
    x = np.clip(np.round(uv[..., 0] / DS).astype(int), 0, w - 1)
    y = np.clip(np.round(uv[..., 1] / DS).astype(int), 0, h - 1)
    inside = (uv[..., 0] >= 0) & (uv[..., 0] < w * DS) & (uv[..., 1] >= 0) & (uv[..., 1] < h * DS)
    v = maps[np.arange(T)[:, None], ch, y, x].astype(np.float32) * DS
    return np.where(inside, v, np.nan)


def swing_twist(R: Rot, axis: np.ndarray) -> tuple[Rot, np.ndarray]:
    """R = swing * twist(axis): -> swing, twist angle (rad, signed about axis)"""
    q = R.as_quat()                                    # xyzw
    a = axis / np.linalg.norm(axis)
    proj = (q[:, :3] @ a)[:, None] * a[None]
    tq = np.concatenate([proj, q[:, 3:]], 1)
    n = np.linalg.norm(tq, axis=1, keepdims=True)
    tq = np.where(n > 1e-9, tq / np.maximum(n, 1e-12), np.array([[0, 0, 0, 1.0]]))
    tw = Rot.from_quat(tq)
    ang = tw.as_rotvec() @ a
    return R * tw.inv(), ang


def clamp_elbow_residual(Rres: Rot, bone: np.ndarray, max_swing_deg: float = 15.0, max_twist_deg: float = 90.0) -> Rot:
    """the elbow's non-hinge part: forearm twist (pronation, about the bone) kept up to +-90 deg, sideways bend
    (varus / valgus, which an elbow cannot do) clamped to 15 deg"""
    a = bone / np.linalg.norm(bone)
    sw, tw = swing_twist(Rres, a)
    rv = sw.as_rotvec()
    n = np.linalg.norm(rv, axis=1, keepdims=True)
    rv = rv * np.minimum(1.0, np.deg2rad(max_swing_deg) / np.maximum(n, 1e-9))
    tw = np.clip(tw, -np.deg2rad(max_twist_deg), np.deg2rad(max_twist_deg))
    return Rot.from_rotvec(rv) * Rot.from_rotvec(tw[:, None] * a[None])


def elbow_stats(z: dict, sk: "Skel") -> dict:
    """per elbow: hinge flexion, sideways bend (swing off the hinge, deg) and twist; share of instants bent sideways > 20 deg
    or hyper-extended > 10 deg - the 'unrealistic arm' numbers"""
    out = {}
    bp = z["body_pose"].reshape(len(z["transl"]), 21, 3)
    for side, (jc, js, je, jw) in SIDES.items():
        erv = bp[:, je - 1]
        big = np.linalg.norm(erv, axis=1) > np.deg2rad(20)
        _, _, vt = np.linalg.svd(erv[big] if big.sum() > 50 else erv, full_matrices=False)
        axis = vt[0] / np.linalg.norm(vt[0])
        if np.median(erv @ axis) < 0:
            axis = -axis
        th = erv @ axis
        res = Rot.from_rotvec(axis[None] * th[:, None]).inv() * Rot.from_rotvec(erv)
        sw, tw = swing_twist(res, sk.J[jw] - sk.J[je])
        swd = np.degrees(np.linalg.norm(sw.as_rotvec(), axis=1))
        out[side] = {"flex_deg_p5_p50_p95": np.percentile(np.degrees(th), [5, 50, 95]).round(0).tolist(),
                     "sideways_deg_p50_p95": np.percentile(swd, [50, 95]).round(0).tolist(),
                     "twist_deg_p5_p95": np.percentile(np.degrees(tw), [5, 95]).round(0).tolist(),
                     "sideways_gt20_pct": round(100 * float((swd > 20).mean()), 1),
                     "hyperextended_gt10_pct": round(100 * float((np.degrees(th) < -10).mean()), 1)}
    return out


def check(P_by_role: dict, cams: dict, maps: dict, tb: np.ndarray, windows: list) -> dict:
    """{cam: {role: {side: open (Tb,) bool}}} + summary"""
    opn = {r: {s: np.zeros((len(cams), len(tb)), bool) for s in SIDES} for r in ROLES}
    valid = {r: {s: np.zeros((len(cams), len(tb)), bool) for s in SIDES} for r in ROLES}
    gate = {}
    for k, (c, cd) in enumerate(cams.items()):
        mp = maps[c]
        ci = _cam_index(cd, tb)
        # a camera's masks are trusted at an instant only when both dancers have one and each dancer's projected torso
        # (pelvis, spine, chest, neck) lies in its OWN mask: a missing partner mask or a mask on a bystander would make a
        # correct arm look like open space
        g = (mp["idx"] >= 0) & mp["seen"].all(1) & cd["ok"][ci]
        for ri, r in enumerate(ROLES):
            uv, fr = _project_np(cd, ci, P_by_role[r][:, [0, 3, 6, 9, 12]])
            dd = np.where(fr, _sample_np(mp["maps"], 1 + ri, uv), np.nan)
            med = np.full(len(tb), np.inf)
            has = np.isfinite(dd).sum(1) >= 3
            med[has] = np.nanmedian(dd[has], 1)
            g &= med <= np.maximum(2 * mp["tol"][:, ri], 20.0)
        gate[c] = g
        for ri, r in enumerate(ROLES):
            for s in SIDES:
                uv, front = _project_np(cd, ci, arm_points(P_by_role[r], s))
                d = _sample_np(mp["maps"], 0, uv)
                dd = np.where(front, d, np.nan)
                med = np.full(len(dd), np.nan)
                has = np.isfinite(dd).any(1)
                med[has] = np.nanmedian(dd[has], 1)
                ok = g & np.isfinite(med)
                valid[r][s][k] = ok
                opn[r][s][k] = ok & (med > mp["tol"][:, ri])
    spans = {"all": np.ones(len(tb), bool)}
    for a, b in windows:
        spans[f"{a:g}-{b:g}s"] = (tb >= a) & (tb <= b)
    rep = {}
    for sname, fm in spans.items():
        rr = {}
        for r in ROLES:
            per = {}
            for s in SIDES:
                o, v = opn[r][s][:, fm], valid[r][s][:, fm]
                per[s] = {"open_by_cam_pct": {c: round(100 * o[k].sum() / max(1, v[k].sum()), 1) for k, c in enumerate(cams)},
                          "open_any_cam_pct": round(100 * o.any(0).sum() / max(1, v.any(0).sum()), 1),
                          "open_2plus_cams_pct": round(100 * (o.sum(0) >= 2).sum() / max(1, v.any(0).sum()), 1)}
            rr[r] = per
        rep[sname] = rr
    for c in cams:
        rep.setdefault("trusted_instants_pct", {})[c] = round(100 * float(gate[c].mean()), 1)
    return {"summary": rep, "open": opn, "valid": valid, "gate": gate}


# ------------------------------------------------------------------ repair
def fix(z_by_role: dict, sk_by_role: dict, cams: dict, maps: dict, work: Path, tb: np.ndarray, chk: dict,
        device: str = "cpu", iters: int = 400) -> dict:
    import torch
    from .cameras.world import dancer_keypoints
    dev = torch.device(device)
    out = {}
    cam_list = list(cams)
    ci = {c: _cam_index(cams[c], tb) for c in cam_list}
    Tn = len(tb)
    tt = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
    camT = {c: {"A": tt(cams[c]["A"][ci[c]]), "b": tt(cams[c]["b"][ci[c]]), "K": tt(cams[c]["K"][ci[c]]),
                "k1": tt(cams[c]["k1"][ci[c]]), "maps": tt(maps[c]["maps"][:, 0], torch.uint8),
                "ok": tt(chk["gate"][c], torch.bool)} for c in cam_list}
    # COCO elbow / wrist detections that lie inside a dancer's mask, on the body time grid
    kp = {}
    for c in cam_list:
        n_nat = len(cams[c]["mask_t"])
        k = dancer_keypoints(work, c, n_nat)
        idx = maps[c]["idx"]
        for r in ROLES:
            a = np.zeros((Tn, 17, 3), np.float32)
            ok = idx >= 0
            a[ok] = k[r][idx[ok]]
            uv = a[..., :2]
            d = _sample_np(maps[c]["maps"], 0, uv)
            a[..., 2] = np.where(np.nan_to_num(d, nan=1e4) <= maps[c]["tol"][:, ROLES.index(r)][:, None], a[..., 2], 0)
            kp[(c, r)] = tt(a)

    def project(c, X):                                  # X (T, n, 3)
        cm = camT[c]
        Xc = torch.einsum("tij,tnj->tni", cm["A"], X) + cm["b"][:, None]
        zc = Xc[..., 2].clamp_min(0.05)
        x, y = Xc[..., 0] / zc, Xc[..., 1] / zc
        d = 1 + cm["k1"][:, None] * (x * x + y * y)
        K = cm["K"]
        return torch.stack([K[:, 0, 0, None] * x * d + K[:, 0, 2, None], K[:, 1, 1, None] * y * d + K[:, 1, 2, None]], -1), Xc[..., 2] > 0.05

    def sample(c, uv):                                  # bilinear distance (full-res px), outside image -> 0 (no evidence)
        m = camT[c]["maps"]
        T, h, w = m.shape
        x, y = uv[..., 0] / DS, uv[..., 1] / DS
        inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        x, y = x.clamp(0, w - 1.001), y.clamp(0, h - 1.001)
        x0, y0 = x.floor().long(), y.floor().long()
        fx, fy = x - x0, y - y0
        ti = torch.arange(T, device=dev)[:, None]
        g = lambda yy, xx: m[ti, yy, xx].float()
        v = (g(y0, x0) * (1 - fx) * (1 - fy) + g(y0, x0 + 1) * fx * (1 - fy) + g(y0 + 1, x0) * (1 - fx) * fy
             + g(y0 + 1, x0 + 1) * fx * fy) * DS
        return torch.where(inside, v, torch.zeros_like(v))

    def rodrigues(rv):
        th = rv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        k = rv / th
        K = torch.zeros(rv.shape[:-1] + (3, 3), device=dev)
        K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
        K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
        s, c_ = torch.sin(th)[..., None], torch.cos(th)[..., None]
        return torch.eye(3, device=dev) + s * K + (1 - c_) * (K @ K)

    for ri, r in enumerate(ROLES):
        z = dict(z_by_role[r])
        sk = sk_by_role[r]
        P0, G0 = sk.fk(z)
        bp = z["body_pose"].reshape(Tn, 21, 3).copy()
        fixed = np.zeros(Tn, bool)
        for side, (jc, js, je, jw) in SIDES.items():
            # the dancer's own elbow hinge: dominant axis of the fit's elbow rotations (sign: flexion positive)
            erv = bp[:, je - 1]
            big = np.linalg.norm(erv, axis=1) > np.deg2rad(20)
            u, sv, vt = np.linalg.svd(erv[big] if big.sum() > 50 else erv, full_matrices=False)
            axis = vt[0] / np.linalg.norm(vt[0])
            if np.median(erv @ axis) < 0:
                axis = -axis
            th0 = erv @ axis
            Rres = Rot.from_rotvec(axis[None] * th0[:, None]).inv() * Rot.from_rotvec(erv)
            rres = clamp_elbow_residual(Rres, sk.J[jw] - sk.J[je]).as_rotvec()
            Gc = tt(G0[:, jc])                                        # collar global (fixed)
            S = tt(P0[:, js])
            r_se, r_ew = tt(sk.J[je] - sk.J[js]), tt(sk.J[jw] - sk.J[je])
            w_s = torch.nn.Parameter(tt(bp[:, js - 1]))
            th = torch.nn.Parameter(tt(np.clip(th0, 0, np.deg2rad(150))))
            w_s0, th0_t = tt(bp[:, js - 1]), tt(np.clip(th0, 0, np.deg2rad(150)))
            ax, Rr = tt(axis), tt(Rres.from_rotvec(rres).as_matrix())
            E0, W0 = tt(P0[:, je]), tt(P0[:, jw])
            # the pull to the input pose is strong where no trusted camera sees this arm in open space, weak (the arm may
            # move far) within +-0.2 s of an instant where one does
            flag = chk["open"][r][side].any(0)
            flag = np.convolve(flag.astype(float), np.ones(13), "same") > 0
            wprior = tt(np.where(flag, 0.03, 1.0))
            opt = torch.optim.Adam([w_s, th], lr=0.01)
            ce, cw = COCO[side]

            def chain():
                Gs = Gc @ rodrigues(w_s)
                E = S + torch.einsum("tij,j->ti", Gs, r_se)
                Ge = Gs @ rodrigues(ax[None] * th[:, None]) @ Rr
                W = E + torch.einsum("tij,j->ti", Ge, r_ew)
                return E, W

            for it in range(iters):
                opt.zero_grad()
                E, W = chain()
                f = torch.as_tensor(FRAC, dtype=torch.float32, device=dev)[None, :, None]
                pts = torch.cat([S[:, None] + f * (E - S)[:, None], E[:, None] + f * (W - E)[:, None]], 1)
                loss = 0.0
                for c in cam_list:
                    uv, front = project(c, pts)
                    tol = tt(maps[c]["tol"][:, ri])[:, None]
                    d = sample(c, uv)
                    okc = (camT[c]["ok"][:, None] & front).float()
                    loss = loss + 3.0 * ((torch.relu(d - tol) / 20.0) ** 2 * okc).mean()
                    uvj, fj = project(c, torch.stack([E, W], 1))
                    k2 = kp[(c, r)][:, [ce, cw]]
                    wgt = (k2[..., 2] >= 0.5).float() * fj.float() * camT[c]["ok"][:, None].float()
                    e2 = ((uvj - k2[..., :2]) ** 2).sum(-1) / (25.0 ** 2)
                    loss = loss + 0.5 * (wgt * e2 / (e2 + 1)).mean()
                loss = loss + 0.5 * (wprior * (((E - E0) ** 2).sum(-1) + ((W - W0) ** 2).sum(-1))).mean() / 0.05 ** 2
                acc = lambda X: ((X[2:] - 2 * X[1:-1] + X[:-2]) ** 2).sum(-1).mean() / 0.01 ** 2
                loss = loss + 0.02 * (acc(E) + acc(W))
                loss = loss + 10.0 * (torch.relu(-th) ** 2 + torch.relu(th - np.deg2rad(150)) ** 2).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                bp[:, js - 1] = w_s.cpu().numpy()
                bp[:, je - 1] = (Rot.from_rotvec(axis[None] * th.cpu().numpy()[:, None]) * Rres.from_rotvec(rres)).as_rotvec()
                E, W = chain()
                moved = np.maximum(np.linalg.norm(E.cpu().numpy() - P0[:, je], axis=1), np.linalg.norm(W.cpu().numpy() - P0[:, jw], axis=1))
                fixed |= moved > 0.03
            print(f"[armfit] {r} {side}: loss {float(loss):.4f}; elbow/wrist moved > 3 cm on {int((moved > 0.03).sum())} instants "
                  f"(median move {np.median(moved) * 100:.1f} cm)", flush=True)
        z["body_pose"] = bp.reshape(Tn, 63)
        z["joints"], _ = sk.fk(z)
        z["arm_fixed"] = fixed
        out[r] = z
    return out


def review_sheet(work: Path, cams: dict, maps: dict, P_before: dict, P_after: dict | None, chk: dict, tb: np.ndarray,
                 windows: list, out: Path, per_window: int = 4) -> Path:
    """rows: per window the instants with the most open arms (before); columns: cameras. Both masks outlined (lead blue,
    follow pink), the fitted arms projected (before: red, after: green; shoulder-elbow-wrist), open arms marked"""
    col = {0: (255, 170, 60), 1: (190, 120, 255)}
    rows = []
    for a_, b_ in windows:
        fm = (tb >= a_) & (tb <= b_)
        score = sum(chk["open"][r][s].sum(0) for r in ROLES for s in SIDES).astype(float)
        score[~fm] = -1
        pick = [int(k) for k in np.argsort(-score)[:per_window * 3] if score[k] >= 0]
        sel = []
        for k in pick:  # spread them out (>= 0.4 s apart)
            if all(abs(tb[k] - tb[j]) > 0.4 for j in sel):
                sel.append(k)
            if len(sel) == per_window:
                break
        for k in sorted(sel):
            tiles = []
            for c, cd in cams.items():
                i = int(maps[c]["idx"][k])
                img = cv2.imread(str(work / "frames" / c / f"{i:06d}.jpg")) if i >= 0 else None
                if img is None:
                    continue
                for p in (1, 2):
                    m = cv2.imread(str(work / "dancers" / c / "masks" / f"mask_{i:04d}_{p:02d}.png"), cv2.IMREAD_GRAYSCALE)
                    if m is not None and m.any():
                        cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(img, cs, -1, col[p - 1], 3)
                ci = _cam_index(cd, tb[k:k + 1])
                for P, colr in ((P_before, (40, 40, 255)), (P_after, (60, 230, 60))):
                    if P is None:
                        continue
                    for r in ROLES:
                        for s in SIDES:
                            _, js, je, jw = SIDES[s]
                            uv, fr = _project_np(cd, ci, P[r][k:k + 1, [js, je, jw]])
                            if not fr.all():
                                continue
                            q = [tuple(int(v) for v in x) for x in uv[0]]
                            cv2.line(img, q[0], q[1], colr, 6, cv2.LINE_AA)
                            cv2.line(img, q[1], q[2], colr, 6, cv2.LINE_AA)
                            cv2.circle(img, q[2], 9, colr, -1)
                ko = [f"{r[0].upper()}{s[0].upper()}" for r in ROLES for s in SIDES
                      if chk["open"][r][s][list(cams).index(c), k]]
                cv2.putText(img, f"{c} t={tb[k]:.2f} open:{','.join(ko) or '-'}", (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                            (255, 255, 255), 4, cv2.LINE_AA)
                h = 480
                tiles.append(cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h)))
            if tiles:
                rows.append(np.hstack(tiles))
    wmax = max(x.shape[1] for x in rows)
    sheet = np.vstack([np.pad(x, ((0, 0), (0, wmax - x.shape[1]), (0, 0))) for x in rows])
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


def main(argv=None) -> None:
    from .take import Take
    ap = argparse.ArgumentParser(prog="python -m dancecap.arm_maskfit")
    ap.add_argument("take")
    ap.add_argument("action", choices=("check", "fix"))
    ap.add_argument("--src", default="smplx_k2fix")
    ap.add_argument("--dst", default="smplx_armfix")
    ap.add_argument("--windows", nargs="*", default=["57.5:65", "84.3:88.4"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iters", type=int, default=400)
    a = ap.parse_args(argv)
    take = Take.load(a.take)
    work = take.work
    cams = _cams(work, [s.id for s in take.sources])
    z = {r: dict(np.load(work / a.src / f"{r}.npz", allow_pickle=True)) for r in ROLES}
    sk = {r: Skel(np.asarray(z[r]["betas"], float)) for r in ROLES}
    for r in ROLES:  # FK self-check against the stored joints
        P, _ = sk[r].fk(z[r])
        err = float(np.abs(P[:, :22] - z[r]["joints"][:, :22]).max() * 1000)
        print(f"[armfit] {r}: FK vs stored joints max {err:.3f} mm", flush=True)
        if err > 1.0:
            raise SystemExit("arm_maskfit: forward kinematics does not reproduce the stored joints")
    tb = z["lead"]["t"].astype(float)
    windows = [tuple(float(x) for x in w.split(":")) for w in a.windows]
    maps = build_maps(work, cams, tb)
    before = check({r: z[r]["joints"] for r in ROLES}, cams, maps, tb, windows)
    rep = {"src": a.src, "before": before["summary"], "elbows_before": {r: elbow_stats(z[r], sk[r]) for r in ROLES}}
    print(f"[armfit] elbows before: {json.dumps(rep['elbows_before'])}", flush=True)
    if a.action == "fix":
        import torch
        dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
        zf = fix(z, sk, cams, maps, work, tb, before, dev, a.iters)
        d = work / a.dst
        d.mkdir(parents=True, exist_ok=True)
        for r in ROLES:
            np.savez(d / f"{r}.npz", **zf[r])
        after = check({r: zf[r]["joints"] for r in ROLES}, cams, maps, tb, windows)
        rep.update({"dst": a.dst, "after": after["summary"], "elbows_after": {r: elbow_stats(zf[r], sk[r]) for r in ROLES}})
        print(f"[armfit] elbows after: {json.dumps(rep['elbows_after'])}", flush=True)
    (work / "review").mkdir(exist_ok=True)
    tag = a.src.replace('/', '_')
    (work / "review" / f"arm_mask_{tag}.json").write_text(json.dumps(rep, indent=1))
    if windows:
        Pa = {r: zf[r]["joints"] for r in ROLES} if a.action == "fix" else None
        sh = review_sheet(work, cams, maps, {r: z[r]["joints"] for r in ROLES}, Pa, before, tb, windows,
                          work / "review" / f"arm_mask_{tag}.jpg")
        print(f"[armfit] review -> {sh}", flush=True)
    for key in ("before", "after"):
        if key not in rep:
            continue
        for sname, rr in rep[key].items():
            if sname == "trusted_instants_pct":
                print(f"[armfit] {key:6s} trusted camera instants %: {rr}")
                continue
            print(f"[armfit] {key:6s} {sname:>11s}: " + "  ".join(
                f"{r} {s[0].upper()} open {rr[r][s]['open_any_cam_pct']:5.1f}% (2+ cams {rr[r][s]['open_2plus_cams_pct']:4.1f}%)"
                for r in ROLES for s in SIDES))


if __name__ == "__main__":
    main()
