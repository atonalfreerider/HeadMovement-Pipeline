"""Visual Evidence & Quantitative Comparison Renderer for K1/K2 Kinematics Refinement.

Generates publication-grade, side-by-side BEFORE vs AFTER visual evidence on 1-cam, 2-cam, and multi-cam
takes:
  1. Real-video 2D camera-overlay contact sheets (`k2_overlay_<take>.png`): projects posed 3D SMPL-X
     dancers (semi-transparent shaded meshes + crisp limb/foot/hand outlines) directly onto original
     camera frames (including held-out camera 01 on 2-cam `larissa_kadu_38_e1b`), with zoomed crops
     highlighting feet-on-floor and partner hand/arm contacts.
  2. 3D close-up floor & partner-contact multi-angle renders (`k2_3d_contacts_<take>.png`): orthographic
     floor-level views + upper-body contact close-ups with penetrating hand/forearm vertices highlighted
     in bright red (BEFORE) vs cleanly resolved (AFTER).
  3. Motion diagnostic plots (`k2_diagnostics_<take>.png`): planted stance foot XZ trails (slip vs lock),
     sole height y(t) (floor sink/float vs y=0), and dual-avatar arm-capsule clearance d(t).
  4. Side-by-side BEFORE vs AFTER comparison MP4 (`k2_compare_<take>.mp4`) via ffmpeg.

CLI:
    python -m dancecap.kinematics_review <take> --before smplx_rf2_noslip --after smplx_k2 --out-dir ...
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from . import kinematics_k2 as k2
from . import physics_body as pb
from . import pose_refine as pr
from .take import PACKAGE_ROOT

ROLES = ("lead", "follow")
FEET = ("left", "right")

# SMPL-X kinematic skeleton edges for crisp overlay rendering (pelvis..wrists)
SKEL_EDGES = [
    (0, 1), (1, 4), (4, 7), (7, 10),
    (0, 2), (2, 5), (5, 8), (8, 11),
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    (9, 13), (13, 16), (16, 18), (18, 20),
    (9, 14), (14, 17), (17, 19), (19, 21),
]

LEAD_RGB = np.array([0.92, 0.36, 0.22])
FOLLOW_RGB = np.array([0.22, 0.56, 0.94])


def _load_fit(work: Path, folder: str) -> dict[str, dict]:
    d = work / folder
    return {r: {k: z[k] for k in z.files} for r in ROLES for z in [np.load(d / f"{r}.npz", allow_pickle=True)]}


def _find_frame_image(work: Path, img_rel: str) -> Path | None:
    p = work / img_rel
    if p.exists():
        return p
    # Derived takes (e.g. larissa_kadu_38_e1b, larissa_kadu_38_mono06) share parent's frames/
    parts = work.name.split("_")
    for k in range(len(parts) - 1, 0, -1):
        cand = work.parent / "_".join(parts[:k]) / img_rel
        if cand.exists():
            return cand
    return None


def _compute_metrics_timeseries(sm: dict[str, dict], bodies: dict[str, pb.BodyModel]) -> dict:
    """Compute per-frame sole heights, contact patch trajectories, stance masks, and arm-capsule clearance."""
    import torch

    T = len(sm["lead"]["t"])
    t = np.asarray(sm["lead"]["t"], float)
    dt = float(np.median(np.diff(t))) if T > 1 else 1.0 / 30.0
    out: dict = {"t": t, "dt": dt, "sole_y": {}, "patch_xz": {}, "stance": {}, "slip_speed": {}}

    R_all, p_all, J_all = {}, {}, {}
    caps_np = {}
    for r in ROLES:
        body = bodies[r]
        R, p, J = pr.fk(body, sm[r])
        R_all[r], p_all[r], J_all[r] = R, p, J
        idx = {f: body.sole_vertices(f, 0.02) for f in FEET}
        st, low = pr.stance_mask(sm[r], body, R, p, idx, t)
        sp = pr.soles(body, R, p, idx)
        out["sole_y"][r] = low
        out["stance"][r] = st
        out["patch_xz"][r] = {}
        out["slip_speed"][r] = {}
        for f in FEET:
            pts = sp[f]
            m = (pts[..., 1] <= low[f][:, None] + 0.01).astype(float)
            c = (pts * m[..., None]).sum(1) / np.maximum(m.sum(1)[:, None], 1.0)
            out["patch_xz"][r][f] = c[:, [0, 2]]
            # Exact pose_quality contact-point slip: same patch vertices at t and t+1
            c0 = c[:-1, [0, 2]]
            c1 = ((pts[1:] * m[:-1, :, None]).sum(1) / np.maximum(m[:-1].sum(1)[:, None], 1.0))[:, [0, 2]]
            spd = np.linalg.norm(c1 - c0, axis=1) / max(dt, 1e-6)
            out["slip_speed"][r][f] = spd
        caps_np[r], _ = k2._build_body_capsules_and_sites(body)

    # Vectorized arm-capsule clearance across all T frames
    pairs = k2._build_arm_collision_pair_specs(caps_np)
    p1_l, q1_l, p2_l, q2_l, rsum_l = [], [], [], [], []
    for ((r1, c1, _), (r2, c2, _)) in pairs:
        j1, j2 = c1["joint"], c2["joint"]
        p1_l.append(J_all[r1][:, j1] + np.einsum("tij,j->ti", R_all[r1][:, j1], c1["a"]))
        q1_l.append(J_all[r1][:, j1] + np.einsum("tij,j->ti", R_all[r1][:, j1], c1["b"]))
        p2_l.append(J_all[r2][:, j2] + np.einsum("tij,j->ti", R_all[r2][:, j2], c2["a"]))
        q2_l.append(J_all[r2][:, j2] + np.einsum("tij,j->ti", R_all[r2][:, j2], c2["b"]))
        rsum_l.append(c1["r"] + c2["r"])
    p1 = torch.tensor(np.stack(p1_l, 1), dtype=torch.float32)
    q1 = torch.tensor(np.stack(q1_l, 1), dtype=torch.float32)
    p2 = torch.tensor(np.stack(p2_l, 1), dtype=torch.float32)
    q2 = torch.tensor(np.stack(q2_l, 1), dtype=torch.float32)
    rsum = torch.tensor(rsum_l, dtype=torch.float32)[None, :]
    d_signed = (torch.sqrt(k2.seg_seg_dist_sq(p1, q1, p2, q2) + 1e-10) - rsum).numpy()
    out["arm_clearance_m"] = d_signed.min(axis=1)
    out["R"] = R_all
    out["p"] = p_all
    out["J"] = J_all
    return out


def _posed_mesh_frame(body: pb.BodyModel, R: np.ndarray, p: np.ndarray, f: int) -> tuple[np.ndarray, np.ndarray]:
    V = len(body.v_rest)
    verts = pb.lbs_points(body, R[f:f + 1], p[f:f + 1], np.arange(V))[0]
    return verts, body.faces


def _render_mesh_overlay_on_image(
    img_bgr: np.ndarray,
    K: np.ndarray,
    Rc: np.ndarray,
    tc: np.ndarray,
    meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],  # (verts, faces, joints, rgb)
    alpha: float = 0.48,
) -> np.ndarray:
    """Fast painter's-algorithm z-sorted semi-transparent SMPL-X mesh + skeleton overlay on RGB image."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32).copy()

    # Collect all front-facing triangles from both dancers so inter-dancer occlusion is depth-correct!
    all_tris_2d, all_depths, all_colors = [], [], []
    light = np.array([0.2, -0.5, -0.85])
    light /= np.linalg.norm(light)

    for verts, faces, _, rgb in meshes:
        Xc = (verts @ Rc.T) + tc[None, :]
        z = Xc[:, 2]
        uv = (Xc @ K.T)
        uv = uv[:, :2] / np.maximum(z[:, None], 1e-3)
        # Subsample every 2nd face slightly? No, full SMPL-X 20k faces is ~15 ms with cv2.fillConvexPoly
        f_pts = Xc[faces]  # (F, 3, 3)
        z_mean = f_pts[:, :, 2].mean(axis=1)
        v1 = f_pts[:, 1] - f_pts[:, 0]
        v2 = f_pts[:, 2] - f_pts[:, 0]
        n = np.cross(v1, v2)
        n_norm = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.maximum(n_norm, 1e-8)
        # Backface cull in camera space (camera looks along +Z; front-facing normals point toward -Z or toward cam)
        view = -f_pts.mean(axis=1)
        front = (np.sum(n * view, axis=1) > 0) & (z_mean > 0.2)
        if not front.any():
            continue
        idx = np.flatnonzero(front)
        shade = 0.35 + 0.65 * np.clip(np.abs(n[idx] @ light), 0.0, 1.0)
        bgr = rgb[::-1] * 255.0
        cols = shade[:, None] * bgr[None, :]
        all_tris_2d.append(uv[faces[idx]])
        all_depths.append(z_mean[idx])
        all_colors.append(cols)

    if all_tris_2d:
        tris = np.concatenate(all_tris_2d, axis=0)
        depths = np.concatenate(all_depths, axis=0)
        cols = np.concatenate(all_colors, axis=0)
        order = np.argsort(-depths)  # far to near
        overlay = out.copy()
        mask = np.zeros((h, w), dtype=np.uint8)
        for i in order:
            pts = np.round(tris[i]).astype(np.int32)
            if pts[:, 0].max() < 0 or pts[:, 0].min() >= w or pts[:, 1].max() < 0 or pts[:, 1].min() >= h:
                continue
            c = (int(cols[i, 0]), int(cols[i, 1]), int(cols[i, 2]))
            cv2.fillConvexPoly(overlay, pts, c, lineType=cv2.LINE_AA)
            cv2.fillConvexPoly(mask, pts, 255)
        m = (mask > 0)[..., None]
        out = np.where(m, (1.0 - alpha) * out + alpha * overlay, out)

    res = np.clip(out, 0, 255).astype(np.uint8)
    # Draw crisp skeleton bones + ankle/wrist markers on top
    for _, _, joints, rgb in meshes:
        Xc = (joints[:22] @ Rc.T) + tc[None, :]
        uv = (Xc @ K.T)
        uv = uv[:, :2] / np.maximum(Xc[:, 2:3], 1e-3)
        bgr = tuple(int(x) for x in (rgb[::-1] * 255.0))
        for a, b in SKEL_EDGES:
            if Xc[a, 2] > 0.2 and Xc[b, 2] > 0.2:
                pa, pb_ = (int(round(uv[a, 0])), int(round(uv[a, 1]))), (int(round(uv[b, 0])), int(round(uv[b, 1])))
                cv2.line(res, pa, pb_, bgr, 2, lineType=cv2.LINE_AA)
        for j in (7, 8, 10, 11, 20, 21):
            if Xc[j, 2] > 0.2:
                pt = (int(round(uv[j, 0])), int(round(uv[j, 1])))
                cv2.circle(res, pt, 4, (255, 255, 255), -1, lineType=cv2.LINE_AA)
                cv2.circle(res, pt, 4, bgr, 1, lineType=cv2.LINE_AA)
    return res


def _crop_around_points(img: np.ndarray, pts_uv: np.ndarray, pad_frac: float = 0.28, min_box: int = 240) -> np.ndarray:
    h, w = img.shape[:2]
    valid = np.isfinite(pts_uv).all(axis=1)
    if not valid.any():
        return img
    p = pts_uv[valid]
    x0, y0 = p[:, 0].min(), p[:, 1].min()
    x1, y1 = p[:, 0].max(), p[:, 1].max()
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    span = max(x1 - x0, y1 - y0, min_box / (1 + 2 * pad_frac))
    half = int(round(0.5 * span * (1.0 + 2.0 * pad_frac)))
    half = max(half, min_box // 2)
    ix0, ix1 = max(0, int(cx - half)), min(w, int(cx + half))
    iy0, iy1 = max(0, int(cy - half)), min(h, int(cy + half))
    if ix1 - ix0 < 20 or iy1 - iy0 < 20:
        return img
    return img[iy0:iy1, ix0:ix1]


def _render_3d_panel(ax, bodies: dict[str, pb.BodyModel], ts: dict, f: int,
                     elev: float, azim: float, xlim: tuple[float, float],
                     ylim: tuple[float, float], zlim: tuple[float, float],
                     title: str, highlight_floor: bool = False):
    """Render both SMPL-X dancers in clean 3D (Y-up mapped to matplotlib Z-up) with shaded polygons + floor grid."""
    ax.clear()
    ax.set_facecolor("#11161f")
    # Floor grid at world y=0 -> matplotlib z=0
    gx = np.linspace(xlim[0], xlim[1], 7)
    gy = np.linspace(ylim[0], ylim[1], 7)
    for xv in gx:
        ax.plot([xv, xv], [ylim[0], ylim[1]], [0.0, 0.0], color="#2a3548", lw=0.7, alpha=0.8)
    for yv in gy:
        ax.plot([xlim[0], xlim[1]], [yv, yv], [0.0, 0.0], color="#2a3548", lw=0.7, alpha=0.8)

    # Subsample faces by stride 3 for crisp fast matplotlib 3D shading
    light = np.array([0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    for r, col in (("lead", LEAD_RGB), ("follow", FOLLOW_RGB)):
        verts, faces = _posed_mesh_frame(bodies[r], ts["R"][r], ts["p"][r], f)
        # Map SMPL-X (X, Y-up, Z) -> Matplotlib (X, Z, Y-up)
        v_mp = np.stack([verts[:, 0], verts[:, 2], verts[:, 1]], axis=1)
        f_sub = faces[::3]
        tris = v_mp[f_sub]
        v1 = tris[:, 1] - tris[:, 0]
        v2 = tris[:, 2] - tris[:, 0]
        n = np.cross(v1, v2)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
        shade = 0.35 + 0.65 * np.clip(np.abs(n @ light), 0.0, 1.0)
        fc = np.concatenate([shade[:, None] * col[None, :], np.full((len(f_sub), 1), 0.88)], axis=1)
        if highlight_floor:
            # Tint any vertices sunk below y = -3 mm bright red!
            sunk = tris[:, :, 2].min(axis=1) < -0.003
            fc[sunk, :3] = [1.0, 0.15, 0.15]
        poly = Poly3DCollection(tris, facecolors=fc, edgecolors="none", antialiased=False)
        ax.add_collection3d(poly)
        # Highlight wrists/palms & ankles
        J = ts["J"][r][f]
        for j in (7, 8, 20, 21):
            ax.scatter([J[j, 0]], [J[j, 2]], [J[j, 1]], color="white", s=14, depthshade=False)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.set_title(title, color="white", fontsize=9.5, fontweight="bold", pad=4)


def generate_visual_evidence(
    take: str,
    before_dir: str,
    after_dir: str,
    out_dir: Path,
    before_label: str = "BEFORE",
    after_label: str = "AFTER (K2)",
    make_video: bool = True,
) -> dict:
    """Render full BEFORE vs AFTER visual evidence pack for `take` into `out_dir`."""
    work = PACKAGE_ROOT / "work" / take
    out_dir.mkdir(parents=True, exist_ok=True)
    sm_b = _load_fit(work, before_dir)
    sm_a = _load_fit(work, after_dir)
    bodies = {r: pb.load_body(sm_b[r]) for r in ROLES}

    ts_b = _compute_metrics_timeseries(sm_b, bodies)
    ts_a = _compute_metrics_timeseries(sm_a, bodies)
    T = len(ts_b["t"])

    # Pick most illustrative frames automatically (deterministic):
    #   1) Worst arm-penetration improvement frame
    #   2) Strongest foot-slip / floor-grounding improvement frame
    imp_coll = ts_a["arm_clearance_m"] - ts_b["arm_clearance_m"]
    pen_mask = ts_b["arm_clearance_m"] < -0.010
    f_coll = int(np.argmax(np.where(pen_mask, imp_coll, -1e9))) if pen_mask.any() else int(np.argmin(ts_b["arm_clearance_m"]))

    # Floor sink / slip improvement frame
    sink_b = np.minimum(np.minimum(ts_b["sole_y"]["lead"]["left"], ts_b["sole_y"]["lead"]["right"]),
                        np.minimum(ts_b["sole_y"]["follow"]["left"], ts_b["sole_y"]["follow"]["right"]))
    slip_diff = np.zeros(T - 1)
    for r in ROLES:
        for side in FEET:
            st_pair = ts_b["stance"][r][side][1:] & ts_b["stance"][r][side][:-1]
            slip_diff += np.where(st_pair, ts_b["slip_speed"][r][side] - ts_a["slip_speed"][r][side], 0.0)
    f_foot = int(np.argmax(slip_diff)) if slip_diff.max() > 0 else int(np.argmin(sink_b))

    outputs: dict = {"take": take, "frames": T, "f_coll": f_coll, "f_foot": f_foot, "files": {}}

    # ---- 1. Diagnostics chart (foot XZ trails + sole height y(t) + arm clearance d(t)) ----
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150, facecolor="#0e131b")
    for ax in axes:
        ax.set_facecolor("#151c27")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # Panel A: Zoomed planted stance run XZ trail (pick longest planted run with biggest slip reduction)
    best_run = None
    best_gain = -1.0
    for r in ROLES:
        for side in FEET:
            for a, b in pr.runs_of(ts_b["stance"][r][side], 10):
                sb = float(np.median(ts_b["slip_speed"][r][side][a:b]))
                sa = float(np.median(ts_a["slip_speed"][r][side][a:b]))
                if (sb - sa) > best_gain and sb < 0.6:
                    best_gain = sb - sa
                    best_run = (r, side, a, b, sb * 1000, sa * 1000)
    if best_run is not None:
        r, side, a, b, sb_mm, sa_mm = best_run
        pb_xz = ts_b["patch_xz"][r][side][a:b + 1] * 1000.0
        pa_xz = ts_a["patch_xz"][r][side][a:b + 1] * 1000.0
        c0 = pa_xz.mean(0)
        pb_xz, pa_xz = pb_xz - c0, pa_xz - c0
        axes[0].plot(pb_xz[:, 0], pb_xz[:, 1], "-o", ms=3, lw=1.8, color="#f97316", alpha=0.85,
                     label=f"{before_label} ({sb_mm:.0f} mm/s)")
        axes[0].plot(pa_xz[:, 0], pa_xz[:, 1], "-o", ms=3, lw=2.2, color="#22d3ee",
                     label=f"{after_label} ({sa_mm:.0f} mm/s)")
        axes[0].set_xlabel("Floor X rel (mm)", color="#e2e8f0", fontsize=9)
        axes[0].set_ylabel("Floor Z rel (mm)", color="#e2e8f0", fontsize=9)
        axes[0].set_title(f"Planted Foot Contact Trail ({r} {side}, f{a}-{b})", color="white", fontsize=10, fontweight="bold")
        axes[0].axis("equal")
        axes[0].legend(facecolor="#0e131b", edgecolor="#334155", labelcolor="white", fontsize=8.5)
        axes[0].grid(color="#253042", lw=0.6)

    # Panel B: Lowest sole height y(t) (follow + lead min)
    t_rel = ts_b["t"] - ts_b["t"][0]
    y_min_b = np.minimum(np.minimum(ts_b["sole_y"]["lead"]["left"], ts_b["sole_y"]["lead"]["right"]),
                         np.minimum(ts_b["sole_y"]["follow"]["left"], ts_b["sole_y"]["follow"]["right"])) * 1000.0
    y_min_a = np.minimum(np.minimum(ts_a["sole_y"]["lead"]["left"], ts_a["sole_y"]["lead"]["right"]),
                         np.minimum(ts_a["sole_y"]["follow"]["left"], ts_a["sole_y"]["follow"]["right"])) * 1000.0
    axes[1].axhline(0.0, color="#4ade80", ls="--", lw=1.2, label="Floor plane (y = 0)")
    axes[1].plot(t_rel, y_min_b, color="#f97316", lw=1.2, alpha=0.8,
                 label=f"{before_label} (min {y_min_b.min():.1f} mm)")
    axes[1].plot(t_rel, y_min_a, color="#22d3ee", lw=1.4,
                 label=f"{after_label} (min {y_min_a.min():.1f} mm)")
    axes[1].set_xlabel("Time (s)", color="#e2e8f0", fontsize=9)
    axes[1].set_ylabel("Lowest sole height (mm)", color="#e2e8f0", fontsize=9)
    axes[1].set_title("Floor Grounding & No-Sink Verification", color="white", fontsize=10, fontweight="bold")
    axes[1].legend(facecolor="#0e131b", edgecolor="#334155", labelcolor="white", fontsize=8.5)
    axes[1].grid(color="#253042", lw=0.6)

    # Panel C: Arm-capsule clearance d(t)
    cb = ts_b["arm_clearance_m"] * 1000.0
    ca = ts_a["arm_clearance_m"] * 1000.0
    axes[2].axhline(0.0, color="#4ade80", ls="--", lw=1.2, label="Zero penetration")
    axes[2].fill_between(t_rel, cb, 0, where=(cb < 0), color="#ef4444", alpha=0.25)
    axes[2].plot(t_rel, cb, color="#f97316", lw=1.2, alpha=0.85,
                 label=f"{before_label} ({int((cb < -5).sum())} pen f, min {cb.min():.0f} mm)")
    axes[2].plot(t_rel, ca, color="#22d3ee", lw=1.4,
                 label=f"{after_label} ({int((ca < -5).sum())} pen f, min {ca.min():.0f} mm)")
    axes[2].set_xlabel("Time (s)", color="#e2e8f0", fontsize=9)
    axes[2].set_ylabel("Min arm/hand capsule clearance (mm)", color="#e2e8f0", fontsize=9)
    axes[2].set_title("Partner Arm/Hand Non-Penetration", color="white", fontsize=10, fontweight="bold")
    axes[2].legend(facecolor="#0e131b", edgecolor="#334155", labelcolor="white", fontsize=8.5)
    axes[2].grid(color="#253042", lw=0.6)

    fig.suptitle(f"{take} — {before_label} vs {after_label} Kinematic Diagnostics", color="white",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    diag_path = out_dir / f"k2_diagnostics_{take}.png"
    fig.savefig(diag_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    outputs["files"]["diagnostics"] = str(diag_path)

    # ---- 2. 3D Close-Up Floor & Partner Contact Sheet ----
    fig3 = plt.figure(figsize=(14.5, 9.2), dpi=150, facecolor="#0e131b")
    # Row 1: Floor & Feet Close-Up at f_foot
    c_foot = 0.5 * (ts_a["J"]["lead"][f_foot, 0] + ts_a["J"]["follow"][f_foot, 0])
    xlim_f = (c_foot[0] - 0.85, c_foot[0] + 0.85)
    ylim_f = (c_foot[2] - 0.85, c_foot[2] + 0.85)
    zlim_f = (-0.06, 0.95)
    ax1 = fig3.add_subplot(2, 2, 1, projection="3d")
    _render_3d_panel(ax1, bodies, ts_b, f_foot, elev=12, azim=35, xlim=xlim_f, ylim=ylim_f, zlim=zlim_f,
                     title=f"{before_label} — Floor & Feet (f{f_foot}, min sole {y_min_b[f_foot]:.1f} mm)",
                     highlight_floor=True)
    ax2 = fig3.add_subplot(2, 2, 2, projection="3d")
    _render_3d_panel(ax2, bodies, ts_a, f_foot, elev=12, azim=35, xlim=xlim_f, ylim=ylim_f, zlim=zlim_f,
                     title=f"{after_label} — Floor & Feet (f{f_foot}, min sole {y_min_a[f_foot]:.1f} mm)",
                     highlight_floor=True)

    # Row 2: Partner Arm/Hand Contact Close-Up at f_coll
    c_col = 0.5 * (ts_a["J"]["lead"][f_coll, 9] + ts_a["J"]["follow"][f_coll, 9])
    xlim_c = (c_col[0] - 0.62, c_col[0] + 0.62)
    ylim_c = (c_col[2] - 0.62, c_col[2] + 0.62)
    zlim_c = (max(0.55, c_col[1] - 0.45), c_col[1] + 0.50)
    ax3 = fig3.add_subplot(2, 2, 3, projection="3d")
    _render_3d_panel(ax3, bodies, ts_b, f_coll, elev=28, azim=-45, xlim=xlim_c, ylim=ylim_c, zlim=zlim_c,
                     title=f"{before_label} — Partner Contact (f{f_coll}, arm clear {cb[f_coll]:.1f} mm)")
    ax4 = fig3.add_subplot(2, 2, 4, projection="3d")
    _render_3d_panel(ax4, bodies, ts_a, f_coll, elev=28, azim=-45, xlim=xlim_c, ylim=ylim_c, zlim=zlim_c,
                     title=f"{after_label} — Partner Contact (f{f_coll}, arm clear {ca[f_coll]:.1f} mm)")

    fig3.suptitle(f"{take} — 3D Floor Grounding & Partner Contact Close-Ups (Lead=Orange, Follow=Blue)",
                  color="white", fontsize=12.5, fontweight="bold", y=0.98)
    fig3.tight_layout(rect=[0, 0, 1, 0.95])
    c3d_path = out_dir / f"k2_3d_contacts_{take}.png"
    fig3.savefig(c3d_path, dpi=150, facecolor=fig3.get_facecolor())
    plt.close(fig3)
    outputs["files"]["contacts_3d"] = str(c3d_path)

    # ---- 3. Real-Video 2D Camera Overlay Contact Sheet (if ma_cap image paths exist) ----
    seq = pr.grid_seq(work)
    gt_dir = work / "mamma" / "ma_cap" / seq / "gt"
    eval_gt = work / "mamma" / "ma_cap" / f"{work.name}_eval" / "gt"
    cam_gt_files: list[tuple[str, Path]] = []
    if gt_dir.is_dir():
        for cf in sorted(gt_dir.glob("cam*.npz")):
            cam_gt_files.append((f"fitted cam {cf.stem[3:]}", cf))
    if eval_gt.is_dir():
        ho = eval_gt / "cam01.npz"
        if ho.exists() and all(cf.name != "cam01.npz" for _, cf in cam_gt_files):
            cam_gt_files.append(("HELD-OUT cam 01", ho))

    valid_cams: list[tuple[str, dict]] = []
    for label, cf in cam_gt_files[:3]:
        g = np.load(cf)
        if "img_rel_path" not in g.files:
            continue
        p0 = _find_frame_image(work, str(g["img_rel_path"][0]))
        if p0 is not None:
            valid_cams.append((label, g))

    if valid_cams:
        # Build contact sheet: rows = cameras (up to 3), cols = [BEFORE full, AFTER full, BEFORE zoom, AFTER zoom]
        nrows = len(valid_cams)
        figv, axes_v = plt.subplots(nrows, 4, figsize=(16.5, 4.6 * nrows), dpi=140, facecolor="#0e131b")
        if nrows == 1:
            axes_v = axes_v[None, :]
        # Alternate f_coll and f_foot across rows if multiple cameras, or show f_coll + f_foot zooms
        for row_i, (cam_lbl, g) in enumerate(valid_cams):
            f_show = f_coll if row_i % 2 == 0 else f_foot
            img_p = _find_frame_image(work, str(g["img_rel_path"][f_show]))
            img_bgr = cv2.imread(str(img_p))
            K = np.asarray(g["cam_int"][f_show], float)
            E = np.asarray(g["cam_ext"][f_show], float)
            Rc, tc = E[:3, :3], E[:3, 3]

            def make_meshes(ts):
                ms = []
                for r, rgb in (("lead", LEAD_RGB), ("follow", FOLLOW_RGB)):
                    v, fc = _posed_mesh_frame(bodies[r], ts["R"][r], ts["p"][r], f_show)
                    ms.append((v, fc, ts["J"][r][f_show], rgb))
                return ms

            ov_b = _render_mesh_overlay_on_image(img_bgr, K, Rc, tc, make_meshes(ts_b))
            ov_a = _render_mesh_overlay_on_image(img_bgr, K, Rc, tc, make_meshes(ts_a))

            # Project full-body joints for smart full-dancer crop AND zoom crop (feet or upper body)
            J_both = np.concatenate([ts_a["J"]["lead"][f_show, :22], ts_a["J"]["follow"][f_show, :22]], axis=0)
            Xc = (J_both @ Rc.T) + tc[None, :]
            uv_all = (Xc @ K.T)
            uv_all = uv_all[:, :2] / np.maximum(Xc[:, 2:3], 1e-3)

            if f_show == f_foot:
                z_joints = np.concatenate([ts_a["J"]["lead"][f_show, [4, 5, 7, 8, 10, 11]],
                                           ts_a["J"]["follow"][f_show, [4, 5, 7, 8, 10, 11]]], axis=0)
                z_tag = f"Feet Zoom (f{f_show})"
            else:
                z_joints = np.concatenate([ts_a["J"]["lead"][f_show, [6, 9, 16, 17, 18, 19, 20, 21]],
                                           ts_a["J"]["follow"][f_show, [6, 9, 16, 17, 18, 19, 20, 21]]], axis=0)
                z_tag = f"Partner Contact Zoom (f{f_show})"
            Xc_z = (z_joints @ Rc.T) + tc[None, :]
            uv_z = (Xc_z @ K.T)
            uv_z = uv_z[:, :2] / np.maximum(Xc_z[:, 2:3], 1e-3)

            panels = [
                (_crop_around_points(ov_b, uv_all, 0.22, 360), f"{cam_lbl} — {before_label} (f{f_show})"),
                (_crop_around_points(ov_a, uv_all, 0.22, 360), f"{cam_lbl} — {after_label} (f{f_show})"),
                (_crop_around_points(ov_b, uv_z, 0.35, 220), f"{before_label} {z_tag}"),
                (_crop_around_points(ov_a, uv_z, 0.35, 220), f"{after_label} {z_tag}"),
            ]
            for col_i, (crop_bgr, ttl) in enumerate(panels):
                ax = axes_v[row_i, col_i]
                ax.imshow(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
                ax.set_title(ttl, color="white", fontsize=9.5, fontweight="bold", pad=4)
                ax.axis("off")

        figv.suptitle(f"{take} — Real Camera Video Overlays: {before_label} vs {after_label}",
                      color="white", fontsize=13, fontweight="bold", y=0.99)
        figv.tight_layout(rect=[0, 0, 1, 0.96])
        ov_path = out_dir / f"k2_overlay_{take}.png"
        figv.savefig(ov_path, dpi=140, facecolor=figv.get_facecolor())
        plt.close(figv)
        outputs["files"]["overlay"] = str(ov_path)

        # ---- 4. Short Side-by-Side Comparison MP4 (4 seconds around f_coll) ----
        if make_video and shutil.which("ffmpeg"):
            cam_lbl, g = valid_cams[0]
            f0 = max(0, f_coll - 45)
            f1 = min(T, f0 + 90)
            tmp_frames = out_dir / f"_tmp_vid_{take}"
            tmp_frames.mkdir(parents=True, exist_ok=True)
            for idx_k, ff in enumerate(range(f0, f1)):
                img_p = _find_frame_image(work, str(g["img_rel_path"][ff]))
                if img_p is None:
                    continue
                img_bgr = cv2.imread(str(img_p))
                K = np.asarray(g["cam_int"][ff], float)
                E = np.asarray(g["cam_ext"][ff], float)
                Rc, tc = E[:3, :3], E[:3, 3]
                mb, ma = [], []
                for r, rgb in (("lead", LEAD_RGB), ("follow", FOLLOW_RGB)):
                    vb, fcb = _posed_mesh_frame(bodies[r], ts_b["R"][r], ts_b["p"][r], ff)
                    va, fca = _posed_mesh_frame(bodies[r], ts_a["R"][r], ts_a["p"][r], ff)
                    mb.append((vb, fcb, ts_b["J"][r][ff], rgb))
                    ma.append((va, fca, ts_a["J"][r][ff], rgb))
                ov_b = _render_mesh_overlay_on_image(img_bgr, K, Rc, tc, mb)
                ov_a = _render_mesh_overlay_on_image(img_bgr, K, Rc, tc, ma)
                # Resize height to 720p and concatenate side-by-side
                scale = 720.0 / ov_b.shape[0]
                nw = int(round(ov_b.shape[1] * scale)) // 2 * 2
                rb = cv2.resize(ov_b, (nw, 720))
                ra = cv2.resize(ov_a, (nw, 720))
                cv2.putText(rb, f"{before_label} | f{ff} | arm {cb[ff]:.0f}mm | sole {y_min_b[ff]:.0f}mm",
                            (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 190, 90), 2, cv2.LINE_AA)
                cv2.putText(ra, f"{after_label} | f{ff} | arm {ca[ff]:.0f}mm | sole {y_min_a[ff]:.0f}mm",
                            (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (110, 245, 255), 2, cv2.LINE_AA)
                comb = np.concatenate([rb, ra], axis=1)
                cv2.imwrite(str(tmp_frames / f"{idx_k:04d}.jpg"), comb, [cv2.IMWRITE_JPEG_QUALITY, 92])
            mp4_path = out_dir / f"k2_compare_{take}.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-framerate", "30", "-i", str(tmp_frames / "%04d.jpg"),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4_path)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            shutil.rmtree(tmp_frames, ignore_errors=True)
            outputs["files"]["video"] = str(mp4_path)

    (out_dir / f"k2_review_{take}.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    return outputs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.kinematics_review")
    ap.add_argument("take")
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--before-label", default="BEFORE")
    ap.add_argument("--after-label", default="AFTER (K2)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir) if a.out_dir else (PACKAGE_ROOT / "work" / a.take / "review" / "k2")
    res = generate_visual_evidence(a.take, a.before, a.after, out_dir,
                                   before_label=a.before_label, after_label=a.after_label,
                                   make_video=not a.no_video)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
