"""Unit tests for K2 Joint Multi-Frame 2D-Reprojection + Dual-Avatar Kinematics & Contact Optimizer."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from dancecap import kinematics_k2 as k2


def test_seg_seg_dist_sq_exact_and_differentiable():
    # Crossing perpendicular segments separated by 0.5 along Z
    p1 = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
    q1 = torch.tensor([[1.0, 0.0, 0.0]], requires_grad=True)
    p2 = torch.tensor([[0.5, -1.0, 0.5]])
    q2 = torch.tensor([[0.5, 1.0, 0.5]])
    d2 = k2.seg_seg_dist_sq(p1, q1, p2, q2)
    assert np.isclose(float(d2.item()), 0.25, atol=1e-6)
    d2.backward()
    assert torch.isfinite(p1.grad).all() and torch.isfinite(q1.grad).all()
    assert float(p1.grad[0, 2]) < 0.0  # moving p1 toward +z reduces distance

    # Parallel overlapping segments separated by 0.3 along Y
    a1 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], requires_grad=True)
    b1 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], requires_grad=True)  # second is degenerate point
    a2 = torch.tensor([[0.2, 0.3, 0.0], [3.0, 4.0, 0.0]])
    b2 = torch.tensor([[1.2, 0.3, 0.0], [3.0, 4.0, 0.0]])
    d2p = k2.seg_seg_dist_sq(a1, b1, a2, b2)
    assert np.allclose(d2p.detach().numpy(), [0.09, 25.0], atol=1e-5)
    d2p.sum().backward()
    assert torch.isfinite(a1.grad).all() and torch.isfinite(b1.grad).all()


def test_multi_step_contact_slip_allows_pivot_and_penalizes_slide():
    T, N = 12, 8
    angles = torch.linspace(0.0, 1.2, T)
    # 8 sole vertices arranged in a circle around (0.2, 0.0, -0.1) rotating in place (pure yaw pivot!)
    r = 0.04
    base_ang = torch.linspace(0, 2 * np.pi * (1 - 1 / N), N)
    cx, cz = 0.2, -0.1
    px = cx + r * torch.cos(angles[:, None] + base_ang[None, :])
    pz = cz + r * torch.sin(angles[:, None] + base_ang[None, :])
    py = torch.zeros_like(px)
    s_pivot = torch.stack([px, py, pz], dim=-1)
    pair_w = torch.ones(T - 1)

    loss_pivot = float(k2.multi_step_contact_slip(s_pivot, pair_w, lags=(1, 2, 4)))
    assert loss_pivot < 1e-6  # pure yaw pivot about contact patch centroid has zero slip!

    # Now add a 5 mm/frame horizontal slide
    slide = torch.linspace(0.0, 0.005 * (T - 1), T)[:, None, None]
    s_slide = s_pivot.clone()
    s_slide[..., 0] = s_slide[..., 0] + slide[..., 0]
    loss_slide = float(k2.multi_step_contact_slip(s_slide, pair_w, lags=(1, 2, 4)))
    assert loss_slide > 2.0


def test_k2_smoke_resolves_floor_sink_and_arm_penetration():
    """Run K2 in camera-less mode on a 10-frame slice of real SMPL-X shapes if available, else skip."""
    from dancecap.take import PACKAGE_ROOT
    src = PACKAGE_ROOT / "work" / "larissa_kadu_38_mono06" / "e2b_b05"
    if not (src / "lead.npz").exists():
        pytest.skip("local larissa_kadu_38_mono06 fixture not present")
    sm = {}
    for role in ("lead", "follow"):
        z = np.load(src / f"{role}.npz", allow_pickle=True)
        d = {}
        for k in z.files:
            v = z[k]
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(z["t"]):
                d[k] = v[:12].copy()
            else:
                d[k] = v
        # Inject an artificial 25 mm floor sink on frame 0..11
        d["transl"] = np.asarray(d["transl"], float).copy()
        d["transl"][:, 1] -= 0.025
        sm[role] = d

    cfg = k2.K2Config(iters=60, prefilter=False, allow_no_cameras=True, requality=False)
    out_sm, rep = k2.refine_dual_k2(sm, work=None, cfg=cfg, device="cpu", log=None)
    assert rep["frames"] == 12
    # Floor sink should be lifted back up toward y = 0
    dy_lead = float(np.median(out_sm["lead"]["transl"][:, 1] - sm["lead"]["transl"][:, 1]))
    assert dy_lead > 0.012
    # Arm penetration frames must not worsen
    assert rep["capsule_clearance"]["post_pen_frames"] <= rep["capsule_clearance"]["pre_pen_frames"]


def test_k2_is_default_refinement_engine_across_pipeline():
    from dancecap.farm import ca_profile as cap
    from dancecap.farm import worker
    from dancecap.pipeline import governor

    assert worker.refine_steps("demo")[0]["cmd"].startswith("python -m dancecap.kinematics_k2 demo --src smplx --dst smplx_rf2_noslip")
    assert cap.LL.refine_engine == "k2"
    assert "kinematics_k2" in governor.DEFAULT_POLICIES
    assert governor.DEFAULT_POLICIES["kinematics_k2"].fallback_step == "pose_refine"


def test_unwrap_anatomical_pose_fixes_backwards_twisted_torso():
    from scipy.spatial.transform import Rotation as Rot
    T = 5
    # Pelvis rotated +170 deg wrong, spine twisted -175 deg to compensate (Carlos & Aline intro failure mode)
    go = np.tile(Rot.from_euler("y", 170.0, degrees=True).as_rotvec(), (T, 1))
    bp = np.zeros((T, 21, 3), dtype=np.float64)
    bp[:, 2] = Rot.from_euler("y", -65.0, degrees=True).as_rotvec()
    bp[:, 5] = Rot.from_euler("y", -60.0, degrees=True).as_rotvec()
    bp[:, 8] = Rot.from_euler("y", -50.0, degrees=True).as_rotvec()
    bp[:, 11] = Rot.from_euler("y", 140.0, degrees=True).as_rotvec()  # impossible 140 deg owl neck

    R_chest_before = (Rot.from_rotvec(go) * Rot.from_rotvec(bp[:, 2])
                      * Rot.from_rotvec(bp[:, 5]) * Rot.from_rotvec(bp[:, 8]))
    z = {"global_orient": go.copy(), "body_pose": bp.reshape(T, 63).copy()}
    rep = k2.unwrap_anatomical_pose(z)
    assert rep["spine_unwrapped_frames"] == T

    bp_out = z["body_pose"].reshape(T, 21, 3)
    _, t1 = k2._swing_twist_y_np(bp_out[:, 2])
    _, t2 = k2._swing_twist_y_np(bp_out[:, 5])
    _, t3 = k2._swing_twist_y_np(bp_out[:, 8])
    _, tn = k2._swing_twist_y_np(bp_out[:, 11])
    assert np.all(np.abs(t1 + t2 + t3) <= 56.5)
    assert np.all(np.abs(tn) <= 58.5)

    # Chest facing must remain preserved after unwrapping excess twist into pelvis
    R_chest_after = (Rot.from_rotvec(z["global_orient"]) * Rot.from_rotvec(bp_out[:, 2])
                     * Rot.from_rotvec(bp_out[:, 5]) * Rot.from_rotvec(bp_out[:, 8]))
    fwd_before = R_chest_before.apply([0, 0, 1])
    fwd_after = R_chest_after.apply([0, 0, 1])
    assert np.allclose(fwd_before, fwd_after, atol=1e-2)


