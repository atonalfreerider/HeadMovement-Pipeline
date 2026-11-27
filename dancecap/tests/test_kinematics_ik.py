"""Unit tests for K1 dual-avatar MuJoCo + Mink kinematics (`dancecap.kinematics_ik`).

Tests run purely in memory with a synthetic shaped BodyModel (no gated SMPL-X files required).
"""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from dancecap import kinematics_ik as kik
from dancecap import physics_body as pb


def _synthetic_body(x_offset: float = 0.0) -> pb.BodyModel:
    """Minimal 55-joint SMPL-X-shaped rest BodyModel for deterministic FK & IK parity tests."""
    parents = np.array([
        -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
        15, 15, 15,
        20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38,
        21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53,
    ], dtype=np.int64)
    j = np.zeros((55, 3), dtype=np.float64)
    j[0] = [0.0, 0.95, 0.0]
    j[1], j[2] = [0.10, 0.88, 0.0], [-0.10, 0.88, 0.0]
    j[3], j[6], j[9] = [0.0, 1.07, 0.0], [0.0, 1.20, 0.0], [0.0, 1.35, 0.0]
    j[4], j[5] = [0.10, 0.50, 0.0], [-0.10, 0.50, 0.0]
    j[7], j[8] = [0.10, 0.08, 0.0], [-0.10, 0.08, 0.0]
    j[10], j[11] = [0.10, 0.02, 0.12], [-0.10, 0.02, 0.12]
    j[12], j[15] = [0.0, 1.48, 0.0], [0.0, 1.60, 0.0]
    j[13], j[14] = [0.08, 1.42, 0.0], [-0.08, 1.42, 0.0]
    j[16], j[17] = [0.18, 1.42, 0.0], [-0.18, 1.42, 0.0]
    j[18], j[19] = [0.45, 1.42, 0.0], [-0.45, 1.42, 0.0]
    j[20], j[21] = [0.70, 1.42, 0.0], [-0.70, 1.42, 0.0]
    for k in range(25, 40):
        j[k] = j[20] + np.array([0.08, 0.0, 0.0])
    for k in range(40, 55):
        j[k] = j[21] + np.array([-0.08, 0.0, 0.0])

    # Create a small cloud of vertices around every joint so capsule & sole fitting work cleanly
    rng = np.random.default_rng(42)
    verts, weights = [], []
    for ji in range(22):
        n = 40
        off = rng.normal(0.0, 0.04, size=(n, 3))
        if ji in (7, 8, 10, 11):
            off[:, 1] = np.linspace(-0.08, 0.02, n)
            off[:, 2] = np.linspace(-0.04, 0.16, n)
        pts = j[ji][None, :] + off
        w = np.zeros((n, 55), dtype=np.float64)
        w[:, ji] = 1.0
        verts.append(pts)
        weights.append(w)
    v_rest = np.concatenate(verts, axis=0)
    W = np.concatenate(weights, axis=0)
    return pb.BodyModel(
        gender="neutral", model_path=pb.WORKSPACE / "synthetic", betas=np.zeros(16),
        parents=parents, v_rest=v_rest, faces=np.zeros((0, 3), dtype=np.int64),
        j_rest=j, weights=W, volume=0.07, stature=1.70,
    )


def test_smplx_mujoco_fk_roundtrip_parity():
    """SMPL-X FK joint positions must match MuJoCo body xpos to < 1e-5 m for both dancers."""
    bodies = {"lead": _synthetic_body(), "follow": _synthetic_body()}
    dm = kik.DualSmplxModel(bodies)
    rng = np.random.default_rng(7)
    poses, transls = {}, {}
    for role, tx in (("lead", 0.0), ("follow", 0.65)):
        p = np.zeros((55, 3))
        p[0] = rng.uniform(-1.2, 1.2, 3)
        for j in range(1, 22):
            p[j] = rng.uniform(-1.1, 1.1, 3)
        poses[role] = p
        transls[role] = np.array([tx, 0.02, 0.1])

    q = dm.smplx_to_q(poses, transls)
    dm.data.qpos[:] = q
    mujoco.mj_kinematics(dm.model, dm.data)

    for role in kik.ROLES:
        R, p_off = pb.forward_kinematics(bodies[role], poses[role][None], transls[role][None])
        J_smplx = (R @ bodies[role].j_rest[..., None])[0, :, :, 0] + p_off[0]
        for j in range(22):
            bid = mujoco.mj_name2id(dm.model, mujoco.mjtObj.mjOBJ_BODY, f"{role}_{kik.JOINT_NAMES[j]}")
            err = float(np.linalg.norm(dm.data.xpos[bid] - J_smplx[j]))
            assert err < 1e-5, f"{role} joint {j} ({kik.JOINT_NAMES[j]}) FK mismatch: {err:.2e} m"

    poses2, transls2 = dm.q_to_smplx(q)
    for role in kik.ROLES:
        assert np.allclose(transls2[role], transls[role], atol=1e-6)
        for j in range(22):
            R1 = Rot.from_rotvec(poses[role][j]).as_matrix()
            R2 = Rot.from_rotvec(poses2[role][j]).as_matrix()
            assert np.allclose(R1, R2, atol=1e-5), f"{role} joint {j} rotation roundtrip failed"


def test_collision_avoidance_pushes_penetrating_hand_out():
    """When lead's right hand penetrates follow's torso, Mink CollisionAvoidanceLimit resolves it."""
    bodies = {"lead": _synthetic_body(), "follow": _synthetic_body()}
    dm = kik.DualSmplxModel(bodies)
    # Place follow right inside lead's extended right hand so penetration is ~3 cm
    poses = {"lead": np.zeros((55, 3)), "follow": np.zeros((55, 3))}
    transls = {"lead": np.array([0.0, 0.0, 0.0]), "follow": np.array([-0.74, 0.06, 0.0])}
    q0 = dm.smplx_to_q(poses, transls)
    # Check pre-collision distance between lead right hand and follow torso
    dm.data.qpos[:] = q0
    mujoco.mj_kinematics(dm.model, dm.data)
    g_hand = mujoco.mj_name2id(dm.model, mujoco.mjtObj.mjOBJ_GEOM, "lead_r_wrist_cap")
    g_torso = mujoco.mj_name2id(dm.model, mujoco.mjtObj.mjOBJ_GEOM, "follow_spine3_cap")
    d_before = mujoco.mj_geomDistance(dm.model, dm.data, g_hand, g_torso, 0.5, np.zeros(6))
    assert d_before < -0.01, f"expected initial penetration, got {d_before}"

    import mink
    conf = mink.Configuration(dm.model, q=q0.copy())
    posture = mink.PostureTask(dm.model, cost=0.5)
    posture.set_target(q0)
    lim = kik.PushOutCollisionLimit(dm.model, geom_pairs=[(["lead_r_wrist_cap"], ["follow_spine3_cap"])],
                                    minimum_distance_from_collisions=0.005, collision_detection_distance=0.1,
                                    bound_relaxation=1e-3, broadphase=False)
    for _ in range(15):
        v = mink.solve_ik(conf, [posture], dt=1 / 30, solver="daqp", damping=1e-4, limits=[lim])
        conf.integrate_inplace(v, 1 / 30)
    dm.data.qpos[:] = conf.q
    mujoco.mj_kinematics(dm.model, dm.data)
    d_after = mujoco.mj_geomDistance(dm.model, dm.data, g_hand, g_torso, 0.5, np.zeros(6))
    assert d_after > d_before + 0.015, f"collision did not resolve: {d_before:.4f} -> {d_after:.4f}"
