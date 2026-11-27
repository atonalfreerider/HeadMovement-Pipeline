"""K1: Dual-Avatar MuJoCo + Mink Constrained Kinematics for Partner Dance (SMPL-X).

Refines a pair of SMPL-X dancers (lead + follow) jointly inside a single MuJoCo scene using
convex QP differential inverse kinematics (`mink` + `daqp`) with two well-governed sub-passes:

  Sub-pass 1 — Pivot-Aware Floor Grounding & Foot-Slip Elimination:
    * All 21 SMPL-X body joints use gimbal-free `<joint type="ball"/>` (exact SO(3) roundtrip,
      zero Euler-wrap spikes) plus `<freejoint/>` pelvis in Y-up SMPL-X world space.
    * Detects planted stance runs (`pose_refine.stance_mask` + 1.5 Hz slow-path speed gate).
    * Dynamically places each foot's MuJoCo contact site at the exact loaded sole patch centroid
      (sole vertices within 1 cm of the lowest vertex) and solves a `FrameTask` onto
      `(anchor_x, y = 0, anchor_z)` with **orientation cost = 0** (yaw/pitch/roll stay free for
      Brazilian Zouk pivots and heel-toe rolls!).
    * Pelvis vertical height `y` is soft (absorbs floor contact naturally via knee bend), while
      pelvis `x/z` and torso stay tightly anchored to MAMMA visual evidence so 2D reprojection
      and couple vector never drift.

  Sub-pass 2 — Joint Dual-Avatar Partner Contacts & Arm Collision Resolution (legs/pelvis frozen):
    * Freezes both dancers' pelvises, spines, and legs (`DofFreezingTask`) so partner contact
      resolution can NEVER push dancers apart or re-introduce foot slip.
    * Jointly solves both dancers' arms (collars, shoulders, elbows, wrists) with:
      - `RelativeFrameTask` for sustained partner holds (hand-to-hand, hand-on-shoulder,
        hand-on-back, automatically detected with hysteresis, zero take-specific hardcoding);
      - `PushOutCollisionLimit` on fitted hand/forearm capsules vs partner torso/head/arms and
        self-forearm, actively resolving interpenetration without whips;
      - Temporal smoothness on the solved arm corrections so contacts blend seamlessly.

CLI:
    python -m dancecap.kinematics_ik <take> [--src smplx_rf2_noslip] [--dst smplx_k1_mink]
"""
from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import mink
import mujoco
import numpy as np
from mink.limits.collision_avoidance_limit import compute_contact_normal_jacobian
from mink.limits.limit import Constraint
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation as Rot

from . import physics_body as pb
from . import pose_refine as pr
from .common import runs_of
from .take import PACKAGE_ROOT

ROLES = ("lead", "follow")
FEET = ("left", "right")
N_BODY_JOINTS = 22  # pelvis (0) + 21 SMPL-X body joints

JOINT_NAMES = (
    "pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2",
    "l_ankle", "r_ankle", "spine3", "l_foot", "r_foot", "neck",
    "l_collar", "r_collar", "head", "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow", "l_wrist", "r_wrist",
)

LEG_JOINTS = (1, 2, 4, 5, 7, 8, 10, 11)
ARM_JOINTS = (13, 14, 16, 17, 18, 19, 20, 21)
UPPER_BODY_NON_LEG = (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)


@dataclass
class KinematicsConfig:
    """Hyperparameters governing K1 dual-avatar MuJoCo + Mink refinement."""
    solver: str = "daqp"
    dt: float = 1.0 / 30.0
    # Sub-pass 1: Floor & Foot-Slip IK
    enable_foot_lock: bool = True
    foot_ik_iters: int = 5
    w_foot_xz: float = 45.0
    w_foot_y: float = 60.0
    w_root_y: float = 4.0                # soft vertical root -> absorbs floor height naturally (XZ & rot frozen!)
    w_leg_posture: float = 0.6
    w_foot_temporal: float = 0.35        # gentle leg smoothness without fighting foot lock
    contact_hz: float = 1.5
    contact_v_lo: float = 0.06
    contact_v_hi: float = 0.28
    max_foot_shift_m: float = 0.025      # 25 mm max shift on sparse noisy fits; stays tight on 8-cam
    ramp_frames: int = 4
    # Sub-pass 2: Dual-Arm Partner Contacts & Capsule Collisions (pelvis & legs frozen)
    enable_partner_contacts: bool = True
    enable_collisions: bool = True
    arm_ik_iters: int = 4
    w_arm_posture: float = 1.8
    w_arm_temporal: float = 1.4
    w_hand_hand: float = 5.0
    w_hand_body: float = 4.0
    hand_hand_thresh_m: float = 0.14
    hand_body_thresh_m: float = 0.09
    hand_body_margin_m: float = 0.012
    contact_min_run: int = 5
    contact_max_rel_v: float = 0.65
    min_collision_dist_m: float = 0.003
    collision_detect_m: float = 0.045
    collision_gain: float = 0.70
    collision_push_gain: float = 0.45
    collision_max_push_m: float = 0.008
    collision_relax: float = 1e-3
    # Optional pre-filter (use False if starting from smplx_rf2_noslip)
    prefilter: bool = False
    root_hz: float = 5.0
    rot_hz: float = 8.0


# ------------------------------------------------------------------------------------------------ capsule & site fitting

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


def _sole_sites(body: pb.BodyModel, side: str) -> dict[str, np.ndarray]:
    """Heel, ball, and mid-sole contact sites in the ankle (j=7/8) local rest frame."""
    aj = 7 if side == "left" else 8
    idx = body.sole_vertices(side, height=0.015)
    loc = body.v_rest[idx] - body.j_rest[aj]
    y_min = float(loc[:, 1].min())
    z_lo, z_hi = float(np.percentile(loc[:, 2], 15)), float(np.percentile(loc[:, 2], 82))
    x_mid = float(np.median(loc[:, 0]))
    return {
        "heel": np.array([x_mid, y_min, z_lo]),
        "ball": np.array([x_mid, y_min, z_hi]),
        "sole": np.array([x_mid, y_min, 0.5 * (z_lo + z_hi)]),
    }


def _fmt(v: np.ndarray) -> str:
    return " ".join(f"{float(x):.6f}" for x in v)


# ------------------------------------------------------------------------------------------------ dual MJCF builder

def build_dual_mjcf(bodies: dict[str, pb.BodyModel]) -> tuple[str, dict]:
    """Build one MuJoCo XML containing both shaped SMPL-X dancers (lead + follow) in Y-up world space.

    Uses `<freejoint/>` on pelvis and gimbal-free `<joint type="ball"/>` on all 21 body joints for exact
    SO(3) roundtrip with SMPL-X.
    """
    mj = ET.Element("mujoco", model="headmovement_dual_smplx")
    ET.SubElement(mj, "compiler", angle="radian", autolimits="true")
    ET.SubElement(mj, "option", gravity="0 -9.81 0", timestep="0.0333333")
    wb = ET.SubElement(mj, "worldbody")
    ET.SubElement(wb, "geom", name="floor", type="plane", pos="0 0 0", zaxis="0 1 0",
                  size="10 10 0.1", contype="0", conaffinity="0")

    children: dict[int, list[int]] = {j: [] for j in range(N_BODY_JOINTS)}
    parents = bodies["lead"].parents[:N_BODY_JOINTS]
    for j in range(1, N_BODY_JOINTS):
        children[int(parents[j])].append(j)

    meta: dict = {"geoms": {r: {} for r in ROLES}, "sites": {r: {} for r in ROLES},
                  "sole_rest_local": {r: {} for r in ROLES}, "palm_rest_local": {r: {} for r in ROLES}}

    def add_capsule(parent_el, name: str, a: np.ndarray, b: np.ndarray, r: float, group: str, role: str):
        if float(np.linalg.norm(b - a)) < 1e-4:
            b = a + np.array([0.0, 1e-3, 0.0])
        ET.SubElement(parent_el, "geom", name=name, type="capsule",
                      fromto=f"{_fmt(a)} {_fmt(b)}", size=f"{r:.5f}",
                      contype="1", conaffinity="1")
        meta["geoms"][role].setdefault(group, []).append(name)

    def add_site(parent_el, name: str, pos: np.ndarray, role: str, key: str):
        ET.SubElement(parent_el, "site", name=name, pos=_fmt(pos), size="0.012")
        meta["sites"][role][key] = name

    for role in ROLES:
        body = bodies[role]
        j_rest = body.j_rest[:N_BODY_JOINTS]

        def build_joint(j: int, parent_el):
            jname = JOINT_NAMES[j]
            bname = f"{role}_{jname}"
            pos = j_rest[0] if j == 0 else (j_rest[j] - j_rest[int(parents[j])])
            el = ET.SubElement(parent_el, "body", name=bname, pos=_fmt(pos))
            ET.SubElement(el, "inertial", pos="0 0 0", mass="1.0", diaginertia="0.01 0.01 0.01")

            if j == 0:
                ET.SubElement(el, "freejoint", name=f"{role}_root")
                add_site(el, f"{role}_pelvis_site", np.zeros(3), role, "pelvis")
            else:
                ET.SubElement(el, "joint", name=f"{bname}_ball", type="ball")

            # Fitted capsules & named contact sites
            if j in (0, 3, 6, 9):
                a, b, r = _fit_torso_capsule(body, j, (j,))
                add_capsule(el, f"{bname}_cap", a, b, r, "torso", role)
                if j == 9:
                    add_site(el, f"{role}_upper_back", _surface_site_on_joint(body, 9, (9, 6), np.array([0, 0, -1])), role, "upper_back")
                    add_site(el, f"{role}_l_scapula", _surface_site_on_joint(body, 9, (9, 13), np.array([0.4, 0.2, -1]), x_sign=1), role, "l_scapula")
                    add_site(el, f"{role}_r_scapula", _surface_site_on_joint(body, 9, (9, 14), np.array([-0.4, 0.2, -1]), x_sign=-1), role, "r_scapula")
                    add_site(el, f"{role}_chest", _surface_site_on_joint(body, 9, (9, 6), np.array([0, 0, 1])), role, "chest")
                elif j == 6:
                    add_site(el, f"{role}_mid_back", _surface_site_on_joint(body, 6, (6, 3), np.array([0, 0, -1])), role, "mid_back")
            elif j == 15:
                a, b, r = _fit_torso_capsule(body, 15, (15, 22, 23, 24))
                add_capsule(el, f"{bname}_cap", a, b, r, "head", role)
            elif j in (16, 17):
                side = "left" if j == 16 else "right"
                ej = 18 if j == 16 else 19
                a, b, r = _fit_limb_capsule(body, j, ej, 0.14, 0.90, (j,), 0.042)
                add_capsule(el, f"{bname}_cap", a, b, r, f"upper_arm_{side[0]}", role)
                top = _surface_site_on_joint(body, j, (j, 13 if j == 16 else 14), np.array([0, 1, 0]))
                add_site(el, f"{role}_{side[0]}_shoulder_top", top, role, f"{side[0]}_shoulder_top")
            elif j in (18, 19):
                side = "left" if j == 18 else "right"
                wj = 20 if j == 18 else 21
                a, b, r = _fit_limb_capsule(body, j, wj, 0.10, 0.90, (j,), 0.032)
                add_capsule(el, f"{bname}_cap", a, b, r, f"forearm_{side[0]}", role)
                add_site(el, f"{role}_{side[0]}_forearm_mid", 0.5 * (a + b), role, f"{side[0]}_forearm_mid")
            elif j in (20, 21):
                side = "left" if j == 20 else "right"
                a, b, r, palm_loc = _fit_hand_capsule(body, side)
                add_capsule(el, f"{bname}_cap", a, b, r, f"hand_{side[0]}", role)
                add_site(el, f"{role}_{side[0]}_palm", palm_loc, role, f"{side[0]}_palm")
                meta["palm_rest_local"][role][side] = palm_loc
            elif j in (7, 8):
                side = "left" if j == 7 else "right"
                ss = _sole_sites(body, side)
                meta["sole_rest_local"][role][side] = ss
                for sk, spos in ss.items():
                    add_site(el, f"{role}_{side[0]}_{sk}", spos, role, f"{side[0]}_{sk}")
                add_site(el, f"{role}_{side[0]}_contact", ss["sole"], role, f"{side[0]}_contact")

            for c in children[j]:
                build_joint(c, el)

        build_joint(0, wb)

    return ET.tostring(mj, encoding="unicode"), meta


# ------------------------------------------------------------------------------------------------ SMPL-X <-> MuJoCo q

class DualSmplxModel:
    """Wrapper holding the compiled dual-dancer MjModel + exact gimbal-free SMPL-X <-> qpos converters."""

    def __init__(self, bodies: dict[str, pb.BodyModel]):
        self.bodies = bodies
        self.xml, self.meta = build_dual_mjcf(bodies)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.q_map: dict[tuple[str, int], tuple[int, int]] = {}
        self.v_map: dict[tuple[str, int], tuple[int, int]] = {}
        for role in ROLES:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{role}_root")
            qa, va = int(self.model.jnt_qposadr[jid]), int(self.model.jnt_dofadr[jid])
            self.q_map[(role, 0)] = (qa, qa + 7)
            self.v_map[(role, 0)] = (va, va + 6)
            for j in range(1, N_BODY_JOINTS):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{role}_{JOINT_NAMES[j]}_ball")
                qa, va = int(self.model.jnt_qposadr[jid]), int(self.model.jnt_dofadr[jid])
                self.q_map[(role, j)] = (qa, qa + 4)
                self.v_map[(role, j)] = (va, va + 3)

    def smplx_to_q(self, pose: dict[str, np.ndarray], transl: dict[str, np.ndarray]) -> np.ndarray:
        """Convert single-frame SMPL-X {role: (55,3) or (22,3) rotvecs} + transl {role: (3,)} -> MuJoCo qpos."""
        q = np.zeros(self.model.nq, dtype=np.float64)
        for role in ROLES:
            p = np.asarray(pose[role], dtype=np.float64)
            tr = np.asarray(transl[role], dtype=np.float64)
            j0 = self.bodies[role].j_rest[0]
            qa, _ = self.q_map[(role, 0)]
            q[qa:qa + 3] = j0 + tr
            q[qa + 3:qa + 7] = Rot.from_rotvec(p[0]).as_quat(scalar_first=True)
            for j in range(1, N_BODY_JOINTS):
                a, b = self.q_map[(role, j)]
                q[a:b] = Rot.from_rotvec(p[j]).as_quat(scalar_first=True)
        return q

    def q_to_smplx(self, q: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Convert MuJoCo qpos -> ({role: (22,3) rotvecs}, {role: (3,) transl})."""
        poses, transls = {}, {}
        for role in ROLES:
            p = np.zeros((N_BODY_JOINTS, 3), dtype=np.float64)
            j0 = self.bodies[role].j_rest[0]
            qa, _ = self.q_map[(role, 0)]
            transls[role] = q[qa:qa + 3] - j0
            p[0] = Rot.from_quat(q[qa + 3:qa + 7], scalar_first=True).as_rotvec()
            for j in range(1, N_BODY_JOINTS):
                a, b = self.q_map[(role, j)]
                p[j] = Rot.from_quat(q[a:b], scalar_first=True).as_rotvec()
            poses[role] = p
        return poses, transls

    def arm_collision_pairs(self) -> list[tuple[list[str], list[str]]]:
        """Hand/forearm collision pairs against partner torso/head/arms & self forearm (never torso-vs-torso!)."""
        gl, gf = self.meta["geoms"]["lead"], self.meta["geoms"]["follow"]

        def grp(g, keys):
            return [name for k in keys for name in g.get(k, [])]

        l_arms = grp(gl, ("hand_l", "hand_r", "forearm_l", "forearm_r"))
        f_arms = grp(gf, ("hand_l", "hand_r", "forearm_l", "forearm_r"))
        l_body = grp(gl, ("torso", "head", "upper_arm_l", "upper_arm_r"))
        f_body = grp(gf, ("torso", "head", "upper_arm_l", "upper_arm_r"))

        pairs = [
            (l_arms, f_body),
            (f_arms, l_body),
            (grp(gl, ("hand_l", "hand_r")), grp(gf, ("forearm_l", "forearm_r"))),
            (grp(gf, ("hand_l", "hand_r")), grp(gl, ("forearm_l", "forearm_r"))),
            (grp(gl, ("hand_l",)), grp(gl, ("forearm_l", "torso"))),
            (grp(gl, ("hand_r",)), grp(gl, ("forearm_r", "torso"))),
            (grp(gf, ("hand_l",)), grp(gf, ("forearm_l", "torso"))),
            (grp(gf, ("hand_r",)), grp(gf, ("forearm_r", "torso"))),
        ]
        return [(a, b) for a, b in pairs if a and b]

    def dof_indices(self, joints: tuple[int, ...]) -> list[int]:
        out: list[int] = []
        for role in ROLES:
            for j in joints:
                a, b = self.v_map[(role, j)]
                out.extend(range(a, b))
        return out

    def floor_pass_posture_weights(self, cfg: KinematicsConfig) -> np.ndarray:
        """Per-DOF posture weights for Sub-pass 1 (legs free to lock feet; pelvis anchored via FrameTask)."""
        w = np.full(self.model.nv, 10.0, dtype=np.float64)
        for role in ROLES:
            for j in LEG_JOINTS:
                va, vb = self.v_map[(role, j)]
                w[va:vb] = cfg.w_leg_posture
        return w

    def floor_pass_frozen_dofs(self) -> list[int]:
        """Freeze upper body AND pelvis X/Z/orientation in Sub-pass 1 (only pelvis Y + legs move)."""
        dofs = self.dof_indices(UPPER_BODY_NON_LEG)
        for role in ROLES:
            a, _ = self.v_map[(role, 0)]
            # Freejoint velocity order in MuJoCo: [vx, vy, vz, wx, wy, wz]; freeze vx, vz, wx, wy, wz -> leave vy free!
            dofs.extend([a, a + 2, a + 3, a + 4, a + 5])
        return sorted(set(dofs))

    def arm_pass_posture_weights(self, cfg: KinematicsConfig) -> np.ndarray:
        """Per-DOF posture weights for Sub-pass 2 (arms free to resolve holds & collisions)."""
        w = np.full(self.model.nv, 10.0, dtype=np.float64)
        for role in ROLES:
            for j in ARM_JOINTS:
                va, vb = self.v_map[(role, j)]
                w[va:vb] = cfg.w_arm_posture
        return w


# ------------------------------------------------------------------------------------------------ push-out collision limit

class PushOutCollisionLimit(mink.CollisionAvoidanceLimit):
    """CollisionAvoidanceLimit that actively resolves *existing* penetration (d < d_min) with capped step size."""

    def __init__(self, *args, push_gain: float = 0.45, max_push_step: float = 0.008, **kwargs):
        super().__init__(*args, **kwargs)
        self.push_gain = float(push_gain)
        self.max_push_step = float(max_push_step)

    def compute_qp_inequalities(self, configuration: mink.Configuration, dt: float) -> Constraint:
        del dt
        model = self.model
        data = configuration.data
        upper_bound = np.full((self.max_num_contacts,), np.inf)
        coefficient_matrix = np.zeros((self.max_num_contacts, model.nv))
        fromto = self._fromto
        normal = self._normal
        jac1 = self._jac1
        jac2 = self._jac2
        distmax = self.collision_detection_distance
        min_dist = self.minimum_distance_from_collisions
        gain = self.gain
        relaxation = self.bound_relaxation
        for idx in range(self.max_num_contacts):
            geom1_id, geom2_id = self.geom_id_pairs[idx]
            dist = mujoco.mj_geomDistance(model, data, geom1_id, geom2_id, distmax, fromto)
            if abs(dist - distmax) < 1e-12:
                continue
            row = compute_contact_normal_jacobian(model, data, geom1_id, geom2_id, fromto, normal, jac1, jac2)
            if dist > min_dist:
                upper_bound[idx] = gain * (dist - min_dist) + relaxation
            else:
                push = min(self.max_push_step, self.push_gain * (min_dist - dist))
                upper_bound[idx] = -push
            sign = -1.0 if dist >= 0 else 1.0
            coefficient_matrix[idx] = sign * row
        return Constraint(G=coefficient_matrix, h=upper_bound)


# ------------------------------------------------------------------------------------------------ stance & contact plans

def plan_foot_contacts(sm: dict[str, dict], bodies: dict[str, pb.BodyModel],
                       cfg: KinematicsConfig) -> dict[str, dict]:
    """Compute per-frame stance weights, exact loaded contact patch (in ankle frame), and clamped anchor XZ."""
    out: dict[str, dict] = {}
    for role in ROLES:
        z = sm[role]
        body = bodies[role]
        t = np.asarray(z["t"], float)
        T = len(t)
        idx = {f: body.sole_vertices(f) for f in FEET}
        R, p, J = pr.fk(body, z)
        st, low = pr.stance_mask(z, body, R, p, idx, t)
        sp_world = pr.soles(body, R, p, idx)
        role_plan: dict[str, dict] = {}
        for side in FEET:
            aj = 7 if side == "left" else 8
            pts = sp_world[side]
            patch_mask = (pts[..., 1] <= low[side][:, None] + 0.01)
            patch_w = patch_mask.astype(float)
            patch_world = (pts * patch_w[..., None]).sum(1) / np.maximum(patch_w.sum(1)[:, None], 1.0)
            Ra = R[:, aj]
            ja_world = J[:, aj]
            patch_local = np.einsum("tji,tj->ti", Ra, patch_world - ja_world)

            # Use 1.5 Hz low-passed speed gate (validated in E2b)
            v_slow = pr.path_speed(patch_world[:, [0, 2]], t, cfg.contact_hz) if T >= 30 else np.zeros(T)
            gate = np.clip((cfg.contact_v_hi - v_slow) / max(cfg.contact_v_hi - cfg.contact_v_lo, 1e-6), 0.0, 1.0)
            stance_b = st[side].astype(bool)
            runs = runs_of(stance_b, 3)
            ramp = pr.ramp_weights(T, runs, n=cfg.ramp_frames)
            w_xz = ramp * gate
            w_y = ramp

            # Compute smooth target XZ path inside each stance run, clamped to max_foot_shift_m
            anchor_xz = patch_world[:, [0, 2]].copy()
            fs = 1.0 / float(np.median(np.diff(t))) if T > 1 else 30.0
            for a, b in runs:
                seg = patch_world[a:b + 1, [0, 2]]
                run_w = gate[a:b + 1]
                if run_w.mean() >= 0.40:
                    # Planted stance: pin to weighted median centroid -> kills frame-to-frame & p95 slip!
                    c_xz = (seg * np.maximum(run_w, 0.1)[:, None]).sum(0) / np.maximum(run_w, 0.1).sum()
                    target = np.broadcast_to(c_xz[None, :], seg.shape).copy()
                elif b - a + 1 >= 8:
                    target = pr.lowpass(seg, cfg.contact_hz, fs)
                else:
                    target = seg.copy()
                # Clamp deviation from visual fit to protect 2D reprojection
                diff = target - seg
                dist = np.linalg.norm(diff, axis=1, keepdims=True)
                scale = np.minimum(1.0, cfg.max_foot_shift_m / np.maximum(dist, 1e-9))
                anchor_xz[a:b + 1] = seg + diff * scale

            role_plan[side] = {
                "stance": stance_b,
                "w_xz": w_xz,
                "w_y": w_y,
                "patch_local": patch_local,
                "anchor_xz": anchor_xz,
                "runs": len(runs),
            }
        out[role] = role_plan
    return out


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


def plan_partner_contacts(dm: DualSmplxModel, q_ref: np.ndarray, t: np.ndarray,
                          cfg: KinematicsConfig) -> list[dict]:
    """Detect sustained close-contact partner holds from dual-avatar site trajectories."""
    T = len(q_ref)
    dt = float(np.median(np.diff(t))) if T > 1 else cfg.dt
    site_names = sorted({dm.meta["sites"][r][k] for (r, k, _, _, _) in PARTNER_HOLD_SPECS}
                        | {dm.meta["sites"][r][k] for (_, _, r, k, _) in PARTNER_HOLD_SPECS})
    sids = {nm: mujoco.mj_name2id(dm.model, mujoco.mjtObj.mjOBJ_SITE, nm) for nm in site_names}
    spos = {nm: np.zeros((T, 3)) for nm in site_names}
    smat = {nm: np.zeros((T, 3, 3)) for nm in site_names}
    for f in range(T):
        dm.data.qpos[:] = q_ref[f]
        mujoco.mj_kinematics(dm.model, dm.data)
        for nm, sid in sids.items():
            spos[nm][f] = dm.data.site_xpos[sid]
            smat[nm][f] = dm.data.site_xmat[sid].reshape(3, 3)

    hand_best_dist: dict[str, np.ndarray] = {}
    raw_holds: list[dict] = []
    for (cr, ck, pr_, pk, kind) in PARTNER_HOLD_SPECS:
        cnm, pnm = dm.meta["sites"][cr][ck], dm.meta["sites"][pr_][pk]
        diff = spos[cnm] - spos[pnm]
        dist = np.linalg.norm(diff, axis=1)
        rel_v = np.linalg.norm(np.gradient(diff, dt, axis=0), axis=1) if T >= 3 else np.zeros(T)
        thresh = cfg.hand_hand_thresh_m if kind == "hand_hand" else cfg.hand_body_thresh_m
        active = (dist <= thresh) & (rel_v <= cfg.contact_max_rel_v)
        active = median_filter(active.astype(np.uint8), size=3, mode="nearest").astype(bool)
        if not active.any():
            continue
        raw_holds.append({
            "child_site": cnm, "root_site": pnm, "kind": kind,
            "dist": dist, "active": active, "diff": diff, "smat_root": smat[pnm],
        })
        prev = hand_best_dist.get(cnm)
        hand_best_dist[cnm] = np.minimum(prev, np.where(active, dist, np.inf)) if prev is not None else np.where(active, dist, np.inf)

    plans: list[dict] = []
    for h in raw_holds:
        cnm = h["child_site"]
        win = h["active"] & (h["dist"] <= hand_best_dist[cnm] + 1e-6)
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
                target_local[a:b + 1] = 0.4 * seg + 0.6 * med[None, :]
            else:
                if nrm > 1e-6:
                    target_dist = min(nrm, cfg.hand_body_margin_m + 0.015)
                    med = med * (target_dist / nrm)
                target_local[a:b + 1] = 0.35 * seg + 0.65 * med[None, :]
        plans.append({
            "child_site": h["child_site"],
            "root_site": h["root_site"],
            "kind": h["kind"],
            "weight": w,
            "target_local": target_local,
            "runs": len(runs),
            "frames": int(sum(b - a + 1 for a, b in runs)),
        })
    return plans


# ------------------------------------------------------------------------------------------------ main solver

def refine_dual_kinematics(sm: dict[str, dict], cfg: KinematicsConfig | None = None,
                           verbose: bool = True) -> tuple[dict[str, dict], dict]:
    """Run K1 two-subpass dual-avatar MuJoCo + Mink constrained IK on `{lead, follow}` SMPL-X dicts."""
    cfg = cfg or KinematicsConfig()
    t0 = time.time()
    bodies = {r: pb.load_body(sm[r]) for r in ROLES}
    t = np.asarray(sm["lead"]["t"], float)
    T = len(t)
    dt = float(np.median(np.diff(t))) if T > 1 else cfg.dt

    work_sm = {r: dict(sm[r]) for r in ROLES}
    if cfg.prefilter and T >= 30:
        fs = 1.0 / dt
        for r in ROLES:
            work_sm[r]["transl"] = pr.lowpass(np.asarray(work_sm[r]["transl"], float), cfg.root_hz, fs)
            work_sm[r]["global_orient"] = pr.filter_rotations(np.asarray(work_sm[r]["global_orient"], float), cfg.rot_hz, fs)
            bp = np.asarray(work_sm[r]["body_pose"], float).reshape(T, 21, 3)
            for j in range(21):
                bp[:, j] = pr.filter_rotations(bp[:, j], cfg.rot_hz, fs)
            work_sm[r]["body_pose"] = bp.reshape(T, 63)

    dm = DualSmplxModel(bodies)
    full_poses = {r: pb.full_pose(work_sm[r]) for r in ROLES}
    transls = {r: np.asarray(work_sm[r]["transl"], float) for r in ROLES}

    q_ref = np.zeros((T, dm.model.nq), dtype=np.float64)
    for f in range(T):
        q_ref[f] = dm.smplx_to_q({r: full_poses[r][f] for r in ROLES}, {r: transls[r][f] for r in ROLES})

    q_mid = q_ref.copy()
    fallbacks = 0

    # ---- Sub-pass 1: Pivot-Aware Floor Grounding & Foot-Slip Elimination (upper body + pelvis XZ/rot frozen!) ----
    foot_plans = plan_foot_contacts(work_sm, bodies, cfg) if cfg.enable_foot_lock else {}
    if cfg.enable_foot_lock:
        conf1 = mink.Configuration(dm.model, q=q_ref[0].copy())
        posture1 = mink.PostureTask(dm.model, cost=dm.floor_pass_posture_weights(cfg), gain=1.0)
        temporal1 = mink.PostureTask(dm.model, cost=cfg.w_foot_temporal, gain=1.0)
        freeze_upper = mink.DofFreezingTask(dm.model, dof_indices=dm.floor_pass_frozen_dofs())
        # Mink PostureTask skips freejoint DOFs, so anchor pelvis vertical height via FrameTask!
        pelvis_tasks: dict[str, tuple[mink.FrameTask, int]] = {}
        for role in ROLES:
            psn = dm.meta["sites"][role]["pelvis"]
            psid = mujoco.mj_name2id(dm.model, mujoco.mjtObj.mjOBJ_SITE, psn)
            pelvis_tasks[role] = (mink.FrameTask(psn, "site", position_cost=cfg.w_root_y, orientation_cost=0.0, gain=1.0), psid)

        foot_tasks: dict[tuple[str, str], tuple[mink.FrameTask, int]] = {}
        for role in ROLES:
            for side in FEET:
                sname = dm.meta["sites"][role][f"{side[0]}_contact"]
                sid = mujoco.mj_name2id(dm.model, mujoco.mjtObj.mjOBJ_SITE, sname)
                ft = mink.FrameTask(sname, "site", position_cost=0.0, orientation_cost=0.0, gain=1.0)
                foot_tasks[(role, side)] = (ft, sid)

        for f in range(T):
            conf1.update(q_ref[f])
            posture1.set_target(q_ref[f])
            if f > 0:
                temporal1.set_target(q_mid[f - 1])

            # Record reference pelvis SE3 for vertical anchor
            pelvis_ref = {}
            for role, (ptk, psid) in pelvis_tasks.items():
                pelvis_ref[role] = (conf1.data.site_xpos[psid].copy(), conf1.data.site_xmat[psid].reshape(3, 3).copy())

            has_foot = False
            for role in ROLES:
                for side in FEET:
                    fp = foot_plans[role][side]
                    wxz, wy = float(fp["w_xz"][f]), float(fp["w_y"][f])
                    if wxz > 1e-4 or wy > 1e-4:
                        has_foot = True
                        ft, sid = foot_tasks[(role, side)]
                        dm.model.site_pos[sid] = fp["patch_local"][f]

            if has_foot:
                conf1.update(conf1.q)
                for _ in range(cfg.foot_ik_iters):
                    tasks1_iter: list[mink.Task] = [posture1]
                    if f > 0:
                        tasks1_iter.append(temporal1)
                    for role, (ptk, psid) in pelvis_tasks.items():
                        ppos, pR = pelvis_ref[role]
                        ptk.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(pR), ppos))
                        tasks1_iter.append(ptk)
                    for role in ROLES:
                        for side in FEET:
                            fp = foot_plans[role][side]
                            wxz, wy = float(fp["w_xz"][f]), float(fp["w_y"][f])
                            if wxz > 1e-4 or wy > 1e-4:
                                ft, sid = foot_tasks[(role, side)]
                                # Use current site world orientation so SE3.log() has R_err = I (zero rotation-translation coupling!)
                                cur_pos = conf1.data.site_xpos[sid].copy()
                                cur_R = conf1.data.site_xmat[sid].reshape(3, 3).copy()
                                ax, az = fp["anchor_xz"][f]
                                w_eff = max(cfg.w_foot_xz * wxz, cfg.w_foot_y * wy)
                                tx = cur_pos[0] + (ax - cur_pos[0]) * min(1.0, (cfg.w_foot_xz * wxz) / max(w_eff, 1e-6))
                                ty = cur_pos[1] + (0.0 - cur_pos[1]) * min(1.0, (cfg.w_foot_y * wy) / max(w_eff, 1e-6))
                                tz = cur_pos[2] + (az - cur_pos[2]) * min(1.0, (cfg.w_foot_xz * wxz) / max(w_eff, 1e-6))
                                ft.cost[:3] = w_eff
                                ft.cost[3:] = 0.0
                                ft.set_target(mink.SE3.from_rotation_and_translation(
                                    mink.SO3.from_matrix(cur_R), np.array([tx, ty, tz])
                                ))
                                tasks1_iter.append(ft)
                    try:
                        vel = mink.solve_ik(conf1, tasks1_iter, dt=dt, solver=cfg.solver, damping=1e-3,
                                            constraints=[freeze_upper], safety_break=False)
                        vel = np.clip(vel, -4.0, 4.0)
                        conf1.integrate_inplace(vel, dt)
                    except Exception:  # noqa: BLE001
                        fallbacks += 1
                        break
            q_mid[f] = conf1.q.copy()

    # ---- Sub-pass 2: Dual-Arm Partner Contacts & Arm Collision Resolution (legs/pelvis/spine frozen!) ----
    q_out = q_mid.copy()
    partner_plans = plan_partner_contacts(dm, q_mid, t, cfg) if cfg.enable_partner_contacts else []
    cpairs = dm.arm_collision_pairs() if cfg.enable_collisions else []

    def measure_arm_collisions(q_arr: np.ndarray) -> tuple[float, int]:
        if not cpairs:
            return 0.0, 0
        gids = [(mujoco.mj_name2id(dm.model, mujoco.mjtObj.mjOBJ_GEOM, a),
                 mujoco.mj_name2id(dm.model, mujoco.mjtObj.mjOBJ_GEOM, b))
                for ga, gb in cpairs for a in ga for b in gb]
        worst, n_pen = 1.0, 0
        fromto = np.zeros(6)
        step = max(1, len(q_arr) // 300)
        for f in range(0, len(q_arr), step):
            dm.data.qpos[:] = q_arr[f]
            mujoco.mj_kinematics(dm.model, dm.data)
            f_min = 1.0
            for a, b in gids:
                d = mujoco.mj_geomDistance(dm.model, dm.data, a, b, 0.1, fromto)
                if d < f_min:
                    f_min = d
            if f_min < -0.005:
                n_pen += 1
            if f_min < worst:
                worst = f_min
        return float(worst), int(n_pen)

    pre_min_d, pre_pen_samples = measure_arm_collisions(q_mid)

    if cfg.enable_partner_contacts or cfg.enable_collisions:
        conf2 = mink.Configuration(dm.model, q=q_mid[0].copy())
        posture2 = mink.PostureTask(dm.model, cost=dm.arm_pass_posture_weights(cfg), gain=1.0)
        temporal2 = mink.PostureTask(dm.model, cost=cfg.w_arm_temporal, gain=1.0)
        non_arm = tuple(j for j in range(N_BODY_JOINTS) if j not in ARM_JOINTS)
        freeze_base = mink.DofFreezingTask(dm.model, dof_indices=dm.dof_indices(non_arm))

        partner_tasks: list[tuple[mink.RelativeFrameTask, dict, int, int]] = [
            (mink.RelativeFrameTask(hp["child_site"], "site", hp["root_site"], "site",
                                    position_cost=0.0, orientation_cost=0.0, gain=0.85),
             hp,
             mujoco.mj_name2id(dm.model, mujoco.mjtObj.mjOBJ_SITE, hp["child_site"]),
             mujoco.mj_name2id(dm.model, mujoco.mjtObj.mjOBJ_SITE, hp["root_site"]))
            for hp in partner_plans
        ]
        arm_limits: list[mink.Limit] = []
        if cpairs:
            arm_limits.append(PushOutCollisionLimit(
                dm.model, geom_pairs=cpairs,
                gain=cfg.collision_gain,
                push_gain=cfg.collision_push_gain,
                max_push_step=cfg.collision_max_push_m,
                minimum_distance_from_collisions=cfg.min_collision_dist_m,
                collision_detection_distance=cfg.collision_detect_m,
                bound_relaxation=cfg.collision_relax,
                broadphase=False,
            ))

        for f in range(T):
            conf2.update(q_mid[f])
            posture2.set_target(q_mid[f])
            if f > 0:
                temporal2.set_target(q_out[f - 1])

            for _ in range(cfg.arm_ik_iters):
                tasks2: list[mink.Task] = [posture2]
                if f > 0:
                    tasks2.append(temporal2)
                for rt, hp, csid, rsid in partner_tasks:
                    w = float(hp["weight"][f])
                    if w > 1e-4:
                        base_w = cfg.w_hand_hand if hp["kind"] == "hand_hand" else cfg.w_hand_body
                        rt.cost[:3] = base_w * w
                        rt.cost[3:] = 0.0
                        # Keep current relative orientation R_root^T @ R_child so SE3.log() has R_err = I!
                        Rc = conf2.data.site_xmat[csid].reshape(3, 3)
                        Rr = conf2.data.site_xmat[rsid].reshape(3, 3)
                        R_rel = Rr.T @ Rc
                        rt.set_target(mink.SE3.from_rotation_and_translation(
                            mink.SO3.from_matrix(R_rel), hp["target_local"][f]
                        ))
                        tasks2.append(rt)
                try:
                    vel = mink.solve_ik(conf2, tasks2, dt=dt, solver=cfg.solver, damping=1e-3,
                                        limits=arm_limits or None, constraints=[freeze_base], safety_break=False)
                    vel = np.clip(vel, -4.0, 4.0)
                    conf2.integrate_inplace(vel, dt)
                except Exception:  # noqa: BLE001
                    fallbacks += 1
                    try:
                        vel = mink.solve_ik(conf2, tasks2, dt=dt, solver=cfg.solver, damping=1e-2,
                                            constraints=[freeze_base], safety_break=False)
                        vel = np.clip(vel, -4.0, 4.0)
                        conf2.integrate_inplace(vel, dt)
                    except Exception:  # noqa: BLE001
                        break
            q_out[f] = conf2.q.copy()

    post_min_d, post_pen_samples = measure_arm_collisions(q_out)

    # Convert back to SMPL-X contract dicts, preserving fingers/face/metadata
    out_sm: dict[str, dict] = {}
    for role in ROLES:
        out_sm[role] = {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v for k, v in work_sm[role].items()}
        out_sm[role]["global_orient"] = np.zeros((T, 3), dtype=np.float64)
        out_sm[role]["body_pose"] = np.zeros((T, 63), dtype=np.float64)
        out_sm[role]["transl"] = np.zeros((T, 3), dtype=np.float64)

    for f in range(T):
        poses_f, transls_f = dm.q_to_smplx(q_out[f])
        for role in ROLES:
            out_sm[role]["global_orient"][f] = poses_f[role][0]
            out_sm[role]["body_pose"][f] = poses_f[role][1:].reshape(63)
            out_sm[role]["transl"][f] = transls_f[role]

    for role in ROLES:
        _, _, J_new = pr.fk(bodies[role], out_sm[role])
        out_sm[role]["joints"] = J_new
        if cfg.enable_foot_lock:
            out_sm[role]["stance"] = np.column_stack([foot_plans[role]["left"]["stance"],
                                                      foot_plans[role]["right"]["stance"]])

    elapsed = time.time() - t0
    report = {
        "frames": T,
        "elapsed_s": round(elapsed, 2),
        "ms_per_frame": round(1000.0 * elapsed / max(T, 1), 2),
        "fallback_frames": fallbacks,
        "partner_holds": [{k: v for k, v in hp.items() if k in ("child_site", "root_site", "kind", "runs", "frames")}
                          for hp in partner_plans],
        "foot_runs": {r: {s: foot_plans[r][s]["runs"] for s in FEET} for r in ROLES} if cfg.enable_foot_lock else {},
        "capsule_clearance": {
            "pre_min_mm": round(pre_min_d * 1e3, 1),
            "post_min_mm": round(post_min_d * 1e3, 1),
            "pre_pen_samples": pre_pen_samples,
            "post_pen_samples": post_pen_samples,
        },
        "config": asdict(cfg),
    }
    if verbose:
        print(f"[kinematics_ik] {T} frames in {elapsed:.2f} s ({report['ms_per_frame']:.2f} ms/f), "
              f"holds={len(partner_plans)}, arm-capsule min {pre_min_d*1e3:.1f} -> {post_min_d*1e3:.1f} mm "
              f"(pen samples {pre_pen_samples} -> {post_pen_samples}), fallbacks={fallbacks}", flush=True)
    return out_sm, report


def save_fit(out_sm: dict[str, dict], dst: Path, report: dict) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for role in ROLES:
        np.savez(dst / f"{role}.npz", **out_sm[role])
    (dst / "kinematics_ik.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_take(take: str, src: str = "smplx_rf2_noslip", dst: str = "smplx_k1_mink",
             cfg: KinematicsConfig | None = None) -> tuple[Path, dict]:
    work = PACKAGE_ROOT / "work" / take
    src_dir = work / src
    dst_dir = work / dst
    sm = {r: {k: z[k] for k in z.files} for r in ROLES
          for z in [np.load(src_dir / f"{r}.npz", allow_pickle=True)]}
    out_sm, report = refine_dual_kinematics(sm, cfg=cfg)
    save_fit(out_sm, dst_dir, report)
    return dst_dir, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.kinematics_ik")
    ap.add_argument("take")
    ap.add_argument("--src", default="smplx_rf2_noslip")
    ap.add_argument("--dst", default="smplx_k1_mink")
    ap.add_argument("--mode", choices=("partner", "full"), default="partner",
                    help="partner = dual-arm partner holds + collision barriers (stack on E2b, default); "
                         "full = also run Sub-pass 1 blind 3D foot lock")
    ap.add_argument("--prefilter", action="store_true")
    ap.add_argument("--no-partner", action="store_true")
    ap.add_argument("--no-collisions", action="store_true")
    ap.add_argument("--no-foot-lock", action="store_true")
    ap.add_argument("--w-foot-xz", type=float, default=45.0)
    ap.add_argument("--w-foot-y", type=float, default=60.0)
    ap.add_argument("--max-foot-shift-mm", type=float, default=25.0)
    a = ap.parse_args(argv)
    cfg = KinematicsConfig(
        prefilter=a.prefilter,
        enable_partner_contacts=not a.no_partner,
        enable_collisions=not a.no_collisions,
        enable_foot_lock=(a.mode == "full") and (not a.no_foot_lock),
        w_foot_xz=a.w_foot_xz,
        w_foot_y=a.w_foot_y,
        max_foot_shift_m=a.max_foot_shift_mm / 1000.0,
    )
    dst_dir, _ = run_take(a.take, a.src, a.dst, cfg)
    print(f"[kinematics_ik] wrote {dst_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
