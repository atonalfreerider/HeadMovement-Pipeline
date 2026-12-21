r"""Unit tests for World Tracing as a MAMMA_MONO term (docs/WORLD_TRACING.md 2.2, 2026-12-20): mamma-turing
utils/mono.py wt_points_loss / wt_correspond / wt_points, optimization.py's loss-table entry and per-iteration refresh, and
dancecap.mono4d.wt_mamma's prior helpers, configs, pod commands and decision rule. Synthetic meshes, plus (skipped when
absent) the prior built from the "perfect WT" stand-ins against the reference surface. No network, no pod.

    ../.venv/bin/python -m pytest tests/test_wt_mamma.py -q        (from dancecap/)
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dancecap.mono4d import wt_mamma as M  # noqa: E402


def _mono():
    from dancecap import env
    p = Path(env.mamma_root()) / "optimization" / "utils" / "mono.py"
    if not p.exists():
        pytest.skip("mamma-turing checkout not present")
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("mamma_mono_wt_test", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not hasattr(m, "wt_points_loss"):
        pytest.skip("mamma-turing utils/mono.py predates wt_points_loss")
    return m


def _rot_y(th):
    return np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])


def _scene(T=3, V=1500, seed=0):
    """A unit-ish blob (sphere of radius 0.3 m, jittered) 3 m in front of a camera that is NOT at the origin: E world->camera."""
    import torch
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(T, V, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    R = _rot_y(np.radians(35.0))
    C = np.array([0.4, 1.3, -0.7])                         # camera centre (world)
    centre_w = C + R.T @ np.array([0.0, 0.0, 3.0])         # 3 m along the optical axis
    verts = 0.3 * u + centre_w + rng.normal(scale=0.02, size=(T, 1, 3))
    E = np.tile(np.eye(4), (T, 1, 1))
    E[:, :3, :3] = R
    E[:, :3, 3] = -R @ C
    f = lambda x: torch.tensor(x, dtype=torch.float64)    # noqa: E731
    return f(verts), f(E), C


def _pick(verts, n=400, seed=1):
    import torch
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, verts.shape[1], (verts.shape[0], n), generator=g)
    return idx, torch.gather(verts, 1, idx[..., None].expand(-1, -1, 3))


# ------------------------------------------------------------------------------------------------ mamma-turing mono.py


def test_points_on_the_surface_within_the_margin_cost_nothing():
    import torch
    m = _mono()
    verts, E, _ = _scene()
    _, P = _pick(verts)
    off = torch.randn_like(P)
    P = P + 0.01 * off / off.norm(dim=-1, keepdim=True)          # 1 cm < the 1.5 cm dead zone
    v = verts.clone().requires_grad_()
    conf, fc = torch.ones(P.shape[:2], dtype=torch.float64), torch.ones(P.shape[0], dtype=torch.float64)
    loss = m.wt_points_loss(v, P, conf, fc, 1.0, 0.03, 0.015, "none")
    loss.backward()
    assert float(loss) == 0.0
    assert float(v.grad.abs().max()) == 0.0


def test_offset_points_pull_their_vertices_towards_them():
    import torch
    m = _mono()
    verts, E, _ = _scene()
    idx, P = _pick(verts, n=200)
    d = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    P = P + 0.05 * d                                              # 5 cm beyond the vertices along +z
    conf, fc = torch.ones(P.shape[:2], dtype=torch.float64), torch.ones(P.shape[0], dtype=torch.float64)
    for mode in ("none", "window"):
        v = verts.clone().requires_grad_()
        loss = m.wt_points_loss(v, P, conf, fc, 1.0, 0.03, 0.015, mode, extr=E)
        loss.backward()
        assert float(loss) > 0.05
        g = v.grad
        moved = g.abs().sum(-1) > 0
        assert moved.any()
        # every vertex the term moves is moved towards the points: -grad . d > 0 on the whole (a few nearest-vertex swaps aside)
        assert float((-(g[moved] @ d)).sum()) > 0
        with torch.no_grad():
            v2 = verts - 0.5 * g / g.abs().max() * 0.01               # a 5 mm step along -grad
        assert float(m.wt_points_loss(v2, P, conf, fc, 1.0, 0.03, 0.015, mode, extr=E)) < float(loss)


def test_nan_padding_and_zero_confidence_are_ignored():
    import torch
    m = _mono()
    verts, E, _ = _scene()
    _, P = _pick(verts, n=100)
    P = P + 0.04
    conf, fc = torch.ones(P.shape[:2], dtype=torch.float64), torch.ones(P.shape[0], dtype=torch.float64)
    base = m.wt_points_loss(verts, P, conf, fc, 1.0, 0.03, 0.015, "window", extr=E)
    pad = torch.full((P.shape[0], 30, 3), float("nan"), dtype=torch.float64)
    junk = torch.full((P.shape[0], 20, 3), 50.0, dtype=torch.float64)       # far away but conf 0
    P2 = torch.cat([P, pad, junk], 1)
    c2 = torch.cat([conf, torch.ones(P.shape[0], 30, dtype=torch.float64), torch.zeros(P.shape[0], 20, dtype=torch.float64)], 1)
    v = verts.clone().requires_grad_()
    l2 = m.wt_points_loss(v, P2, c2, fc, 1.0, 0.03, 0.015, "window", extr=E)
    l2.backward()
    assert float(l2) == pytest.approx(float(base), rel=1e-9)
    assert torch.isfinite(v.grad).all()
    # a frame with frame_conf 0 drops out (= the loss of the other frames); no weight at all -> exactly zero and no NaN
    fc0 = fc.clone()
    fc0[0] = 0.0
    assert float(m.wt_points_loss(verts, P, conf, fc0, 1.0, 0.03, 0.015, "none")) == pytest.approx(float(
        m.wt_points_loss(verts[1:], P[1:], conf[1:], fc[1:], 1.0, 0.03, 0.015, "none")), rel=1e-9)
    z = m.wt_points_loss(verts.clone().requires_grad_(), P, conf, torch.zeros_like(fc), 1.0, 0.03, 0.015, "none")
    assert float(z) == 0.0


def test_window_scale_recovers_a_known_scale_about_the_camera():
    m = _mono()
    verts, E, C = _scene()
    idx, V = _pick(verts, n=500)
    import torch
    Ct = torch.tensor(C, dtype=torch.float64)
    P = Ct + (V - Ct) / 1.1                         # WT 10 % too shallow: the right answer is s = 1.1
    conf, fc = torch.ones(P.shape[:2], dtype=torch.float64), torch.ones(P.shape[0], dtype=torch.float64)
    c, s = None, 1.0
    for _ in range(60):                             # one refresh per outer LBFGS iteration
        c = m.wt_correspond(verts, P, conf, fc, "window", E, s_prev=s)
        if abs(c["s"] - s) < 1e-7:
            break
        s = c["s"]
    assert c["s"] == pytest.approx(1.1, abs=2e-3)
    assert float(m.wt_points_loss(verts, P, conf, fc, 1.0, 0.03, 0.015, "window", corr=c, extr=E)) < 1e-4
    # 'none' keeps WT's scale: the same points cost
    assert float(m.wt_points_loss(verts, P, conf, fc, 1.0, 0.03, 0.015, "none")) > 0.3
    # the REAL r91b output (A_couple_s42, phone 06) is 2.14x too shallow: from s = 1 the alternation must reach it (review
    # 2026-12-20: the first clamp [0.8, 1.25] pinned it at 1.25, the cloud stayed ~1.5 m in front and the term did nothing)
    P3 = Ct + (V - Ct) / 2.14
    c3, s = None, 1.0
    for _ in range(60):
        c3 = m.wt_correspond(verts, P3, conf, fc, "window", E, s_prev=s)
        if abs(c3["s"] - s) < 1e-7:
            break
        s = c3["s"]
    assert c3["s"] == pytest.approx(2.14, abs=5e-3)
    assert float(m.wt_points_loss(verts, P3, conf, fc, 1.0, 0.03, 0.015, "window", corr=c3, extr=E)) < 1e-4
    # the scale is still clamped, to [0.25, 4]
    P2 = Ct + (V - Ct) / 6.0
    c2 = m.wt_correspond(verts, P2, conf, fc, "window", E, s_prev=4.0)
    assert c2["s"] == pytest.approx(4.0)
    with pytest.raises(ValueError):
        m.wt_correspond(verts, P, conf, fc, "window", None)


def test_nearest_vertex_search_is_exact_under_chunking():
    import torch
    m = _mono()
    verts, _, _ = _scene(T=2, V=700)
    _, P = _pick(verts, n=333)
    P = P + 0.01 * torch.randn_like(P)
    brute = torch.cdist(P, verts, compute_mode="donot_use_mm_for_euclid_dist").argmin(-1)
    assert torch.equal(m.wt_nearest(verts, P, chunk_elems=1000), brute)
    assert torch.equal(m.wt_nearest(verts, P), brute)


def test_wt_points_env_loading_overrides_and_shape_checks(tmp_path, monkeypatch):
    m = _mono()
    T, B, P = 4, 2, 5
    xyz = np.random.default_rng(0).normal(size=(T, B, P, 3)).astype(np.float32)
    xyz[:, :, -1] = np.nan
    p = tmp_path / "wt.npz"
    np.savez(p, xyz=xyz, conf=np.ones((T, B, P), np.float32), frame_conf=np.ones((T, B), np.float32), sigma_m=0.05,
             margin_m=0.01, scale_mode="none")
    monkeypatch.delenv("MAMMA_WT_POINTS", raising=False)
    assert m.wt_points("cpu") is None
    monkeypatch.setenv("MAMMA_WT_POINTS", str(p))
    for k in ("MAMMA_WT_POINTS_SIGMA", "MAMMA_WT_POINTS_MARGIN", "MAMMA_WT_POINTS_SCALE"):
        monkeypatch.delenv(k, raising=False)
    m._WT_CACHE.clear()
    wt = m.wt_points("cpu")
    assert tuple(wt["xyz"].shape) == (T, B, P, 3) and wt["sigma"] == 0.05 and wt["margin"] == 0.01 and wt["scale_mode"] == "none"
    assert m.wt_points("cpu") is wt                                  # cached per (path, device)
    m._WT_CACHE.clear()
    monkeypatch.setenv("MAMMA_WT_POINTS_SCALE", "window")
    monkeypatch.setenv("MAMMA_WT_POINTS_SIGMA", "0.03")
    wt = m.wt_points("cpu")
    assert wt["scale_mode"] == "window" and wt["sigma"] == 0.03
    m._WT_CACHE.clear()
    bad = tmp_path / "bad.npz"
    np.savez(bad, xyz=xyz, conf=np.ones((T, B), np.float32), frame_conf=np.ones((T, B), np.float32))
    monkeypatch.setenv("MAMMA_WT_POINTS", str(bad))
    with pytest.raises(ValueError):
        m.wt_points("cpu")
    m._WT_CACHE.clear()
    monkeypatch.setenv("MAMMA_WT_POINTS", str(p))
    monkeypatch.setenv("MAMMA_WT_POINTS_SCALE", "metric")
    with pytest.raises(ValueError):
        m.wt_points("cpu")
    m._WT_CACHE.clear()


# ------------------------------------------------------------------------------------------------ optimization.py (subprocess)

_OPT_SCRIPT = r'''
import json, os, sys, types
import numpy as np, torch
sys.path.insert(0, os.path.join(sys.argv[1], "optimization"))
from utils import optimization as O
from utils import mono
out = {}
T, V, n_skip = 6, 130, 2
g = torch.Generator().manual_seed(0)
verts = torch.randn(T, V, 3, generator=g, dtype=torch.float32) * 0.3 + torch.tensor([0.0, 1.0, 3.0])
E = torch.eye(4).expand(T, 4, 4).clone()
fake = types.SimpleNamespace(angle_prior=lambda *a: torch.tensor(0.0), dt=1 / 30.0,
                             sdf_loss=types.SimpleNamespace(batch_multi_sdf_loss=lambda *a: torch.tensor(0.0)),
                             _cur_body=0, triangulated_floor_contact=None,
                             faces=np.random.default_rng(0).integers(0, V, (240, 3)).astype(np.uint32))
for k in ("_floor_contact", "_stature_loss", "_pose_prior_loss", "_facing_hint_loss", "_wt_points_loss"):
    setattr(fake, k, types.MethodType(getattr(O.OptimizeSMPLX, k), fake))
pts3d = verts[n_skip:, :10]
joints = verts[n_skip:, :127]          # SMPL-X joint count (the table indexes the hand joints)
def table(names, w):
    cfg = {k: {"weight": w} for k in names}
    return O.OptimizeSMPLX.loss_functions(fake, [None], [None], [E[n_skip:]], pts3d, joints, torch.zeros(T - n_skip, 165),
                                          torch.zeros(1, 16), names, weights_cfg=cfg, verts3d_pred=verts)
os.environ.pop("MAMMA_WT_POINTS", None); os.environ.pop("MAMMA_POSE_PRIOR", None)
a = table(["floor_loss", "pose_prior_loss"], 2.0)
a2 = table(["floor_loss", "pose_prior_loss"], 2.0)
out["unset_others_equal"] = all(torch.equal(a[k], a2[k]) for k in a)
out["unset_table_without_name_has_no_wt"] = "wt_points_loss" not in a
try:        # a config naming the term without its points is a broken recipe (it would silently become the control)
    table(["floor_loss", "pose_prior_loss", "wt_points_loss"], 2.0)
    out["unset_named_raises"] = False
except RuntimeError:
    out["unset_named_raises"] = True
# set: a prior whose frames 0..1 are junk (outside the fit's view after skip) and frames 2..5 sit on the vertices
pts = verts[:, :20].clone().numpy()[:, None].repeat(2, 1)
pts[:n_skip] = 100.0
np.savez(sys.argv[2], xyz=pts, conf=np.ones(pts.shape[:3], np.float32), frame_conf=np.ones((T, 2), np.float32),
         scale_mode="none")
os.environ["MAMMA_WT_POINTS"] = sys.argv[2]
calls = []
orig = mono.wt_correspond
def counting(*a, **k):
    calls.append(1)
    return orig(*a, **k)
mono.wt_correspond = counting
fake._opt_iter = 1
l1 = float(table(["wt_points_loss"], 1.0)["wt_points_loss"])
l1b = float(table(["wt_points_loss"], 1.0)["wt_points_loss"])
fake._opt_iter = 2
table(["wt_points_loss"], 1.0)
out["set_loss_last_n_frames"] = l1
out["refresh_calls_after_two_iterations"] = len(calls)
fake._cur_body = 1
table(["wt_points_loss"], 1.0)
out["refresh_calls_after_body_1"] = len(calls)
fake._cur_body = 0
try:        # the 'window' scale is about ONE camera: a multi-camera fit is refused
    np.savez(sys.argv[2] + ".w.npz", xyz=pts, conf=np.ones(pts.shape[:3], np.float32), frame_conf=np.ones((T, 2), np.float32),
             scale_mode="window")
    os.environ["MAMMA_WT_POINTS"] = sys.argv[2] + ".w.npz"
    O.OptimizeSMPLX.loss_functions(fake, [None, None], [None, None], [E[n_skip:], E[n_skip:]], pts3d, joints,
                                   torch.zeros(T - n_skip, 165), torch.zeros(1, 16), ["wt_points_loss"],
                                   weights_cfg={"wt_points_loss": {"weight": 1.0}}, verts3d_pred=verts)
    out["multi_camera_window_raises"] = False
except ValueError:
    out["multi_camera_window_raises"] = True
os.environ["MAMMA_WT_POINTS"] = sys.argv[2]
try:
    fake._cur_body = 0
    O.OptimizeSMPLX.loss_functions(fake, [None], [None], [E[n_skip:]], pts3d, joints, torch.zeros(T - n_skip, 165),
                                   torch.zeros(1, 16), ["wt_points_loss"], weights_cfg={"wt_points_loss": {"weight": 1.0}},
                                   verts3d_pred=verts[1:])
    out["frame_mismatch_raises"] = False
except ValueError:
    out["frame_mismatch_raises"] = True
print("RESULT " + json.dumps(out))
'''


def test_loss_table_unchanged_when_unset_and_refresh_once_per_outer_iteration(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("smplx")
    from dancecap import env
    root = Path(env.mamma_root())
    if not (root / "optimization" / "utils" / "optimization.py").exists():
        pytest.skip("mamma-turing checkout not present")
    r = subprocess.run([sys.executable, "-c", _OPT_SCRIPT, str(root), str(tmp_path / "wt.npz")], capture_output=True, text=True,
                       timeout=120, cwd=str(root / "optimization"))
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT ")), None)
    assert line, r.stdout[-2000:] + r.stderr[-2000:]
    out = json.loads(line[len("RESULT "):])
    assert out["unset_others_equal"] and out["unset_table_without_name_has_no_wt"] and out["unset_named_raises"]
    assert out["multi_camera_window_raises"]
    assert out["set_loss_last_n_frames"] == 0.0                  # the junk frames before skip_start are never read
    assert out["refresh_calls_after_two_iterations"] == 2       # once per outer iteration, not per closure call
    assert out["refresh_calls_after_body_1"] == 3               # per body
    assert out["frame_mismatch_raises"]


# ------------------------------------------------------------------------------------------------ dancecap wt_mamma


def test_merge_duplicate_layers_keeps_distinct_surfaces_only():
    nan = np.nan
    z = np.array([[[2.0, 2.0, nan]], [[2.005, 2.3, nan]], [[2.3, 2.305, 3.0]], [[2.3, nan, nan]]])   # (L=4, H=1, W=3)
    keep = M.merge_duplicate_layers(z)
    # pixel 0: 2.0 kept, 2.005 duplicate, 2.3 kept, repeated 2.3 duplicate; pixel 1: 2.0, 2.3 kept, 2.305 dup; pixel 2: 3.0
    assert keep[:, 0, 0].tolist() == [True, False, True, False]
    assert keep[:, 0, 1].tolist() == [True, True, False, False]
    assert keep[:, 0, 2].tolist() == [False, False, True, False]


def test_depth_outlier_gate_keeps_the_extremities_the_3d_gate_drops():
    rng = np.random.default_rng(0)
    y = rng.uniform(0.0, 1.75, 2000)                            # a standing dancer 3 m away, 30 cm thick
    X = np.stack([rng.uniform(-0.25, 0.25, 2000), y, 3.0 + rng.uniform(-0.15, 0.15, 2000)], 1)
    X = np.vstack([X, [[0.0, 1.0, 4.2]]])                       # one edge flyer 1.2 m behind
    z = X[:, 2]
    kd, k3 = M.outlier_keep(X, z, "depth"), M.outlier_keep(X, z, "3d")
    assert not kd[-1] and not k3[-1]
    assert kd[:-1].all()                                         # head and feet kept
    assert (~k3[:-1]).sum() > 100                                # the literal 3D gate drops head / feet
    with pytest.raises(ValueError):
        M.outlier_keep(X, z, "box")


def test_voxel_subsample_prefers_the_visible_layer_and_is_deterministic():
    X = np.array([[0.001, 0.0, 0.0], [0.002, 0.0, 0.0], [0.5, 0.0, 0.0]])
    layer = np.array([1, 0, 2])
    assert M.voxel_subsample(X, layer).tolist() == [1, 2]
    rng = np.random.default_rng(3)
    Y = rng.uniform(0, 1, (6000, 3))
    a = M.voxel_subsample(Y, np.zeros(6000, int), max_pts=500, seed=[7, 1])
    b = M.voxel_subsample(Y, np.zeros(6000, int), max_pts=500, seed=[7, 1])
    assert len(a) == 500 and np.array_equal(a, b) and np.all(np.diff(a) > 0)


def test_frame_points_applies_mask_dedup_and_counts():
    S, L = 8, 3
    body = np.zeros((S, S), bool)
    body[2:6, 2:6] = True
    pts, zs, ls, vs, us = [], [], [], [], []
    for v in range(S):
        for u in range(S):
            for l, z in enumerate((2.0, 2.3, 2.3)):            # layer 2 repeats layer 1 (WT's padding)
                pts.append([u * 0.05, v * 0.05, z]); zs.append(z); ls.append(l); vs.append(v); us.append(u)
    idx, lay, st = M.frame_points(np.array(pts), np.array(zs), np.array(ls), np.array(vs), np.array(us), body, L, seed=[0, 0])
    assert st["wt"] == S * S * L and st["in_body_mask"] == 16 * L and st["after_dedup"] == 16 * 2
    assert set(lay.tolist()) == {0, 1}
    assert st["outliers_3d_rule"] == 0 and st["outliers_depth_rule"] == 0


def test_recipe_configs_and_pod_commands():
    base = {"optim": {r: {"num_iters": 50, "losses": {"reproj_loss": {"weight": 20.0}}} for r in
                      ("first_run", "second_run", "third_run", "fourth_run")}}
    c = M.recipe_config(base, 0.5, "window", smoke=True)
    assert base["optim"]["first_run"]["losses"] == {"reproj_loss": {"weight": 20.0}}     # not mutated
    for r in c["optim"].values():
        assert r["losses"]["pose_prior_loss"] == {"weight": 0.5} and r["losses"]["wt_points_loss"] == {"weight": 1.0}
        assert r["num_iters"] == 2
    c = M.recipe_config(base, None, "window")
    assert all("pose_prior_loss" not in r["losses"] and r["num_iters"] == 50 for r in c["optim"].values())
    cmd = {t: M.fit_cmd(w, t) for w, t in M.ORDER}
    assert "MAMMA_WT_POINTS=" not in cmd["c3db"].split("export", 1)[1] and "MAMMA_POSE_PRIOR=" in cmd["c3db"]
    assert "MAMMA_WT_POINTS_SCALE=window" in cmd["wt1"] and "MAMMA_WT_POINTS_SCALE=none" in cmd["wt1raw"]
    assert "MAMMA_POSE_PRIOR=" not in cmd["wtonly"].split("export", 1)[1] and "MAMMA_WT_POINTS=" in cmd["wtonly"]
    b = M.fit_cmd("B", "wt1")
    assert "larissa_kadu_38_mono06_w44/mamma/mono_init.npz" in b and b.endswith("mamma fit larissa_kadu_38_mono06_w44 --tag wt1")
    assert all(c.startswith("unset ") for c in cmd.values())
    assert [w for w, _ in M.ORDER[:4]] == ["A", "A", "B", "B"] and {t for _, t in M.ORDER[:4]} == {"c3db", "wt1"}
    assert M.cand_name("A", "wt1") == "mamma_mono06_wt1" and M.cand_name("B", "c3db") == "mamma_mono06_c3db_w44"


def test_decision_rule():
    ctrl = {"pa22": 50.0, "pelvis": 80.0, "accel": 4.0}
    ok = M.rule({"pa22": 48.0, "pelvis": 84.0, "accel": 4.6}, ctrl)
    assert ok["complete"] and ok["pass"]
    assert not M.rule({"pa22": 50.0, "pelvis": 70.0, "accel": 3.0}, ctrl)["pass"]          # PA22 not lower
    assert not M.rule({"pa22": 45.0, "pelvis": 85.5, "accel": 4.0}, ctrl)["pass"]          # pelvis worse by > 5 mm
    assert not M.rule({"pa22": 45.0, "pelvis": 80.0, "accel": 4.9}, ctrl)["pass"]          # jitter > 1.2x
    assert M.rule(None, ctrl) == {"complete": False, "pass": None}
    assert M.rule({"pa22": 45.0, "pelvis": None, "accel": 4.0}, ctrl)["complete"] is False


def test_wt_log_summary(tmp_path):
    p = tmp_path / "ma_3d_wt1.log"
    p.write_text("x\n[mono] WT body 0 refresh 1 (outer iteration 1): scale window s=1.0203, {'points': 5}\n"
                 "[mono] WT body 1 refresh 25 (outer iteration 25): scale window s=0.9871, {'points': 7}\n"
                 "[mono] WT body 0 refresh 50 (outer iteration 50): scale window s=1.0412, {'points': 5}\n")
    s = M.wt_log_summary(p)
    assert s["lead"]["s"] == 1.0412 and s["lead"]["refresh"] == 50 and s["follow"]["s"] == 0.9871
    assert M.wt_log_summary(tmp_path / "none.log") == {}


def test_job_refuses_a_prior_built_from_the_fake_stand_ins(tmp_path, monkeypatch):
    preps = [M.take_work(w) / "mamma" / "prepare.json" for w in M.WINDOWS]
    if not all(p.exists() for p in preps) or M.SMOKE not in json.loads(preps[0].read_text())["sets"]:
        pytest.skip("derived takes not prepared / wt_mamma configs not written")
    if any(M.REPLICATES > 1 and "c3db_r2" not in json.loads(p.read_text())["sets"] for p in preps):
        pytest.skip("wt_mamma configs predates the replicate sets (re-run `python -m dancecap.mono4d.wt_mamma configs`)")
    fake = tmp_path / "wt_points_s42.npz"
    monkeypatch.setattr(M, "prior_path", lambda win, tag="s42": fake)
    monkeypatch.setattr(M, "JOB_DIR", tmp_path / "job")
    with pytest.raises(SystemExit, match="does not exist"):            # no prior at all: refused too
        M.job()
    np.savez(fake, fake=True)
    with pytest.raises(SystemExit, match="FAKE"):
        M.job()
    assert not (tmp_path / "job").exists()
    np.savez(fake, fake=False)
    p = M.job()
    d = json.loads(p.read_text())
    assert d == M.job_spec()                                           # job() writes exactly job_spec()
    assert [c["name"] for c in d["commands"]][:3] == ["fit_wt_smoke", "fit_c3db", "fit_wt1"]
    assert not d["commands"][0].get("optional") and all(c.get("optional") for c in d["commands"][1:])
    assert "DANCECAP_GPU_SHARED" not in d["env"] and "&" not in " ".join(c["cmd"] for c in d["commands"])   # never in parallel


def test_fake_prior_points_lie_on_the_reference_surface():
    """The prior built from the 'perfect WT' stand-ins (python -m dancecap.mono4d.wt_mamma prior --pod-out .../pod_out_fake):
    every point within 2 cm of its own dancer's reference surface; camera-not-ok frames carry no weight."""
    p = M.prior_path("A", "fake")
    if not p.exists():
        pytest.skip("fake prior not built")
    pytest.importorskip("open3d")
    import open3d as o3d
    from dancecap.mono4d import wt_reference as R
    pr = M.load_prior(p)
    assert pr["source"]["fake"] and str(pr["schema"]) == M.SCHEMA
    T = len(pr["t"])
    assert pr["xyz"].shape[:2] == (T, 2) and pr["xyz"].shape[2] <= M.MAX_PTS
    for fi in (917, 918, 951, 952):                     # phone 06 not registered: no weight
        g = np.flatnonzero(pr["phone_frame"][:, 0] == fi)
        assert len(g) == 1 and pr["frame_conf"][g[0]].max() == 0.0
    assert set(np.unique(pr["conf"][pr["layer"] >= 0].astype(np.float64).round(3)).tolist()) <= {1.0, 0.7}
    gs = [10, 60, 110]
    V = R.role_verts(M.REF_WORK / "smplx", pr["t"][gs])
    for j, g in enumerate(gs):
        for b, role in enumerate(M.ROLES):
            ok = (pr["conf"][g, b] > 0) & np.isfinite(pr["xyz"][g, b]).all(-1)
            assert ok.sum() > 500
            Vc, Fc = R.cap(np.asarray(V[role][j], np.float64))
            sc = o3d.t.geometry.RaycastingScene()
            sc.add_triangles(o3d.core.Tensor(Vc.astype(np.float32)), o3d.core.Tensor(Fc.astype(np.uint32)))
            d = sc.compute_distance(o3d.core.Tensor(pr["xyz"][g, b][ok].astype(np.float32))).numpy()
            assert d.max() < 0.02, (g, role, float(d.max()))


def _fake_runs(monkeypatch, tmp_path, runs: dict):
    """runs: {(window, recipe): [(pa22, pelvis, accel[, wt_term_ok]) per run, run 1 first]} -> decide() reads them as scored
    candidates (the per-body numbers are the criterion +- 2 mm, the WT scales 2.1 + run / 100 for WT recipes)."""
    rows = {}
    for (win, recipe), rr in runs.items():
        for k, v in enumerate(rr, 1):
            pa, pe, ac, ok = (tuple(v) + (True,))[:4]
            rows[M.cand_name(win, M.rep_tag(recipe, k))] = {
                "pa22": pa, "pa22_lead": pa - 2.0, "pa22_follow": pa + 2.0, "pelvis": pe, "accel": ac, "wt_term_ok": ok,
                "wt_s_lead": 2.1 + k / 100 if recipe != "c3db" else None, "wt_s_follow": 2.0 + k / 100 if recipe != "c3db" else None}
    monkeypatch.setattr(M, "_metrics", lambda name: {"name": name, **rows[name]} if name in rows else None)
    monkeypatch.setattr(M, "OUT", tmp_path)
    return rows


GOOD = {("A", "c3db"): [(50.0, 80.0, 4.0)] * 3, ("A", "wt1"): [(47.0, 83.0, 4.5)] * 3,
        ("B", "c3db"): [(70.0, 100.0, 6.0)] * 3, ("B", "wt1"): [(65.0, 99.0, 6.1)] * 3}


def test_decide_applies_the_rule_on_both_windows(tmp_path, monkeypatch):
    runs = {k: list(v) for k, v in GOOD.items()}
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["final"] == "PASS" and rep["verdict"].startswith("PASS") and (tmp_path / "decision.md").exists()
    assert rep["verdict_a"]["status"] == rep["verdict_b"]["status"] == "PASS"
    runs[("B", "wt1")] = [(71.0, 99.0, 6.1)] * 3                       # B: PA22 not lower on every run -> (a) and (b) fail
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["final"] == "KEEP CURRENT" and "does NOT pass on window(s) B" in rep["verdict"]
    del runs[("B", "c3db")]                                             # nothing to compare B with: incomplete
    runs[("B", "wt1")] = GOOD[("B", "wt1")]
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["final"] == "INCOMPLETE" and rep["verdict"].startswith("INCOMPLETE")
    assert "c3db 0/3" in rep["verdict_b"]["text"]


def test_import_points_cand_fitb_at_the_window_take_and_restores_it():
    from dancecap.mono4d import cand_fitb as F
    old = F.WORK
    with M._fitb_take("B"):
        assert F.WORK == M.take_work("B")
    assert F.WORK == old


# ------------------------------------------------------------------------------------------------ review 2026-12-20 (adversarial)


def _plane_mesh(n=9, h=0.05, z=3.0):
    """A flat n x n vertex grid (spacing h) in the plane z = const in front of a camera at the origin (identity extrinsics):
    verts (1, V, 3) float64, faces (F, 3), the camera E (1, 4, 4)."""
    import torch
    g = (np.arange(n) - (n - 1) / 2) * h
    X, Y = np.meshgrid(g, g)
    V = np.stack([X.ravel(), Y.ravel(), np.full(n * n, z)], 1)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            F += [[a, b, d], [a, d, c]]
    return torch.tensor(V[None]), np.asarray(F), torch.eye(4, dtype=torch.float64)[None]


def test_closest_point_on_triangle_matches_brute_force_and_handles_degenerates():
    import torch
    m = _mono()
    rng = np.random.default_rng(5)
    n = 400
    A, B, Cc = (torch.tensor(rng.normal(size=(n, 3))) for _ in range(3))
    B[:20] = A[:20]                                                    # degenerate: a segment
    B[20:40] = A[20:40]
    Cc[20:40] = A[20:40]                                               # degenerate: a point
    Cc[40:60] = 2 * B[40:60] - A[40:60]                                # collinear
    p = torch.tensor(rng.normal(scale=1.5, size=(n, 3)))
    bc = m._closest_bary(p, A, B, Cc)
    assert torch.isfinite(bc).all() and (bc >= 0).all() and torch.allclose(bc.sum(-1), torch.ones(n, dtype=bc.dtype))
    q = bc[:, :1] * A + bc[:, 1:2] * B + bc[:, 2:] * Cc
    d = (q - p).norm(dim=-1)
    s = torch.linspace(0, 1, 161, dtype=torch.float64)
    u, v = torch.meshgrid(s, s, indexing="ij")
    keep = (u + v) <= 1
    u, v = u[keep], v[keep]                                            # barycentric samples of the triangle
    S = A[:, None] + u[None, :, None] * (B - A)[:, None] + v[None, :, None] * (Cc - A)[:, None]
    brute = (S - p[:, None]).norm(dim=-1).min(1).values
    assert float((d - brute).max()) <= 1e-9                           # never farther than any sample of the triangle
    assert float((brute - d).max()) < 0.02                            # and the samples (1/160 spacing) get as close


def test_vertex_face_table_lists_every_incident_triangle():
    m = _mono()
    _, F, _ = _plane_mesh(n=4)
    vf = m.wt_vertex_faces(F, 16, "cpu").numpy()
    for v in range(16):
        rows = {tuple(r) for r in vf[v].tolist()}
        inc = {tuple(f) for f in F.tolist() if v in f}
        assert inc <= rows and rows - inc <= {(v, v, v)}
    assert m.wt_vertex_faces(F, 16, "cpu") is m.wt_vertex_faces(F.copy(), 16, "cpu")      # cached by content


def test_point_to_surface_removes_the_vertex_spacing_floor():
    """Points ON a coarse mesh (5 cm spacing) cost nothing with the pre-registered point-to-surface correspondences, while the
    nearest vertex alone leaves them centimetres away (the first version's floor); points 2 cm off the surface are exactly 2 cm."""
    import torch
    m = _mono()
    V, F, E = _plane_mesh()
    rng = np.random.default_rng(1)
    P = torch.tensor(np.c_[rng.uniform(-0.15, 0.15, (500, 2)), np.full(500, 3.0)][None])
    conf, fc = torch.ones(1, 500, dtype=torch.float64), torch.ones(1, dtype=torch.float64)
    cs = m.wt_correspond(V, P, conf, fc, "none", faces=F)
    cv = m.wt_correspond(V, P, conf, fc, "none")
    ds = (m.wt_corr_points(V, cs) - P).norm(dim=-1)
    dv = (m.wt_corr_points(V, cv) - P).norm(dim=-1)
    assert float(ds.max()) < 1e-9 and float(dv.median()) > 0.01
    assert float(m.wt_points_loss(V, P, conf, fc, 1.0, 0.03, 0.0, "none", corr=cs)) < 1e-8     # the sqrt eps (1e-6 m) only
    assert float(m.wt_points_loss(V, P, conf, fc, 1.0, 0.03, 0.0, "none", corr=cv)) > 0.05
    off = P + torch.tensor([0.0, 0.0, 0.02], dtype=torch.float64)
    c2 = m.wt_correspond(V, off, conf, fc, "none", faces=F)
    assert torch.allclose((m.wt_corr_points(V, c2) - off).norm(dim=-1), torch.full((1, 500), 0.02, dtype=torch.float64), atol=1e-9)
    # gradient through the barycentric point: the term pulls the plane towards points 5 cm behind it
    far = P + torch.tensor([0.0, 0.0, 0.05], dtype=torch.float64)
    v = V.clone().requires_grad_()
    m.wt_points_loss(v, far, conf, fc, 1.0, 0.03, 0.015, "none", faces=F).backward()
    assert float(-v.grad[..., 2].sum()) > 0 and float(v.grad[..., :2].abs().max()) < 1e-6 * float(v.grad[..., 2].abs().max()) + 1e-12
    # window scale with surface correspondences: points 10 % too shallow -> s = 1.1
    sh = P / 1.1
    c, s = None, 1.0
    for _ in range(30):
        c = m.wt_correspond(V, sh, conf, fc, "window", E, s_prev=s, faces=F)
        if abs(c["s"] - s) < 1e-9:
            break
        s = c["s"]
    assert c["s"] == pytest.approx(1.1, abs=1e-6) and c["tri"] is not None
    st = m.wt_fit_stats(V, sh, conf, fc, c, 0.015, 0.03, E, "window")
    assert st["corr"] == "surface" and st["median_cm"] < 1e-3


def test_merge_duplicate_layers_zero_padding_and_repeats_of_earlier_layers():
    nan = np.nan
    # pixel 0: 2.0, 2.3, then a zero-filled layer, then the repeated 2.3: the zero is no surface and must not hide the repeat
    # pixel 1: padding that repeats layer 0 (2.0) after the exit 2.3; pixel 2: negative depth (behind the camera)
    z = np.array([[[2.0, 2.0, -1.0]], [[2.3, 2.3, 2.5]], [[0.0, 2.004, nan]], [[2.3, 2.3, nan]]])
    keep = M.merge_duplicate_layers(z)
    assert keep[:, 0, 0].tolist() == [True, True, False, False]
    assert keep[:, 0, 1].tolist() == [True, True, False, False]
    assert keep[:, 0, 2].tolist() == [False, True, False, False]


def test_decide_refuses_fits_whose_log_check_failed(tmp_path, monkeypatch):
    runs = {k: list(v) for k, v in GOOD.items()}
    runs[("A", "wt1")] = [(47.0, 83.0, 4.5, False)] + [(47.0, 83.0, 4.5)] * 2      # first run: WT term not in its log
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["final"] == "INCOMPLETE" and "mamma_mono06_wt1" in rep["verdict"]
    assert rep["tests_a"]["A"]["wt1"]["invalid_fits"] == ["mamma_mono06_wt1"]
    assert rep["tests_b"]["A"]["wt1"]["invalid_fits"] == ["mamma_mono06_wt1"]
    runs[("A", "wt1")] = list(GOOD[("A", "wt1")])
    runs[("B", "c3db")] = [(70.0, 100.0, 6.0)] * 2 + [(70.0, 100.0, 6.0, False)]   # a replicate of the control with WT lines
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["verdict_a"]["status"] == "PASS" and rep["verdict_b"]["status"] == "INCOMPLETE"
    assert rep["final"] == "INCOMPLETE" and "mamma_mono06_c3db_r3_w44" in rep["verdict"]
    assert rep["spread"]["B/c3db"]["pa22"]["n"] == 2                     # a refused run is not in the spread either
    runs[("B", "c3db")] = list(GOOD[("B", "c3db")])
    _fake_runs(monkeypatch, tmp_path, runs)
    assert M.decide()["final"] == "PASS"


def test_fake_prior_costs_nothing_at_the_reference_with_surface_correspondences():
    """End to end on SMPL-X topology: the 'perfect WT' prior against the 8-phone reference meshes. Point-to-surface: median well
    below 1 mm (float16 storage); the nearest vertex alone: ~0.8 cm (the floor the review removed)."""
    p = M.prior_path("A", "fake")
    if not p.exists():
        pytest.skip("fake prior not built")
    import torch
    m = _mono()
    from dancecap.mono4d import wt_reference as R
    pr = M.load_prior(p)
    gs = [5, 50, 100]
    V = R.role_verts(M.REF_WORK / "smplx", pr["t"][gs])
    F = M.smplx_faces()
    for b, role in enumerate(M.ROLES):
        vt = torch.tensor(V[role], dtype=torch.float32)
        pts, cf = torch.tensor(pr["xyz"][gs, b]), torch.tensor(pr["conf"][gs, b])
        fc = torch.ones(len(gs))
        cs = m.wt_correspond(vt, pts, cf, fc, "none", faces=F)
        cv = m.wt_correspond(vt, pts, cf, fc, "none")
        ss = m.wt_fit_stats(vt, pts, cf, fc, cs, 0.015, 0.03, scale_mode="none")
        sv = m.wt_fit_stats(vt, pts, cf, fc, cv, 0.015, 0.03, scale_mode="none")
        assert ss["median_cm"] < 0.1 and sv["median_cm"] > 0.5, (role, ss, sv)
        assert float(m.wt_points_loss(vt, pts, cf, fc, 1.0, 0.03, 0.015, "none", corr=cs)) < 1e-4


def test_wt_term_check_from_the_log(tmp_path):
    p = tmp_path / "ma_3d_wt1.log"
    ok_lines = ("[mono] WT body 0 refresh 275 (outer iteration 275): scale window s=0.9964, {'points': 5, 'corr': 'surface'}\n"
                "[mono] WT body 1 refresh 275 (outer iteration 275): scale window s=4.0000, {'points': 7, 'corr': 'surface'}\n")
    p.write_text(ok_lines)
    c = M.wt_term_check(M.wt_log_summary(p), "window")
    assert c["ok"] and c["scale_at_clamp"] == ["follow"]
    assert not M.wt_term_check(M.wt_log_summary(p), "none")["ok"]             # wt1raw's log must say scale none
    assert not M.wt_term_check(M.wt_log_summary(p), None)["ok"]               # a control with WT lines
    assert M.wt_term_check({}, None)["ok"] and not M.wt_term_check({}, "window")["ok"]    # a WT recipe whose term never ran
    p.write_text(ok_lines.splitlines()[0] + "\n")                             # one body only
    assert not M.wt_term_check(M.wt_log_summary(p), "window")["ok"]
    p.write_text(ok_lines.replace("'corr': 'surface'", "'corr': 'vertex'"))   # not the pre-registered correspondences
    assert not M.wt_term_check(M.wt_log_summary(p), "window")["ok"]
    p.write_text(ok_lines.replace(", 'corr': 'surface'", ""))                 # a log of the first (nearest-vertex) version
    assert not M.wt_term_check(M.wt_log_summary(p), "window")["ok"]


def test_surface_correspondences_are_identical_under_chunking():
    import torch
    m = _mono()
    V, F, _ = _plane_mesh(n=7)
    V = V.repeat(3, 1, 1) + torch.randn(3, 1, 3, dtype=torch.float64) * 0.01
    V = V + torch.randn_like(V) * 0.004                                   # a bumpy, non-planar surface
    P = V[:, torch.randint(0, V.shape[1], (90,))] + torch.randn(3, 90, 3, dtype=torch.float64) * 0.02
    vf = m.wt_vertex_faces(F, V.shape[1], "cpu")
    idx = m.wt_nearest(V, P)
    a = m.wt_surface_corr(V, P, idx, vf)
    b = m.wt_surface_corr(V, P, idx, vf, chunk_pairs=50)
    assert torch.equal(a[0], b[0]) and torch.allclose(a[1], b[1])
    q = m.wt_corr_points(V, {"tri": a[0], "bary": a[1]})
    assert float(((q - P).norm(dim=-1) - (V.gather(1, idx[..., None].expand(-1, -1, 3)) - P).norm(dim=-1)).max()) <= 1e-12


# ------------------------------------------------------------------------------------------------ replicates (2.2 addendum)


def _synthetic_takes(tmp_path, monkeypatch):
    """Both derived takes as minimal stand-ins under tmp_path (prepare.json with the m06 set + a base ma3d config): configs(),
    job_spec() and import_fits() then run without the real data, the real prior or a pod."""
    import yaml
    from dancecap.mono4d import cand_fitb as F
    roots = {}
    for win, spec in M.WINDOWS.items():
        root = tmp_path / spec["take"] / "mamma"
        root.mkdir(parents=True)
        seq = f"{spec['take']}_m06"
        (root / "prepare.json").write_text(json.dumps({"config": "ma3d_config.yaml", "sets": {"m06": {
            "seq": seq, "cams": ["06"], "config": "ma3d_config.yaml"}}}))
        (root / "ma3d_config.yaml").write_text(yaml.safe_dump({"optim": {r: {"num_iters": 50, "losses": {
            "reproj_loss": {"weight": 20.0}}} for r in F.PRIOR_RUNS}}))
        roots[win] = root
    monkeypatch.setattr(M, "take_work", lambda win: tmp_path / M.WINDOWS[win]["take"])
    monkeypatch.setattr(M, "OUT", tmp_path / "out")
    return roots


def test_job_order_names_timeouts_and_replicate_folders(tmp_path, monkeypatch):
    """The pod job without the real prior: smoke, round 1 of the four decision fits (the pre-registered names), round 2, round
    3, then wt1raw / wtonly; one after another; a replicate = its first run's command with only --tag changed."""
    from dancecap import remote, remote_jobs as RJ
    _synthetic_takes(tmp_path, monkeypatch)
    d = M.job_spec()
    names = [c["name"] for c in d["commands"]]
    assert names == ["fit_wt_smoke",
                     "fit_c3db", "fit_wt1", "fit_c3db_w44", "fit_wt1_w44",
                     "fit_c3db_r2", "fit_wt1_r2", "fit_c3db_r2_w44", "fit_wt1_r2_w44",
                     "fit_c3db_r3", "fit_wt1_r3", "fit_c3db_r3_w44", "fit_wt1_r3_w44",
                     "fit_wt1raw", "fit_wtonly"]
    cmds = {c["name"]: c for c in d["commands"]}
    assert cmds["fit_wt_smoke"]["timeout_min"] == 12 and not cmds["fit_wt_smoke"].get("optional")
    assert "dancecap_kill_at" not in cmds["fit_wt_smoke"]["cmd"]                 # the smoke always runs
    for n in names[1:]:
        assert cmds[n]["optional"] and cmds[n]["timeout_min"] == 25 and M.KILL_AT in cmds[n]["cmd"]
    for k in (2, 3):
        for win, tag in M.DECISION:
            r, first = cmds[M.job_name(win, M.rep_tag(tag, k))]["cmd"], cmds[M.job_name(win, tag)]["cmd"]
            take = M.WINDOWS[win]["take"]
            assert r.endswith(f"mamma fit {take} --tag {tag}_r{k}") and first.endswith(f"mamma fit {take} --tag {tag}")
            strip = lambda c: c.rsplit(" --tag ", 1)[0].split("; unset ", 1)[1]   # noqa: E731  (minus guard and tag)
            assert strip(r) == strip(first)                                       # the SAME environment
    assert "&" not in " ".join(c["cmd"] for c in d["commands"]) and "DANCECAP_GPU_SHARED" not in d["env"]
    # own output folders and logs for every run; one yaml per recipe (a replicate has none of its own)
    for win in M.WINDOWS:
        w = f"dancecap/work/{M.WINDOWS[win]['take']}/mamma"
        for t in M.run_tags(win):
            assert f"{w}/fits/{t}/" in d["outputs"] and f"{w}/logs/ma_3d_{t}.log" in d["outputs"]
        assert not any("_r2.yaml" in i or "_r3.yaml" in i for i in d["inputs"])
        assert len([i for i in d["inputs"] if i.endswith(".yaml")]) == len(set(i for i in d["inputs"] if i.endswith(".yaml")))
    assert len(d["verify"]) == 3 * len(M.DECISION) * M.REPLICATES                # every run the decision needs
    assert not any("wt1raw" in v or "wtonly" in v for v in d["verify"])
    # a 24 GB card: the runner's ladder from the RTX 4090; max_minutes covers 15 fits at ~10 min
    j = RJ.parse_job(d, "test")
    assert d["min_vram_gb"] == 24 and RJ.job_vram_gb(j) == 24.0
    assert remote.gpus_for([RJ.job_vram_gb(j)])[0] == "NVIDIA GeForce RTX 4090"
    assert len(j.commands) == 15 and 15 * 9.25 + 2 <= j.max_minutes <= 15 * 12 + 30
    assert j.max_minutes == M.job_minutes(15) and M.job_spec(max_minutes=200)["max_minutes"] == 200.0
    assert M.job_spec(fit_timeout=30)["commands"][1]["timeout_min"] == 30


def test_kill_guard_skips_a_fit_that_cannot_end_before_the_kill_switch(tmp_path, monkeypatch):
    import shutil
    import time
    if not shutil.which("bash"):
        pytest.skip("no bash")
    ka = tmp_path / "kill_at"
    monkeypatch.setattr(M, "KILL_AT", str(ka))
    run = lambda: subprocess.run(["bash", "-c", M.kill_guard("fit_x", 30) + "echo RAN"], capture_output=True, text=True)  # noqa: E731
    r = run()
    assert r.returncode == 0 and "RAN" in r.stdout                               # no kill-switch file: no guard
    ka.write_text(f"{int(time.time()) + 10 * 60}\n")
    r = run()
    assert r.returncode == 75 and "RAN" not in r.stdout and "fit_x SKIPPED" in r.stdout
    ka.write_text(f"{int(time.time()) + 60 * 60}\n")
    r = run()
    assert r.returncode == 0 and "RAN" in r.stdout


def test_configs_writes_replicate_sets_that_run_the_first_runs_yaml(tmp_path, monkeypatch):
    roots = _synthetic_takes(tmp_path, monkeypatch)
    M.configs()
    for win, root in roots.items():
        prep = json.loads((root / "prepare.json").read_text())
        assert set(M.run_tags(win)) <= set(prep["sets"])
        for tag in ("c3db", "wt1"):
            first = prep["sets"][tag]
            for k in (2, 3):
                s = prep["sets"][f"{tag}_r{k}"]
                assert s["config"] == first["config"] == f"ma3d_config_{tag}.yaml"
                assert s["candidate"] == M.cand_name(win, f"{tag}_r{k}") != first["candidate"]
                assert s["replicate"] == {"run": k, "of": 3, "recipe": tag} and first["replicate"]["run"] == 1
                assert {kk: v for kk, v in s.items() if kk not in ("candidate", "replicate")} == \
                       {kk: v for kk, v in first.items() if kk not in ("candidate", "replicate")}
                assert not (root / f"ma3d_config_{tag}_r{k}.yaml").exists()
        assert M.cand_name("B", "wt1_r3") == "mamma_mono06_wt1_r3_w44"
    assert "wt1raw_r2" not in json.loads((roots["A"] / "prepare.json").read_text())["sets"]   # reported-only recipes run once


def test_recipe_of_and_run_tags():
    assert M.recipe_of("wt1_r3") == ("wt1", 3) and M.recipe_of("c3db_r2") == ("c3db", 2)
    assert M.recipe_of("wt1") == ("wt1", 1) and M.recipe_of("wt1raw") == ("wt1raw", 1) and M.recipe_of(M.SMOKE) == (M.SMOKE, 1)
    assert M.run_tags("A") == ["c3db", "c3db_r2", "c3db_r3", "wt1", "wt1_r2", "wt1_r3", "wt1raw", "wtonly"]
    assert M.run_tags("B") == ["c3db", "c3db_r2", "c3db_r3", "wt1", "wt1_r2", "wt1_r3"]
    assert [M.rep_tag("wt1", k) for k in (1, 2, 3)] == ["wt1", "wt1_r2", "wt1_r3"]


def _wt_log(scale="window", corr="surface", bodies=(0, 1)):
    return "".join(f"[mono] WT body {b} refresh 275 (outer iteration 275): scale {scale} s=2.{b}1, "
                   f"{{'points': 5, 'corr': '{corr}'}}\n" for b in bodies)


def test_import_scores_every_replicate_with_its_own_log_check(tmp_path, monkeypatch):
    from dancecap.mono4d import cand_fitb as F
    from dancecap.mono4d import candidates as C
    roots = _synthetic_takes(tmp_path, monkeypatch)
    logs = {("A", "c3db"): "", ("A", "c3db_r2"): "", ("A", "c3db_r3"): _wt_log(),     # r3: a control with WT lines
            ("A", "wt1"): _wt_log(), ("A", "wt1_r2"): _wt_log(corr="vertex"),          # r2: not the pre-registered corr
            ("A", "wt1raw"): _wt_log(scale="none"),
            ("B", "wt1"): _wt_log(bodies=(0,)), ("B", "wt1_r3"): _wt_log()}              # B wt1: one body only
    for (win, tag), text in logs.items():
        (roots[win] / "fits" / tag).mkdir(parents=True)
        (roots[win] / "fits" / tag / "fit.json").write_text("{}")
        (roots[win] / "logs").mkdir(exist_ok=True)
        (roots[win] / "logs" / f"ma_3d_{tag}.log").write_text(text)
    calls, scored = [], []

    def fake_import(tag, name, sid, extra):
        calls.append((F.WORK, tag, name, extra))

    monkeypatch.setattr(F, "import_fit", fake_import)
    monkeypatch.setattr(F, "_mamma_version", lambda: "test")
    monkeypatch.setattr(C, "score", lambda take, name, window: scored.append((name, tuple(window))) or {"roles": {}})
    out = M.import_fits(sid="s1")
    by = {c[2]: c for c in calls}
    assert set(by) == {M.cand_name(w, t) for w, t in logs}
    assert {n for n, v in out.items() if "missing" in v} == {M.cand_name(w, t) for w in M.WINDOWS for t in M.run_tags(w)} - set(by)
    for (win, tag) in logs:
        work, ftag, name, extra = by[M.cand_name(win, tag)]
        assert work == tmp_path / M.WINDOWS[win]["take"] and ftag == tag           # cand_fitb pointed at the window's take
        assert extra["variant"] == tag and extra["recipe"] == M.recipe_of(tag)[0] and extra["replicate"] == M.recipe_of(tag)[1]
        assert (name, M.WINDOWS[win]["window"]) in scored
    ok = {(w, t): by[M.cand_name(w, t)][3]["wt_term_check"]["ok"] for w, t in logs}
    assert ok == {("A", "c3db"): True, ("A", "c3db_r2"): True, ("A", "c3db_r3"): False, ("A", "wt1"): True,
                  ("A", "wt1_r2"): False, ("A", "wt1raw"): True, ("B", "wt1"): False, ("B", "wt1_r3"): True}
    assert by["mamma_mono06_wt1_r3_w44"][3]["wt_points"]["final_scale_from_log"]["follow"]["s"] == 2.11
    assert F.WORK != tmp_path / M.WINDOWS["B"]["take"]                              # restored


def test_metrics_reads_the_final_wt_scale_and_the_log_check(tmp_path, monkeypatch):
    from dancecap.mono4d import candidates as C
    d = tmp_path / "mamma_mono06_wt1_r2"
    d.mkdir()
    roles = {r: {"pa22_mm": {"median": 40.0 + i}, "pelvis_mm": {"median": 90.0 + 2 * i}, "accel_rr": {"median": 3.0 + i},
                 "rr_mm": {"median": 60.0}, "limb_deg": {"median": 9.0}} for i, r in enumerate(M.ROLES)}
    meta = {"wt_term_check": {"ok": True}, "wt_points": {"final_scale_from_log": {"lead": {"s": 2.08}, "follow": {"s": 2.13}}}}
    (d / "score.json").write_text(json.dumps({"roles": roles, "meta": meta}))
    monkeypatch.setattr(C, "cand_dir", lambda take, name: tmp_path / name)
    r = M._metrics("mamma_mono06_wt1_r2")
    assert r["pa22"] == 40.5 and r["pelvis"] == 91.0 and r["accel"] == 3.5 and r["pa22_follow"] == 41.0
    assert r["wt_s_lead"] == 2.08 and r["wt_s_follow"] == 2.13 and r["wt_term_ok"] is True
    assert M._metrics("absent") is None


def test_rule_b_uses_per_criterion_medians_of_all_three_runs():
    row = lambda n, pa, pe, ac, ok=True: {"name": n, "pa22": pa, "pelvis": pe, "accel": ac, "wt_term_ok": ok}  # noqa: E731
    # per criterion: the medians come from different runs (wt1: PA22 45 from run 3, pelvis 84 from run 1)
    wt1 = [row("w1", 60.0, 84.0, 4.0), row("w2", 40.0, 95.0, 4.4), row("w3", 45.0, 70.0, 4.8)]
    c3 = [row("c1", 50.0, 80.0, 4.0), row("c2", 49.0, 79.0, 3.0), row("c3", 70.0, 90.0, 4.0)]
    m = M.median_row(wt1)
    assert (m["pa22"], m["pelvis"], m["accel"], m["n_runs"]) == (45.0, 84.0, 4.4, 3)
    b = M.rule_b(wt1, c3)
    assert b["complete"] and b["pass"] and b["d_pa22_mm"] == -5.0 and b["d_pelvis_mm"] == 4.0
    assert b["accel_ratio"] == pytest.approx(1.1) and b["runs"] == {"wt1": 3, "c3db": 3, "need": 3}
    assert not M.rule(wt1[0], c3[0])["pass"]                                    # run 1 alone fails (a) on PA22 ...
    # ... and the opposite: run 1 passes, the medians do not (pelvis worse by 6 mm)
    wt1b = [row("w1", 45.0, 82.0, 4.0), row("w2", 52.0, 86.0, 4.0), row("w3", 47.0, 86.0, 4.0)]
    assert M.rule(wt1b[0], c3[0])["pass"] and not M.rule_b(wt1b, c3)["pass"] and M.rule_b(wt1b, c3)["complete"]
    assert M.rule_b(wt1b, c3)["pelvis_not_worse_5mm"] is False
    # jitter over 1.2 x on the medians
    assert not M.rule_b([row("w", 45.0, 80.0, 5.0)] * 3, c3)["accel_within_1.2x"]
    # incomplete: a missing run, an unscored run (no pelvis), a run whose log check failed
    two = M.rule_b(wt1[:2] + [None], c3)
    assert two["complete"] is False and two["pass"] is None and two["runs"]["wt1"] == 2 and two["wt1_median"]["n_runs"] == 2
    assert M.rule_b(wt1, c3[:2] + [row("c3", 70.0, None, 4.0)])["runs"]["c3db"] == 2
    bad = M.rule_b(wt1[:2] + [row("w3", 45.0, 70.0, 4.8, False)], c3)
    assert bad["complete"] is False and bad["invalid_fits"] == ["w3"]
    assert M.rule_b([None] * 3, [None] * 3)["wt1_median"] is None


def test_spread_reports_min_max_per_criterion():
    runs = [{"pa22": 50.0, "pelvis": 80.0, "accel": 4.0, "wt_s_lead": 2.08},
            {"pa22": 48.0, "pelvis": 170.0, "accel": 4.2, "wt_s_lead": 2.13},
            {"pa22": 53.0, "pelvis": 95.0, "accel": 3.9, "wt_s_lead": None}]
    s = M.spread(runs)
    assert s["pelvis"] == {"n": 3, "min": 80.0, "max": 170.0, "range": 90.0, "median": 95.0}
    assert s["pa22"]["range"] == 5.0 and s["wt_s_lead"]["n"] == 2 and s["wt_s_lead"]["max"] == 2.13
    assert s["wt_s_follow"] == {"n": 0, "min": None, "max": None, "range": None, "median": None}


def test_decide_final_verdict_needs_both_rules_and_reports_every_run(tmp_path, monkeypatch):
    runs = {k: list(v) for k, v in GOOD.items()}
    # (a) passes (run 1 is good), (b) fails on window A: the median wt1 PA22 is above the control's
    runs[("A", "wt1")] = [(47.0, 83.0, 4.5), (55.0, 83.0, 4.5), (56.0, 83.0, 4.5)]
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["verdict_a"]["status"] == "PASS" and rep["verdict_b"]["status"] == "FAIL" and rep["final"] == "KEEP CURRENT"
    assert rep["tests_b"]["A"]["wt1"]["wt1_median"]["pa22"] == 55.0 and rep["tests_b"]["B"]["wt1"]["pass"]
    # the spread shows the noise per recipe
    assert rep["spread"]["A/wt1"]["pa22"]["min"] == 47.0 and rep["spread"]["A/wt1"]["pa22"]["max"] == 56.0
    # (a) fails (run 1 bad), (b) passes on the medians: still not the default
    runs[("A", "wt1")] = [(52.0, 83.0, 4.5), (47.0, 83.0, 4.5), (46.0, 83.0, 4.5)]
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["verdict_a"]["status"] == "FAIL" and rep["verdict_b"]["status"] == "PASS" and rep["final"] == "KEEP CURRENT"
    # (a) fails while (b) is incomplete: (a) alone decides KEEP CURRENT
    runs[("B", "c3db")] = runs[("B", "c3db")][:1]
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["verdict_b"]["status"] == "INCOMPLETE" and rep["final"] == "KEEP CURRENT"
    # only the first runs came back: (a) passes, (b) is INCOMPLETE with the counts
    runs = {k: v[:1] for k, v in GOOD.items()}
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["verdict_a"]["status"] == "PASS" and rep["final"] == "INCOMPLETE"
    assert "wt1 1/3, c3db 1/3" in rep["verdict"] and "window B" in rep["verdict"]
    # two of three: still INCOMPLETE (all three are needed for a pass)
    runs = {k: v[:2] for k, v in GOOD.items()}
    _fake_runs(monkeypatch, tmp_path, runs)
    assert M.decide()["final"] == "INCOMPLETE"
    # the records: every run (missing ones flagged), per-run numbers and WT scales, both verdicts, the final one
    runs = {k: list(v) for k, v in GOOD.items()}
    runs[("B", "wt1")] = runs[("B", "wt1")][:2]
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    dj = json.loads((tmp_path / "decision.json").read_text())
    assert dj["final"] == rep["final"] == "INCOMPLETE" and dj["verdict_a"]["status"] == "PASS"
    assert len(dj["runs"]) == len(M.run_tags("A")) + len(M.run_tags("B"))
    r3 = next(r for r in dj["runs"] if r["name"] == "mamma_mono06_wt1_r3_w44")
    assert r3["missing"] and r3["recipe"] == "wt1" and r3["run"] == 3
    r2 = next(r for r in dj["runs"] if r["name"] == "mamma_mono06_wt1_r2_w44")
    assert (r2["pa22_lead"], r2["pa22_follow"], r2["pa22"], r2["pelvis"], r2["accel"], r2["wt_s_lead"]) == \
           (63.0, 67.0, 65.0, 99.0, 6.1, 2.12)
    assert dj["spread"]["B/wt1"]["pa22"]["n"] == 2 and dj["tests_b"]["B"]["wt1"]["runs"]["wt1"] == 2
    md = (tmp_path / "decision.md").read_text()
    for s in ("Rule (a): the first runs", "Rule (b): per-criterion medians", "Run-to-run spread", "mamma_mono06_c3db_r3_w44",
              "wt1 2/3", rep["verdict"]):
        assert s in md, s


# ------------------------------------------------------------------------------------------------ verifier 2026-12-20 (mutants that survived)


def test_rule_thresholds_are_inclusive_at_the_pre_registered_bounds():
    """'not worse by MORE than 5 mm' and 'within 1.2x': exactly +5 mm and exactly 1.2x pass, a hair beyond fails."""
    ctrl = {"pa22": 50.0, "pelvis": 80.0, "accel": 5.0}
    at = M.rule({"pa22": 49.0, "pelvis": 85.0, "accel": 6.0}, ctrl)
    assert at["pelvis_not_worse_5mm"] and at["accel_within_1.2x"] and at["pass"]
    assert not M.rule({"pa22": 49.0, "pelvis": 85.01, "accel": 6.0}, ctrl)["pelvis_not_worse_5mm"]
    assert not M.rule({"pa22": 49.0, "pelvis": 85.0, "accel": 6.01}, ctrl)["accel_within_1.2x"]


def test_rule_a_compares_with_the_controls_first_run_and_rule_b_with_the_controls_medians(tmp_path, monkeypatch):
    runs = {k: list(v) for k, v in GOOD.items()}
    # c3db A: run 1 PA22 50, runs 2-3 PA22 45 (median 45); wt1 A: 47 on every run -> (a) passes (47 < 50), (b) fails (47 > 45)
    runs[("A", "c3db")] = [(50.0, 80.0, 4.0), (45.0, 80.0, 4.0), (45.0, 80.0, 4.0)]
    runs[("A", "wt1")] = [(47.0, 83.0, 4.5)] * 3
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["tests_a"]["A"]["wt1"]["d_pa22_mm"] == -3.0 and rep["tests_b"]["A"]["wt1"]["c3db_median"]["pa22"] == 45.0
    assert rep["verdict_a"]["status"] == "PASS" and rep["verdict_b"]["status"] == "FAIL" and rep["final"] == "KEEP CURRENT"
    # the opposite: c3db A run 1 PA22 44 (median 50) -> (a) fails (47 > 44), (b) passes on the control's own medians (47 < 50)
    runs[("A", "c3db")] = [(44.0, 80.0, 4.0), (50.0, 80.0, 4.0), (50.0, 80.0, 4.0)]
    _fake_runs(monkeypatch, tmp_path, runs)
    rep = M.decide()
    assert rep["tests_b"]["A"]["wt1"]["c3db_median"]["pa22"] == 50.0 and rep["tests_b"]["A"]["wt1"]["d_pa22_mm"] == -3.0
    assert rep["verdict_a"]["status"] == "FAIL" and rep["verdict_b"]["status"] == "PASS" and rep["final"] == "KEEP CURRENT"


def test_job_spec_guard_threshold_is_the_fit_timeout_plus_the_reserve(tmp_path, monkeypatch):
    """The guard as job_spec writes it (not only kill_guard called by hand): an optional fit is skipped with timeout + reserve - 1
    min left and runs with timeout + reserve + 1 min left; --fit-timeout moves the threshold."""
    import shutil
    import time
    if not shutil.which("bash"):
        pytest.skip("no bash")
    _synthetic_takes(tmp_path, monkeypatch)
    ka = tmp_path / "kill_at"
    monkeypatch.setattr(M, "KILL_AT", str(ka))
    for timeout in (M.FIT_TIMEOUT_MIN, 30):
        need = timeout + M.KILL_RESERVE_MIN
        for c in M.job_spec(fit_timeout=timeout)["commands"][1:]:
            guard = c["cmd"].split("unset ", 1)[0]
            for left_min, rc in ((need - 1, 75), (need + 1, 0)):
                ka.write_text(f"{int(time.time() + left_min * 60)}\n")
                r = subprocess.run(["bash", "-c", guard + "echo RAN"], capture_output=True, text=True)
                assert r.returncode == rc and (("RAN" in r.stdout) == (rc == 0)), (c["name"], timeout, left_min, r.stdout)
