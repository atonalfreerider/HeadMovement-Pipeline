"""World Tracing 4DGS track: the PyTorch splat rasteriser (against a brute-force per-pixel reference, pixel-centre
convention, early stop, chunking), the 3DGS PLY round trip, and wt_4dgs's pure pieces (duplicate-layer merge, flyers,
role rule, colour sampling, naming, the per-frame splat reader, the LHM++ LBS round trip, the appearance_compose
registration). CPU only, no network, < 60 s.

    ../.venv/bin/python -m pytest tests/test_wt_4dgs.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dancecap.mono4d import splat_render as SR  # noqa: E402
from dancecap.mono4d import wt_4dgs as M  # noqa: E402

K = np.array([[50.0, 0.0, 19.3], [0.0, 52.0, 14.6], [0.0, 0.0, 1.0]])
W, H = 40, 30


def _scene(rng, n=60, aniso=False, full=False):
    means = np.c_[rng.uniform(-1.2, 1.2, n), rng.uniform(-0.9, 0.9, n), rng.uniform(1.5, 4.0, n)]
    kw = {}
    if full:
        A = rng.normal(size=(n, 3, 3)) * 0.06
        kw["covs"] = A @ A.transpose(0, 2, 1) + 1e-4 * np.eye(3)
    elif aniso:
        kw["scales"] = rng.uniform(0.005, 0.2, (n, 3))
        kw["quats"] = rng.normal(size=(n, 4))
    else:
        kw["scales"] = rng.uniform(0.01, 0.15, n)
    return means, rng.uniform(0, 1, (n, 3)), rng.uniform(0.05, 1.0, n), np.eye(2)[rng.integers(0, 2, n)], kw


def _cam(rng):
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_rotvec(rng.normal(size=3) * 0.15).as_matrix()
    return R, rng.normal(size=3) * 0.1


@pytest.mark.parametrize("kind", ["iso", "aniso", "full"])
@pytest.mark.parametrize("seed", [0, 1])
def test_render_matches_bruteforce(kind, seed):
    rng = np.random.default_rng(seed)
    means, rgb, op, feat, kw = _scene(rng, aniso=kind == "aniso", full=kind == "full")
    R, t = _cam(rng)
    a = SR.render(means, rgb, op, K, R, t, W, H, features=feat, device="cpu", **kw)
    b = SR.render_reference(means, rgb, op, K, R, t, W, H, features=feat, **kw)
    assert b["alpha"].max() > 0.5
    for k in ("rgb", "alpha", "features"):
        assert np.abs(a[k] - b[k]).max() < 1e-4, k
    on = b["alpha"] > 1e-3
    assert np.abs(a["depth"][on] - b["depth"][on]).max() < 1e-3


def test_render_chunking_and_bands_are_exact():
    rng = np.random.default_rng(3)
    means, rgb, op, feat, kw = _scene(rng, n=80)
    R, t = np.eye(3), np.zeros(3)
    ref = SR.render(means, rgb, op, K, R, t, W, H, features=feat, device="cpu", **kw)
    small = SR.render(means, rgb, op, K, R, t, W, H, features=feat, device="cpu", max_entries=300, band_rows=7, **kw)
    assert small["stats"]["bands"] > 1
    for k in ("rgb", "alpha", "features", "depth"):
        assert np.abs(ref[k] - small[k]).max() < 1e-6, k


def test_early_stop_on_opaque_stack():
    """Many nearly opaque Gaussians on one ray: gsplat's exclusive stop (T would fall to <= 1e-4) must be reproduced."""
    n = 12
    means = np.c_[np.zeros(n), np.zeros(n), np.linspace(2.0, 3.0, n)]
    rgb = np.linspace(0, 1, n)[:, None].repeat(3, 1)
    op = np.full(n, 0.98)
    kw = {"scales": np.full(n, 0.3)}
    Kc = np.array([[30.0, 0, 10.0], [0, 30.0, 8.0], [0, 0, 1]])
    a = SR.render(means, rgb, op, Kc, np.eye(3), np.zeros(3), 21, 17, device="cpu", **kw)
    b = SR.render_reference(means, rgb, op, Kc, np.eye(3), np.zeros(3), 21, 17, **kw)
    assert np.abs(a["rgb"] - b["rgb"]).max() < 1e-5
    # at the centre: 0.98 each -> T after k entries = 0.02^k; the third would bring T to 8e-6 <= 1e-4: two composited
    assert abs(a["alpha"][8, 10] - (1 - 0.02 ** 2)) < 1e-5


def test_pixel_centre_convention():
    """A tiny Gaussian projecting onto (12, 7) exactly: the brightest pixel is (u=12, v=7), symmetric neighbours."""
    Kc = np.array([[100.0, 0, 12.0], [0, 100.0, 7.0], [0, 0, 1]])
    r = SR.render(np.array([[0.0, 0.0, 2.0]]), np.ones((1, 3)), np.array([0.9]), Kc, np.eye(3), np.zeros(3), 25, 15,
                  scales=np.array([0.004]), device="cpu")
    a = r["alpha"]
    assert np.unravel_index(a.argmax(), a.shape) == (7, 12)
    assert abs(a[7, 11] - a[7, 13]) < 1e-6 and abs(a[6, 12] - a[8, 12]) < 1e-6
    # sigma_2d^2 = (100 * 0.004 / 2)^2 + 0.3 (the EWA low-pass): the peak alpha is the opacity
    assert abs(a[7, 12] - 0.9) < 1e-6
    s2 = (100 * 0.004 / 2.0) ** 2 + SR.EPS2D
    assert abs(a[7, 13] - 0.9 * np.exp(-0.5 / s2)) < 1e-5
    # shifting the principal point by +0.5 moves the centre half a pixel: the two pixels tie
    Kh = Kc.copy()
    Kh[0, 2] += 0.5
    b = SR.render(np.array([[0.0, 0.0, 2.0]]), np.ones((1, 3)), np.array([0.9]), Kh, np.eye(3), np.zeros(3), 25, 15,
                  scales=np.array([0.004]), device="cpu")["alpha"]
    assert abs(b[7, 12] - b[7, 13]) < 1e-6


def test_near_plane_and_empty():
    r = SR.render(np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.005]]), np.ones((2, 3)), np.ones(2) * 0.9, K, np.eye(3),
                  np.zeros(3), W, H, scales=np.ones(2) * 0.1, device="cpu")
    assert r["alpha"].max() == 0
    e = SR.render(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), K, np.eye(3), np.zeros(3), W, H,
                  scales=np.zeros(0), device="cpu")
    assert e["alpha"].shape == (H, W) and e["alpha"].max() == 0


def test_ply_roundtrip_and_straight(tmp_path):
    rng = np.random.default_rng(5)
    n = 50
    means, rgb = rng.normal(size=(n, 3)), rng.uniform(0, 1, (n, 3))
    op, sc = rng.uniform(0.1, 0.9, n), rng.uniform(0.002, 0.02, n)
    p = SR.write_ply(tmp_path / "f.ply", means, rgb, op, sc)
    g = SR.read_ply(p)
    assert np.allclose(g["means"], means, atol=1e-6) and np.allclose(g["rgb"], rgb, atol=1e-5)
    assert np.allclose(g["opacity"], op, atol=1e-5) and np.allclose(g["scales"], sc[:, None].repeat(3, 1), rtol=1e-5)
    assert np.allclose(g["quats"], [1, 0, 0, 0])
    head = p.read_bytes()[:400].decode(errors="ignore")
    for prop in ("f_dc_0", "opacity", "scale_2", "rot_3"):
        assert f"property float {prop}" in head
    prem, a = np.array([[[0.2, 0.1, 0.0]]]), np.array([[0.5]])
    assert np.allclose(SR.straight(prem, a), [[[0.4, 0.2, 0.0]]])
    assert SR.straight(prem, np.array([[0.0]])).max() == 0


# ------------------------------------------------------------------------------------------------ wt_4dgs pieces


def test_dedup_layers_merges_repeats_only():
    L, Hh, Ww = 6, 1, 3
    z = np.full((L, Hh, Ww), np.nan, np.float32)
    v = np.zeros((L, Hh, Ww), bool)
    # pixel 0: 3.0, 3.2, 3.205 (dup), 3.205 (dup, WT padding), 3.6 ; pixel 1: one surface repeated 6 times
    z[:5, 0, 0] = [3.0, 3.2, 3.205, 3.205, 3.6]
    v[:5, 0, 0] = True
    z[:, 0, 1] = 4.0
    v[:, 0, 1] = True
    # pixel 2: an inverted deeper layer (in front of the previous one) is kept and counted
    z[:2, 0, 2] = [3.0, 2.8]
    v[:2, 0, 2] = True
    keep, st = M.dedup_layers(z, v)
    assert keep[:, 0, 0].tolist() == [True, True, False, False, True, False]
    assert keep[:, 0, 1].tolist() == [True, False, False, False, False, False]
    assert keep[:, 0, 2].tolist() == [True, True, False, False, False, False]
    assert sum(st["merged"]) == 2 + 5 and sum(st["inverted"]) == 1


def test_flyer_mask():
    g = np.stack(np.meshgrid(np.arange(10), np.arange(10)), -1).reshape(-1, 2) * 0.005
    P = np.c_[g, np.full(len(g), 3.0)]
    P = np.vstack([P, [[0.5, 0.5, 3.0]]])
    fly = M.flyer_mask(P, np.full(len(P), 0.005))
    assert fly[-1] and not fly[:-1].any()


def test_mask_role_rule():
    pix = np.array([1, 1, 2, 3, 0, 1])
    z = np.array([3.5, 3.5, 3.6, 3.5, 3.5, 3.5])
    z0 = np.array([3.4, 3.0, 3.0, 3.0, np.nan, 3.0])
    near = np.array([True, True, True, False, True, False])
    r = M.mask_role_rule(pix, z, z0, near)
    # 0.1 m behind: inherit; 0.5 m behind + other mask adjacent: switch; 3 / 0 -> lead; no adjacency: inherit
    assert r.tolist() == [1, 2, 1, 1, 1, 1]


def test_sample_full_many_points_and_box_filter():
    img = np.zeros((40, 50, 3), np.float32)
    img[:, 25:] = 1.0
    xs = np.r_[np.full(20000, 10.0), np.full(20000, 40.0), [24.5]]
    ys = np.full(len(xs), 20.0)
    c = M.sample_full(img, xs, ys, 1.0)          # > 32767 points (cv2.remap's map limit)
    assert c.shape == (40001, 3)
    assert np.allclose(c[:20000], 0) and np.allclose(c[20000:40000], 1) and abs(c[-1, 0] - 0.5) < 1e-6


def test_naming_and_seen():
    assert M.method_id("canon") == "wt_4dgs_canon"
    assert M.method_id("copy", fake=True) == "wt_4dgs_copy_fake"
    assert M.method_id("canon", "A_couple_s43") == "wt_4dgs_canon_A_couple_s43"
    assert M.method_id("canon", scale="fit") == "wt_4dgs_canon_sfit"
    assert M.build_dir("A_couple_s42", "canon", True).parent == M.OUT_FAKE
    assert M.build_dir("A_couple_s42", "canon", False).name == "A_couple_s42_canon"
    fr = np.arange(840, 960)
    assert M.wt_seen({"cam": "06", "frame": 896}, fr)["exact_frame_input_for"] == ["wt_window"]
    assert not M.wt_seen({"cam": "02", "frame": 1790}, fr)["phone_used"]
    refs = {"v": {"lead": {"frames": [{"cam": "03", "i": 10, "t": 1.0}]}, "follow": {"frames": []}}}
    s = M.lhmpp_seen(refs, "v", "03", 10, 1.2)
    assert s["phone_used"] and s["exact_frame_input_for"] == ["lead"] and s["nearest_input_frame_same_phone_s"] == 0.2
    assert not M.lhmpp_seen(refs, "v", "01", 10, 1.0)["phone_used"]
    f = np.zeros((2, 2, 2), np.float32)
    f[0, 0] = [0.9, 0.1]
    f[0, 1] = [0.2, 0.7]
    al = np.array([[0.95, 0.8], [0.1, 0.0]])
    assert M.roles_from_features(f, al).tolist() == [[1, 2], [0, 0]]


def test_splat4d_reader_skips_bad_frames(tmp_path):
    d = tmp_path / "A_couple_s42_canon"
    d.mkdir()
    counts = [3, 2, 4]
    frames = [840, 841, 842]
    for fr, c in zip(frames, counts):
        SR.write_ply(d / f"frame_{fr:06d}.ply", np.ones((c, 3)) * fr, np.full((c, 3), 0.5), np.full(c, 0.95),
                     np.full(c, 0.004))
    np.savez(d / "extras.npz", offsets=np.cumsum([0] + counts), frames=np.asarray(frames),
             role=np.r_[[1, 1, 2], [2, 2], [1, 2, 2, 1]].astype(np.int8), layer=np.zeros(9, np.uint8))
    (d / "manifest.json").write_text(json.dumps({"frames": frames, "t_ref": [58.0, 58.0333, 58.0667],
                                                 "ok": [True, False, True], "points_per_frame": counts}))
    S = M.Splat4D(d)
    n, dt = S.nearest(58.035)             # frame 841 is nearest but not ok
    assert n in (0, 2) and abs(dt) < 0.04
    g = S.frame(2)
    assert g["means"].shape == (4, 3) and g["role"].tolist() == [1, 2, 2, 1] and np.allclose(g["sigma"], 0.004)


def test_lhm_pose_identity_and_orth():
    from dancecap.mono4d.jl_splatav import MODEL
    if not MODEL.exists():
        pytest.skip("SMPL-X model not installed")
    model = M.smplx_model()
    rng = np.random.default_rng(0)
    _, J = model.shaped(np.zeros(10))
    x0 = rng.normal(size=(30, 3)) * 0.3 + J[0]
    Wt = rng.dirichlet(np.ones(55), 30).astype(np.float32)
    av = {"J": J, "W": Wt, "x0": x0, "R0": np.tile(np.eye(3), (30, 1, 1))}
    p = M.lhm_pose(av, np.zeros((55, 3)), J[0], model)
    assert np.abs(p["means"] - x0).max() < 1e-6 and np.abs(p["R"] - np.eye(3)).max() < 1e-6   # float32 weights
    # a pure root rotation about the pelvis moves points rigidly
    fp = np.zeros((55, 3))
    fp[0] = [0, np.pi / 2, 0]
    q = M.lhm_pose(av, fp, J[0] + [1.0, 0, 0], model)
    Ry = np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])
    assert np.abs(q["means"] - ((x0 - J[0]) @ Ry.T + J[0] + [1.0, 0, 0])).max() < 1e-6
    Rr = M._orth(np.array([[[2.0, 0, 0], [0, 1.0, 0], [0, 0, 0.5]]]))
    assert np.allclose(Rr, np.eye(3))


def test_compose_registration_and_status():
    from dancecap.mono4d import appearance_compose as AC
    from dancecap.mono4d import appearance_lpips as AL
    for m in ("wt_4dgs_canon", "wt_4dgs_copy", "lhmpp_1phone_mono"):
        assert m in AC.METHODS and m in AC.SHORT and m in AL.METHODS
        assert m not in AC.SPLATS          # no clip renders: never the phone-03 video's splat (pick_best)
    ctx = AC.Ctx.__new__(AC.Ctx)
    ctx.real = {"i0_c06": {"cam": "06", "seen_by": {}}, "i0_c02": {"cam": "02", "seen_by": {}}}
    ctx.lh_seen = {"lhmpp_1phone": {"i0_c02": {"phone_used": False, "exact_frame_input_for": [],
                                               "nearest_input_frame_same_phone_s": None}}}
    assert AC.Ctx.status(ctx, "wt_4dgs_canon", "i0_c06")[0] == 2
    assert AC.Ctx.status(ctx, "wt_4dgs_copy", "i0_c02") == (0, "held out")
    assert AC.Ctx.status(ctx, "lhmpp_1phone_mono", "i0_c02") == (0, "held out")     # inherits lhmpp_1phone's inputs
    ctx.lh_seen["wt_4dgs_canon"] = {"i0_c06": {"phone_used": True, "exact_frame_input_for": ["wt_window"],
                                               "nearest_input_frame_same_phone_s": 0.0}}
    assert AC.Ctx.status(ctx, "wt_4dgs_canon", "i0_c06") == (2, "input frame (wt_window)")


# ------------------------------------------------------------------------------------------------ review (adversarial)


def test_project_matches_independent_finite_difference_jacobian():
    """project() is shared by render and render_reference, so check it against a from-scratch linearisation: the 2D
    covariance must be J_w Sigma J_w^T + eps2d I with J_w the numerical Jacobian of the pinhole map of WORLD points
    (catches a transposed R / wrong J that the brute-force comparison cannot see)."""
    from scipy.spatial.transform import Rotation as Rot
    rng = np.random.default_rng(11)
    Kc = np.array([[900.0, 0, 520.3], [0, 910.0, 377.8], [0, 0, 1]])
    R = Rot.from_rotvec([0.3, -0.5, 0.2]).as_matrix()
    t = np.array([0.4, -0.2, 3.0])
    for _ in range(5):
        C = -R.T @ t
        m = C + R.T @ np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.3, 0.3), rng.uniform(2.0, 4.0)])
        A = rng.normal(size=(3, 3)) * 0.05
        cov = A @ A.T + 1e-4 * np.eye(3)
        P = SR.project(m[None], cov[None], Kc, R, t, 1040, 760)

        def f(X):
            x = R @ X + t
            return np.array([Kc[0, 0] * x[0] / x[2] + Kc[0, 2], Kc[1, 1] * x[1] / x[2] + Kc[1, 2]])
        h = 1e-6
        J = np.stack([(f(m + h * e) - f(m - h * e)) / (2 * h) for e in np.eye(3)], 1)
        S = J @ cov @ J.T + SR.EPS2D * np.eye(2)
        assert np.allclose(P["uv"][0], f(m), atol=1e-6)
        A_, B_, C_ = P["conic"][0]
        assert np.allclose(np.linalg.inv(np.array([[A_, B_], [B_, C_]])), S, rtol=1e-5, atol=1e-6)


def test_wt_pixel_convention_end_to_end():
    """A WT point of grid pixel (u, v) (WT pixel centres at +0.5, WT's own focal) -> phone_xyz (our K504, integer
    centres) -> world_xyz -> splat_render at phone 06's camera: the splat lands on pixel (u, v) exactly, at WT's depth."""
    from scipy.spatial.transform import Rotation as Rot
    from dancecap.mono4d import cand_worldtracing as WT
    S_ = 64
    K504 = np.array([[80.0, 0, 31.7], [0, 80.0, 30.2], [0, 0, 1]])
    Kwt = np.array([[71.0, 0, 33.9], [0, 71.0, 29.1], [0, 0, 1]])     # WT's fitted intrinsics (different focal / centre)
    R = Rot.from_rotvec([0.1, 0.4, -0.05]).as_matrix()
    tv = np.array([0.3, -1.2, 4.0])
    mask = np.zeros((1, 2, S_, S_), bool)
    pix = [(10, 20, 0, 3.1), (40, 33, 0, 2.9), (40, 33, 1, 3.15)]        # (u, v, layer, z)
    xyz = []
    for u, v, l, z in pix:
        mask[0, l, v, u] = True
    for n, l, v, u in zip(*np.nonzero(mask)):
        z = next(p[3] for p in pix if p[0] == u and p[1] == v and p[2] == l)
        xyz.append(z * np.linalg.inv(Kwt) @ np.array([u + 0.5, v + 0.5, 1.0]))
    r = WT.WTResult("A_couple_s42", "A", "couple", 42, np.array([900]), np.array([60.0]), mask,
                    np.asarray(xyz, np.float32), Kwt[None], K504[None], R[None], tv[None], np.array([True]), None, {})
    P = r.phone_xyz()
    _, _, vv, uu = r.pixel_uv()
    q = P @ K504.T
    assert np.allclose(q[:, 0] / q[:, 2], uu, atol=1e-4) and np.allclose(q[:, 1] / q[:, 2], vv, atol=1e-4)
    assert np.allclose(P[:, 2], [p[3] for p in sorted(pix, key=lambda p: (p[2], p[1], p[0]))], atol=1e-5)
    Xw = r.world_xyz()
    assert np.allclose(Xw @ R.T + tv, P, atol=1e-5)
    lay0 = np.nonzero(mask)[1] == 0
    for X, u, v in zip(Xw[lay0], uu[lay0], vv[lay0]):
        a = SR.render(X[None], np.ones((1, 3)), np.array([0.9]), K504, R, tv, S_, S_, scales=np.array([0.002]),
                      device="cpu")["alpha"]
        assert np.unravel_index(a.argmax(), a.shape) == (v, u)
        assert abs(a[v, u - 1] - a[v, u + 1]) < 1e-4 and abs(a[v - 1, u] - a[v + 1, u]) < 1e-4


def test_dedup_noisy_repeat_chain_and_padding_guard():
    """Real WT may pad a ray by repeating its last surface with a little noise: a chain of repeats a few mm apart must
    merge as a whole (consecutive |dz| < 1 cm), while distinct surfaces > 1 cm apart stay; zero-filled points are
    padding, never surfaces."""
    L = 6
    z = np.full((L, 1, 3), np.nan, np.float32)
    v = np.zeros((L, 1, 3), bool)
    z[:, 0, 0] = [3.0, 3.25, 3.257, 3.264, 3.271, 3.278]      # back surface + a repeat chain drifting 2.8 cm
    z[:, 0, 1] = [3.0, 3.02, 3.04, 3.06, 3.08, 3.10]          # distinct surfaces 2 cm apart: all kept
    z[:3, 0, 2] = [3.0, 3.008, 3.3]                            # a thin sliver merged, then a real surface
    v[:, 0, :2] = True
    v[:3, 0, 2] = True
    keep, st = M.dedup_layers(z, v)
    assert keep[:, 0, 0].tolist() == [True, True, False, False, False, False]
    assert keep[:, 0, 1].all()
    assert keep[:, 0, 2].tolist() == [True, False, True, False, False, False]
    P = np.array([[0.1, 0.2, 3.0], [0.0, 0.0, 0.0], [np.nan, 0, 3.0], [0.0, 0.0, -2.0], [0.0, 0.0, 0.05],
                  [0.0, 0.0, np.inf]])
    assert M.padding_points(P).tolist() == [False, True, True, True, True, True]


def test_sample_full_even_box_is_centred():
    """cv2.blur centres an even box half a pixel up-left of the output pixel; sample_full must undo that (window A's
    grid pixel is 1.76 full-res pixels -> a 2 x 2 box)."""
    img = np.zeros((41, 41, 3), np.float32)
    img[20, 20] = 1.0
    for s in (2.0, 1.76, 4.2):
        c = M.sample_full(img, np.array([19.0, 21.0, 20.0, 20.0, 20.0]), np.array([20.0, 20.0, 19.0, 21.0, 20.0]), s)
        assert abs(c[0, 0] - c[1, 0]) < 1e-6 and abs(c[2, 0] - c[3, 0]) < 1e-6, s
        assert c[4, 0] >= c[0, 0] - 1e-6
    k3 = M.sample_full(img, np.array([19.0, 21.0]), np.array([20.0, 20.0]), 3.0)
    assert abs(k3[0, 0] - k3[1, 0]) < 1e-6


def _score_rows(method, vals):
    return [{"view": vid, "role": role, "method": method, "status": st, "lpips_cc": lp, "psnr_cc": ps, "cam": "02"}
            for vid, role, st, lp, ps in vals]


def test_table_decision_uses_common_heldout_rows_and_jev(tmp_path, monkeypatch):
    """The pre-registered rule (WORLD_TRACING.md 2.3): medians over dancer-views held out for BOTH WT and the bar
    (status 0 for both), win on LPIPS cc AND PSNR cc, then the Jev gate; a seen view (status 2) never counts, a stale
    or missing Jev verdict never promotes."""
    import os
    monkeypatch.setattr(M, "CMP", tmp_path)
    wt = _score_rows("wt_4dgs_canon", [("a", "lead", 0, 0.10, 20.0), ("b", "lead", 0, 0.10, 20.0),
                                       ("c", "lead", 0, 0.50, 5.0),        # bar not held out here -> excluded
                                       ("e", "lead", 2, 0.01, 40.0)])      # WT's input phone -> excluded
    bar = _score_rows(M.BAR, [("a", "lead", 0, 0.20, 18.0), ("b", "lead", 0, 0.20, 18.0), ("c", "lead", 1, 0.0, 99.0),
                              ("d", "lead", 0, 0.0, 99.0)])
    (tmp_path / "wt_scores_views.json").write_text(json.dumps({"rows": wt + bar}))
    out = M.table(["wt_4dgs_canon"])
    d = out["decision"]["wt_4dgs_canon"]
    assert d["common_dancer_views"] == 2 and d["wt"] == {"lpips_cc": 0.1, "psnr_cc": 20.0}
    assert d["bar_values"] == {"lpips_cc": 0.2, "psnr_cc": 18.0} and d["beats_bar_on_lpips_cc_and_psnr_cc"]
    assert d["jev_defect_gate"]["ok"] is None and d["verdict"].startswith("pixel part passed")
    jp = tmp_path / "wt_jev.json"
    jp.write_text(json.dumps({"views": {"wt_4dgs_canon": {"ok": True, "judged": 36, "bad": 1, "bad_frac": 0.03}}}))
    assert M.table(["wt_4dgs_canon"])["decision"]["wt_4dgs_canon"]["verdict"].startswith("PRIMARY")
    jp.write_text(json.dumps({"views": {"wt_4dgs_canon": {"ok": False, "judged": 36, "bad": 9, "bad_frac": 0.25}}}))
    assert "fails the Jev" in M.table(["wt_4dgs_canon"])["decision"]["wt_4dgs_canon"]["verdict"]
    # renders re-made after the Jev run: the verdict is stale -> not a pass
    jp.write_text(json.dumps({"views": {"wt_4dgs_canon": {"ok": True}}}))
    man = tmp_path / "renders" / "wt_4dgs_canon" / "manifest.json"
    man.parent.mkdir(parents=True)
    man.write_text("{}")
    os.utime(jp, (1_000_000, 1_000_000))
    g = M.table(["wt_4dgs_canon"])["decision"]["wt_4dgs_canon"]
    assert g["jev_defect_gate"]["ok"] is None and "stale" in g["jev_defect_gate"]["note"]
    # losing on one metric is a loss
    for r in wt:
        r["psnr_cc"] = 10.0
    (tmp_path / "wt_scores_views.json").write_text(json.dumps({"rows": wt + bar}))
    assert not M.table(["wt_4dgs_canon"])["decision"]["wt_4dgs_canon"]["beats_bar_on_lpips_cc_and_psnr_cc"]


def test_far_points_guard():
    """A far-depth padding (or the room) behind the couple is dropped; the partner up to ~2 m behind is kept."""
    z = np.array([3.0, 3.1, 3.2, 3.3, 4.6, 5.4, 60.0, 5.0])
    layer = np.array([0, 0, 0, 1, 1, 2, 3, 0])
    # layer-0 median = 3.15 -> cut at 5.65 m
    assert M.far_points(z, layer).tolist() == [False] * 6 + [True, False]
    assert not M.far_points(np.array([50.0]), np.array([2])).any()          # no layer 0 in the frame: nothing to judge


# ------------------------------------------------------------------------------------------------ matching gauge range


def _gauge_scene(shrink, n_frames=3, nv=4000, seed=0):
    """Two 'dancers' (spheres r = 0.2 m, ~1 cm vertex spacing) at 3.3 / 3.8 m in front of a rotated phone; the
    layer-0 points are their visible vertices (+ 3 mm noise) in camera space, multiplied by `shrink` along the rays
    (the real A_couple_s42 is 1 / 2.1395 = 0.467 too near)."""
    from scipy.spatial.transform import Rotation as Rot
    rng = np.random.default_rng(seed)
    k = np.arange(nv) + 0.5
    ph, th = np.arccos(1 - 2 * k / nv), np.pi * (1 + 5 ** 0.5) * k
    unit = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
    R = Rot.from_rotvec([0.05, -0.3, 0.02]).as_matrix()
    tv = np.array([0.2, -1.1, 3.0])
    C = -R.T @ tv                                            # camera centre in the world
    V, frames = {"lead": [], "follow": []}, []
    for n in range(n_frames):
        P, roles = [], []
        for rid, (role, depth, dx) in enumerate((("lead", 3.3, -0.15), ("follow", 3.8, 0.2)), start=1):
            ctr = C + R.T @ np.array([dx + 0.01 * n, 0.0, depth])
            verts = ctr + 0.2 * unit
            V[role].append(verts)
            vis = np.einsum("ij,ij->i", unit, C - verts) > 0
            X = verts[vis] + rng.normal(scale=0.003, size=(int(vis.sum()), 3))
            P.append(X @ R.T + tv)                           # camera = R X + t
            roles.append(np.full(int(vis.sum()), rid, np.int8))
        P = np.concatenate(P) * shrink
        frames.append({"n": n, "ok": True, "layer": np.zeros(len(P), np.uint8), "role0": np.concatenate(roles),
                       "P_ph": P.astype(np.float32)})
    V = {r: np.stack(v) for r, v in V.items()}
    return frames, V, np.repeat(R[None], n_frames, 0), np.repeat(tv[None], n_frames, 0)


def test_gauge_recovers_real_case_scale_far_from_one():
    """The real case: WT 2.14x too near. The widened log grid must find s ~ 1 / 0.47 = 2.128 (the first range
    0.80-1.25 could not: it stays at s = 1 with nothing matched), with the curve's peak, the value at s = 1 and no edge
    flag."""
    frames, V, R, tv = _gauge_scene(0.47)
    g = M.fit_gauge(frames, V, R, tv, every=1)
    assert abs(g["s"] - 1 / 0.47) < 0.01, g["s"]
    assert g["frac_at_s"] > 0.9 and g["frac_at_1"] == 0.0
    assert g["peak"]["s"] == g["s"] and g["peak"]["frac"] == g["frac_at_s"]
    assert not g["at_edge"] and g["range"] == list(M.GAUGE_RANGE)
    lo, hi = g["half_max_interval"]
    assert lo < g["s"] < hi and hi / lo < 1.1                # a sharp peak, not a plateau
    v1 = g["first_range_diagnostic"]
    assert v1["s"] == 1.0 and v1["frac_at_s"] == 0.0         # what the first range would have done
    sc = np.array(g["curve"])
    assert len(sc) > 100 and sc[0, 0] == pytest.approx(M.GAUGE_RANGE[0])
    assert sc[-1, 0] == pytest.approx(M.GAUGE_RANGE[1])
    assert np.all(np.diff(np.log(sc[:, 0])) <= np.log1p(M.GAUGE_COARSE_STEP) + 1e-3)   # log-spaced, ~1.5 % (rounded)
    assert sc[np.argmax(sc[:, 1]), 0] == pytest.approx(g["peak"]["coarse_best"])


@pytest.mark.parametrize("shrink", [0.33, 0.8, 1.0, 1.2, 2.5])
def test_gauge_recovers_scales_across_the_range(shrink):
    frames, V, R, tv = _gauge_scene(shrink, n_frames=2)
    g = M.fit_gauge(frames, V, R, tv, every=1)
    assert abs(g["s"] * shrink - 1) < 0.004, (shrink, g["s"])
    assert not g["at_edge"]
    if shrink == 1.0:
        assert g["s"] == 1.0                                 # s = 1 unless another scale matches more


def test_gauge_flags_best_scale_on_range_edge():
    """True scale 1 / 0.285 = 3.51 just beyond the 3.5 edge: the best grid scale is the edge, flagged (build logs a
    WARNING); nothing matched at all is not an edge."""
    frames, V, R, tv = _gauge_scene(0.285, n_frames=2)
    g = M.fit_gauge(frames, V, R, tv, every=1)
    assert g["at_edge"] and g["peak"]["coarse_best"] == pytest.approx(M.GAUGE_RANGE[1]) and g["s"] <= M.GAUGE_RANGE[1]
    assert "at_edge True" in M.gauge_summary(g)
    frames, V, R, tv = _gauge_scene(0.1, n_frames=2)        # needs s = 10: nothing in range matches
    g = M.fit_gauge(frames, V, R, tv, every=1)
    assert g["s"] == 1.0 and g["frac_at_s"] == 0.0 and not g["at_edge"] and g["half_max_interval"] is None


def test_gauge_grid():
    g = M.gauge_grid(0.3, 3.5, 0.015)
    assert g[0] == pytest.approx(0.3) and g[-1] == pytest.approx(3.5)
    assert np.diff(np.log(g)).max() <= np.log1p(0.015) + 1e-12 and np.diff(np.log(g)).min() > np.log1p(0.014)
    assert len(M.gauge_grid(1.0, 1.0001, 0.015)) == 2


def test_table_labels_the_decision_row_and_reports_the_oracle(tmp_path, monkeypatch):
    """Only wt_4dgs_canon (canon, WT's metric scale) is the pre-registered decision; _sfit (post-result) and copy rows
    are labelled as not the decision; the oracle (LHM++ posed by the 8-phone reference) is reported on the same
    dancer-views and never used as the bar."""
    monkeypatch.setattr(M, "CMP", tmp_path)
    assert M.decision_role("wt_4dgs_canon").startswith("DECISION")
    assert "post-result" in M.decision_role("wt_4dgs_canon_sfit") and "not the decision" in M.decision_role(
        "wt_4dgs_copy_sfit")
    assert "not the decision" in M.decision_role("wt_4dgs_copy")
    assert "not the decision" in M.decision_role("wt_4dgs_canon_A_couple_s43")
    assert M.decision_role("wt_4dgs_canon_fake").startswith("FAKE")
    vals = [("a", "lead", 0, 0.30, 12.0), ("b", "lead", 0, 0.30, 12.0)]
    rows = (_score_rows("wt_4dgs_canon", vals) + _score_rows("wt_4dgs_canon_sfit", vals)
            + _score_rows("wt_4dgs_copy", vals)
            + _score_rows(M.BAR, [("a", "lead", 0, 0.20, 16.0), ("b", "lead", 0, 0.20, 16.0)])
            + _score_rows(M.ORACLE, [("a", "lead", 0, 0.01, 30.0), ("b", "lead", 1, 0.0, 99.0)]))
    (tmp_path / "wt_scores_views.json").write_text(json.dumps({"rows": rows}))
    out = M.table()
    d = out["decision"]
    assert set(d) == {"wt_4dgs_canon", "wt_4dgs_canon_sfit", "wt_4dgs_copy"}
    assert d["wt_4dgs_canon"]["role"].startswith("DECISION") and "post-result" in d["wt_4dgs_canon_sfit"]["role"]
    assert d["wt_4dgs_canon"]["bar_values"] == {"lpips_cc": 0.2, "psnr_cc": 16.0}          # the bar, not the oracle
    assert d["wt_4dgs_canon"]["oracle_values"] == {"n": 1, "lpips_cc": 0.01, "psnr_cc": 30.0}
    md = (tmp_path / "wt_4dgs_scores.md").read_text()
    assert "| wt_4dgs_canon | DECISION" in md and "| wt_4dgs_canon_sfit | post-result" in md
