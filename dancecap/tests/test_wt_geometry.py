"""mono4d/wt_geometry: the World Tracing geometry benchmark (docs/WORLD_TRACING.md 2.1).

The pure parts (duplicate-layer merging, the compare table) always run. The end-to-end checks run on the "perfect World
Tracing" stand-in (wt_reference fake: layers = reference mesh hits inside the alpha, float16) restricted to 3 frames, and
skip where the git-ignored work data of larissa_kadu_38 is not on this machine. No network, < 60 s.
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from dancecap.mono4d import cand_worldtracing as WT
from dancecap.mono4d import wt_geometry as G
from dancecap.mono4d import wt_reference as WR

FAKE = WR.POD_OUT_FAKE / "wt_A_couple_s42.npz"
REF = WT.WORK / "smplx"
needs_fake = pytest.mark.skipif(not (FAKE.exists() and (REF / "lead.npz").exists()
                                     and (WT.INPUT / "A" / "prep.json").exists()),
                                reason="larissa_kadu_38 WT inputs / fake pod output / reference fit not on this machine")
PICK = (0, 40, 82)        # phone-06 frames 840, 880, 922 (922 = the embrace frame of window A)


def _subset(r: WT.WTResult, idx) -> WT.WTResult:
    idx = np.asarray(idx)
    off = np.concatenate([[0], np.cumsum(r.mask.reshape(len(r.mask), -1).sum(1))])
    xyz = np.concatenate([r.xyz[off[n]:off[n + 1]] for n in idx])
    return dataclasses.replace(r, frames=r.frames[idx], t_ref=r.t_ref[idx], mask=r.mask[idx], xyz=xyz,
                               K_wt=r.K_wt[idx], K504=r.K504[idx], R=r.R[idx], tvec=r.tvec[idx], ok=r.ok[idx],
                               rgb=None if r.rgb is None else r.rgb[idx])


def _scaled_repeating(r: WT.WTResult, scale: float, seed: int = 0) -> WT.WTResult:
    """Every alpha pixel gets all layers; a missing layer repeats the pixel's last real surface (+-4 mm noise along the
    ray), the way real WT may fill rays with fewer intersections; every point is then scaled by `scale` (WT camera)."""
    rng = np.random.default_rng(seed)
    N, L, H, W = r.mask.shape
    off = np.concatenate([[0], np.cumsum(r.mask.reshape(N, -1).sum(1))])
    masks, pts = [], []
    for n in range(N):
        D = np.full((L, H, W, 3), np.nan, np.float64)
        D[r.mask[n]] = r.xyz[off[n]:off[n + 1]]
        m = r.mask[n].copy()
        last = D[0].copy()
        for l in range(1, L):
            fill = m[l - 1] & ~m[l]
            z = last[fill][:, 2]
            D[l][fill] = last[fill] * (1 + rng.uniform(-0.004, 0.004, len(z)) / z)[:, None]
            m[l] |= m[l - 1]
            real = r.mask[n][l]
            last[real] = D[l][real]
        masks.append(m)
        pts.append(D[m] * scale)
    return dataclasses.replace(r, mask=np.stack(masks), xyz=np.concatenate(pts).astype(np.float32))


@pytest.fixture(scope="module")
def fake_sub():
    r = WT.load("A_couple_s42", pod_out=WR.POD_OUT_FAKE, with_rgb=True)
    assert all(r.ok[list(PICK)])
    return _subset(r, PICK)


# ------------------------------------------------------------------------------------------------ pure


def test_distinct_layers_merges_repeats_across_gaps():
    inf = np.inf
    z = np.array([[3.0, 3.004, 3.2, 3.2, 3.2, 3.2],      # a near-duplicate of layer 0, then one surface repeated
                  [3.0, inf, 3.005, 3.3, inf, inf],       # a duplicate across an invalid gap
                  [inf] * 6,
                  [2.0, 2.02, 2.025, 2.5, 2.5, 2.9],      # compared with the last KEPT layer, not the previous one
                  [np.nan, 4.0, 4.0, 4.5, inf, inf]])     # layer 0 invalid: the first valid layer is kept
    zd, nd, keep = G.distinct_layers(z)
    assert nd.tolist() == [2, 2, 0, 4, 2]
    np.testing.assert_allclose(zd[0, :2], [3.0, 3.2])
    np.testing.assert_allclose(zd[3, :4], [2.0, 2.02, 2.5, 2.9])
    assert np.isinf(zd[0, 2:]).all() and np.isinf(zd[2]).all()
    assert keep[1].tolist() == [True, False, False, True, False, False]
    assert keep[4].tolist() == [False, True, False, True, False, False]


def test_compare_table_from_metrics(tmp_path):
    def rep(variant, win, l0):
        return {"variant": variant, "window": win, "fake": False, "labels": {f"WT {variant}": f"WT {variant}"},
                "methods": {f"WT {variant}": {"layer0": {"med_mm": l0, "s_star": 1.01}, "partner": {"recall_5cm": 0.5}},
                            "fitB_3db_w05": {"layer0": {"med_mm": 44.0}}}}
    for v, w, l0 in (("A_couple_s42", "A", 20.0), ("B_couple_s42", "B", 30.0)):
        (tmp_path / v).mkdir()
        (tmp_path / v / "metrics.json").write_text(json.dumps(rep(v, w, l0)))
    res = G.compare(["A_couple_s42", "B_couple_s42", "A_lead_s42"], root=tmp_path)   # the missing one is skipped
    assert [r["variant"] for r in res["rows"]] == ["A_couple_s42", "A_couple_s42", "B_couple_s42", "B_couple_s42"]
    assert res["seed_to_seed"] == []
    md = (tmp_path / "compare.md").read_text()
    assert "| A | A_couple_s42 | WT A_couple_s42 | 20.0 |" in md
    # a lead-only variant's baselines were scored on the lead's alpha and mesh only: their row must not be dropped as a
    # duplicate of the couple variant's baseline row of the same window (it was, before the (window, who) key)
    (tmp_path / "A_lead_s42").mkdir()
    lead = rep("A_lead_s42", "A", 25.0)
    lead["methods"]["fitB_3db_w05"]["layer0"]["med_mm"] = 39.0
    (tmp_path / "A_lead_s42" / "metrics.json").write_text(json.dumps(lead))
    res = G.compare(["A_couple_s42", "A_lead_s42"], root=tmp_path)
    base = [(r["variant"], r["l0_med_mm"]) for r in res["rows"] if r["method"] == "fitB_3db_w05"]
    assert base == [("A_couple_s42", 44.0), ("A_lead_s42", 39.0)]


def _acc_px(rows):
    """accumulate() inputs from per-pixel lists: rows of (ref hits [(z, role)], method layers [z]) -> arrays."""
    P = len(rows)
    zr = np.full((P, G.REF_LMAX), np.inf, np.float32)
    rr = np.full((P, G.REF_LMAX), -1, np.int8)
    zm = np.full((P, G.L_WT), np.inf)
    for i, (hits, layers) in enumerate(rows):
        for j, (z, r) in enumerate(hits):
            zr[i, j], rr[i, j] = z, r
        zm[i, :len(layers)] = layers
    nr = (rr >= 0).sum(1)
    sam = {"lead": rr[:, 0] == 0, "follow": rr[:, 0] == 1}
    return zr, rr, nr, zm, sam


def test_partner_recall_follows_the_preregistration():
    """2.1: 'where the ray hits the lead and then the follow behind, is there a WT layer within 5 cm of the follow's
    entry depth' - the headline counts only lead-first pixels; the reverse order and both pooled are diagnostics; a
    layer on the lead's back that touches the follow counts but is not 'unambiguous'."""
    L, F = 0, 1
    rows = [([(3.0, L), (3.3, L), (3.5, F), (3.8, F)], [3.0, 3.3, 3.5, 3.8]),       # follow behind lead, found
            ([(3.0, L), (3.3, L), (3.5, F), (3.8, F)], [3.0, 3.3, 3.3, 3.3]),       # follow behind lead, missed (repeats)
            ([(3.0, L), (3.3, L), (3.305, F), (3.6, F)], [3.0, 3.3]),             # contact: found via the lead's back
            ([(3.0, F), (3.3, F), (3.5, L), (3.8, L)], [3.0, 3.3, 3.52, 3.8]),      # lead behind follow, found
            ([(3.0, L), (3.3, L)], [3.0, 3.31, 3.31])]                            # no partner on the ray
    zr, rr, nr, zm, sam = _acc_px(rows)
    acc = G._new_acc()
    G.accumulate(acc, 900, zr, rr, nr, zm, sam)
    p = G.summarise(acc)["partner"]
    assert p["px"] == 3 and p["recall_5cm"] == pytest.approx(2 / 3, abs=1e-4)
    assert p["lead_behind_follow"] == {"px": 1, "recall_5cm": 1.0, "recall_10cm": 1.0}
    assert p["any_order"]["px"] == 4 and p["any_order"]["recall_5cm"] == 0.75
    assert p["follow_behind_lead_unambiguous"]["px"] == 2 and p["follow_behind_lead_unambiguous"]["recall_5cm"] == 0.5
    h = G.summarise(acc)["hidden1"]
    assert h["eligible_px"] == 5 and h["px"] == 5 and h["depth_med_mm"] == pytest.approx(0.0, abs=1e-3)
    lay = G.summarise(acc)["layers"]
    assert lay["confusion_ref_rows_method_cols_0to6"][4][2] == 2          # 4 reference hits, repeats merged to 2


def test_scale_about_moves_points_along_rays():
    """Metric 8: X' = C + s (X - C) multiplies the camera depth by s and leaves every pixel where it was."""
    rng = np.random.default_rng(0)
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R *= np.sign(np.linalg.det(R))
    tv = rng.normal(size=3)
    C = -R.T @ tv
    Xc = np.c_[rng.uniform(-1, 1, (50, 2)), rng.uniform(2, 5, 50)]
    Xw = (Xc - tv) @ R
    Xc2 = G.scale_about(Xw, C, 2.1395) @ R.T + tv
    np.testing.assert_allclose(Xc2[:, 2], 2.1395 * Xc[:, 2], rtol=1e-10)
    np.testing.assert_allclose(Xc2[:, :2] / Xc2[:, 2:], Xc[:, :2] / Xc[:, 2:], atol=1e-12)


def test_robust_scale_is_the_s_star_rule():
    num = [np.array([2.0, 2.2, 2.4]), np.array([4.0])]
    den = [np.ones(3), np.array([2.0])]
    fid = [np.full(3, 900), np.full(1, 901)]
    r = G.robust_scale(num, den, fid)
    assert r["s"] == pytest.approx(2.1) and r["px"] == 4 and r["frames"] == 2      # pooled over pixels
    assert r["frame"] == {900: pytest.approx(2.2), 901: pytest.approx(2.0)}
    assert r["frames_median"] == pytest.approx(2.1)
    assert G.robust_scale([], [], [])["s"] is None


def test_compare_carries_the_scaled_rows(tmp_path):
    rep = {"variant": "A_couple_s42", "window": "A", "fake": False, "who": "couple",
           "labels": {"WT A_couple_s42": "WT A_couple_s42",
                      "WT A_couple_s42 @s_fit": "WT A_couple_s42 x s_fit 2.1388 [post-result diagnostic, non-oracle]",
                      "WT A_couple_s42 @s*": "WT A_couple_s42 x s* 2.1395 [post-result diagnostic, ORACLE]"},
           "methods": {"WT A_couple_s42": {"layer0": {"med_mm": 1884.2, "s_star": 2.1395}},
                       "WT A_couple_s42 @s_fit": {"layer0": {"med_mm": 96.8, "s_star": 1.0003}},
                       "WT A_couple_s42 @s*": {"layer0": {"med_mm": 97.0, "s_star": 1.0}},
                       "fitB_3db_w05": {"layer0": {"med_mm": 44.0}}},
           "scale_diag": {"s_fit": {"value": 2.1388},
                          "applied": {"WT A_couple_s42 @s_fit": {"key": "s_fit", "scale": 2.1388, "oracle": False},
                                      "WT A_couple_s42 @s*": {"key": "s*", "scale": 2.1395, "oracle": True}}}}
    (tmp_path / "A_couple_s42").mkdir()
    (tmp_path / "A_couple_s42" / "metrics.json").write_text(json.dumps(rep))
    res = G.compare(["A_couple_s42"], root=tmp_path)
    rows = {r["method"].split(" [")[0]: r for r in res["rows"]}
    assert rows["WT A_couple_s42"]["s_fit"] == 2.1388 and rows["WT A_couple_s42"]["x_scale"] is None
    assert rows["WT A_couple_s42 x s_fit 2.1388"]["x_scale"] == 2.1388
    assert rows["WT A_couple_s42 x s* 2.1395"]["l0_med_mm"] == 97.0 and rows["fitB_3db_w05"]["x_scale"] is None
    assert "| x_scale |" in (tmp_path / "compare.md").read_text()


def test_time_match_by_time_within_5ms():
    grid = 30.151176844227862 + np.arange(1000, 1010) / 30
    shuffled = grid[::-1].copy()
    k, ok = G._align(shuffled, grid + 0.0049)
    assert ok.all() and np.array_equal(shuffled[k], grid)                # nearest by time, not by index
    assert not G._align(shuffled, grid + 0.0051)[1].any()


# ------------------------------------------------------------------------------------------------ on the fake WT


@needs_fake
def test_cast_pixels_equals_layered_hits(fake_sub):
    r = fake_sub
    V = WR.role_verts(REF, r.t_ref[:1])
    vb = {k: v[0] for k, v in V.items()}
    full = WR.layered_hits(vb, r.K504[0], r.R[0], r.tvec[0])
    v, u = np.nonzero(G._read_alpha("A", "couple", r.frames[0]))
    sc, lut, _ = G.build_scene(vb)
    z, role, n = G.cast_pixels(sc, lut, r.K504[0], r.R[0], r.tvec[0], v, u)
    np.testing.assert_array_equal(n, full["n"][v, u])
    np.testing.assert_array_equal(role, full["role"][v, u])
    np.testing.assert_allclose(z, full["z"][v, u], atol=1e-5)


@needs_fake
def test_perfect_wt_scores_zero_end_to_end(fake_sub, tmp_path):
    rep = G.run("A_couple_s42", pod_out=WR.POD_OUT_FAKE, out=tmp_path / "A_couple_s42", baselines=(), n_surf=4000,
                chamfer_step=1, sheet=True, wt=fake_sub)
    assert rep["fake"] and rep["frames_evaluated"] == 3 and rep["embrace_frame"] == 922
    m = rep["methods"]["WT A_couple_s42"]
    assert m["coverage"] == 1.0
    assert m["layer0"]["med_mm"] < 2 and m["layer0"]["p90_mm"] < 2 and abs(m["layer0"]["signed_med_mm"]) < 1
    assert abs(m["layer0"]["s_star"] - 1) < 1e-3
    assert m["dancer"]["lead"]["med_abs_mm"] < 2 and m["dancer"]["follow"]["med_abs_mm"] < 2 and m["gap"]["med_mm"] < 2
    assert m["hidden1"]["px"] > 1000 and m["hidden1"]["depth_med_mm"] < 2 and m["hidden1"]["thick_med_mm"] < 2
    # pre-registered direction (lead first, follow behind): on window A phone 06 mostly sees the lead BEHIND the follow
    p = m["partner"]
    assert p["px"] > 300 and p["recall_5cm"] > 0.999 and p["px"] == p["follow_behind_lead"]["px"]
    assert p["lead_behind_follow"]["px"] > 5 * p["px"] and p["any_order"]["recall_5cm"] > 0.99
    # hidden layers only: misses where the follow touches a thin part of the lead (< 1 cm, merged into layer 0)
    assert p["follow_behind_lead_hidden_layers_only_5cm"] > 0.95
    assert m["hidden1"]["frac_with_layer"] > 0.99
    assert m["layer0_common"]["px"] == m["px"] and m["layer0_common"]["med_mm"] < 2      # no baselines: common = own
    assert m["spurious"]["frac_5cm"] == 0.0
    assert m["layers"]["eq_frac_ref_merged"] > 0.98 and m["layers"]["eq_frac"] > 0.94 and m["layers"]["non_monotone_frac"] == 0
    assert m["chamfer"]["acc_med_mm"] < 2 and m["chamfer"]["acc_lt3cm"] > 0.999
    assert m["chamfer"]["comp_3cm"] > 0.97 and m["chamfer"]["comp_hidden"] > 0.97
    assert rep["role_xcheck"]["agree_frac"] > 0.9
    out = tmp_path / "A_couple_s42"
    assert (out / "metrics.json").exists() and (out / "sheet.jpg").stat().st_size > 10_000
    (out / "sheet.jpg").unlink()   # it shows real frames of the dancers: never leave it in pytest's temp folder
    assert "WT A_couple_s42 (fake)" in (out / "metrics.md").read_text()
    res = G.compare(["A_couple_s42"], pod_out=WR.POD_OUT_FAKE, root=tmp_path)
    assert res["rows"][0]["l0_med_mm"] < 2
    # metric 8 (post-result diagnostic): the gauge is loaded although no baseline was asked for; the perfect stand-in's
    # s_fit is 1 / 3db_w05's own depth bias (~1), s* = 1 makes the x s* row the raw row
    sd = rep["scale_diag"]
    assert sd["s_fit"]["gauge"] == "3db_w05" and not sd["s_fit"]["oracle"] and sd["s_star"]["oracle"]
    assert abs(sd["s_fit"]["value"] - 1) < 0.01 and sd["s_star"]["value"] == 1.0
    assert sd["s_star"]["equals_metric1_s_star"]
    assert set(rep["methods"]) == {"WT A_couple_s42", "WT A_couple_s42 @s_fit", "WT A_couple_s42 @s*"}
    ms, mf = rep["methods"]["WT A_couple_s42 @s*"], rep["methods"]["WT A_couple_s42 @s_fit"]
    for k in ("med_mm", "p90_mm"):
        assert ms["layer0"][k] == m["layer0"][k]
    assert ms["partner"]["recall_5cm"] == p["recall_5cm"] and ms["chamfer"]["acc_med_mm"] == m["chamfer"]["acc_med_mm"]
    # x s_fit carries exactly the gauge's bias: |1 - s_fit| x depth (the couple is 3.1-4.1 m from phone 06)
    bias_mm = 1e3 * abs(sd["s_fit"]["value"] - 1) * 4.2
    assert mf["layer0"]["med_mm"] <= bias_mm + 2 and mf["chamfer"]["acc_med_mm"] <= bias_mm + 2
    assert np.sign(mf["layer0"]["signed_med_mm"]) == np.sign(sd["s_fit"]["value"] - 1)
    assert mf["partner"]["recall_5cm"] > 0.99 and abs(mf["layers"]["eq_frac"] - m["layers"]["eq_frac"]) < 0.005
    assert abs(m["hidden1"]["thick_method_med_mm"] - m["hidden1"]["thick_ref_med_mm"]) < 2
    assert "post-result diagnostic" in rep["labels"]["WT A_couple_s42 @s_fit"]
    assert "ORACLE" in rep["labels"]["WT A_couple_s42 @s*"]
    md = (out / "metrics.md").read_text()
    assert "## Post-result diagnostic: WT at a fitted scale" in md and "| oracle s* of the frame" in md
    assert any(r["x_scale"] == sd["applied"]["WT A_couple_s42 @s_fit"]["scale"] for r in res["rows"])
    rep2 = G.run("A_couple_s42", pod_out=WR.POD_OUT_FAKE, out=tmp_path / "noscale", baselines=(), chamfer_step=0,
                 sheet=False, wt=fake_sub, scaled=False)
    assert rep2["scale_diag"] is None and set(rep2["methods"]) == {"WT A_couple_s42"}


@needs_fake
def test_gauge_rule_equals_s_star_rule(fake_sub):
    """s_fit is s*'s rule with the gauge in place of the reference: with the reference meshes as the gauge it IS s*
    (same pixels: alpha AND WT layer 0 AND a hit), and it scales with WT exactly."""
    r = _scaled_repeating(fake_sub, 0.5)
    idx = list(range(len(r.frames)))
    ref_verts = WR.role_verts(REF, r.t_ref)
    as_gauge = G.MeshMethod("ref_as_gauge", "reference as gauge", ref_verts, np.ones(len(idx), bool))
    f = G.fit_gauge_scale(r, as_gauge, idx)
    o = G.oracle_scale(r, ref_verts, idx)
    assert f["s"] == o["s"] and f["px"] == o["px"] and f["frame"] == o["frame"]
    assert abs(o["s"] - 2.0) < 1e-3
    bl, _ = G.load_baselines("A", r.t_ref, ("3db_w05",))
    f1 = G.fit_gauge_scale(fake_sub, bl[0], idx)["s"]
    f2 = G.fit_gauge_scale(r, bl[0], idx)["s"]
    assert abs(f2 / f1 - 2.0) < 2e-3 and abs(f1 - 1) < 0.02


@needs_fake
def test_scaled_rows_merge_after_scaling(fake_sub):
    """WT at HALF scale with repeated deep layers: at raw scale hidden surfaces 1-2 cm apart fall under the 1 cm merge
    and the deep layers are 2x off; the x s* row (scale 2, merged AFTER scaling) must score like the clean stand-in:
    hidden layers, partner recall, layer counts and chamfer. Its per-dancer numbers equal the raw row's '@s*' ones."""
    r = fake_sub
    ref_verts = WR.role_verts(REF, r.t_ref)
    idx = list(range(len(r.frames)))
    clean = G.evaluate(r, [], ref_verts, idx, [2], n_surf=3000)["methods"][f"WT {r.variant}"]
    half = _scaled_repeating(r, 0.5)
    s_star = G.oracle_scale(half, ref_verts, idx)["s"]
    res = G.evaluate(half, [], ref_verts, idx, [2], n_surf=3000, scales={"s*": s_star})
    raw, sc = res["methods"][f"WT {r.variant}"], res["methods"][f"WT {r.variant} @s*"]
    assert res["scaled_names"] == {"s*": f"WT {r.variant} @s*"}
    assert raw["layer0"]["s_star"] == pytest.approx(2.0, abs=1e-3) and raw["layers"]["mean_distinct"] < \
        clean["layers"]["mean_distinct"] - 0.01                                   # raw: surfaces merged at half scale
    assert sc["layer0"]["med_mm"] < 2.5 and sc["layer0"]["s_star"] == pytest.approx(1.0, abs=1e-4)
    assert sc["hidden1"]["depth_med_mm"] < 3 and sc["hidden1"]["thick_med_mm"] < 3
    assert sc["partner"]["any_order"]["recall_5cm"] > 0.99 and raw["partner"]["any_order"]["recall_5cm"] < 0.1
    assert abs(sc["layers"]["eq_frac"] - clean["layers"]["eq_frac"]) < 0.01
    assert abs(sc["layers"]["mean_distinct"] - clean["layers"]["mean_distinct"]) < 0.02
    assert sc["spurious"]["frac_5cm"] < 0.01
    assert sc["chamfer"]["acc_med_mm"] < 3 and sc["chamfer"]["comp_3cm"] > 0.95 and raw["chamfer"]["comp_3cm"] < 0.05
    for who in ("lead", "follow"):
        assert abs(sc["dancer"][who]["med_abs_mm"] - raw["dancer"][who]["med_abs_mm_sstar"]) <= 0.11
    assert abs(sc["gap"]["med_mm"] - raw["gap"]["med_mm_sstar"]) <= 0.11
    dup = res["wt_layers"]["duplicate_frac_per_layer_after_scale"]["s*"]
    assert dup[-1] > 0.8 and dup[1] < res["wt_layers"]["duplicate_frac_per_layer"][1]


@needs_fake
def test_scale_and_repeated_layers(fake_sub):
    """A 5 % scale error is undone by s* exactly; layers that repeat the last surface are merged, so the hidden-layer
    metrics and the layer counts are those of the clean stand-in."""
    r = fake_sub
    ref_verts = WR.role_verts(REF, r.t_ref)
    idx = list(range(len(r.frames)))
    res_clean = G.evaluate(r, [], ref_verts, idx, [])
    clean = res_clean["methods"][f"WT {r.variant}"]
    mod = _scaled_repeating(r, 1.05)
    assert mod.mask[:, -1].sum() > 5 * r.mask[:, -1].sum()          # the deep layers are now mostly repeats
    res = G.evaluate(mod, [], ref_verts, idx, [])
    m = res["methods"][f"WT {r.variant}"]
    assert res_clean["wt_layers"]["duplicate_frac_per_layer"][0] == 0
    assert max(res_clean["wt_layers"]["duplicate_frac_per_layer"]) < 0.1        # thin / grazing hits < 1 cm apart only
    assert res["wt_layers"]["duplicate_frac_per_layer"][-1] > 0.8
    assert res["wt_layers"]["valid_px_per_layer"][-1] == res["wt_layers"]["valid_px_per_layer"][0]
    assert abs(m["layer0"]["s_star"] - 1 / 1.05) < 1e-3
    assert m["layer0"]["med_mm"] > 100 and m["layer0"]["signed_med_mm"] > 100
    assert m["layer0"]["med_mm_sstar"] < 2.5 and m["layer0"]["med_mm_sframe"] < 2.5
    assert m["dancer"]["lead"]["med_abs_mm_sstar"] < 3 and m["gap"]["med_mm_sstar"] < 3
    assert abs(m["layers"]["eq_frac"] - clean["layers"]["eq_frac"]) < 0.01
    assert abs(m["layers"]["mean_distinct"] - clean["layers"]["mean_distinct"]) < 0.02
    assert m["partner"]["any_order"]["recall_5cm"] < 0.5   # a raw-scale metric: 5 % moves the deep layers by ~18 cm
    d = G.seed_diff(r, r)
    assert d["l0_med_mm"] == 0.0 and d["distinct_count_eq_frac"] == 1.0
    d = G.seed_diff(r, mod)
    assert 150 < d["l0_med_mm"] < 220
    assert abs(d["scale_a_over_b"] - 1 / 1.05) < 1e-3 and d["l0_med_mm_scale_aligned"] < 2   # post-result diagnostic


@needs_fake
def test_mesh_baselines_plausible(fake_sub):
    r = fake_sub
    bl, skipped = G.load_baselines("A", r.t_ref, ("3db_w05", "sam3d_body"))
    assert {b.name for b in bl} == {"fitB_3db_w05", "sam3d_body"}, skipped
    s3 = next(b for b in bl if b.name == "sam3d_body")
    assert s3.info["checks"]["lead_fk_vs_joints_mm_max_body22"] < 1
    assert s3.info["checks"]["follow_fk_vs_joints_mm_max_body22"] < 1
    ref_verts = WR.role_verts(REF, r.t_ref)
    res = G.evaluate(r, bl, ref_verts, [0, 2], [2], n_surf=3000)["methods"]
    for name in ("fitB_3db_w05", "sam3d_body"):
        m = res[name]
        assert m["coverage"] > 0.8
        assert 5 < m["layer0"]["med_mm"] < 300 and 0.9 < m["layer0"]["s_star"] < 1.1
        assert 0 < m["chamfer"]["acc_med_mm"] < 200 and 0.1 < m["chamfer"]["comp_3cm"] < 1
    t_b = np.asarray(json.loads((WT.INPUT / "B" / "prep.json").read_text())["t_ref"])[:3]
    assert G.load_baselines("B", t_b, ("sam3d_body",))[1]["sam3d_body"].startswith("no SAM 3D Body frame")


def _shift_where(r: WT.WTResult, sel_px, dz: float) -> WT.WTResult:
    """Every WT point (all layers) of the pixels sel_px(frame) -> (H, W) bool, moved dz metres deeper along its ray."""
    n, l, v, u = r.pixel_uv()
    sel = np.zeros(len(n), bool)
    for k in range(len(r.frames)):
        i = n == k
        sel[i] = sel_px(k)[v[i], u[i]]
    xyz = r.xyz.astype(np.float64)
    f = np.where(sel, (xyz[:, 2] + dz) / xyz[:, 2], 1.0)
    return dataclasses.replace(r, xyz=(xyz * f[:, None]).astype(np.float32))


@needs_fake
def test_role_handling_follow_only_offset(fake_sub):
    """Push WT 10 cm deeper on the follow's SAM pixels only (mask 02): the follow's along-ray error must read +100 mm,
    the lead's ~0 and the couple gap +100 mm. A lead / follow swap anywhere (01/02, body index 0/1, ROLES order) fails."""
    r = fake_sub
    import cv2

    def sam(pid, k):     # read independently of the module: prep's alpha of SAM id 01 (lead) / 02 (follow)
        who = {"01": "lead", "02": "follow"}[pid]
        return cv2.imread(str(WT.INPUT / "A" / f"alpha_{who}" / f"{int(r.frames[k]):06d}.png"), cv2.IMREAD_GRAYSCALE) > 127

    only_f = lambda k: sam("02", k) & ~sam("01", k)  # noqa: E731
    mod = _shift_where(r, only_f, 0.10)
    ref_verts = WR.role_verts(REF, r.t_ref)
    m = G.evaluate(mod, [], ref_verts, list(range(len(r.frames))), [])["methods"][f"WT {r.variant}"]
    d = m["dancer"]
    assert d["lead"]["frames"] == 3 and d["follow"]["frames"] == 3
    assert d["lead"]["med_abs_mm"] < 2 and abs(d["follow"]["signed_med_mm"] - 100) < 3
    assert abs(d["follow"]["med_abs_mm_pxdiff"] - 100) < 3 and d["lead"]["med_abs_mm_pxdiff"] < 2
    assert abs(m["gap"]["signed_med_mm"] - 100) < 3


@needs_fake
def test_flyer_gaps_and_common_pixels(fake_sub):
    """Real WT: every alpha pixel has all 6 layers (alpha = validity) and the per-layer edge-flyer filter then drops some,
    which can leave a deeper layer under a dropped layer 0. Such pixels are not evaluated (coverage < 1, no crash), the
    repeats keep the hidden surfaces, and the common-pixel row scores a mesh baseline on exactly WT's pixels."""
    r = _scaled_repeating(fake_sub, 1.0)
    rng = np.random.default_rng(1)
    m = r.mask.copy()
    drop0 = rng.random(m[:, 0].shape) < 0.10
    drop1 = rng.random(m[:, 1].shape) < 0.10
    n, l, v, u = r.pixel_uv()
    gone = ((l == 0) & drop0[n, v, u]) | ((l == 1) & drop1[n, v, u])
    m[:, 0] &= ~drop0
    m[:, 1] &= ~drop1
    r = dataclasses.replace(r, mask=m, xyz=r.xyz[~gone])
    assert (m[:, 2] & ~m[:, 0]).any()                                    # deeper layers valid under a dropped layer 0
    bl, _ = G.load_baselines("A", r.t_ref, ("3db_w05",))
    ref_verts = WR.role_verts(REF, r.t_ref)
    res = G.evaluate(r, bl, ref_verts, [0, 2], [])["methods"]
    w, b = res[f"WT {r.variant}"], res["fitB_3db_w05"]
    assert 0.85 < w["coverage"] < 0.95 and b["coverage"] > w["coverage"]
    assert w["layer0"]["med_mm"] < 2 and w["hidden1"]["depth_med_mm"] < 3 and w["hidden1"]["frac_with_layer"] > 0.95
    assert w["layer0_common"]["px"] == b["layer0_common"]["px"] <= w["px"] < b["px"]
    assert w["layer0_common"]["med_mm"] < 2 and b["layer0_common"]["med_mm"] > 10
