"""E5 mask metrics on synthetic masks (dancecap.e5_masks): IoU, swap / drop flags, episodes and recovery, summaries,
the pass verdict and the start-frame rule. Pure numpy, no data."""
import numpy as np

from dancecap import e5_masks as E

H, W = 60, 80


def rect(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


LEAD = rect(5, 10, 30, 55)
FOLLOW = rect(45, 10, 70, 55)
VIS = np.stack([LEAD, FOLLOW])
FULL = VIS.copy()


def test_iou_basic():
    assert E.iou(LEAD, LEAD) == 1.0
    assert E.iou(LEAD, FOLLOW) == 0.0
    assert E.iou(np.zeros((H, W), bool), np.zeros((H, W), bool)) == 0.0
    half = rect(5, 10, 30, 33)
    assert abs(E.iou(half, LEAD) - half.sum() / LEAD.sum()) < 1e-9


def test_frame_metrics_good_swap_drop():
    good = E.frame_metrics(VIS.copy(), VIS, FULL)
    assert all(m["iou"] == 1.0 and not m["fail"] and m["visible"] for m in good)
    swapped = E.frame_metrics(VIS[::-1].copy(), VIS, FULL)
    assert all(m["swap"] and not m["drop"] for m in swapped)
    dropped = np.stack([np.zeros((H, W), bool), FOLLOW])
    m = E.frame_metrics(dropped, VIS, FULL)
    assert m[0]["drop"] and not m[0]["swap"] and not m[1]["fail"]


def test_drop_needs_visibility():
    """An empty mask of a dancer hidden behind the partner (< 20 % visible) is not a drop."""
    vis = np.stack([rect(5, 10, 8, 12), FOLLOW])          # lead: a sliver of the full silhouette visible
    m = E.frame_metrics(np.stack([np.zeros((H, W), bool), FOLLOW]), vis, FULL)
    assert m[0]["vis_frac"] < E.VIS_MIN and not m[0]["drop"] and not m[0]["visible"]


def test_tiny_mask_is_drop_and_small_overlap_is_no_swap():
    tiny = rect(5, 10, 6, 11)                               # 1 px << 3 % of the silhouette
    m = E.frame_metrics(np.stack([tiny, FOLLOW]), VIS, FULL)
    assert m[0]["drop"]
    # a mask that misses both dancers but touches the partner a little: IoUs both < SWAP_MIN_IOU -> no swap
    stray = rect(40, 0, 50, 8) | rect(45, 10, 46, 12)
    m = E.frame_metrics(np.stack([stray, FOLLOW]), VIS, FULL)
    assert m[0]["iou_other"] > m[0]["iou"] and m[0]["iou_other"] < E.SWAP_MIN_IOU and not m[0]["swap"]


def test_episodes_and_recovery():
    sw = np.array([0, 1, 1, 0, 0, 0, 0, 0, 0, 0], bool)
    dr = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 1], bool)
    ev = E.episodes(sw, dr)
    assert [(e["start"], e["frames"], e["kind"], e["recovered"]) for e in ev] == [
        (1, 2, "swap", True), (5, 3, "drop", True), (9, 1, "drop", False)]
    # a swap that turns into a drop is ONE event (kind of its first frame)
    ev = E.episodes(np.array([1, 1, 0, 0], bool), np.array([0, 0, 1, 0], bool))
    assert len(ev) == 1 and ev[0]["kind"] == "swap" and ev[0]["frames"] == 3


def _series(kinds):
    """kinds per frame for the lead: 'g' good, 's' swap, 'd' drop; the follow always good."""
    rows = []
    for k in kinds:
        pred = VIS.copy()
        if k == "s":
            pred[0] = FOLLOW
        elif k == "d":
            pred[0] = False
        rows.append(E.frame_metrics(pred, VIS, FULL))
    return rows


def test_summarize_counts():
    s = E.summarize(_series("ggssgggddgg"))
    assert s["swaps"] == 1 and s["drops"] == 1 and s["swaps_plus_drops"] == 2
    assert s["fail_frames"] == 4 and s["mean_recovery_frames"] == 2.0 and s["unrecovered"] == 0
    assert s["per_role"]["follow"]["swaps"] == 0 and s["per_role"]["lead"]["drops"] == 1
    # IoU on visible frames: lead 7 good frames (1.0), 2 swaps (0.0), 2 drops (0.0); follow 11 x 1.0
    assert s["visible_dancer_frames"] == 22 and s["median_iou_visible"] == 1.0
    s2 = E.summarize(_series("ggggsss"))
    assert s2["unrecovered"] == 1 and s2["mean_recovery_frames"] is None


def test_verdict():
    base = E.summarize(_series("gssggddggsgg"))            # 3 events
    better = E.summarize(_series("gsgggggggggg"))           # 1 event
    assert base["swaps_plus_drops"] == 3 and better["swaps_plus_drops"] == 1
    v = E.verdict(better, {"prod": base, "sam21": base})
    assert v["pass"], v
    same = E.verdict(base, {"sam21": base})
    assert not same["pass"]
    # fewer events but a lower IoU on visible frames: fails
    worse_iou = dict(better, median_iou_visible=base["median_iou_visible"] - 0.05)
    assert not E.verdict(worse_iou, {"sam21": base})["pass"]
    # a baseline with zero events can only be matched by zero
    zero = E.summarize(_series("gggg"))
    assert E.verdict(zero, {"sam21": zero})["pass"] and not E.verdict(better, {"sam21": zero})["pass"]


def test_start_frame_rule():
    c = lambda i, biou, ok=True, area=(1000, 1000): {"i": i, "t_ref": 30 + i / 30, "ok_roles": ok, "area": list(area),
                                                    "box_iou": biou, "gap_px": 0.0}
    # the latest separated frame wins
    st = E.start_frame_rule([c(1, 0.0), c(2, 0.3), c(3, 0.01), c(4, 0.4)])
    assert st["i"] == 3
    # an embrace / swap-flagged or half-hidden frame is skipped even when separated
    st = E.start_frame_rule([c(1, 0.0), c(2, 0.3), c(3, 0.0, ok=False), c(4, 0.0, area=(1000, 100))])
    assert st["i"] == 1
    # none separated: the smallest box IoU (latest on ties)
    st = E.start_frame_rule([c(1, 0.3), c(2, 0.2), c(3, 0.2), c(4, 0.5)])
    assert st["i"] == 3 and "smallest" in st["why"]


def test_box_iou_and_grid():
    assert E.box_iou(LEAD, FOLLOW) == 0.0
    assert E.box_iou(LEAD, LEAD) == 1.0
    big = np.zeros((1920, 1080), bool)
    big[100:900, 200:500] = True
    g = E.to_grid(big)
    assert g.shape == (E.SCORE_WH[1], E.SCORE_WH[0]) and abs(g.sum() - big.sum() / 4) < 0.02 * big.sum() / 4


def test_parse_windows():
    w = E.parse_windows("w112=112.7:117.7, w160=160.7:165.1")
    assert w == {"w112": (112.7, 117.7), "w160": (160.7, 165.1)}
    for bad in ("w1=5:4", "w1=1:2,w1=3:4", "w1", ""):
        try:
            E.parse_windows(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_presets_cover_both_takes():
    assert E.PRESETS["larissa_kadu_38"]["windows"] == E.WINDOWS and E.PRESETS["larissa_kadu_38"]["cam"] == E.CAM
    ll = E.PRESETS["lucas_luiza"]
    assert ll["cam"] == "01" and ll["windows"] == {"w112": (112.7, 117.7), "w160": (160.7, 165.1)}


def test_match_times():
    src = np.array([10.0, 10.0345, 10.069, 10.1035])
    got = E.match_times(src, np.array([10.0345, 10.0, 10.1036, 10.05, 9.0]))
    assert got.tolist() == [1, 0, 3, -1, -1]
    # unsorted source rows keep their own indices
    assert E.match_times(src[::-1], np.array([10.0]))[0] == 3
    assert E.match_times(np.array([]), np.array([1.0]))[0] == -1


def test_score_grid_and_custom_wh():
    assert E.score_grid(1080, 1920) == E.SCORE_WH
    assert E.score_grid(720, 1280) == (360, 640)
    m = np.zeros((1280, 720), bool)
    m[100:500, 100:300] = True
    g = E.to_grid(m, (360, 640))
    assert g.shape == (640, 360) and abs(g.sum() - m.sum() / 4) < 0.02 * m.sum() / 4


def test_box_helpers():
    assert E.xyxy_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert abs(E.xyxy_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 50 / 150) < 1e-9
    assert E.box_gap_px((0, 0, 10, 10), (13, 14, 20, 20)) == 5.0
    assert E.box_gap_px((0, 0, 10, 10), (5, 5, 20, 20)) == 0.0


def test_fit_paths():
    assert E.fit_key("smplx") == "smplx"
    assert E.fit_key("lucas_luiza_ll3g2760/smplx_rf2_noslip") == "lucas_luiza_ll3g2760__smplx_rf2_noslip"
    assert E.fit_path("t", "smplx") == E.work("t") / "smplx"
    assert E.fit_path("t", "other/smplx_rf2_noslip") == E.PACKAGE_ROOT / "work" / "other" / "smplx_rf2_noslip"


def test_reanchor_arms_and_baselines():
    assert set(E.REANCHOR_ARMS) <= set(E.ARMS) and set(E.SAM31_ARMS) <= set(E.ARMS)
    assert "sam21r" in E.SAM21_BASELINES and not set(E.SAM31_ARMS) & set(E.SAM21_BASELINES)
    assert all(a in E.ARM_LABEL for a in E.ARMS)


def test_reanchor_candidates_from_teachers(tmp_path, monkeypatch):
    """clean = both present, pair IoU < clean_iou, off the bottom edge; lost = pair IoU < evidence_iou (edge allowed); the
    start frame and frames without both teacher rows are never candidates."""
    t = np.arange(6) * 0.1
    box = np.full((6, 2, 4), np.nan, np.float32)
    row = np.full((6, 2), -1, np.int16)
    apart = [[0, 0, 100, 500], [300, 0, 400, 500]]
    near = [[0, 0, 100, 500], [60, 0, 160, 500]]          # IoU 40 / 160 = 0.25
    edge = [[0, 0, 100, 1000], [300, 0, 400, 1000]]        # y2 = h: at the bottom
    for i, b in ((0, apart), (1, apart), (2, near), (3, edge), (5, [[0, 0, 100, 100], [0, 0, 100, 100]])):
        box[i], row[i] = b, [0, 1]
    p = tmp_path / "teachers_01.npz"
    np.savez(p, t=t, box=box, row=row)
    plan = {"take": "x", "cam": "01", "sources": {"teachers": str(p)}, "windows": {"w": {"start": 0, "end": 5}}}
    monkeypatch.setattr(E, "teachers_path", lambda plan: p)
    monkeypatch.setattr(E, "plan_frames", lambda plan: ([f"{i}.jpg" for i in range(6)], t, t))
    monkeypatch.setattr(E, "frames_size", lambda take, cam: (720, 1000))
    monkeypatch.setattr(E, "PACKAGE_ROOT", tmp_path)
    c = E.reanchor_candidates(plan, "w", {"clean_iou": 0.1, "evidence_iou": 0.3, "reanchor_lost": True})
    assert sorted(c["role_dets"]) == [1]
    assert sorted(c["lost_dets"]) == [2, 3]
    assert c["role_dets"][1]["lead"] == [0, 0, 100, 500]
