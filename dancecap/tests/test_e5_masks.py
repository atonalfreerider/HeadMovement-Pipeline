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
