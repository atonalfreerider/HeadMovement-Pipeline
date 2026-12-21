r"""Unit tests for dancecap.mono4d.wt_views2d (synthetic images and a fake pose detector: no YOLO, no footage, no network).

    ../.venv/bin/python -m pytest tests/test_wt_views2d.py -q        (from dancecap/)

The fake detector finds solid colour blocks (one per person) and puts 17 COCO keypoints at fixed places in each block,
left-side keypoints at 30 % of the block's width and right-side ones at 70 %, so a left/right swap moves them by more than
the PCK@0.1 threshold.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dancecap.mono4d import gate  # noqa: E402
from dancecap.mono4d import wt_views2d as V  # noqa: E402

H, W = 240, 200
LEAD, FOLLOW, GHOST = (230, 20, 20), (20, 20, 230), (20, 200, 20)
COLOURS = {LEAD: 0.92, FOLLOW: 0.88, GHOST: 0.8}
# (u, v) of the 17 COCO keypoints in a block: 0 nose, odd = left, even = right
KP_UV = [(0.5, 0.06)] + [(0.3 if j % 2 else 0.7, v) for j, v in
                         zip(range(1, 17), (0.05, 0.05, 0.07, 0.07, 0.2, 0.2, 0.35, 0.35, 0.5, 0.5, 0.55, 0.55,
                                            0.75, 0.75, 0.95, 0.95))]
LEAD_BOX, FOLLOW_BOX, GHOST_BOX = (20, 30, 80, 210), (110, 40, 170, 220), (85, 5, 105, 60)


def kp_in_box(b, conf=0.9) -> np.ndarray:
    x0, y0, x1, y1 = b
    return np.array([[x0 + u * (x1 - x0), y0 + v * (y1 - y0), conf] for u, v in KP_UV], float)


def fake_detect(rgb: np.ndarray) -> V.Det:
    boxes, scores, kpts = [], [], []
    for col, sc in COLOURS.items():
        m = np.all(rgb == np.array(col, np.uint8), -1)
        b = V.mask_box(m)
        if b is None:
            continue
        boxes.append(b)
        scores.append(sc)
        kpts.append(kp_in_box(b))
    if not boxes:
        return V.Det.empty()
    return V.Det(np.array(boxes, float), np.array(scores, float), np.array(kpts, float))


class Factory:
    """Counts how often the (expensive) base detector is built and called."""

    def __init__(self):
        self.built = self.calls = 0

    def __call__(self):
        self.built += 1

        def det(rgb):
            self.calls += 1
            return fake_detect(rgb)
        return det


def block(img, b, col):
    x0, y0, x1, y1 = b
    img[y0:y1, x0:x1] = col


def box_mask(b) -> np.ndarray:
    m = np.zeros((H, W), bool)
    x0, y0, x1, y1 = b
    m[y0:y1, x0:x1] = True
    return m


# ------------------------------------------------------------------------------------------------ assignment + scoring


def test_assign_one_to_one_and_confident_first():
    roles = {"lead": [20, 30, 80, 210], "follow": [40, 30, 100, 210]}      # heavily overlapping dancers
    det = V.Det(np.array([[40, 30, 100, 210], [20, 30, 80, 210]], float), np.array([0.9, 0.9]), np.zeros((2, 17, 3)))
    a = V.assign(roles, det)
    assert a["lead"][0] == 1 and a["follow"][0] == 0 and a["lead"][1] == pytest.approx(1.0)
    # a weak duplicate with a slightly better IoU must not take the dancer from the confident detection
    det = V.Det(np.array([[20, 30, 80, 210], [22, 32, 80, 210]], float), np.array([0.28, 0.61]), np.zeros((2, 17, 3)))
    roles = {"lead": [21, 31, 80, 210], "follow": None}
    assert V.assign(roles, det)["lead"][0] == 1
    # a weak detection still serves a role nobody confident matches; far boxes never match
    det = V.Det(np.array([[20, 30, 80, 210], [150, 0, 190, 40]], float), np.array([0.3, 0.9]), np.zeros((2, 17, 3)))
    a = V.assign({"lead": [20, 30, 80, 210], "follow": [100, 100, 140, 200]}, det)
    assert a["lead"][0] == 0 and a["follow"] is None


def test_swap_lr_and_mirror_flag():
    kp = kp_in_box(LEAD_BOX)
    s = V.swap_lr(kp)
    assert np.allclose(s[1], kp[2]) and np.allclose(s[16], kp[15]) and np.allclose(s[0], kp[0])
    real = V.Det(np.array([LEAD_BOX], float), np.array([0.9]), kp[None])
    ren = V.Det(np.array([LEAD_BOX], float), np.array([0.9]), s[None])
    masks = {"lead": box_mask(LEAD_BOX), "follow": None}
    row = V.score_view(real, ren, masks, box_mask(LEAD_BOX).astype(np.uint8) * 255,
                       {"lead": box_mask(LEAD_BOX), "follow": np.zeros((H, W), bool)})
    d = row["dancers"]["lead"]
    assert d["pck_swap"] == 1.0 and d["pck"] < 0.2 and d["mirrored"] is True
    assert row["dancers"]["follow"]["pck"] is None and row["dancers"]["follow"]["why"] == "no real SAM mask"
    assert row["mask_iou"] == 1.0 and row["extra_people"] == 0


def test_score_view_missing_dancer_extra_people_and_iou():
    real = fake_detect(_real_img([LEAD_BOX, FOLLOW_BOX]))
    comp = np.full((H, W, 3), V.GREY, np.uint8)
    block(comp, FOLLOW_BOX, FOLLOW)
    block(comp, GHOST_BOX, GHOST)
    ren = fake_detect(comp)
    alpha = (box_mask(FOLLOW_BOX) | box_mask(GHOST_BOX)).astype(np.uint8) * 255
    masks = {"lead": box_mask(LEAD_BOX), "follow": box_mask(FOLLOW_BOX)}
    row = V.score_view(real, ren, masks, alpha, {"lead": np.zeros((H, W), bool), "follow": box_mask(FOLLOW_BOX)})
    assert row["dancers"]["follow"]["pck"] == 1.0 and row["dancers"]["follow"]["kp_err"] == 0.0
    assert row["dancers"]["lead"]["pck"] == 0.0 and row["dancers"]["lead"]["why"] == "absent in render"
    assert row["extra_people"] == 1 and row["people_render"] == 2
    inter = box_mask(FOLLOW_BOX).sum()
    union = (box_mask(LEAD_BOX) | box_mask(FOLLOW_BOX) | box_mask(GHOST_BOX)).sum()
    assert row["mask_iou"] == pytest.approx(inter / union, abs=1e-3)
    # without a role map the render detections are matched to the real dancers' boxes
    row2 = V.score_view(real, ren, masks, alpha, None)
    assert row2["roles_source"].startswith("real dancer boxes") and row2["dancers"]["follow"]["pck"] == 1.0


def test_render_roles_formats(tmp_path):
    lab = np.zeros((H, W), np.uint8)
    lab[box_mask(LEAD_BOX)] = 1
    lab[box_mask(FOLLOW_BOX)] = 2
    (tmp_path / "a" / "roles").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "a" / "roles" / "v.png"), lab)
    r, note = V.render_roles(tmp_path / "a", "v", (H, W))
    assert note == "roles/ labels" and (r["lead"] == box_mask(LEAD_BOX)).all() and (r["follow"] == box_mask(FOLLOW_BOX)).all()
    rgb = np.zeros((H, W, 3), np.uint8)           # LHM++: RGB weights, R lead, G follow (written as BGR by cv2)
    rgb[box_mask(LEAD_BOX), 0] = 255
    rgb[box_mask(FOLLOW_BOX), 1] = 200
    (tmp_path / "b" / "role").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "b" / "role" / "v.png"), rgb[:, :, ::-1])
    r, note = V.render_roles(tmp_path / "b", "v", (H, W))
    assert note == "role/ RGB weights" and (r["lead"] == box_mask(LEAD_BOX)).all() and (r["follow"] == box_mask(FOLLOW_BOX)).all()
    assert V.render_roles(tmp_path / "b", "v", (H + 1, W))[0] is None
    assert V.render_roles(tmp_path / "c", "v", (H, W)) == (None, "none")


# ------------------------------------------------------------------------------------------------ seen-by, verdict, WT


def test_seen_level_sources():
    view = {"id": "i0_c03", "cam": "03", "seen_by": {"avatar": {"phone_in_bake": True, "frame_in_bake": False},
                                                     "ags": "test_cam (bundle view 218)", "lhmpp": "never seen (held out)"}}
    lh = {"files": {"real": [{"id": "i0_c03", "seen_by_this": {"phone_used": True, "exact_frame_input_for": [],
                                                                "nearest_input_frame_same_phone_s": 0.1}}]}}
    assert V.seen_level("lhmpp_8phone", view, lh)[0] == 1
    lh["files"]["real"][0]["seen_by_this"]["exact_frame_input_for"] = ["follow"]
    assert V.seen_level("lhmpp_8phone", view, lh)[0] == 2
    assert V.seen_level("wt_4dgs", view, {"views": {"i0_c03": {"seen_by_this": {"phone_used": False}}}})[0] == 0
    hyb = {"seen_by": {"real_views": {"i0_c03": {"lead": "phone not an input", "follow": "phone not an input"}}}}
    assert V.seen_level("hybrid_mesh", view, hyb)[0] == 0
    hyb["seen_by"]["real_views"]["i0_c03"]["lead"] = "phone is an input phone, nearest input frame 3 frames away"
    assert V.seen_level("hybrid_mesh", view, hyb)[0] == 1
    assert V.seen_level("avatar", view, None) == (1, "phone in bake (spec)")
    assert V.seen_level("ags_8phone", view, None)[0] == 0
    assert V.seen_level("lhmpp_1phone", view, None)[0] == 0
    assert V.seen_level("mystery", view, None) == (1, "unknown: counted as seen")
    assert V.seen_level("lhmpp_8phone", view, lh, input_cams=["06"])[0] == 0      # explicit wins
    assert V.seen_level("x", {**view, "cam": "06"}, None, input_cams=["06"])[0] == 1


def _row(seen=0, pck=(1.0, 1.0), iou=0.9, extra=0, cam="03"):
    d = {r: {"pck": p, "pck_swap": 0.1, "mirrored": False, "kp_err": 0.02, "iou_real": 0.9, "iou_render": 0.9, "n_kp": 15}
         for r, p in zip(V.ROLES, pck)}
    return {"view": "v", "cam": cam, "status": "scored", "seen": seen, "dancers": d, "mask_iou": iou, "extra_people": extra}


def test_verdict_uses_gate_thresholds_on_held_out_views_only():
    assert {k: gate.GATE[k] for k in V.GATE_KEYS} == {"pck_median": 0.8, "mask_iou_median": 0.6, "extra_people_frac": 0.05}
    rows = [_row() for _ in range(10)] + [_row(seen=1, pck=(0.0, 0.0), iou=0.1, extra=3)]   # the seen view is ignored
    v = V.verdict(rows)
    assert v["pass"] and v["status"] == "PASS" and v["views"] == 10 and v["thresholds"]["pck_median"] == 0.8
    assert not V.verdict([_row(pck=(0.7, 0.75)) for _ in range(5)])["pass"]
    assert not V.verdict([_row(iou=0.55) for _ in range(5)])["pass"]
    v = V.verdict([_row() for _ in range(19)] + [_row(extra=1)])          # exactly 5 % of views: still passes
    assert v["pass"] and v["extra_people_frac"] == 0.05
    v = V.verdict([_row() for _ in range(9)] + [_row(extra=1)])
    assert not v["pass"] and "extra people" in v["why"][0]
    v = V.verdict([_row(seen=1)])
    assert not v["pass"] and v["status"] == "NO HELD-OUT VIEWS"
    excluded = {**_row(), "status": "excluded"}
    assert V.verdict([excluded])["views"] == 0
    g = V.gate_shape([_row(cam="03"), _row(cam="02", extra=1), _row(seen=1, cam="06")])
    assert set(g) == {"h02", "h03"} and g["h02"]["extra_people_frac"] == 1.0 and g["h03"]["pck_0.1"]["median"] == 1.0


def test_wt_frames_and_flags(tmp_path):
    inp, pod = tmp_path / "input", tmp_path / "pod_out_fake"
    (inp / "A").mkdir(parents=True)
    frames = np.arange(840, 850)
    t = 58.0 + (frames - 840) / 30.0
    ok = np.ones(10, bool)
    ok[[5, 6]] = False
    (inp / "A" / "prep.json").write_text(json.dumps({"frames": frames.tolist(), "t_ref": t.tolist(), "ok": ok.tolist()}))
    wt = V.wt_frames(pod, inp)
    assert wt["delivered"] == {} and "does not exist" in wt["notes"][0]
    pod.mkdir()
    np.savez(pod / "wt_A_couple_s42.npz", frames=frames)
    np.savez(pod / "wt_A_lead_s42.npz", frames=frames + 1)
    wt = V.wt_frames(pod, inp)
    assert wt["delivered"] == {"A_couple_s42": "ok", "A_lead_s42": "frames differ from prep.json"}
    assert V.wt_flag(58.0 + 5 / 30 + 0.004, wt) == {"covered": True, "bad_frames": [845, 846]}
    assert V.wt_flag(58.05, wt) == {"covered": True, "bad_frames": []}
    assert V.wt_flag(60.0, wt) == {"covered": False, "bad_frames": []}
    assert V.wt_flag(None, wt)["covered"] is None


# ------------------------------------------------------------------------------------------------ end to end


def _real_img(boxes, cols=(LEAD, FOLLOW)) -> np.ndarray:
    rng = np.random.default_rng(0)
    img = rng.integers(60, 200, (H, W, 3)).astype(np.uint8)    # never one of the person colours
    for b, c in zip(boxes, cols):
        block(img, b, c)
    return img


def _write_render(d: Path, vid: str, boxes: dict, extra=None, roles=True):
    d.mkdir(parents=True, exist_ok=True)
    rgba = np.zeros((H, W, 4), np.uint8)
    lab = np.zeros((H, W), np.uint8)
    for r, b in boxes.items():
        col = LEAD if r == "lead" else FOLLOW
        x0, y0, x1, y1 = b
        rgba[y0:y1, x0:x1, :3] = col[::-1]                       # BGR on disk
        rgba[y0:y1, x0:x1, 3] = 255
        lab[box_mask(b)] = 1 if r == "lead" else 2
    if extra is not None:
        x0, y0, x1, y1 = extra
        rgba[y0:y1, x0:x1, :3] = GHOST[::-1]
        rgba[y0:y1, x0:x1, 3] = 255
    cv2.imwrite(str(d / f"{vid}.png"), rgba)
    if roles:
        (d / "roles").mkdir(exist_ok=True)
        cv2.imwrite(str(d / "roles" / f"{vid}.png"), lab)


@pytest.fixture
def take(tmp_path):
    """A tiny take: 5 real views (frames + SAM masks) in a spec, a WT window whose frame 845 has ok = False."""
    frames_dir, masks_dir = tmp_path / "frames", tmp_path / "masks"
    frames_dir.mkdir()
    masks_dir.mkdir()
    views = []
    for k, (vid, cam, t) in enumerate((("i0_c03", "03", 59.0), ("i0_c06", "06", 59.0), ("i0_c02", "02", 59.0),
                                        ("i1_c03", "03", 59.5), ("i2_c03", "03", 58.0 + 5 / 30))):
        cv2.imwrite(str(frames_dir / f"{vid}.png"), _real_img([LEAD_BOX, FOLLOW_BOX])[:, :, ::-1])
        m = {}
        for r, b in (("lead", LEAD_BOX), ("follow", FOLLOW_BOX)):
            p = masks_dir / f"{vid}_{r}.png"
            cv2.imwrite(str(p), box_mask(b).astype(np.uint8) * 255)
            m[r] = str(p)
        views.append({"id": vid, "cam": cam, "instant": vid[:2], "frame": 100 + k, "t": t, "W": W, "H": H,
                      "file": str(frames_dir / f"{vid}.png"), "masks": m, "ok": True})
    spec = tmp_path / "views_test.json"
    spec.write_text(json.dumps({"schema": "dancecap.mono4d.appearance_compare.spec/1", "real_views": views}))
    inp = tmp_path / "wt_input"
    (inp / "A").mkdir(parents=True)
    fr = np.arange(840, 850)
    (inp / "A" / "prep.json").write_text(json.dumps({"frames": fr.tolist(), "t_ref": (58.0 + (fr - 840) / 30).tolist(),
                                                     "ok": [bool(f != 845) for f in fr]}))
    return tmp_path, spec, inp


def test_run_end_to_end_and_cache(take):
    tmp, spec, inp = take
    root = tmp / "renders"
    m = root / "wt_test"
    both = {"lead": LEAD_BOX, "follow": FOLLOW_BOX}
    _write_render(m, "i0_c03", both)                             # held out, perfect
    _write_render(m, "i0_c06", both)                             # the input phone: seen
    _write_render(m, "i0_c02", both, extra=GHOST_BOX)            # held out, a ghost
    _write_render(m, "i2_c03", both)                             # its instant's WT frame is bad -> excluded
    # i1_c03: no render -> missing
    man = {"files": {"real": [{"id": v, "t": t, "seen_by_this": {"phone_used": v.endswith("c06"), "exact_frame_input_for": []}}
                              for v, t in (("i0_c03", 59.0), ("i0_c06", 59.0), ("i0_c02", 59.0), ("i2_c03", 58.0 + 5 / 30))]}}
    (m / "manifest.json").write_text(json.dumps(man))
    f = Factory()
    out, cache = tmp / "out", tmp / "cache"
    rep = V.run("wt_test", spec, root, out=out, pod_out=tmp / "no_pod", detector=f, cache_dir=cache, wt_input=inp, work=tmp)
    rows = {r["view"]: r for r in rep["views"]}
    assert rows["i0_c03"]["seen"] == 0 and rows["i0_c03"]["dancers"]["lead"]["pck"] == 1.0
    assert rows["i0_c03"]["mask_iou"] == 1.0 and rows["i0_c03"]["extra_people"] == 0
    assert rows["i0_c06"]["seen"] == 1 and rows["i0_c02"]["extra_people"] == 1
    assert rows["i1_c03"]["status"] == "missing render"
    assert rows["i2_c03"]["status"] == "excluded" and "845" in rows["i2_c03"]["excluded"]
    v = rep["verdict"]
    assert v["views"] == 2 and v["pck_median"] == 1.0 and v["extra_people_frac"] == 0.5 and not v["pass"]
    assert rep["summary"]["all"]["views"] == 3 and rep["counts"]["missing"] == ["i1_c03"]
    for p in ("views2d.json", "views2d.md", "gate_views2d.json", "sheet.jpg"):
        assert (out / p).exists(), p
    assert set(json.loads((out / "gate_views2d.json").read_text())) == {"h02", "h03"}
    assert "FAIL" in (out / "views2d.md").read_text()
    assert f.built == 1 and f.calls == rep["detector"]["cache_misses"] > 0
    # re-run: every detection comes from the cache, the base detector is never built
    f2 = Factory()
    rep2 = V.run("wt_test", spec, root, out=out, pod_out=tmp / "no_pod", detector=f2, cache_dir=cache, wt_input=inp,
                 work=tmp, sheet=False)
    assert f2.built == 0 and rep2["detector"]["cache_misses"] == 0 and rep2["detector"]["cache_hits"] > 0
    assert rep2["verdict"] == v
    # a render posed at another time than the view is excluded (time matched, never the index)
    man["files"]["real"][0]["t"] = 59.010
    (m / "manifest.json").write_text(json.dumps(man))
    rep3 = V.run("wt_test", spec, root, out=out, pod_out=tmp / "no_pod", detector=Factory(), cache_dir=cache,
                 wt_input=inp, work=tmp, sheet=False)
    r3 = {r["view"]: r for r in rep3["views"]}["i0_c03"]
    assert r3["status"] == "excluded" and "ms" in r3["excluded"]


def test_sanity_real_frames_as_render(take):
    tmp, spec, inp = take
    root = V.make_real_renders(spec, root=tmp / "sanity", work=tmp)
    rep = V.run("real_sam", spec, root, out=tmp / "o1", pod_out=tmp / "no_pod", detector=Factory(),
                cache_dir=tmp / "cache", wt_input=tmp / "none", work=tmp, sheet=False)
    s = rep["summary"]["all"]
    assert s["views"] == 5 and s["pck_0.1"]["median"] == 1.0 and s["mask_iou"]["median"] == 1.0 and s["extra_people_frac"] == 0
    assert rep["verdict"]["pass"] and rep["summary"]["held_out"]["views"] == 5
    rep = V.run("real_full", spec, root, out=tmp / "o2", pod_out=tmp / "no_pod", detector=Factory(),
                cache_dir=tmp / "cache", wt_input=tmp / "none", work=tmp, sheet=False)
    s = rep["summary"]["all"]
    assert s["pck_0.1"]["mean"] == 1.0 and s["mask_iou"]["median"] < 0.6 and not rep["verdict"]["pass"]


def test_cli_parses_run(monkeypatch, tmp_path):
    seen = {}

    def fake_run(*a, **k):
        seen["a"], seen["k"] = a, k
        return {"verdict": {"pass": True}}
    monkeypatch.setattr(V, "run", fake_run)
    assert V.main(["run", "--method", "wt_4dgs", "--spec", "views_ext.json", "--renders-root", str(tmp_path),
                   "--input-cams", "06", "--pod-out", str(tmp_path / "pod_out_fake"), "--no-sheet"]) == 0
    a, k = seen["a"], seen["k"]
    assert a[0] == "wt_4dgs" and a[1] == "views_ext.json" and a[2] == tmp_path and a[5] == ["06"]
    assert a[6] == tmp_path / "pod_out_fake" and k["sheet"] is False


# ------------------------------------------------------------------------------------------------ adversarial (review)


def test_mask_box_ignores_specks_keeps_body_parts():
    m = box_mask(LEAD_BOX)
    m[200, 190] = True                                   # a 1-px splat flyer far from the body
    assert V.mask_box(m) == list(LEAD_BOX)
    assert V.mask_box(m, speck_frac=0) == [20, 30, 191, 210]
    arm = m.copy()
    arm[100:110, 120:160] = True                         # a detached forearm (400 px, ~3.5 %): part of the dancer
    assert V.mask_box(arm) == [20, 30, 160, 210]
    only = np.zeros((H, W), bool)
    only[5:7, 5:7] = True                                # nothing but specks: the biggest one still gives a box
    assert V.mask_box(only) == [5, 5, 7, 7]


def test_speck_in_render_role_map_does_not_lose_the_dancer():
    """A flyer labelled 'lead' 110 px from the lead stretched the raw role box so far that the lead's own detection fell
    below ASSIGN_MIN_IOU: the lead scored PCK 0 and its detection counted as an extra person (a false FAIL)."""
    real = fake_detect(_real_img([LEAD_BOX, FOLLOW_BOX]))
    comp = np.full((H, W, 3), V.GREY, np.uint8)
    block(comp, LEAD_BOX, LEAD)
    block(comp, FOLLOW_BOX, FOLLOW)
    ren = fake_detect(comp)
    roles = {"lead": box_mask(LEAD_BOX), "follow": box_mask(FOLLOW_BOX)}
    roles["lead"][235:237, 195:197] = True               # 4 px, bottom-right corner
    alpha = (box_mask(LEAD_BOX) | box_mask(FOLLOW_BOX)).astype(np.uint8) * 255
    masks = {"lead": box_mask(LEAD_BOX), "follow": box_mask(FOLLOW_BOX)}
    raw = [20, 30, 197, 237]
    assert V.holdout.box_iou(np.array(raw, float), np.array(LEAD_BOX, float)) < V.ASSIGN_MIN_IOU   # the old failure
    row = V.score_view(real, ren, masks, alpha, roles)
    assert row["dancers"]["lead"]["pck"] == 1.0 and row["extra_people"] == 0


def test_level_text_input_phone_not_input_crop_is_seen():
    assert V._level_from_text("input phone, not an input crop") == 1          # views.json lhmpp text for phone 06
    assert V._level_from_text("input phone, this frame is an input crop (lead:w8)") == 2
    assert V._level_from_text("phone not an input") == 0 and V._level_from_text("never seen (held out)") == 0
    v06 = {"id": "i0_c06", "cam": "06", "seen_by": {"lhmpp": "input phone, not an input crop"}}
    assert V.seen_level("lhmpp_1phone", v06, None)[0] == 1
    v03 = {"id": "i0_c03", "cam": "03", "seen_by": {"lhmpp": "never seen (held out)", "ags": "test_cam (bundle view 1)"}}
    assert V.seen_level("lhmpp_8phone", v03, None)[0] == 1                      # 8-phone LHM++ saw every phone
    assert V.seen_level("lhmpp_1phone", v03, None)[0] == 0
    assert V.seen_level("ags_8phone", v03, None)[0] == 0                        # the spec's ags entry IS the 8-phone AGS


def test_render_times_reads_wt_geometry_time():
    man = {"files": {"real": [{"id": "a", "t": 59.0}]}, "views": {"a": {"t": 59.0, "wt_t": 58.9907, "dt_ms": -9.3}}}
    assert V.render_times(man, "a") == (59.0, 58.9907)
    assert V.render_times({"views": {"b": {"t": 1.0, "t_posed": 1.001}}}, "b") == (1.001, None)
    assert V.render_times(None, "a") == (None, None)
    assert V.GEOM_TOL_S == pytest.approx(1 / 60 + 0.005)


def _wt_manifest(views, dt: dict, fake=False):
    files, vv = [], {}
    for v in views:
        files.append({"id": v["id"], "t": v["t"], "cam": v["cam"], "seen_by_this": {
            "phone_used": v["cam"] == "06", "exact_frame_input_for": [], "nearest_input_frame_same_phone_s": None}})
        vv[v["id"]] = {"t": v["t"], "wt_t": round(v["t"] + dt.get(v["id"], 0.0), 6), "dt_ms": 1e3 * dt.get(v["id"], 0.0)}
    return {"fake": fake, "files": {"real": files}, "views": vv}


def test_run_wt_geometry_time_incomplete_and_fake_label(take):
    """wt_4dgs's manifest gives t = the VIEW's time; only views[id].wt_t says which WT frame was rendered. A render of a
    frame 40 ms away (not the nearest) must be excluded (method side), and a held-out view without a usable render
    makes the screen INCOMPLETE, never PASS. A view excluded for everyone (bad WT frame) does not."""
    tmp, spec, inp = take
    views = json.loads(spec.read_text())["real_views"]
    root = tmp / "renders"
    m = root / "wt_4dgs_canon_fake"
    both = {"lead": LEAD_BOX, "follow": FOLLOW_BOX}
    for v in views:
        if v["id"] != "i2_c03":                                    # bad-WT-frame view: no render, excluded for all
            _write_render(m, v["id"], both)
    dt = {"i0_c03": -0.0093, "i0_c02": -0.040}
    (m / "manifest.json").write_text(json.dumps(_wt_manifest(views, dt, fake=True)))
    kw = dict(out=tmp / "o", pod_out=tmp / "pod_out", detector=Factory(), cache_dir=tmp / "c", wt_input=inp, work=tmp,
              sheet=False)
    rep = V.run("wt_4dgs_canon_fake", spec, root, **kw)
    rows = {r["view"]: r for r in rep["views"]}
    assert rows["i0_c03"]["status"] == "scored" and rows["i0_c03"]["dt_geometry_ms"] == pytest.approx(-9.3)
    assert rows["i0_c02"]["status"] == "excluded" and rows["i0_c02"]["excluded_by"] == "method"
    assert "nearest frame" in rows["i0_c02"]["excluded"]
    assert rows["i2_c03"]["status"] == "excluded" and rows["i2_c03"]["excluded_by"] == "view"
    v = rep["verdict"]
    assert v["status"] == "INCOMPLETE" and not v["pass"] and v["unusable_held_out"] == ["i0_c02"]
    assert rep["fake_renders"] and v["fake_renders"]
    md = (tmp / "o" / "views2d.md").read_text()
    assert "FAKE stand-in" in md and "INCOMPLETE" in md
    assert any("FAKE" in n and "real delivery" in n for n in rep["world_tracing"]["notes"])
    # the nearest-frame render everywhere -> the same views pass
    (m / "manifest.json").write_text(json.dumps(_wt_manifest(views, {"i0_c03": -0.0093}, fake=True)))
    rep = V.run("wt_4dgs_canon_fake", spec, root, **kw)
    assert rep["verdict"]["status"] == "PASS" and rep["verdict"]["views"] == 3 and rep["verdict"]["per_phone_pass"]


def test_verdict_pooled_vs_per_phone_gate():
    """Pooled PCK median 0.85 passes; phone 03 alone (0.7) fails gate.decide's per-phone reading. Both are reported;
    the pre-registered pooled rule decides pass."""
    rows = [_row(cam="02") for _ in range(6)] + [_row(cam="03", pck=(0.7, 0.7)) for _ in range(6)]
    v = V.verdict(rows)
    assert v["pass"] and v["pck_median"] == pytest.approx(0.85)
    assert not v["per_phone_pass"] and v["per_phone"]["h02"] == "ok" and "PCK" in v["per_phone"]["h03"][0]
    # gate.decide itself, fed the gate_views2d.json this tool writes, agrees with per_phone
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "result.json").write_text(json.dumps({"kind": "video", "dynamic": True}))
        (d / "views2d.json").write_text(json.dumps(V.gate_shape(rows)))
        g = gate.decide(d)
        assert g["checks"]["held_out_views"]["h02"] == "ok" and g["checks"]["held_out_views"]["h03"] != "ok"


def test_verdict_missing_held_out_render_is_incomplete():
    rows = [_row() for _ in range(5)] + [{"view": "m", "cam": "03", "seen": 0, "status": "missing render"}]
    v = V.verdict(rows)
    assert v["status"] == "INCOMPLETE" and not v["pass"] and v["unusable_held_out"] == ["m"]
    rows[-1] = {"view": "m", "cam": "03", "seen": 1, "status": "missing render"}    # a seen view: irrelevant
    assert V.verdict(rows)["pass"]
    rows[-1] = {"view": "m", "cam": "03", "seen": 0, "status": "excluded", "excluded_by": "view"}
    assert V.verdict(rows)["pass"]
    rows += [_row(pck=(0.1, 0.1)) for _ in range(9)]                                # thresholds fail first: FAIL
    rows.append({"view": "n", "cam": "03", "seen": 0, "status": "missing render"})
    assert V.verdict(rows)["status"] == "FAIL"


def test_default_renders_root_follows_spec():
    assert V.default_renders_root(Path("x/views.json")) == V.compare_dir() / "renders"
    assert V.default_renders_root(Path("x/views_ext.json")) == V.compare_dir() / "renders_ext"
    assert V.default_renders_root(Path("my_spec.json")) == V.compare_dir() / "renders"


def test_level_text_views_ext_strings():
    assert V._level_from_text("frame not in the bundle (training phone, a neighbour frame trained)") == 1
    assert V._level_from_text("train (bundle view 113)") == 2
    assert V._level_from_text("test_time (bundle view 140)") == 1
