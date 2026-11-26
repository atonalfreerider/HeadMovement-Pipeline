"""SAM 3.1 backend of dancers_sam (dancecap.dancers_sam31) without sam3 or a GPU: backend selection and dispatch, the
backend-aware SAM cache, and the re-anchoring control flow of dancers_sam31.propagate against a fake multiplex tracker that
records the calls the real one gets (sam3 @ 7f473cf API: init_state / add_new_points / add_new_masks(reconditioning) /
propagate_in_video_preflight / propagate_in_video)."""
import numpy as np
import pytest
import torch

from dancecap import dancers, dancers_sam
from dancecap import dancers_sam31 as S

H, W = 40, 60          # native = working resolution (long edge < 1280)
LEAD_BOX = np.array([5.0, 5.0, 25.0, 35.0])
FOLLOW_BOX = np.array([35.0, 5.0, 55.0, 35.0])


def box_mask(b, h=H, w=W):
    m = np.zeros((h, w), bool)
    x0, y0, x1, y1 = (int(round(v)) for v in b)
    m[y0:y1, x0:x1] = True
    return m


class FakeTracker:
    """Multiplex tracker stand-in: masks prompted on a frame stay until the next prompt in the propagation direction;
    forward past `swap_at` the two objects come out swapped (a drift) unless a prompt at or after swap_at is nearer."""
    image_size = 32

    def __init__(self, swap_at=None):
        self.swap_at = swap_at
        self.calls = []
        self.model = type("M", (), {k: None for k in S.MODEL_FLAGS})()

    def init_state(self, video_height, video_width, num_frames, offload_state_to_cpu=False):
        self.calls.append(("init_state", video_height, video_width, num_frames, offload_state_to_cpu))
        return {"device": torch.device("cpu"), "output_dict": {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                "cond": {}, "obj_ids": [1, 2], "hw": (video_height, video_width), "obj_id_to_idx": {1: 0, 2: 1},
                "temp_output_dict_per_obj": {i: {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}} for i in (0, 1)}}

    def add_new_points(self, st, frame_idx, obj_id, points, labels, clear_old_points, rel_coordinates):
        assert labels.tolist() == [2, 3] and rel_coordinates
        h, w = st["hw"]
        p = points.numpy() * np.array([w, h])
        logits = torch.where(torch.from_numpy(box_mask(p.reshape(-1), h, w)), 10.0, -10.0)[None, None]
        self.calls.append(("add_new_points", frame_idx, obj_id))
        return frame_idx, [obj_id], None, logits

    def add_new_masks(self, st, frame_idx, obj_ids, masks, reconditioning=False):
        """As sam3 @ 7f473cf: +-NO_OBJ_SCORE video-res temp outputs, each new object carved by the OTHER new objects'
        masks (Step 3, exclude_self_masks), stored under cond_frame_outputs (add_all_frames_to_correct_as_cond)."""
        assert masks.dtype == torch.bool and masks.shape[0] == len(obj_ids)
        for i, oid in enumerate(obj_ids):
            others = torch.cat([masks[:i], masks[i + 1:]]).any(0) if len(obj_ids) > 1 else torch.zeros_like(masks[i])
            v = torch.where(masks[i], -S.NO_OBJ_SCORE, S.NO_OBJ_SCORE)
            v = torch.where(others, S.NO_OBJ_SCORE, v)
            st["temp_output_dict_per_obj"][st["obj_id_to_idx"][oid]]["cond_frame_outputs"][frame_idx] = {
                "pred_masks_video_res": v[None, None].float()}
        st["output_dict"]["non_cond_frame_outputs"].pop(frame_idx, None)
        self.calls.append(("add_new_masks", frame_idx, tuple(obj_ids), reconditioning))

    def propagate_in_video_preflight(self, st, run_mem_encoder=True):
        """Consolidate the temp outputs into the conditioning memory (what the tracker propagates from)."""
        self.calls.append(("preflight", run_mem_encoder))
        temp = st["temp_output_dict_per_obj"]
        frames = set(temp[0]["cond_frame_outputs"]) | set(temp[1]["cond_frame_outputs"])
        for f in frames:
            st["cond"][f] = np.stack([temp[i]["cond_frame_outputs"][f]["pred_masks_video_res"][0, 0].numpy() > 0
                                      for i in (0, 1)])
            self.soft = getattr(self, "soft", {})
            self.soft[f] = [temp[i]["cond_frame_outputs"][f]["pred_masks_video_res"][0, 0].numpy().copy() for i in (0, 1)]
        for i in (0, 1):
            temp[i]["cond_frame_outputs"].clear()

    def propagate_in_video(self, st, start_frame_idx, max_frame_num_to_track, reverse, tqdm_disable=False):
        n = max_frame_num_to_track
        order = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, n)
        self.calls.append(("propagate", start_frame_idx, reverse))
        for fi in order:
            src = [c for c in st["cond"] if (c >= fi if reverse else c <= fi)] or list(st["cond"])
            c = min(src, key=lambda c: abs(c - fi))
            m = st["cond"][c]
            if not reverse and self.swap_at is not None and fi >= self.swap_at and c < self.swap_at:
                m = m[::-1]
            st["output_dict"]["non_cond_frame_outputs"][fi] = {"pred_masks": torch.zeros(1)}
            logits = torch.where(torch.from_numpy(np.ascontiguousarray(m)), 8.0, -8.0)[:, None].float()
            yield fi, [2, 1][::-1], None, logits, torch.zeros(2, 1)


def make_pred(tracker):
    p = S.Sam31Predictor.__new__(S.Sam31Predictor)
    p.tracker, p.model, p.offload_state, p.log = tracker, tracker.model, True, lambda m: None
    p.dancecap_overrides = S.apply_flags(tracker.model)
    return p


def swap_check(frames_checked):
    """The production check's shape: re-anchor (both boxes) where the lead mask sits in the follow's box."""
    def check(fi, probs):
        frames_checked.append(fi)
        lead = probs[0] > 127
        if lead[:, 40:].sum() > lead[:, :30].sum():
            return {1: LEAD_BOX, 2: FOLLOW_BOX}
        return None
    return check


def test_backend_name_and_dispatch(monkeypatch):
    monkeypatch.delenv("DANCECAP_SAM_BACKEND", raising=False)
    assert dancers_sam.backend_name() == "sam21" == dancers_sam.DEFAULT_BACKEND
    monkeypatch.setenv("DANCECAP_SAM_BACKEND", "SAM3.1")
    assert dancers_sam.backend_name() == "sam31"
    assert dancers_sam.backend_name("sam2.1") == "sam21"
    with pytest.raises(ValueError):
        dancers_sam.backend_name("sam4")

    class P:
        dancecap_backend = "sam31"

        def propagate(self, *a, **k):
            return {"got": (a, k)}
    r = dancers_sam.propagate(P(), ["f"], (W, H), 3, {1: LEAD_BOX}, check=None, min_gap=5)
    assert r["got"][0][2] == 3 and r["got"][1]["min_gap"] == 5
    assert dancers_sam.predictor_backend(object()) == "sam21"


def test_sam2_checkpoint_env(monkeypatch, tmp_path):
    monkeypatch.delenv("DANCECAP_SAM2_CKPT", raising=False)
    assert dancers_sam.checkpoint() == dancers_sam.CHECKPOINT
    ck = tmp_path / "x.pt"
    monkeypatch.setenv("DANCECAP_SAM2_CKPT", str(ck))
    assert dancers_sam.checkpoint() == dancers_sam.CHECKPOINT      # missing file: the default
    ck.write_bytes(b"0")
    assert dancers_sam.checkpoint() == ck


def test_apply_flags_and_missing_attribute():
    m = type("M", (), {k: None for k in S.MODEL_FLAGS})()
    act = S.apply_flags(m)
    assert m.max_cond_frames_in_attn == 4 and m.clear_non_cond_mem_for_multi_obj is True
    assert m.non_overlap_masks_for_output is False and m.add_all_frames_to_correct_as_cond is True
    assert "clear_non_cond_mem_around_input=True" in act
    with pytest.raises(RuntimeError):
        S.apply_flags(object())


def test_box_points_relative():
    pts, lab = S.box_points(np.array([6.0, 4.0, 30.0, 40.0]), (60, 40))
    assert np.allclose(pts.numpy(), [[0.1, 0.1], [0.5, 1.0]]) and lab.tolist() == [2, 3]


def test_propagate_no_drift_contract(tmp_path):
    files = [tmp_path / f"{i:05d}.jpg" for i in range(30)]
    tr = FakeTracker()
    res = S.propagate(make_pred(tr), files, (W, H), 10, {1: LEAD_BOX, 2: FOLLOW_BOX}, check=None)
    assert res["probs"].shape == (30, 2, H, W) and res["probs"].dtype == np.uint8 and res["done"].all()
    assert res["backend"] == "sam31" and list(res["anchors"]) == [10] and res["work_wh"] == (W, H)
    assert (res["probs"][:, 0] > 127)[:, 5:25, 5:25].all() and not (res["probs"][:, 0] > 127)[:, :, 40:].any()
    # boxes -> masks on scratch states, then ONE initial mask prompt (not reconditioning) + preflight, fwd then bwd
    kinds = [c[0] for c in tr.calls]
    assert kinds.count("add_new_points") == 2 and kinds.count("add_new_masks") == 1
    assert ("add_new_masks", 10, (1, 2), False) in tr.calls
    assert [c for c in tr.calls if c[0] == "propagate"] == [("propagate", 10, False), ("propagate", 10, True)]
    assert res["frame_evals"] == 20 + 11


def test_propagate_reanchors_on_drift(tmp_path):
    files = [tmp_path / f"{i:05d}.jpg" for i in range(40)]
    tr = FakeTracker(swap_at=25)
    checked = []
    res = S.propagate(make_pred(tr), files, (W, H), 5, {1: LEAD_BOX, 2: FOLLOW_BOX}, check=swap_check(checked), min_gap=8)
    assert sorted(res["anchors"]) == [5, 25]
    # the drifted frame is re-prompted with reconditioning (the tracked frame keeps its state), then propagation restarts there
    assert ("add_new_masks", 25, (1, 2), True) in tr.calls
    props = [c for c in tr.calls if c[0] == "propagate"]
    assert props == [("propagate", 5, False), ("propagate", 25, False), ("propagate", 5, True)]
    assert all(c[0] != "preflight" or c[1] is True for c in tr.calls)
    assert sum(c[0] == "preflight" for c in tr.calls) == 2
    lead = res["probs"][:, 0] > 127
    assert lead[:, 5:25, 5:25].all(1).all(1).all(), "every frame ends with the lead in its own box"
    assert not lead[:, :, 40:].any()
    assert all(abs(f - a) >= 8 for f in checked for a in (5,) if f < 25)
    assert res["done"].all()


def test_propagate_partial_reprompt_keeps_other_mask(tmp_path):
    files = [tmp_path / f"{i:05d}.jpg" for i in range(30)]
    tr = FakeTracker()

    def check(fi, probs):
        return {1: LEAD_BOX + np.array([0, 2, 0, 0])} if fi == 20 else None
    res = S.propagate(make_pred(tr), files, (W, H), 0, {1: LEAD_BOX, 2: FOLLOW_BOX}, check=check, min_gap=8)
    assert sorted(res["anchors"]) == [0, 20] and set(res["anchors"][20]) == {1}
    follow = res["probs"][25, 1] > 127
    assert follow[5:35, 35:55].all(), "the follow keeps its tracked mask at a lead-only re-prompt"


def test_sam_cache_backend_guard(tmp_path):
    key = np.array([3.0, 1, 2, 3, 4, 5, 6, 7, 8])
    res = {"probs": np.zeros((2, 2, 4, 4), np.uint8), "anchors": {3: {1: np.ones(4), 2: np.ones(4)}}, "seconds": 1.0,
           "frame_evals": 2, "work_wh": (4, 4), "backend": "sam31"}
    p = tmp_path / "c_sam.npz"
    dancers.save_sam_cache(p, key, res)
    assert dancers.load_sam_cache(p, key, "sam21") is None
    got = dancers.load_sam_cache(p, key, "sam31")
    assert got["backend"] == "sam31" and got["anchors"][3][1].shape == (4,)
    assert dancers.load_sam_cache(p, key)["backend"] == "sam31"       # no backend asked: key only (old behaviour)
    res.pop("backend")
    dancers.save_sam_cache(p, key, res)
    assert dancers.load_sam_cache(p, key, "sam21")["backend"] == "sam21"


def test_prompt_keeps_overlap_in_conditioning_memory(tmp_path):
    """add_new_masks carves the two new objects against each other; the prompt must put the overlap back before preflight
    encodes it (embrace frames are exactly where re-anchors fire), for the anchor and for a re-anchor."""
    files = [tmp_path / f"{i:05d}.jpg" for i in range(30)]
    lead, follow = np.array([5.0, 5.0, 35.0, 35.0]), np.array([25.0, 5.0, 55.0, 35.0])   # overlap x 25..35
    tr = FakeTracker()

    def check(fi, probs):
        return {1: lead, 2: follow} if fi == 20 else None
    res = S.propagate(make_pred(tr), files, (W, H), 5, {1: lead, 2: follow}, check=check, min_gap=8)
    assert sorted(res["anchors"]) == [5, 20]
    both = (res["probs"][:, 0] > 127) & (res["probs"][:, 1] > 127)
    for f in (5, 20):
        assert both[f, 5:35, 25:35].all(), f"frame {f}: the lead/follow overlap was carved out of the memory"
        assert tr.soft[f][0].max() < 100, "box prompts keep the decode's soft logits, not +-NO_OBJ_SCORE"
    # given (binary) anchor masks: +-NO_OBJ_SCORE, overlap kept
    tr = FakeTracker()
    res = S.propagate(make_pred(tr), files, (W, H), 5, {1: lead, 2: follow}, check=None,
                      anchor_masks={1: box_mask(lead), 2: box_mask(follow)})
    assert ((res["probs"][5, 0] > 127) & (res["probs"][5, 1] > 127))[5:35, 25:35].all()
    assert tr.soft[5][0].max() == -S.NO_OBJ_SCORE


def test_restore_prompt_raises_without_temp_output():
    st = {"obj_id_to_idx": {1: 0}, "temp_output_dict_per_obj": {0: {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}}}
    with pytest.raises(RuntimeError):
        S.restore_prompt(st, 3, {1: np.zeros((2, 2), np.float32)})
