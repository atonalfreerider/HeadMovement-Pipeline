"""SAM 3.1 Object Multiplex backend of dancers_sam: the same propagate() contract as the SAM 2.1 path, re-anchoring included.

Selected with dancers_sam.build_predictor(backend="sam31") / DANCECAP_SAM_BACKEND=sam31 / `--sam-backend sam31`; SAM 2.1 stays
the default and the fallback until the owner decides. Runs only in the SAM pod venv (remote/sam_env/install.sh: python 3.12,
torch 2.10, facebookresearch/sam3 @ SAM3_COMMIT) on an Ampere or newer GPU: the multiplex decoder forces the FLASH SDPA backend
(sm80+) and the model does not fit the 11 GB 2080 Ti (DANCECAP_SAM31_ANY_GPU=1 skips the check, for API tests only).

The API, read at facebookresearch/sam3 @ 7f473cfd983d5eb43040ff608f66bff0d7bdcb53 (not guessed):
  - model_builder.build_sam3_multiplex_video_predictor().model.tracker = Sam3MultiplexPredictorWrapper around
    video_tracking_multiplex_demo.Sam3VideoTrackingMultiplexDemo; the builder deletes the tracker's backbone, so it is pointed
    at the detector's tri-neck backbone (the "SAM 3 for the SAM 2 video task" route; E5 / remote/cand_e5/sam31_pod.py).
  - init_state(video_height, video_width, num_frames, offload_state_to_cpu) takes no images: state["images"] = Frames
    (io_utils._load_img_as_tensor + mean/std 0.5 at image_size 1008), read by _get_image_feature on a cache miss.
    _get_image_feature is patched per instance to need_sam3_out=False (E5: the tri-backbone's top-level detector features
    break VideoTrackingDynamicMultiplex.forward_image's clone loop).
  - BOX prompts -> masks: add_new_points(points = the box corners, labels 2 / 3 = SAM's box encoding; prompt_encoder.py
    embeds labels 2 and 3 as box corners) on a SCRATCH one-object state: a new object on a new multiplex state is the plain
    interactive decode of that frame (track_step, is_init_cond_frame=True). The tracker itself only ever gets masks.
  - initial prompt: add_new_masks(state, anchor, [1, 2], masks) on the fresh state (an initial conditioning frame).
  - re-anchor at an already tracked frame f: add_new_masks(..., reconditioning=True), the path Sam3MultiplexBase
    ._recondition_masklets uses to overwrite tracked objects with detector masks: the masks are encoded as output
    (use_mask_input_as_output_without_sam), merged into f's stored output and the objects marked conditioning. With
    add_all_frames_to_correct_as_cond=True the frame moves to cond_frame_outputs (the SAM 2.1 forget_frame + fresh prompt
    equivalent: no refinement of the old - drifted - logits). propagate_in_video_preflight(run_mem_encoder=True) then
    re-encodes its memory, and propagation restarts from f.
  - drifted memory: clear_non_cond_mem_around_input=True + clear_non_cond_mem_for_multi_obj=True (both objects share one
    multiplex output per frame, so the per-object guard of the stock flag must be lifted): preflight and propagate_in_video
    drop the non-conditioning memories within memory_temporal_stride_for_eval x num_maskmem frames of a prompted frame,
    as ++model.clear_non_cond_mem_around_input does for SAM 2.1.
  - conditioning frames: max_cond_frames_in_attn=4 (the builder's value, set again here explicitly) = SAM 2.1's override.
  - outputs: non_overlap_masks_for_output=False (the multiplex builder leaves the demo class default True; SAM 2.1's predictor
    and the upstream onevision tracker config output overlapping masks, and dancers.run_camera's embrace test reads the overlap).
  - prompted frames: add_new_masks with several objects ALWAYS carves each new object's video-res output with the other new
    objects' masks (Step 3 "exclude_self_masks" -> NO_OBJ_SCORE), whatever non_overlap_masks_for_output says, and writes the
    masks as +-NO_OBJ_SCORE. preflight memory-encodes those temp outputs (_consolidate_temp_output_across_obj), so the
    lead/follow overlap would be told to belong to NEITHER dancer exactly at the (embrace) frames we re-anchor. restore_prompt
    puts each object's own, overlapping logits back into temp_output_dict_per_obj before preflight: the box decode's soft
    logits (what SAM 2.1's add_new_points_or_box encodes), +-NO_OBJ_SCORE for given binary masks, and the current probs as
    logits for an object without a new box.
  - a re-anchored frame stored on the CPU (offload_state_to_cpu) is moved back to the GPU first: recondition_masks_in_existing_state
    index-assigns GPU tensors into it (video_tracking_multiplex._merge).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import progress as _progress

SAM3_COMMIT = "7f473cfd983d5eb43040ff608f66bff0d7bdcb53"
HF_REPO, HF_FILE = "facebook/sam3.1", "sam3.1_multiplex.pt"
MAX_COND_FRAMES = 4
OBJ_IDS = (1, 2)   # = dancers_sam.OBJ_IDS (1 = lead, 2 = follow)
NO_OBJ_SCORE = -1024.0   # sam3.model.video_tracking_multiplex.NO_OBJ_SCORE @ 7f473cf
MODEL_FLAGS = {    # attribute on the tracker model -> value (dancecap_overrides; module docstring says why)
    "max_cond_frames_in_attn": MAX_COND_FRAMES,
    "clear_non_cond_mem_around_input": True,
    "clear_non_cond_mem_for_multi_obj": True,
    "add_all_frames_to_correct_as_cond": True,
    "non_overlap_masks_for_output": False,
}

Boxes = dict[int, np.ndarray]


def checkpoint_path() -> str | None:
    """DANCECAP_SAM31_CKPT (the farm volume's cached copy on a pod), else None = huggingface_hub download (gated: HF_TOKEN)."""
    p = os.environ.get("DANCECAP_SAM31_CKPT")
    return p if p and Path(p).is_file() else None


class Frames:
    """state["images"]: (3, S, S) float tensors read on demand, as sam3.model.io_utils._load_img_as_tensor (PIL RGB,
    torchvision resize to S x S, to_tensor) + the mean/std 0.5 normalisation of load_video_frames_from_image_folder."""

    def __init__(self, files: list[Path], size: int, cache: int = 4):
        self.files, self.size, self.cap = list(files), int(size), cache
        self.cache: dict[int, object] = {}

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        import torchvision.transforms.functional as TF
        from PIL import Image
        i = int(i)
        if i not in self.cache:
            img = TF.to_tensor(TF.resize(Image.open(self.files[i]).convert("RGB"), size=(self.size, self.size)))
            if len(self.cache) >= self.cap:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = (img - 0.5) / 0.5
        return self.cache[i]


def bpe_path() -> str:
    """sam3's BPE vocab next to model_builder.py (pkg_resources returns None when sam3 resolves as a namespace package)."""
    import sam3.model_builder as mb
    p = Path(mb.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    if not p.is_file():
        raise FileNotFoundError(f"sam3 BPE vocab not found at {p}")
    return str(p)


def patch_image_feature(model) -> None:
    """VideoTrackingMultiplexDemo._get_image_feature with need_sam3_out=False (see the module docstring); one frame cached."""
    import types

    from sam3.model.data_misc import NestedTensor

    def _get_image_feature(self, inference_state, frame_idx, batch_size):
        image, backbone_out = inference_state["cached_features"].get(frame_idx, (None, None))
        if backbone_out is None:
            image = inference_state["images"][frame_idx].cuda().float().unsqueeze(0)
            backbone_out = self.forward_image(NestedTensor(tensors=image, mask=None), need_sam3_out=False,
                                              need_interactive_out=True, need_propagation_out=True)
            inference_state["cached_features"] = {frame_idx: (image, backbone_out)}
        return image, self._prepare_backbone_features(backbone_out)

    model._get_image_feature = types.MethodType(_get_image_feature, model)


def apply_flags(model, flags: dict = MODEL_FLAGS) -> list[str]:
    """Set MODEL_FLAGS on the tracker model; -> the active ones (name=value). A missing attribute is an API change: raise."""
    active = []
    for k, v in flags.items():
        if not hasattr(model, k):
            raise RuntimeError(f"SAM 3.1 tracker has no attribute {k} (sam3 is not at {SAM3_COMMIT[:7]}?)")
        setattr(model, k, v)
        active.append(f"{k}={v}")
    return active


def check_gpu() -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("SAM 3.1 needs CUDA")
    cc = torch.cuda.get_device_capability(0)
    if cc < (8, 0) and os.environ.get("DANCECAP_SAM31_ANY_GPU") != "1":
        raise RuntimeError(f"SAM 3.1 needs an Ampere or newer GPU (sm80+, FLASH attention); this is sm{cc[0]}{cc[1]} "
                           f"({torch.cuda.get_device_name(0)}): use backend sam21 here")


class Sam31Predictor:
    """What dancers_sam.build_predictor(backend="sam31") returns: the tracker + its propagate(). Not callable on purpose
    (dancers.run_camera treats a callable predictor as a lazy builder)."""
    dancecap_backend = "sam31"

    def __init__(self, tracker, offload_state: bool = True, log: Callable[[str], None] = print):
        self.tracker = tracker
        self.model = getattr(tracker, "model", tracker)
        self.offload_state = offload_state
        self.log = log
        self.dancecap_overrides = apply_flags(self.model)

    @property
    def image_size(self) -> int:
        return int(self.tracker.image_size)

    def propagate(self, files: list[Path], native_wh: tuple[int, int], anchor: int, anchor_boxes: Boxes,
                  check: Callable[[int, np.ndarray], Boxes | None] | None = None, min_gap: int = 8,
                  log: Callable[[str], None] | None = None, anchor_masks: dict[int, np.ndarray] | None = None) -> dict:
        return propagate(self, files, native_wh, anchor, anchor_boxes, check, min_gap, log or self.log, anchor_masks)


def build_predictor(device: str = "cuda", ckpt: str | None = None, offload_state: bool | None = None,
                    log: Callable[[str], None] = print) -> Sam31Predictor:
    from sam3.model_builder import build_sam3_multiplex_video_predictor
    check_gpu()
    ckpt = ckpt or checkpoint_path()
    if ckpt is None:
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download(HF_REPO, HF_FILE)
    t0 = time.time()
    pred = build_sam3_multiplex_video_predictor(checkpoint_path=ckpt, bpe_path=bpe_path(), use_fa3=False, compile=False,
                                                async_loading_frames=False)
    demo = pred.model if hasattr(pred, "model") else pred
    tracker = demo.tracker
    tracker.model.backbone = demo.detector.backbone
    patch_image_feature(tracker.model)
    if offload_state is None:
        offload_state = os.environ.get("DANCECAP_SAM31_OFFLOAD", "1") != "0"
    p = Sam31Predictor(tracker, offload_state=offload_state, log=log)
    log(f"[dancers] SAM 3.1 multiplex built in {time.time() - t0:.0f} s ({Path(ckpt).name}); overrides {p.dancecap_overrides}; "
        f"state offload {offload_state}")
    return p


# ------------------------------------------------------------------------------------------------ propagation


def _to_device(d: dict, device) -> None:
    for k, v in list(d.items()):
        if hasattr(v, "to") and hasattr(v, "device") and str(v.device) != str(device):
            d[k] = v.to(device)


def box_points(box: np.ndarray, native_wh: tuple[int, int]):
    """xyxy native px -> (points (2, 2) relative [0, 1], labels (2,) = 2, 3: SAM's box-corner encoding)."""
    import torch
    w, h = native_wh
    b = np.asarray(box, np.float32)
    pts = torch.tensor([[b[0] / w, b[1] / h], [b[2] / w, b[3] / h]], dtype=torch.float32).clamp_(0, 1)
    return pts, torch.tensor([2, 3], dtype=torch.int32)


def box_masks(tracker, images, work_wh: tuple[int, int], native_wh: tuple[int, int], frame: int,
              boxes: Boxes, offload: bool) -> dict[int, np.ndarray]:
    """{obj: box} -> {obj: float32 logits (h, w) at working res; > 0 = the mask}: each box on its own scratch state (a new
    object on a new multiplex state = the interactive decode of that frame alone)."""
    out = {}
    for oid, b in boxes.items():
        st = tracker.init_state(video_height=work_wh[1], video_width=work_wh[0], num_frames=len(images),
                                offload_state_to_cpu=offload)
        st["images"] = images
        pts, lab = box_points(b, native_wh)
        _, _, _, vr = tracker.add_new_points(st, frame_idx=int(frame), obj_id=1, points=pts, labels=lab,
                                             clear_old_points=True, rel_coordinates=True)
        out[int(oid)] = vr[0, 0].float().cpu().numpy()
    return out


def probs_to_logits(p: np.ndarray) -> np.ndarray:
    """uint8 sigmoid*255 -> float32 logits (clipped: 0 / 255 map to about -/+6.2)."""
    q = np.clip(np.asarray(p, np.float32) / 255.0, 1 / 512, 1 - 1 / 512)
    return np.log(q / (1 - q)).astype(np.float32)


def restore_prompt(st: dict, frame: int, logits: dict[int, np.ndarray]) -> int:
    """Undo add_new_masks' mutual carving of the new objects (module docstring): each object's temp output on `frame` gets
    its own logits back (overlap with the other dancer kept). -> number of objects restored; an object without a temp
    output on that frame (API change) raises, so a silent no-op cannot bring the carving back."""
    import torch
    n = 0
    for oid, lg in logits.items():
        idx = st["obj_id_to_idx"][oid]
        per = st["temp_output_dict_per_obj"][idx]
        out = next((per[k][frame] for k in ("cond_frame_outputs", "non_cond_frame_outputs") if frame in per[k]), None)
        if out is None or "pred_masks_video_res" not in out:
            raise RuntimeError(f"SAM 3.1: no temp output for object {oid} on frame {frame} (sam3 not at {SAM3_COMMIT[:7]}?)")
        ref = out["pred_masks_video_res"]
        t = torch.as_tensor(np.ascontiguousarray(lg), dtype=torch.float32)
        if tuple(t.shape) != tuple(ref.shape[-2:]):
            raise RuntimeError(f"SAM 3.1: prompt logits {tuple(t.shape)} vs video res {tuple(ref.shape[-2:])}")
        out["pred_masks_video_res"] = t.reshape(ref.shape).to(device=ref.device, dtype=ref.dtype)
        n += 1
    return n


def propagate(pred: Sam31Predictor, files: list[Path], native_wh: tuple[int, int], anchor: int, anchor_boxes: Boxes,
              check: Callable[[int, np.ndarray], Boxes | None] | None = None, min_gap: int = 8,
              log: Callable[[str], None] = print, anchor_masks: dict[int, np.ndarray] | None = None) -> dict:
    """dancers_sam.propagate for SAM 3.1: OBJ_IDS through all frames, forward then backward from the anchor; a check(frame,
    probs) that returns boxes re-anchors that frame (boxes -> masks; objects without a new box keep their current mask) and
    restarts propagation there. Returns the SAM 2.1 path's dict: probs (F, 2, h, w) uint8 (sigmoid*255 at working res), done,
    anchors {frame: boxes}, seconds, frame_evals, work_wh (+ backend, mask_anchors = frames prompted with masks)."""
    import cv2
    import torch

    from .dancers_sam import work_size
    tracker = pred.tracker
    work_wh = work_size(*native_wh)
    f = len(files)
    probs = np.zeros((f, 2, work_wh[1], work_wh[0]), np.uint8)
    done = np.zeros(f, bool)
    anchors: dict[int, Boxes] = {}
    t0 = time.time()
    n_inf = n_done = 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        images = Frames(files, pred.image_size)
        st = tracker.init_state(video_height=work_wh[1], video_width=work_wh[0], num_frames=f,
                                offload_state_to_cpu=pred.offload_state)
        st["images"] = images

        def prompt(frame: int, boxes: Boxes, first: bool, given: dict[int, np.ndarray] | None = None) -> None:
            anchors[frame] = {k: np.asarray(v, float) for k, v in boxes.items()}
            if given:   # mask prompts (native res) -> working res, as +-NO_OBJ_SCORE logits (what add_new_masks writes)
                bin_ = {int(o): (cv2.resize(np.asarray(m, np.uint8), work_wh, interpolation=cv2.INTER_NEAREST) > 0
                                 if tuple(np.shape(m)[::-1]) != tuple(work_wh) else np.asarray(m, bool))
                        for o, m in given.items()}
                logits = {o: np.where(m, -NO_OBJ_SCORE, NO_OBJ_SCORE).astype(np.float32) for o, m in bin_.items()}
            else:
                logits = box_masks(tracker, images, work_wh, native_wh, frame, boxes, pred.offload_state)
            for k, oid in enumerate(OBJ_IDS):   # an object without a new box keeps the mask it has now
                if oid not in logits:
                    logits[oid] = probs_to_logits(probs[frame, k])
            masks = torch.from_numpy(np.stack([logits[o] > 0 for o in OBJ_IDS])).bool()
            if first:
                tracker.add_new_masks(st, frame_idx=frame, obj_ids=list(OBJ_IDS), masks=masks)
            else:
                for key in ("cond_frame_outputs", "non_cond_frame_outputs"):
                    out = st["output_dict"][key].get(frame)
                    if out is not None:
                        _to_device(out, st["device"])
                tracker.add_new_masks(st, frame_idx=frame, obj_ids=list(OBJ_IDS), masks=masks, reconditioning=True)
            restore_prompt(st, frame, {o: logits[o] for o in OBJ_IDS})   # before preflight encodes the memory
            tracker.propagate_in_video_preflight(st, run_mem_encoder=True)

        prompt(anchor, anchor_boxes, first=True, given=anchor_masks)
        for reverse in (False, True):
            start = anchor
            while True:
                restarted = False
                for fi, obj_ids, _low, video_res, _scores in tracker.propagate_in_video(
                        st, start_frame_idx=start, max_frame_num_to_track=f, reverse=reverse, tqdm_disable=True):
                    fi = int(fi)
                    n_inf += 1
                    ol = list(obj_ids)
                    order = [ol.index(o) for o in OBJ_IDS]
                    p = torch.sigmoid(video_res[order, 0].float()).mul_(255).to(torch.uint8).cpu().numpy()
                    probs[fi] = p
                    n_done += not done[fi]
                    done[fi] = True
                    _progress.tick("sam", n_done, f, "frames")
                    if check is None or fi in anchors or min(abs(fi - a) for a in anchors) < min_gap:
                        continue
                    if reverse and fi == 0:
                        continue
                    new = check(fi, p)
                    if new:
                        log(f"[dancers]   re-anchor frame {fi} ({'bwd' if reverse else 'fwd'}) objs {sorted(new)} (SAM 3.1)")
                        prompt(fi, new, first=False)
                        start, restarted = fi, True
                        break
                if not restarted:
                    break
    dt = time.time() - t0
    return {"probs": probs, "done": done, "anchors": anchors, "seconds": dt, "frame_evals": n_inf, "work_wh": work_wh,
            "backend": "sam31"}
