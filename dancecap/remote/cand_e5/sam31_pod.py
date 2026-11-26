#!/usr/bin/env python
"""Pod side of E5 arm A2 (dancecap.e5_masks run-sam31): SAM 3.1 Object Multiplex, forward-only propagation from OUR
production masks of the start frame (obj 1 = lead, 2 = follow). Runs in the venv install.sh builds, never in the image
python.

    sam31_pod.py check  [--ckpt <pt>]                            # build the predictor; random weights without --ckpt
    sam31_pod.py run --bundle <dir> --out <dir> [--ckpt <pt>]    # every <bundle>/<win>/ -> <out>/<win>/mask_<i>_0k.png

The API, read at facebookresearch/sam3 @ 7f473cfd983d5eb43040ff608f66bff0d7bdcb53 (not guessed):
  - model_builder.build_sam3_multiplex_video_predictor() -> Sam3MultiplexVideoPredictor; .model is the demo model
    Sam3MultiplexTrackingWithInteractivity (detector + tracker). Its request API (handle_request start_session /
    add_prompt / propagate_in_video) takes text, points and boxes only: add_prompt boxes are DETECTOR exemplar prompts
    (concept boxes, not instance prompts), and handle_request {"type": "add_mask"} raises NotImplementedError for the
    multiplex model ("Only the instance-interactivity model takes a caller mask").
  - MASK prompts exist one level down, on the tracker: demo_model.tracker (Sam3MultiplexPredictorWrapper around
    video_tracking_multiplex_demo.Sam3VideoTrackingMultiplexDemo) has add_new_masks(state, frame_idx, obj_ids, masks
    (N, H, W)), propagate_in_video_preflight(state, run_mem_encoder=True) and propagate_in_video(state,
    start_frame_idx, max_frame_num_to_track, reverse) -> (frame_idx, obj_ids, low_res, video_res_masks, obj_scores).
    This is the "SAM 3 for the SAM 2 video task" route of examples/sam3_for_sam2_video_task_example.ipynb
    (tracker.backbone = detector.backbone), here for the 3.1 multiplex tracker. The builder deletes the tracker's own
    backbone, so it is pointed at the detector's (the tri-neck SAM3VLBackboneTri that also feeds it in the demo flow).
  - The tracker's image-loading init_state (VideoTrackingMultiplexDemo.init_state) calls load_video_frames with
    use_torchcodec / use_cv2 keywords that io_utils.load_video_frames at this commit no longer accepts, and the subclass
    init_state takes no images at all (the demo model feeds cached features). So the state comes from the subclass
    init_state(video_height, video_width, num_frames) and gets state["images"] = lazily read frames, preprocessed as
    io_utils._load_img_as_tensor does (RGB, resized to image_size x image_size = 1008, mean 0.5 / std 0.5);
    _get_image_feature reads state["images"][i] on a cache miss.
  - Precision: the predictor enters bf16 autocast itself (Ada / Hopper: native). use_fa3=False (FlashAttention 3 is
    Hopper-only; a 4090 is Ada).
Integrity (a failure = "not run correctly"): the start frame's output equals the prompts (IoU >= 0.95 each), both
objects present in the output on every frame, frame count = the bundle's. Writes <out>/<win>/run.json and <out>/run.json.
Never prints a token: the checkpoint is fetched with HF_TOKEN from the environment (huggingface_hub reads it).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("E5_ROOT", "/workspace/e5"))
SAM3_COMMIT = os.environ.get("SAM3_COMMIT", "7f473cfd983d5eb43040ff608f66bff0d7bdcb53")
HF_REPO, HF_FILE = "facebook/sam3.1", "sam3.1_multiplex.pt"
PROMPT_IOU_MIN = 0.95


def log(msg: str) -> None:
    print(f"[sam31_pod {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class LazyFrames:
    """state["images"]: (3, S, S) float tensors read on demand, as sam3.model.io_utils._load_img_as_tensor + the
    mean/std normalisation of load_video_frames_from_image_folder."""

    def __init__(self, files: list[Path], size: int, device):
        self.files, self.size, self.device, self.cache = files, size, device, {}

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        import torch
        from PIL import Image
        i = int(i)
        if i not in self.cache:
            img = Image.open(self.files[i]).convert("RGB").resize((self.size, self.size))
            t = torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1)
            self.cache = {i: ((t - 0.5) / 0.5)}
        return self.cache[i]


def bpe_path() -> str:
    """sam3's BPE vocab, located from model_builder's own file: the builders' pkg_resources.resource_filename("sam3", ...)
    returns None on the pod (sam3 resolves as a namespace package there: the clone at $E5_ROOT/sam3 sits next to this
    script on sys.path), which crashed the first SAM 3.1 run with a TypeError."""
    import sam3.model_builder as mb
    p = Path(mb.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    if not p.is_file():
        raise FileNotFoundError(f"sam3 BPE vocab not found at {p}")
    return str(p)


def build(ckpt: str | None):
    """-> (tracker wrapper, demo model). ckpt None and no HF access = random weights (the API check only)."""
    from sam3.model_builder import build_sam3_multiplex_video_predictor
    if ckpt is None and os.environ.get("E5_RANDOM_WEIGHTS") != "1":
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download(HF_REPO, HF_FILE)
        log(f"checkpoint {HF_REPO}/{HF_FILE}: {Path(ckpt).stat().st_size / 1e6:.0f} MB")
    pred = build_sam3_multiplex_video_predictor(checkpoint_path=ckpt, bpe_path=bpe_path(), use_fa3=False, compile=False,
                                                async_loading_frames=False) if ckpt else _build_random()
    if os.environ.get("E5_SDPA_ANY") == "1":
        # local API check on a pre-Ampere card only (2080 Ti): decoder.functional_attention forces the FLASH SDPA
        # backend, which needs sm80+; any backend then. Never set on the pod (a 4090 runs the stock flash path).
        import contextlib

        import sam3.model.decoder as dec
        dec.sdpa_kernel = lambda *a, **k: contextlib.nullcontext()
    demo = pred.model if hasattr(pred, "model") else pred
    tracker = demo.tracker
    tracker.model.backbone = demo.detector.backbone
    patch_image_feature(tracker.model)
    return tracker, demo


def patch_image_feature(model) -> None:
    """VideoTrackingMultiplexDemo._get_image_feature at 7f473cf asks forward_image for need_sam3_out=True; the tri
    backbone then puts the detector's features at the TOP level of backbone_out (vision_features: a tensor), and
    VideoTrackingDynamicMultiplex.forward_image's clone loop over backbone_out's keys fails on it ("too many indices
    for tensor of dimension 4"). The tracker only reads the "interactive" and "sam2_backbone_out" necks
    (_prepare_backbone_features), so this per-instance copy of the method differs in need_sam3_out=False only."""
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


def _build_random():
    """The same builder without a checkpoint (it would download one): API check with random weights."""
    import sam3.model_builder as mb
    orig = mb.download_ckpt_from_hf
    mb.download_ckpt_from_hf = lambda version="sam3": None
    try:
        return mb.build_sam3_multiplex_video_predictor(checkpoint_path=None, bpe_path=bpe_path(), use_fa3=False, compile=False,
                                                       async_loading_frames=False)
    finally:
        mb.download_ckpt_from_hf = orig


def track(tracker, frames: list[Path], prompts: dict[int, np.ndarray], H: int, W: int, on_frame) -> dict:
    """Mask prompts on frame 0, forward propagation over every frame. on_frame(idx, {obj_id: bool (H, W)})."""
    import torch
    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = tracker.init_state(video_height=H, video_width=W, num_frames=len(frames))
        st["images"] = LazyFrames(frames, int(tracker.image_size), st["device"])
        ids = sorted(prompts)
        masks = torch.from_numpy(np.stack([prompts[o] for o in ids])).bool()
        tracker.add_new_masks(st, frame_idx=0, obj_ids=ids, masks=masks)
        tracker.propagate_in_video_preflight(st, run_mem_encoder=True)
        n, present = 0, []
        for fi, obj_ids, _low, video_res, scores in tracker.propagate_in_video(
                st, start_frame_idx=0, max_frame_num_to_track=len(frames), reverse=False, tqdm_disable=True):
            ol = list(obj_ids)
            out = {o: (video_res[ol.index(o), 0] > 0).cpu().numpy() if o in ol else np.zeros((H, W), bool) for o in ids}
            present.append(all(o in ol for o in ids))
            on_frame(int(fi), out)
            n += 1
            if n % 50 == 0:
                log(f"  {n}/{len(frames)} frames, {(time.time() - t0) / n:.3f} s/frame")
    return {"frames": n, "seconds": round(time.time() - t0, 1), "all_present": bool(all(present))}


def iou(a, b) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def run_window(tracker, wdir: Path, out: Path) -> dict:
    from PIL import Image
    meta = json.loads((wdir / "meta.json").read_text())
    frames = sorted((wdir / "frames").glob("*.jpg"))
    gidx = meta["frames"]
    if len(frames) != len(gidx):
        raise RuntimeError(f"{wdir.name}: {len(frames)} jpgs vs {len(gidx)} frames in meta.json")
    W, H = Image.open(frames[0]).size
    prompts = {int(o): np.asarray(Image.open(wdir / "prompts" / f"obj_{int(o):02d}.png").convert("L")) > 127
               for o in meta["obj_ids"].values()}
    out.mkdir(parents=True, exist_ok=True)
    first: dict = {}

    def on_frame(fi, masks):
        if fi == 0:
            first.update(masks)
        for o, m in masks.items():
            Image.fromarray(m.astype(np.uint8) * 255).save(out / f"mask_{gidx[fi]:04d}_{o:02d}.png")
    r = track(tracker, frames, prompts, H, W, on_frame)
    r["prompt_iou"] = {str(o): round(iou(first.get(o, np.zeros_like(p)), p), 4) for o, p in prompts.items()}
    r["ok"] = bool(r["frames"] == len(frames) and r["all_present"]
                   and min(r["prompt_iou"].values()) >= PROMPT_IOU_MIN)
    r.update({"start": meta["start"], "wh": [W, H], "prompt": "masks (tracker.add_new_masks), forward only"})
    (out / "run.json").write_text(json.dumps(r, indent=1))
    log(f"{wdir.name}: {r['frames']} frames in {r['seconds']} s, prompt IoU {r['prompt_iou']}, "
        f"{'OK' if r['ok'] else 'NOT OK'}")
    return r


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("--ckpt")
    p.add_argument("--frames", help="a directory of jpgs + one prompt png per object (optional smoke)")
    p = sub.add_parser("run")
    p.add_argument("--bundle", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt")
    p.add_argument("--only", help="comma-separated windows")
    a = ap.parse_args(argv)
    import torch
    t0 = time.time()
    tracker, _ = build(a.ckpt)
    log(f"predictor built in {time.time() - t0:.0f} s on {torch.cuda.get_device_name(0)}; tracker "
        f"{type(tracker.model).__name__}, image_size {tracker.image_size}")
    if a.cmd == "check":
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"schema": "dancecap.e5_sam31/1", "sam3_commit": SAM3_COMMIT, "checkpoint": f"{HF_REPO}/{HF_FILE}",
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "windows": {}}
    wins = sorted(p for p in Path(a.bundle).iterdir() if (p / "meta.json").exists())
    if a.only:
        wins = [w for w in wins if w.name in a.only.split(",")]
    for w in wins:
        try:
            rep["windows"][w.name] = run_window(tracker, w, out / w.name)
        except Exception as e:  # noqa: BLE001 - recorded; the other window still runs
            rep["windows"][w.name] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}
            log(f"{w.name}: FAILED {type(e).__name__}: {str(e)[:400]}")
        torch.cuda.empty_cache()
    rep["ok"] = bool(rep["windows"]) and all(v.get("ok") for v in rep["windows"].values())
    (out / "run.json").write_text(json.dumps(rep, indent=1))
    if not rep["ok"]:
        sys.exit(3)


if __name__ == "__main__":
    main()
