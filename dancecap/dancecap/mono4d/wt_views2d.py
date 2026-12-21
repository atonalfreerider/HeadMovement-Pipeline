r"""mono4d views2d screen (2026-12-20): renders at real phones' poses vs those phones' real frames, in 2D, as one tool.

This is the cheap screen of docs/WORLD_TRACING.md section 2.4 (and the views2d step of MONO4D_NOVEL_VIEWS.md section 6):
before a method's generated views may feed a multi-view MAMMA fit, its renders at the held-out phones must agree with
what those phones really filmed. Atlas scored PCK 0.19 here (MONO4D_NOVEL_VIEWS.md 10.2); the bar is gate.GATE.

Input: a render folder of the appearance harness (renders/<method>/<view_id>.png RGBA at the phone's native size,
roles/<view_id>.png 0 / 1 lead / 2 follow - or LHM++'s role/<view_id>.png RGB weights, R lead, G follow - and
manifest.json) plus a view spec of the harness schema (compare/views.json, views_ext.json or any file with a
`real_views` list: id, cam, frame, file, W, H, t, optional masks / ok / seen_by). Nothing here renders.

Decisions (fixed before any World Tracing render existed; thresholds are gate.GATE, never edited here):
    detector     YOLO11x-pose (weights/yolo11x-pose.pt, ultralytics 8.4, GPU when there is one), as atlas_eval scores
                 Atlas's views. Run on the render composited over mid-grey 128 (the harness's GREY and World Tracing's
                 background) and on the real canonical frame (distorted; k1 <= ~7 px at phone 02's corners is ignored,
                 as the harness does). NMS IoU 0.7 is passed explicitly: ultralytics 8.4's predict default (iou=None)
                 lost the lead hugging the follow on phone 06 (i2_c06, i3_c06: a 0.9-confidence box suppressed).
                 Every detection >= 0.25 is cached per image hash (sha1 of the pixels + weights + confidence floor +
                 NMS IoU) in views2d/_yolo_cache/, so a re-run or a second method on the same real frames is
                 cheap and a fully cached run never loads the model.
    roles        real detections -> lead / follow by box IoU with the boxes of the real SAM 2.1 role masks (body + hair,
                 dancers/<cam>/masks/mask_<frame>_<01|02>.png); render detections -> by box IoU with the boxes of the
                 render's own role map. Role boxes ignore specks (8-connected components < 0.2 % of the role's pixels:
                 splat flyers, SAM dust), which otherwise stretch a box by up to 170 px (review fix, mask_box).
                 One-to-one (Hungarian on IoU) among the detections > 0.5 first, then a role left over among the
                 weaker ones (>= 0.25), so a weak duplicate box never takes a dancer from the
                 confident one; a pair needs IoU >= 0.3. A render without a role map falls back to the real dancer's
                 matched box (reported as roles_source).
    PCK@0.1      holdout.pck: render keypoints vs real keypoints of the same dancer, threshold 0.1 x the diagonal of the
                 real dancer's YOLO box, on the keypoints confident (>= 0.35) in the real frame. A dancer detected in
                 the real frame but not in the render scores 0; a dancer YOLO cannot find in the real frame (or with
                 no confident keypoint) is not scored and is listed.
    mirror check PCK again after swapping the render's COCO left / right pairs: a body facing the wrong way (or
                 mirrored) scores far better swapped. Flag: swapped PCK >= PCK + 0.2 and >= 0.5. Reported, not gated
                 (the pre-registration gates PCK, IoU and extra people only).
    extra people render detections with confidence > 0.5 assigned to neither dancer (ghosts, duplicates, a third
                 body). A view "has extra people" when there is at least one.
    mask IoU     render alpha > 0.5 vs the union of the real SAM role masks (holdout.mask_iou).
    held out     the verdict uses only the views the method did NOT see (level 0). Seen level per view, first source
                 that answers: --input-cams (explicit), the manifest's files.real[*].seen_by_this (phone_used /
                 exact_frame_input_for), manifest views[id].seen_by_this, manifest seen_by.real_views[id] (hybrid
                 renders), the spec's real_views[*].seen_by[<avatar|ags|lhmpp>]. Unknown counts as seen (level 1).
                 Levels: 0 held out, 1 phone seen (other frames), 2 this very frame was an input.
    exclusions   a spec view with ok = False; a render posed more than 5 ms from the view's time (manifest t vs spec
                 t; time is matched, never the index); a per-frame render (wt_4dgs: views[id].wt_t, the WT frame its
                 geometry comes from; its manifest t is only the view's time) whose source frame is more than half a
                 30 fps frame + 5 ms (21.7 ms) from the view, i.e. not the nearest frame (views.json: -9.3 ms at every
                 phone-03 view, <= 3.2 ms elsewhere; a view outside the WT window is excluded instead of being scored
                 on the window's edge frame); a render of the wrong size; an instant whose World Tracing input
                 frame (phone 06, any frame within 1/30 s of the view's time in mono4d/worldtracing/input/<win>/
                 prep.json) has ok = False (phone-06 frames 917, 918, 951, 952): that frame's WT points sit on a bad
                 camera, so the instant is excluded for every method alike. --pod-out names the WT delivery (default
                 the real pod_out; pod_out_fake for the stand-ins); its wt_<variant>.npz frames are cross-checked with
                 prep.json and listed in the report. Exclusions are tagged excluded_by "view" (for every method: ok,
                 bad WT frame, no real frame) or "method" (render size, posed / geometry time).
    verdict      on the held-out views: PCK@0.1 median (over view x dancer) >= GATE["pck_median"] (0.8), mask IoU
                 median (over views) >= GATE["mask_iou_median"] (0.6), fraction of views with extra people <=
                 GATE["extra_people_frac"] (0.05). No held-out view scored -> no pass. A held-out view with no render
                 or a method-side exclusion -> INCOMPLETE, never PASS (a half-written render folder must not pass on
                 the views it happens to have). holdout.VERDICT is the fit-level rule (fit A vs fit B) and applies
                 later, to the multi-view fit, not here. Reported next to it, not part of pass: per_phone = gate.
                 decide's own reading of gate_views2d.json (EVERY held-out phone must pass on its own); the two can
                 disagree (fake copy-mode WT: pooled PCK 0.83 passes, phone 03 alone 0.69 fails) - WORLD_TRACING.md
                 2.4 does not say which, so both are printed. Renders made from the fake stand-in (manifest fake /
                 method *_fake) are labelled FAKE in the report, the sheet title, the log and the table.

Outputs (work/<take>/mono4d/compare/views2d/<method>/<spec stem>/):
    views2d.json       per view and dancer: PCK, swapped PCK, mirror flag, error / diagonal, assignment IoUs; per view:
                       mask IoU, extra people, seen level, exclusion; summaries (held out, seen, all, per phone);
                       verdict; provenance (spec, renders, manifest, WT delivery, YOLO cache hits)
    views2d.md         the same as tables
    gate_views2d.json  held-out views per phone in holdout.compare_views' shape ({"h<cam>": {...}}), what gate.decide
                       reads as views2d.json
    sheet[_NN].jpg     contact sheet: per view the real frame with its YOLO skeletons | the render on grey with its
                       skeletons (white dots: the real keypoints), lead orange / follow cyan, extra people red

    python -m dancecap.mono4d.wt_views2d run --method lhmpp_1phone [--spec views.json|views_ext.json]
                                             [--renders-root DIR] [--input-cams 06] [--pod-out DIR] [--take T]
        (--renders-root defaults to compare/renders for views.json and compare/renders_ext for views_ext.json)
    python -m dancecap.mono4d.wt_views2d sanity [--spec views.json]     # the real frames fed as the 'render'
    python -m dancecap.mono4d.wt_views2d table [--spec views.json]      # every scored method side by side
`sanity` writes two render folders under views2d/_sanity_renders/ from the real frames: real_sam (alpha = SAM union,
roles = SAM masks: expect PCK ~1, IoU = 1, no extra people) and real_full (alpha = 1: the composite IS the real frame,
PCK = 1 exactly; IoU = mask area / image area; extra people = whoever else is in the room) and scores both.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..take import PACKAGE_ROOT, WORKSPACE
from . import gate, holdout

SCHEMA = "dancecap.mono4d.wt_views2d/1"
TAKE = "larissa_kadu_38"
ROLES = ("lead", "follow")
PID = {"lead": "01", "follow": "02"}
GREY = 128
WEIGHTS = PACKAGE_ROOT / "weights" / "yolo11x-pose.pt"
DET_CONF = 0.25            # detections cached and eligible as a dancer
NMS_IOU = 0.7              # explicit: ultralytics 8.4's predict default (iou=None) drops a partner overlapping the other
EXTRA_CONF = 0.5           # an unassigned render detection above this is an extra person
ASSIGN_MIN_IOU = 0.3
KP_CONF = 0.35             # = holdout.pck min_conf: keypoints confident in the real frame
PCK_ALPHA = 0.1
MIRROR_GAIN, MIRROR_MIN = 0.2, 0.5
TIME_TOL_S = 0.005
GEOM_TOL_S = 0.5 / 30.0 + TIME_TOL_S   # per-frame geometry (WT 4DGS): the nearest frame of a 30 fps source, + 5 ms
WT_NEAR_S = 1.0 / 30.0     # WT input frames a render at time t can depend on
SPECK_FRAC = 0.002         # role-box components below 0.2 % of the role's pixels are specks (splat flyers, SAM dust)
CACHE_VERSION = "wt_views2d.yolo/2"
GATE_KEYS = ("pck_median", "mask_iou_median", "extra_people_frac")
COCO_LR = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
COCO_EDGES = ((15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9),
              (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6))
COL = {"lead": (0, 140, 255), "follow": (255, 200, 0), "extra": (0, 0, 255), "other": (150, 150, 150)}  # BGR
SHEET_VIEWS, SHEET_COLS, TILE_H = 24, 3, 360
LEVEL_TEXT = {0: "held out", 1: "phone seen", 2: "frame seen"}


def log(msg: str) -> None:
    print(f"[wt_views2d] {msg}", flush=True)


def compare_dir(take: str = TAKE) -> Path:
    return PACKAGE_ROOT / "work" / take / "mono4d" / "compare"


def views2d_dir(take: str = TAKE) -> Path:
    return compare_dir(take) / "views2d"


def _resolve(rel: str | Path) -> Path:
    """A path of a spec / manifest: absolute, relative to dancecap/ (the harness) or to the workspace root."""
    p = Path(rel)
    if p.is_absolute():
        return p
    q = PACKAGE_ROOT / p
    return q if q.exists() or not (WORKSPACE / p).exists() else WORKSPACE / p


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(WORKSPACE.resolve())).replace("\\", "/")
    except ValueError:
        return str(p)


def _f(x, n=3):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


# ------------------------------------------------------------------------------------------------ detection + cache


@dataclass
class Det:
    boxes: np.ndarray      # (n, 4) xyxy px
    scores: np.ndarray     # (n,)
    kpts: np.ndarray       # (n, 17, 3) x, y, conf

    @staticmethod
    def empty() -> "Det":
        return Det(np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 3)))


class Yolo:
    """YOLO11x-pose on an RGB uint8 array (ultralytics takes BGR arrays)."""

    def __init__(self, weights: Path = WEIGHTS, device=None, conf: float = DET_CONF, iou: float = NMS_IOU):
        from ultralytics import YOLO
        import torch
        self.model = YOLO(str(weights))
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self.conf, self.iou = conf, iou

    def __call__(self, rgb: np.ndarray) -> Det:
        r = self.model.predict(np.ascontiguousarray(rgb[..., ::-1]), conf=self.conf, iou=self.iou,
                               verbose=False, device=self.device)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return Det.empty()
        kc = r.keypoints.conf
        kc = kc.cpu().numpy() if kc is not None else np.ones(r.keypoints.xy.shape[:2], np.float32)
        return Det(r.boxes.xyxy.cpu().numpy().astype(np.float64), r.boxes.conf.cpu().numpy().astype(np.float64),
                   np.concatenate([r.keypoints.xy.cpu().numpy(), kc[..., None]], -1).astype(np.float64))


class CachedDetector:
    """Detections per image hash on disk; the base detector (factory) is built only on the first cache miss."""

    def __init__(self, cache_dir: Path, factory: Callable[[], Callable[[np.ndarray], Det]] | None = None,
                 key: str | None = None):
        self.cache_dir = Path(cache_dir)
        self.factory = factory or (lambda: Yolo())
        wsize = WEIGHTS.stat().st_size if WEIGHTS.exists() else 0
        self.key = key or f"{CACHE_VERSION}|{WEIGHTS.name}:{wsize}|conf={DET_CONF}|nms={NMS_IOU}"
        self._base = None
        self.hits = self.misses = 0

    def image_hash(self, rgb: np.ndarray) -> str:
        h = hashlib.sha1(self.key.encode())
        h.update(str(rgb.shape).encode())
        h.update(np.ascontiguousarray(rgb, np.uint8).tobytes())
        return h.hexdigest()

    def __call__(self, rgb: np.ndarray) -> Det:
        p = self.cache_dir / f"{self.image_hash(rgb)}.npz"
        if p.exists():
            try:
                with np.load(p) as z:
                    d = Det(z["boxes"], z["scores"], z["kpts"])
                self.hits += 1
                return d
            except (OSError, KeyError, ValueError):
                pass
        if self._base is None:
            self._base = self.factory()
        d = self._base(rgb)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.stem}.{os.getpid()}.tmp.npz")      # per process: two runs may share the cache
        np.savez(tmp, boxes=d.boxes, scores=d.scores, kpts=d.kpts)
        tmp.replace(p)
        self.misses += 1
        return d


# ------------------------------------------------------------------------------------------------ inputs


def load_spec(spec: str | Path, take: str = TAKE) -> tuple[Path, dict]:
    p = Path(spec)
    if not p.is_absolute() and not p.exists():
        p = compare_dir(take) / p
    d = json.loads(p.read_text())
    if not isinstance(d.get("real_views"), list):
        raise ValueError(f"{p}: no real_views list (not a view spec of the appearance harness schema)")
    return p, d


def real_frame(view: dict, work: Path) -> np.ndarray | None:
    p = _resolve(view["file"]) if view.get("file") else work / "frames" / view["cam"] / f"{int(view['frame']):06d}.jpg"
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return None if im is None else im[:, :, ::-1].copy()


def real_role_masks(view: dict, work: Path, shape: tuple[int, int]) -> dict:
    out = {}
    for r in ROLES:
        rel = (view.get("masks") or {}).get(r)
        p = _resolve(rel) if rel else work / "dancers" / view["cam"] / "masks" / f"mask_{int(view['frame']):04d}_{PID[r]}.png"
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            out[r] = None
            continue
        if m.shape != tuple(shape):
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        out[r] = m > 127
    return out


def load_render(mdir: Path, vid: str) -> tuple[np.ndarray, np.ndarray, str] | None:
    """<vid>.png -> (RGB uint8, alpha uint8, note). A render without alpha counts as opaque (noted)."""
    im = cv2.imread(str(mdir / f"{vid}.png"), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.dtype == np.uint16:
        im = (im // 257).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        return im[:, :, 2::-1].copy(), im[:, :, 3].copy(), ""
    return im[:, :, ::-1].copy(), np.full(im.shape[:2], 255, np.uint8), "no alpha channel: opaque"


def composite(rgb: np.ndarray, alpha: np.ndarray, bg: int = GREY) -> np.ndarray:
    a = alpha.astype(np.float32)[..., None] / 255.0
    return np.clip(rgb.astype(np.float32) * a + bg * (1.0 - a) + 0.5, 0, 255).astype(np.uint8)


def render_roles(mdir: Path, vid: str, shape: tuple[int, int]) -> tuple[dict | None, str]:
    """roles/<vid>.png labels 0 / 1 lead / 2 follow, or role/<vid>.png RGB weights (R lead, G follow; LHM++)."""
    for sub in ("roles", "role"):
        im = cv2.imread(str(mdir / sub / f"{vid}.png"), cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        if im.shape[:2] != tuple(shape):
            return None, f"{sub}/ map of the wrong size"
        if im.ndim == 2:
            return {"lead": im == 1, "follow": im == 2}, f"{sub}/ labels"
        w = im[:, :, 2::-1] if im.shape[2] >= 3 else im
        return {"lead": w[..., 0] > 127, "follow": w[..., 1] > 127}, f"{sub}/ RGB weights"
    return None, "none"


def mask_box(m: np.ndarray | None, speck_frac: float = SPECK_FRAC) -> list | None:
    """[x0, y0, x1, y1) of a mask, ignoring 8-connected components smaller than speck_frac of its pixels.

    A raw min/max box is blown up by one stray pixel: the fake WT 4DGS role maps have 1-5 px splat specks up to 170 px
    from the body (wt_4dgs_canon_fake i2_c02 follow: x1 811 raw vs 638), SAM masks have dust (i4_c03 follow), and real
    WT edge flyers will add more. An inflated role box can drop the render detection below ASSIGN_MIN_IOU, which scores
    the dancer 0 AND counts its detection as an extra person. Detached body parts (an arm across the partner) are
    hundreds of pixels (> 1 %) and stay."""
    if m is None or not m.any():
        return None
    if speck_frac > 0:
        _, _, st, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(m, np.uint8), connectivity=8)
        st = st[1:]
        a = st[:, cv2.CC_STAT_AREA]
        keep = a >= speck_frac * a.sum()
        s = st[keep] if keep.any() else st[a == a.max()]
        return [int(s[:, 0].min()), int(s[:, 1].min()), int((s[:, 0] + s[:, 2]).max()), int((s[:, 1] + s[:, 3]).max())]
    ys, xs = np.nonzero(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


# ------------------------------------------------------------------------------------------------ seen-by + time


def _level_from_text(s: str) -> int:
    s = s.lower()
    # views.json lhmpp "input phone, not an input crop" and views_ext ags "frame not in the bundle (training phone, a
    # neighbour frame trained)": the PHONE was an input, this frame was not
    if "not an input crop" in s or "not in the bundle" in s:
        return 1
    if any(k in s for k in ("never seen", "held out", "not an input", "test_cam")):
        return 0
    if any(k in s for k in ("input crop", "exact", "frame in")) or re.search(r"\btrain\b", s):
        return 2
    return 1


def _level_seen_by_this(s: dict) -> tuple[int, str]:
    if s.get("exact_frame_input_for"):
        return 2, "input frame (" + "/".join(s["exact_frame_input_for"]) + ")"
    if s.get("phone_used"):
        d = s.get("nearest_input_frame_same_phone_s")
        return 1, "phone used" + (f" (nearest input {d:.2f} s)" if d is not None else "")
    return 0, "held out"


def _manifest_real(manifest: dict | None, vid: str) -> dict | None:
    for r in (((manifest or {}).get("files") or {}).get("real") or []):
        if isinstance(r, dict) and r.get("id") == vid:
            return r
    return None


def seen_level(method: str, view: dict, manifest: dict | None, input_cams: list[str] | None = None) -> tuple[int, str]:
    """(0 held out | 1 phone seen | 2 frame seen, why). Sources in the module docstring's order; unknown -> 1."""
    vid = view["id"]
    if input_cams is not None:
        return (1, "input phone (--input-cams)") if view["cam"] in input_cams else (0, "held out (--input-cams)")
    r = _manifest_real(manifest, vid)
    if r is not None and isinstance(r.get("seen_by_this"), dict):
        return _level_seen_by_this(r["seen_by_this"])
    v = ((manifest or {}).get("views") or {}).get(vid)
    if isinstance(v, dict) and isinstance(v.get("seen_by_this"), dict):
        return _level_seen_by_this(v["seen_by_this"])
    sb = (((manifest or {}).get("seen_by") or {}).get("real_views") or {}).get(vid)
    if isinstance(sb, dict) and sb:
        lv = max(_level_from_text(str(x)) for x in sb.values())
        return lv, "manifest seen_by: " + "; ".join(f"{k} {x}" for k, x in sb.items())
    spec_sb = view.get("seen_by") or {}
    key = next((k for pre, k in (("avatar", "avatar"), ("ags", "ags"), ("lhmpp", "lhmpp"), ("hybrid", "lhmpp"))
                if method.startswith(pre)), None)
    if key == "lhmpp" and "8phone" in method:
        key = None    # the spec's "lhmpp" entry describes the ONE-phone avatars; lhmpp_8phone saw every phone
    s = spec_sb.get(key) if key else None
    if isinstance(s, dict):
        if s.get("frame_in_bake"):
            return 2, "frame in bake (spec)"
        return (1, "phone in bake (spec)") if s.get("phone_in_bake") else (0, "held out (spec)")
    if isinstance(s, str):
        return _level_from_text(s), f"spec: {s}"
    return 1, "unknown: counted as seen"


GEOM_KEYS = ("wt_t", "t_geometry", "t_source")


def render_times(manifest: dict | None, vid: str) -> tuple[float | None, float | None]:
    """(posed time, source-geometry time) of a render from its manifest; None when the manifest does not say.

    The posed time is what a posable method was posed at (files.real[*].t, views[id].t_posed / t). A per-frame method
    (wt_4dgs) has no pose: its manifest's t is the VIEW's time, and the geometry comes from the WT frame at
    views[id].wt_t (dt_ms per view; -9.3 ms at every phone-03 view of views.json). Checking only t would accept a
    render of any WT frame, e.g. the window's edge frame for a view outside the window."""
    r = _manifest_real(manifest, vid)
    v = ((manifest or {}).get("views") or {}).get(vid)
    v = v if isinstance(v, dict) else {}
    tp = None
    if r is not None and r.get("t") is not None:
        tp = float(r["t"])
    else:
        tp = next((float(v[k]) for k in ("t_posed", "t") if v.get(k) is not None), None)
    tg = next((float(x[k]) for x in (v, r or {}) for k in GEOM_KEYS if x.get(k) is not None), None)
    return tp, tg


def wt_frames(pod_out: Path | None, input_dir: Path | None = None) -> dict:
    """World Tracing window bookkeeping: per window the phone-06 frames, reference times and ok flags (prep.json), and
    which wt_<variant>.npz the delivery at pod_out holds (frames cross-checked with prep.json)."""
    if input_dir is None:
        from .cand_worldtracing import INPUT as input_dir
    wins, notes = {}, []
    for pj in sorted(Path(input_dir).glob("*/prep.json")):
        d = json.loads(pj.read_text())
        wins[pj.parent.name] = {"frames": np.asarray(d["frames"], int), "t_ref": np.asarray(d["t_ref"], float),
                                "ok": np.asarray(d["ok"], bool)}
    delivered = {}
    if pod_out is not None and Path(pod_out).exists():
        for p in sorted(Path(pod_out).glob("wt_*.npz")):
            variant = p.stem[3:]
            win = variant.split("_")[0]
            try:
                with np.load(p, allow_pickle=False) as z:
                    fr = np.asarray(z["frames"], int)
            except (OSError, KeyError, ValueError) as e:
                delivered[variant] = f"unreadable: {e}"
                continue
            same = win in wins and np.array_equal(fr, wins[win]["frames"])
            delivered[variant] = "ok" if same else "frames differ from prep.json"
    elif pod_out is not None:
        notes.append(f"{_rel(Path(pod_out))} does not exist yet (World Tracing not delivered there)")
    return {"windows": wins, "pod_out": None if pod_out is None else _rel(Path(pod_out)), "delivered": delivered,
            "notes": notes}


def wt_flag(t: float | None, wt: dict) -> dict:
    """{'covered': any WT input frame within 1/30 s, 'bad_frames': those of them with ok False}."""
    if t is None:
        return {"covered": None, "bad_frames": []}
    covered, bad = False, []
    for w in (wt.get("windows") or {}).values():
        near = np.abs(w["t_ref"] - t) < WT_NEAR_S
        covered |= bool(near.any())
        bad += [int(f) for f in w["frames"][near & ~w["ok"]]]
    return {"covered": covered, "bad_frames": bad}


# ------------------------------------------------------------------------------------------------ scoring


def assign(role_boxes: dict, det: Det, min_iou: float = ASSIGN_MIN_IOU,
           tiers: tuple[float, ...] = (EXTRA_CONF, DET_CONF)) -> dict:
    """{role: (detection index, box IoU) | None}: one-to-one, Hungarian on box IoU, pairs below min_iou dropped.

    Confident detections first: the roles are matched among detections above tiers[0] (= the extra-people
    confidence), and only a role left over may take a weaker detection (>= tiers[1]). Otherwise a weak duplicate box
    of a dancer with a slightly better IoU would take the dancer and leave the real detection counted as an extra
    person (lhmpp_8phone i3_c06: 0.28 at IoU 0.80 vs 0.61 at IoU 0.76)."""
    from scipy.optimize import linear_sum_assignment
    out = {r: None for r in ROLES}
    used: set[int] = set()
    for k, lo in enumerate(tiers):
        roles = [r for r in ROLES if role_boxes.get(r) is not None and out[r] is None]
        cand = [j for j in range(len(det.boxes)) if j not in used
                and (det.scores[j] > lo if k == 0 else lo <= det.scores[j] <= tiers[k - 1])]
        if not roles or not cand:
            continue
        M = np.array([[holdout.box_iou(np.asarray(role_boxes[r], float), det.boxes[j]) for j in cand] for r in roles])
        for a, b in zip(*linear_sum_assignment(-M)):
            if M[a, b] >= min_iou:
                out[roles[a]] = (cand[b], float(M[a, b]))
                used.add(cand[b])
    return out


def swap_lr(kp: np.ndarray) -> np.ndarray:
    k = kp.copy()
    for a, b in COCO_LR:
        k[[a, b]] = kp[[b, a]]
    return k


def score_view(real: Det, ren: Det, real_masks: dict, alpha: np.ndarray, ren_roles: dict | None) -> dict:
    """One view: per dancer PCK@0.1 / swapped PCK / mirror flag, extra people in the render, mask IoU."""
    rb = {r: mask_box(real_masks.get(r)) for r in ROLES}
    ar = assign(rb, real)
    if ren_roles is not None:
        gb, src = {r: mask_box(ren_roles.get(r)) for r in ROLES}, "render role map"
    else:
        gb = {r: (real.boxes[ar[r][0]].tolist() if ar[r] else rb[r]) for r in ROLES}
        src = "real dancer boxes (no role map)"
    ag = assign(gb, ren)
    dancers = {}
    for r in ROLES:
        row = {"pck": None, "pck_swap": None, "mirrored": False, "kp_err": None, "iou_real": None,
               "iou_render": None, "conf_real": None, "conf_render": None, "n_kp": 0, "why": None}
        if rb[r] is None:
            row["why"] = "no real SAM mask"
        elif ar[r] is None:
            row["why"] = "no real detection"
        else:
            k, iou_r = ar[r]
            bx, kr = real.boxes[k], real.kpts[k]
            diag = float(np.hypot(bx[2] - bx[0], bx[3] - bx[1]))
            row.update(iou_real=_f(iou_r), conf_real=_f(real.scores[k]), n_kp=int((kr[:, 2] >= KP_CONF).sum()),
                       diag_px=_f(diag, 1))
            if row["n_kp"] == 0:
                row["why"] = "no confident real keypoint"
            elif ag[r] is None:
                row.update(pck=0.0, pck_swap=0.0, why="no render detection" if gb[r] is not None else "absent in render")
            else:
                g, iou_g = ag[r]
                kg = ren.kpts[g]
                p, e = holdout.pck(kg[:, :2], kr[:, :2], kr[:, 2], diag, PCK_ALPHA, KP_CONF)
                ps, _ = holdout.pck(swap_lr(kg)[:, :2], kr[:, :2], kr[:, 2], diag, PCK_ALPHA, KP_CONF)
                row.update(pck=_f(p), pck_swap=_f(ps), kp_err=_f(e), iou_render=_f(iou_g), conf_render=_f(ren.scores[g]),
                           mirrored=bool(ps - p >= MIRROR_GAIN and ps >= MIRROR_MIN))
        dancers[r] = row
    used = {v[0] for v in ag.values() if v}
    extra = [j for j in range(len(ren.boxes)) if j not in used and ren.scores[j] > EXTRA_CONF]
    ms = [m for m in real_masks.values() if m is not None]
    union = np.logical_or.reduce(ms) if ms else None
    miou = holdout.mask_iou((alpha > 127).astype(np.uint8) * 255, union.astype(np.uint8) * 255) \
        if union is not None and union.shape == alpha.shape else None
    return {"dancers": dancers, "extra_people": len(extra),
            "extra_boxes": [[_f(x, 1) for x in ren.boxes[j]] + [_f(ren.scores[j])] for j in extra],
            "people_render": int((ren.scores > EXTRA_CONF).sum()), "people_real": int((real.scores > EXTRA_CONF).sum()),
            "mask_iou": _f(miou), "roles_source": src,
            "_draw": {"real": {r: (ar[r][0] if ar[r] else None) for r in ROLES},
                      "render": {r: (ag[r][0] if ag[r] else None) for r in ROLES}, "extra": extra}}


def _dancer_rows(rows: list[dict]) -> list[dict]:
    return [d for r in rows for d in r["dancers"].values() if d.get("pck") is not None]


def summarise(rows: list[dict]) -> dict:
    """Over scored views: PCK@0.1 (view x dancer), swapped PCK, mirror fraction, mask IoU, extra-people fraction."""
    dr = _dancer_rows(rows)
    ious = [r["mask_iou"] for r in rows if r.get("mask_iou") is not None]
    n = len(rows)
    real_det = [d for r in rows for d in r["dancers"].values() if d.get("iou_real") is not None and d.get("n_kp")]
    return {"views": n, "dancer_rows": len(dr),
            "pck_0.1": holdout.summary([d["pck"] for d in dr]),
            "pck_swap": holdout.summary([d["pck_swap"] for d in dr]),
            "kp_err_over_diag": holdout.summary([d["kp_err"] for d in dr if d.get("kp_err") is not None]),
            "mirrored_frac": _f(np.mean([d["mirrored"] for d in dr])) if dr else None,
            "missing_dancer_frac": _f(np.mean([d.get("iou_render") is None for d in real_det])) if real_det else None,
            "mask_iou": holdout.summary(ious),
            "extra_people_frac": _f(np.mean([r["extra_people"] > 0 for r in rows])) if n else None,
            "extra_people_total": int(sum(r["extra_people"] for r in rows))}


def _unusable_held_out(rows: list[dict]) -> list[dict]:
    """Held-out views the METHOD left unscorable: no render, or excluded for a method-side reason (render size, posed
    / geometry time). Excluded-for-everyone views (spec ok False, a bad WT input frame, no real frame) do not count."""
    return [r for r in rows if r.get("seen") == 0 and (r.get("status") == "missing render" or
                                                        (r.get("status") == "excluded" and r.get("excluded_by") == "method"))]


def per_phone_gate(rows: list[dict], th: dict | None = None) -> dict:
    """gate.decide's own reading of gate_views2d.json: EVERY held-out phone must pass on its own (extra people frac >
    th fails, PCK median None or < th fails, mask IoU median < th fails). Reported next to the pooled verdict."""
    th = {**{k: gate.GATE[k] for k in GATE_KEYS}, **(th or {})}
    out = {}
    for vcam, r in gate_shape(rows).items():
        bad = []
        if (r.get("extra_people_frac") or 0.0) > th["extra_people_frac"]:
            bad.append(f"extra people on {100 * r['extra_people_frac']:.0f} % of views")
        pk = (r.get("pck_0.1") or {}).get("median")
        if pk is None or pk < th["pck_median"]:
            bad.append(f"PCK@0.1 median {pk if pk is None else round(pk, 3)}")
        mi = (r.get("mask_iou") or {}).get("median")
        if mi is not None and mi < th["mask_iou_median"]:
            bad.append(f"mask IoU median {mi:.2f}")
        out[vcam] = bad or "ok"
    return {"pass": all(v == "ok" for v in out.values()) if out else None, "phones": out}


def verdict(rows: list[dict], th: dict | None = None) -> dict:
    """The pre-registered screen (WORLD_TRACING.md 2.4) on the held-out views (seen level 0) of the scored rows.

    status: PASS | FAIL (a threshold) | INCOMPLETE (thresholds met, but held-out views have no usable render: a partial
    render folder never passes) | NO HELD-OUT VIEWS. per_phone: gate.decide's per-phone reading of the same rows."""
    th = {**{k: gate.GATE[k] for k in GATE_KEYS}, **(th or {})}
    held = [r for r in rows if r.get("status") == "scored" and r.get("seen") == 0]
    unusable = _unusable_held_out(rows)
    s = summarise(held)
    why = []
    if held:
        pk, mi, ex = s["pck_0.1"]["median"], s["mask_iou"]["median"], s["extra_people_frac"]
        if pk is None or pk < th["pck_median"]:
            why.append(f"PCK@0.1 median {pk if pk is None else round(pk, 3)} < {th['pck_median']}")
        if mi is None or mi < th["mask_iou_median"]:
            why.append(f"mask IoU median {mi if mi is None else round(mi, 3)} < {th['mask_iou_median']}")
        if ex is None or ex > th["extra_people_frac"]:
            why.append(f"extra people on {ex if ex is None else round(100 * ex)} % of views > "
                       f"{round(100 * th['extra_people_frac'])} %")
    status = "FAIL" if why else ("INCOMPLETE" if unusable else ("NO HELD-OUT VIEWS" if not held else "PASS"))
    if unusable:
        why.append(f"{len(unusable)} held-out view(s) without a usable render: "
                   + ", ".join(f"{r['view']} ({r.get('excluded') or r['status']})" for r in unusable))
    if not held:
        why.append("no held-out view scored")
    pp = per_phone_gate(rows, th)
    return {"pass": status == "PASS", "status": status, "why": why, "views": len(held),
            "unusable_held_out": [r["view"] for r in unusable], "pck_median": s["pck_0.1"]["median"],
            "mask_iou_median": s["mask_iou"]["median"], "extra_people_frac": s["extra_people_frac"],
            "mirrored_frac": s["mirrored_frac"], "thresholds": th,
            "per_phone": pp["phones"], "per_phone_pass": pp["pass"],
            "rule": "held-out views only (seen level 0), pooled over view x dancer; thresholds gate.GATE "
                    "(pre-registered, WORLD_TRACING.md 2.4). per_phone = gate.decide's reading (every held-out phone "
                    "on its own), reported, not part of pass"}


def gate_shape(rows: list[dict]) -> dict:
    """Held-out views per phone in holdout.compare_views' shape: gate.decide reads this as views2d.json."""
    out = {}
    held = [r for r in rows if r.get("status") == "scored" and r.get("seen") == 0]
    for cam in sorted({r["cam"] for r in held}):
        rr = [r for r in held if r["cam"] == cam]
        s = summarise(rr)
        out[f"h{cam}"] = {"cam": cam, "vcam": f"h{cam}", "frames": len(rr), "extra_people_frac": s["extra_people_frac"],
                          "missing_people_frac": s["missing_dancer_frac"], "pck_0.1": s["pck_0.1"],
                          "kp_err_over_diag": s["kp_err_over_diag"], "mask_iou": s["mask_iou"],
                          "mirrored_frac": s["mirrored_frac"]}
    return out


# ------------------------------------------------------------------------------------------------ drawing


def draw_pose(img: np.ndarray, kp: np.ndarray, col, th: int) -> None:
    for a, b in COCO_EDGES:
        if kp[a, 2] >= KP_CONF and kp[b, 2] >= KP_CONF:
            cv2.line(img, (int(kp[a, 0]), int(kp[a, 1])), (int(kp[b, 0]), int(kp[b, 1])), col, th, cv2.LINE_AA)
    for j in range(len(kp)):
        if kp[j, 2] >= KP_CONF:
            cv2.circle(img, (int(kp[j, 0]), int(kp[j, 1])), th + 1, col, -1, cv2.LINE_AA)


def _crop_box(boxes: list, W: int, H: int, pad: float = 0.1) -> list:
    bs = [b for b in boxes if b is not None]
    if not bs:
        return [0, 0, W, H]
    x0, y0 = min(b[0] for b in bs), min(b[1] for b in bs)
    x1, y1 = max(b[2] for b in bs), max(b[3] for b in bs)
    p = pad * max(x1 - x0, y1 - y0)
    return [int(max(0, x0 - p)), int(max(0, y0 - p)), int(min(W, x1 + p)), int(min(H, y1 + p))]


def _tile(img_bgr: np.ndarray, box: list, lines: list[str], h: int = TILE_H, hdr: int = 44) -> np.ndarray:
    x0, y0, x1, y1 = box
    c = img_bgr[y0:y1, x0:x1]
    nat = max(1, int(round(c.shape[1] * h / max(1, c.shape[0]))))
    c = cv2.resize(c, (nat, h), interpolation=cv2.INTER_AREA)
    t = np.full((h + hdr, max(nat, 170), 3), 255, np.uint8)
    t[hdr:, :c.shape[1]] = c
    for i, s in enumerate(lines[:2]):
        cv2.putText(t, s, (4, 17 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return t


def view_tiles(view: dict, real_rgb: np.ndarray, comp_rgb: np.ndarray, alpha: np.ndarray, real: Det, ren: Det,
               real_masks: dict, row: dict, method: str) -> tuple[np.ndarray, np.ndarray]:
    H, W = real_rgb.shape[:2]
    th = max(2, int(round(H / 450)))
    a, b = real_rgb[:, :, ::-1].copy(), comp_rgb[:, :, ::-1].copy()
    dr = row["_draw"]
    for r in ROLES:
        k = dr["real"][r]
        if k is not None:
            draw_pose(a, real.kpts[k], COL[r], th)
        g = dr["render"][r]
        if g is not None:
            draw_pose(b, ren.kpts[g], COL[r], th)
        if k is not None:
            for x, y, c in real.kpts[k]:
                if c >= KP_CONF:
                    cv2.circle(b, (int(x), int(y)), th, (255, 255, 255), -1, cv2.LINE_AA)
    for j in dr["extra"]:
        x0, y0, x1, y1 = (int(v) for v in ren.boxes[j])
        cv2.rectangle(b, (x0, y0), (x1, y1), COL["extra"], th)
    box = _crop_box([mask_box(m) for m in real_masks.values()] + [mask_box(alpha > 127)]
                    + [real.boxes[k].tolist() for k in dr["real"].values() if k is not None], W, H)
    d = row["dancers"]

    def p(r):
        x = d[r]["pck"]
        s = "-" if x is None else f"{x:.2f}"
        return s + (" MIRROR" if d[r]["mirrored"] else "")
    iou = "-" if row.get("mask_iou") is None else f"{row['mask_iou']:.2f}"
    ta = _tile(a, box, [f"real {view['id']} (phone {view['cam']})", f"t {view.get('t', 0):.3f}"])
    tag = LEVEL_TEXT.get(row["seen"], "?") + (", EXCLUDED" if row.get("status") == "excluded" else "")
    tb = _tile(b, box, [f"{method[:22]} [{tag}]",
                        f"L {p('lead')}  F {p('follow')}  IoU {iou}  +{row['extra_people']}"])
    return ta, tb


def contact_sheets(pairs: list[tuple[str, np.ndarray, np.ndarray]], out: Path, title: str) -> list[Path]:
    paths = []
    chunks = [pairs[i:i + SHEET_VIEWS] for i in range(0, len(pairs), SHEET_VIEWS)] or [[]]
    for ci, chunk in enumerate(chunks):
        rows = []
        for i in range(0, len(chunk), SHEET_COLS):
            cells = []
            for _, a, b in chunk[i:i + SHEET_COLS]:
                cells += [a, np.full((a.shape[0], 4, 3), 255, np.uint8), b, np.full((a.shape[0], 16, 3), 255, np.uint8)]
            rows.append(np.concatenate(cells, 1) if cells else np.full((TILE_H, 200, 3), 255, np.uint8))
        Wm = max([r.shape[1] for r in rows] + [900])
        body = [np.pad(r, ((0, 8), (0, Wm - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
        head = np.full((34, Wm, 3), 255, np.uint8)
        cv2.putText(head, title + (f"  ({ci + 1}/{len(chunks)})" if len(chunks) > 1 else ""), (6, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        sheet = np.concatenate([head] + body, 0)
        p = out / ("sheet.jpg" if len(chunks) == 1 else f"sheet_{ci + 1:02d}.jpg")
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        paths.append(p)
    return paths


# ------------------------------------------------------------------------------------------------ run


def default_renders_root(spec_path: Path, take: str = TAKE) -> Path:
    """compare/renders for views.json, compare/renders_<x> for views_<x>.json (wt_4dgs writes views_ext renders to
    renders_ext: the old fixed default scored renders/<method> against views_ext and found every view missing)."""
    stem = Path(spec_path).stem
    sub = "renders" + stem[len("views"):] if stem.startswith("views") else "renders"
    return compare_dir(take) / sub


def renders_are_fake(method: str, manifest: dict | None) -> bool:
    """A render folder made from the 'perfect WT' stand-in (wt_4dgs marks the manifest fake and the method *_fake)."""
    return bool((manifest or {}).get("fake")) or method.endswith("_fake") or "_fake_" in method


def run(method: str, spec: str | Path = "views.json", renders_root: Path | None = None, take: str = TAKE,
        out: Path | None = None, input_cams: list[str] | None = None, pod_out: Path | None = None,
        detector: Callable[[], Callable[[np.ndarray], Det]] | None = None, cache_dir: Path | None = None,
        wt_input: Path | None = None, sheet: bool = True, work: Path | None = None) -> dict:
    """Score renders/<method> against the real frames of every spec view -> views2d.json / .md / sheet (see docstring).

    detector: a factory returning a callable RGB uint8 -> Det (default YOLO11x-pose), wrapped by the per-hash cache."""
    t0 = time.time()
    spec_path, sp = load_spec(spec, take)
    work = Path(work) if work is not None else PACKAGE_ROOT / "work" / take
    root = Path(renders_root) if renders_root is not None else default_renders_root(spec_path, take)
    mdir = root / method
    if not mdir.is_dir():
        raise FileNotFoundError(f"no render folder {mdir} (views_ext renders live in compare/renders_ext: --renders-root)")
    out = Path(out) if out is not None else views2d_dir(take) / method / spec_path.stem
    out.mkdir(parents=True, exist_ok=True)
    mp = mdir / "manifest.json"
    manifest = json.loads(mp.read_text()) if mp.exists() else None
    if pod_out is None:
        from .cand_worldtracing import POD_OUT as pod_out
    wt = wt_frames(pod_out, wt_input)
    fake = renders_are_fake(method, manifest)
    pod_fake = "fake" in Path(pod_out).name
    if method.startswith("wt_") and fake != pod_fake:
        wt["notes"].append(f"renders are {'FAKE stand-ins' if fake else 'real World Tracing'} but --pod-out "
                           f"{_rel(Path(pod_out))} is {'the fake' if pod_fake else 'the real'} delivery")
    det = CachedDetector(cache_dir or views2d_dir(take) / "_yolo_cache", detector)
    rows, pairs = [], []
    for view in sp["real_views"]:
        vid = view["id"]
        seen, seen_why = seen_level(method, view, manifest, input_cams)
        row = {"view": vid, "cam": view["cam"], "instant": view.get("instant"), "frame": view.get("frame"),
               "t": view.get("t"), "seen": seen, "seen_text": seen_why, "status": "scored", "excluded": None,
               "excluded_by": None, "notes": []}
        # exclusions that hold for EVERY method (decided before the render is even looked at)
        why_view, why_method = [], []
        if view.get("ok") is False:
            why_view.append("spec view ok = False")
        wf = wt_flag(view.get("t"), wt)
        row["wt"] = wf
        if wf["bad_frames"]:
            why_view.append(f"World Tracing input frame(s) {wf['bad_frames']} ok = False")
        real_rgb = real_frame(view, work)
        H = int(view["H"]) if view.get("H") else (real_rgb.shape[0] if real_rgb is not None else None)
        W = int(view["W"]) if view.get("W") else (real_rgb.shape[1] if real_rgb is not None else None)
        if real_rgb is None or real_rgb.shape[:2] != (H, W):
            why_view.append("real frame missing or of another size")
        rend = load_render(mdir, vid)
        if rend is None:
            if why_view:
                row.update(status="excluded", excluded="; ".join(why_view + ["no render"]), excluded_by="view")
            else:
                row["status"] = "missing render"
            rows.append(row)
            continue
        rgb, alpha, note = rend
        if note:
            row["notes"].append(note)
        if H is None:
            H, W = rgb.shape[:2]
        size_ok = rgb.shape[:2] == (H, W)
        if not size_ok:
            why_method.append(f"render {rgb.shape[1]}x{rgb.shape[0]} != view {W}x{H}")
        # method-side timing: the posed time within 5 ms; per-frame geometry from the nearest source frame
        tp, tg = render_times(manifest, vid)
        row["t_render"], row["t_geometry"] = tp, tg
        tv = None if view.get("t") is None else float(view["t"])
        if tv is not None and tg is not None:
            row["dt_geometry_ms"] = round(1e3 * (tg - tv), 2)
        if tv is not None and tp is not None and abs(tp - tv) > TIME_TOL_S:
            why_method.append(f"render posed at {tp:.4f} s, view at {tv:.4f} s (> {1e3 * TIME_TOL_S:.0f} ms)")
        if tv is not None and tg is not None and abs(tg - tv) > GEOM_TOL_S:
            why_method.append(f"render geometry from the source frame at {tg:.4f} s, {1e3 * (tg - tv):+.1f} ms from the "
                              f"view (> {1e3 * GEOM_TOL_S:.1f} ms: not the nearest frame of a 30 fps source)")
        if why_view or why_method:
            row.update(status="excluded", excluded="; ".join(why_view + why_method),
                       excluded_by="view" if why_view else "method")
        if real_rgb is None or real_rgb.shape[:2] != (H, W) or not size_ok:
            rows.append(row)
            continue
        masks = real_role_masks(view, work, (H, W))
        roles, roles_note = render_roles(mdir, vid, (H, W))
        row["roles_map"] = roles_note
        comp = composite(rgb, alpha)
        d_real, d_ren = det(real_rgb), det(comp)
        sc = score_view(d_real, d_ren, masks, alpha, roles)
        row.update({k: v for k, v in sc.items() if k != "_draw"})
        if sheet:
            ta, tb = view_tiles(view, real_rgb, comp, alpha, d_real, d_ren, masks, {**row, "_draw": sc["_draw"]}, method)
            pairs.append((vid, ta, tb))
        rows.append(row)
    scored = [r for r in rows if r["status"] == "scored"]
    sets = {"held_out": [r for r in scored if r["seen"] == 0], "seen": [r for r in scored if r["seen"] >= 1],
            "all": scored}
    for cam in sorted({r["cam"] for r in scored}):
        sets[f"phone_{cam}"] = [r for r in scored if r["cam"] == cam]
    v = verdict(rows)
    v["fake_renders"] = fake
    rep = {"schema": SCHEMA, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "take": take, "method": method,
           "fake_renders": fake, "spec": _rel(spec_path), "renders": _rel(mdir),
           "manifest": _rel(mp) if manifest else None,
           "manifest_what": (manifest or {}).get("what"), "input_cams": input_cams,
           "detector": {"weights": _rel(WEIGHTS), "det_conf": DET_CONF, "nms_iou": NMS_IOU, "extra_conf": EXTRA_CONF,
                        "assign_min_iou": ASSIGN_MIN_IOU, "kp_conf": KP_CONF, "pck_alpha": PCK_ALPHA,
                        "background": GREY, "cache": _rel(det.cache_dir), "cache_hits": det.hits,
                        "cache_misses": det.misses},
           "world_tracing": {"pod_out": wt["pod_out"], "delivered": wt["delivered"], "notes": wt["notes"],
                             "bad_frames": {w: [int(f) for f in d["frames"][~d["ok"]]] for w, d in wt["windows"].items()}},
           "verdict": v, "summary": {k: summarise(rr) for k, rr in sets.items()},
           "counts": {"views": len(rows), "scored": len(scored), "held_out": len(sets["held_out"]),
                      "missing": [r["view"] for r in rows if r["status"] == "missing render"],
                      "unusable_held_out": v["unusable_held_out"],
                      "excluded": {r["view"]: r["excluded"] for r in rows if r["status"] == "excluded"}},
           "views": rows, "seconds": round(time.time() - t0, 1)}
    (out / "views2d.json").write_text(json.dumps(rep, indent=1), newline="\n")
    (out / "gate_views2d.json").write_text(json.dumps(gate_shape(rows), indent=1), newline="\n")
    (out / "views2d.md").write_text(report_md(rep), newline="\n")
    if sheet:
        title = (f"{'[FAKE stand-in] ' if fake else ''}{method} vs real ({spec_path.name}): screen {v['status']}; "
                 f"lead orange, follow cyan, white = real keypoints, red = extra people")
        rep["sheets"] = [_rel(p) for p in contact_sheets(pairs, out, title)]
        (out / "views2d.json").write_text(json.dumps(rep, indent=1), newline="\n")
    log(f"{'[FAKE stand-in] ' if fake else ''}{method}: {len(scored)} views scored ({len(sets['held_out'])} held out"
        f"{', ' + str(len(v['unusable_held_out'])) + ' held out unusable' if v['unusable_held_out'] else ''}), "
        f"PCK median held out {v['pck_median']}, IoU {v['mask_iou_median']}, extra {v['extra_people_frac']} -> "
        f"{v['status']} (per phone, gate.decide: {_pp(v.get('per_phone_pass'))}) "
        f"({det.hits} cached / {det.misses} new detections) -> {_rel(out)}")
    for n in wt["notes"]:
        log(f"note: {n}")
    return rep


def _pp(x) -> str:
    return "n/a (no held-out phone)" if x is None else ("PASS" if x else "FAIL")


def _s(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def report_md(rep: dict) -> str:
    v = rep["verdict"]
    pp = v.get("per_phone") or {}
    L = [f"# views2d screen: `{rep['method']}` vs the real phones", ""]
    if rep.get("fake_renders"):
        L += ["> **FAKE stand-in renders** (the 'perfect WT' made from the 8-phone reference meshes): NOT a World "
              "Tracing result. Re-run on the real pod_out renders.", ""]
    L += [f"Spec `{rep['spec']}`, renders `{rep['renders']}`, {rep['created']}. Code: `dancecap/dancecap/mono4d/wt_views2d.py`.",
          "", f"**Screen ({v['rule']}): {v['status']}** on {v['views']} held-out views"
          + ("" if v["pass"] else ": " + "; ".join(v["why"])), "",
          f"Per held-out phone (gate.decide's reading of gate_views2d.json): "
          f"**{_pp(v.get('per_phone_pass'))}** - "
          + (", ".join(f"{k} {x if x == 'ok' else '; '.join(x)}" for k, x in pp.items()) or "no held-out phone"), "",
         f"Thresholds: PCK@0.1 median >= {v['thresholds']['pck_median']}, mask IoU median >= "
         f"{v['thresholds']['mask_iou_median']}, extra people on <= {100 * v['thresholds']['extra_people_frac']:.0f} % "
         "of views.", "",
         "| set | views | dancer rows | PCK@0.1 median | mean | error / diagonal median | swapped PCK median | mirrored | "
         "mask IoU median | extra people (views) | dancer missing in render |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in rep["summary"].items():
        L.append(f"| {k} | {s['views']} | {s['dancer_rows']} | {_s(s['pck_0.1']['median'])} | {_s(s['pck_0.1']['mean'])} "
                 f"| {_s(s['kp_err_over_diag']['median'], 3)} | {_s(s['pck_swap']['median'])} | "
                 f"{_s(s['mirrored_frac'])} | {_s(s['mask_iou']['median'])} | {_s(s['extra_people_frac'])} | {_s(s['missing_dancer_frac'])} |")
    L += ["", "| view | phone | seen | lead PCK (swapped) | follow PCK (swapped) | mask IoU | extra | people real / render "
          "| geometry dt (ms) | status |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["views"]:
        d = r.get("dancers") or {}

        def cell(role):
            x = d.get(role) or {}
            if x.get("pck") is None:
                return x.get("why") or "-"
            return f"{x['pck']:.2f} ({x['pck_swap']:.2f})" + (" **mirrored**" if x.get("mirrored") else "") + \
                (f" {x['why']}" if x.get("why") else "")
        st = r["status"] if r["status"] != "excluded" else f"excluded ({r.get('excluded_by')}): {r['excluded']}"
        L.append(f"| {r['view']} | {r['cam']} | {LEVEL_TEXT.get(r['seen'], '?')}: {r['seen_text']} | {cell('lead')} | "
                 f"{cell('follow')} | {_s(r.get('mask_iou'))} | {r.get('extra_people', '-')} | "
                 f"{r.get('people_real', '-')} / {r.get('people_render', '-')} | {_s(r.get('dt_geometry_ms'), 1)} | {st} |")
    wt = rep["world_tracing"]
    dd = rep["detector"]
    L += ["", f"World Tracing delivery `{wt['pod_out']}`: {wt['delivered'] or 'nothing delivered'}; WT input frames "
          f"with ok = False (their instants are excluded): {wt['bad_frames']}." + (" " + " ".join(wt["notes"]) if wt["notes"] else ""),
          "", f"YOLO11x-pose, detections >= {dd['det_conf']}, extra people > {dd['extra_conf']}, assignment IoU >= "
          f"{dd['assign_min_iou']}, real keypoints >= {dd['kp_conf']}; cache `{dd['cache']}` "
          f"({dd['cache_hits']} hits, {dd['cache_misses']} new).", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ sanity + table


def make_real_renders(spec: str | Path = "views.json", take: str = TAKE, root: Path | None = None,
                      work: Path | None = None) -> Path:
    """The real frames as render folders: real_sam (alpha = SAM union) and real_full (alpha = 1), roles from SAM."""
    spec_path, sp = load_spec(spec, take)
    work = Path(work) if work is not None else PACKAGE_ROOT / "work" / take
    root = Path(root) if root is not None else views2d_dir(take) / "_sanity_renders"
    for kind in ("real_sam", "real_full"):
        d = root / kind
        (d / "roles").mkdir(parents=True, exist_ok=True)
        files = []
        for view in sp["real_views"]:
            rgb = real_frame(view, work)
            if rgb is None:
                continue
            H, W = rgb.shape[:2]
            m = real_role_masks(view, work, (H, W))
            lab = np.zeros((H, W), np.uint8)
            if m["lead"] is not None:
                lab[m["lead"]] = 1
            if m["follow"] is not None:
                lab[m["follow"] & (lab == 0)] = 2
            a = (lab > 0).astype(np.uint8) * 255 if kind == "real_sam" else np.full((H, W), 255, np.uint8)
            cv2.imwrite(str(d / f"{view['id']}.png"), np.dstack([rgb[:, :, ::-1], a]))
            cv2.imwrite(str(d / "roles" / f"{view['id']}.png"), lab)
            files.append({"id": view["id"], "file": f"{view['id']}.png", "role": f"roles/{view['id']}.png",
                          "cam": view["cam"], "frame": view.get("frame"), "t": view.get("t"),
                          "seen_by_this": {"phone_used": False, "exact_frame_input_for": [],
                                           "nearest_input_frame_same_phone_s": None}})
        man = {"schema": "dancecap.mono4d.appearance_compare.renders/1", "method": kind,
               "what": f"sanity: the real frames as the render ({'alpha = SAM union' if kind == 'real_sam' else 'alpha = 1'})",
               "spec": _rel(spec_path), "files": {"real": files}}
        (d / "manifest.json").write_text(json.dumps(man, indent=1), newline="\n")
    log(f"real-as-render folders under {_rel(root)}")
    return root


def table(spec: str | Path = "views.json", take: str = TAKE) -> dict:
    """Every views2d.json scored with this spec -> views2d/summary_<spec stem>.md / .json."""
    spec_path, _ = load_spec(spec, take)
    rows = {}
    for p in sorted(views2d_dir(take).glob(f"*/{spec_path.stem}/views2d.json")):
        r = json.loads(p.read_text())
        rows[r["method"]] = {"verdict": r["verdict"], "held_out": r["summary"].get("held_out"),
                             "all": r["summary"].get("all"), "renders": r["renders"], "created": r["created"],
                             "fake_renders": bool(r.get("fake_renders"))}
    L = [f"# views2d screen, every method ({spec_path.name})", "",
         "| method | screen | per phone (gate.decide) | held-out views | PCK@0.1 median (held out) | PCK mean | "
         "error / diagonal median | mask IoU (held out) | extra (held out) | mirrored (held out) | all views | "
         "PCK@0.1 median (all) | error / diagonal (all) | mask IoU (all) | extra (all) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in rows.items():
        h, a = r["held_out"] or {}, r["all"] or {}
        vd = r["verdict"]
        pp = "-" if vd.get("per_phone_pass") is None else ("PASS" if vd["per_phone_pass"] else "FAIL: " + ", ".join(
            k for k, x in (vd.get("per_phone") or {}).items() if x != "ok"))
        L.append(f"| {m}{' **(FAKE)**' if r['fake_renders'] else ''} | "
                 f"{vd.get('status') or ('PASS' if vd['pass'] else 'FAIL')} | {pp} | {h.get('views', 0)} | "
                 f"{_s((h.get('pck_0.1') or {}).get('median'))} | {_s((h.get('pck_0.1') or {}).get('mean'))} | "
                 f"{_s((h.get('kp_err_over_diag') or {}).get('median'), 3)} | {_s((h.get('mask_iou') or {}).get('median'))} | "
                 f"{_s(h.get('extra_people_frac'))} | {_s(h.get('mirrored_frac'))} | {a.get('views', 0)} | "
                 f"{_s((a.get('pck_0.1') or {}).get('median'))} | {_s((a.get('kp_err_over_diag') or {}).get('median'), 3)} | "
                 f"{_s((a.get('mask_iou') or {}).get('median'))} | "
                 f"{_s(a.get('extra_people_frac'))} |")
    out = views2d_dir(take)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"summary_{spec_path.stem}.json").write_text(json.dumps(rows, indent=1), newline="\n")
    (out / f"summary_{spec_path.stem}.md").write_text("\n".join(L) + "\n", newline="\n")
    print("\n".join(L))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.mono4d.wt_views2d", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(a):
        a.add_argument("--spec", default="views.json", help="view spec (in compare/ unless a path): views.json, views_ext.json")
        a.add_argument("--take", default=TAKE)
    a = sub.add_parser("run", help="score one render folder")
    common(a)
    a.add_argument("--method", required=True, help="render folder name under --renders-root")
    a.add_argument("--renders-root", type=Path, default=None, help="default compare/renders for views.json, compare/renders_ext for views_ext.json")
    a.add_argument("--input-cams", default=None, help="comma list: phones the method saw (overrides the manifest)")
    a.add_argument("--pod-out", type=Path, default=None,
                   help="World Tracing delivery (default the real mono4d/worldtracing/pod_out; pod_out_fake for stand-ins)")
    a.add_argument("--out", type=Path, default=None, help="default compare/views2d/<method>/<spec stem>")
    a.add_argument("--no-sheet", action="store_true")
    a.add_argument("--device", default=None, help="YOLO device (default GPU 0 when available, else cpu)")
    a = sub.add_parser("sanity", help="real frames as the render (real_sam, real_full) and score them")
    common(a)
    a.add_argument("--pod-out", type=Path, default=None)
    a = sub.add_parser("table", help="every scored method side by side")
    common(a)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        dev = args.device
        if dev is not None and dev.isdigit():
            dev = int(dev)
        rep = run(args.method, args.spec, args.renders_root, args.take, args.out,
                  args.input_cams.split(",") if args.input_cams else None, args.pod_out,
                  detector=(lambda: Yolo(device=dev)) if dev is not None else None, sheet=not args.no_sheet)
        print(json.dumps(rep["verdict"], indent=1))
    elif args.cmd == "sanity":
        root = make_real_renders(args.spec, args.take)
        for kind in ("real_sam", "real_full"):
            rep = run(kind, args.spec, root, args.take, pod_out=args.pod_out)
            print(kind, json.dumps(rep["summary"]["all"], indent=1))
    elif args.cmd == "table":
        table(args.spec, args.take)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
