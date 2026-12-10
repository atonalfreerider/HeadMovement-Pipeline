"""Mask veto: a 2D landmark that lies outside its own dancer's SAM mask is not evidence - drop it before the 3D fit.

    python -m dancecap.dancers_maskveto <take>                 # measure -> dancers/mask_veto.json + review/mask_veto.jpg
    python -m dancecap.dancers_maskveto <take> --apply         # + set those landmarks' visibilities to 0 (backup first)
    python -m dancecap.dancers_maskveto <take> --windows 58:65 84.5:88.5   # also report / show these reference-time spans

MAMMA's 512 dense landmarks are points on the body surface, so every visible one must sit inside the person's segmentation
mask (dancers/<cam>/masks/mask_{i:04d}_{pid:02d}.png, full person incl. hair; 01 lead / 02 follow). An arm drawn into
open floor, or onto the partner, is a network guess: where the partner covers a limb, SAM gives those pixels to the partner,
so occluded landmarks fall outside their own mask too and are dropped by the same rule. The other cameras (and ma_3d's
priors) then carry that limb.

Rule, per camera, native frame i and role: a landmark with visibility > VIS_MIN whose distance to the role's mask is
more than tol = max(TOL_MIN_PX, TOL_FRAC x the mask's height) gets visibility 0. An empty mask (the role was not seen or was
vetoed) drops all of the role's landmarks in that frame. Parts come from the landmarks' dominant SMPL-X skinning joint.

--apply: mamma/ma_2d_native/<cam>.npz visibilities -> 0 (original kept once as <cam>.pre_maskveto.npz; --apply always
starts again from that original, so it is idempotent). Afterwards re-run `mamma prepare <take> --skip-2d` and the 3D fit.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import mamma_dyn as md

ROLES = ("lead", "follow")
VIS_MIN = 0.5
TOL_MIN_PX, TOL_FRAC = 8.0, 0.03
ARM_J = list(range(16, 22)) + list(range(25, 55))
PART_JOINTS = {"arm": ARM_J, "leg": [1, 2, 4, 5, 7, 8, 10, 11], "head": [12, 15, 22, 23, 24]}


def landmark_parts() -> np.ndarray:
    """(512,) part name per MAMMA landmark: arm / leg / head / torso (dominant skinning joint of its vertex mix)"""
    V = pickle.load(open(md.VERTS_512, "rb"))
    V = V.numpy() if hasattr(V, "numpy") else np.asarray(V)
    cand = sorted(md.SMPLX_MODELS.rglob("SMPLX_NEUTRAL.npz")) + sorted(Path(md.MAMMA_DATA).parent.parent.rglob("SMPLX_NEUTRAL.npz"))
    W = np.load(cand[0], allow_pickle=True)["weights"]
    j = (V @ W).argmax(1)
    out = np.full(len(j), "torso", dtype=object)
    for name, js in PART_JOINTS.items():
        out[np.isin(j, js)] = name
    return out


def _times(work: Path, cam: str) -> np.ndarray:
    z = np.load(work / "cameras" / f"{cam}.npz")
    return md.apply_offset(np.asarray(z["t"], float), md.read_sync_offsets(work).get(cam))


def _frame(work: Path, cam: str, i: int, lm: np.ndarray, vis: np.ndarray):
    """-> (2, 512) bool veto, (2, 512) float distance-to-own-mask px, (2,) tol"""
    veto = np.zeros(vis.shape, bool)
    dist = np.zeros(vis.shape, np.float32)
    tol = np.zeros(2, np.float32)
    for p in range(2):
        m = cv2.imread(str(work / "dancers" / cam / "masks" / f"mask_{i:04d}_{p + 1:02d}.png"), cv2.IMREAD_GRAYSCALE)
        seen = vis[p] > VIS_MIN
        if m is None or not m.any():
            veto[p] = seen
            dist[p] = np.where(seen, 1e4, 0)
            continue
        ys = np.flatnonzero(m.any(1))
        tol[p] = max(TOL_MIN_PX, TOL_FRAC * float(ys[-1] - ys[0] + 1))
        if not seen.any():
            continue
        dt = cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 3)
        h, w = m.shape
        uv = lm[p, :, :2]
        x = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
        y = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
        d = dt[y, x]
        off = (uv[:, 0] < 0) | (uv[:, 0] >= w) | (uv[:, 1] < 0) | (uv[:, 1] >= h)
        d = np.where(off, 1e4, d)
        dist[p] = np.where(seen, d, 0)
        veto[p] = seen & (d > tol[p])
    return veto, dist, tol


def measure(work: Path, cams: list[str], workers: int = 8) -> dict:
    out = {}
    for c in cams:
        src = work / "mamma" / "ma_2d_native" / f"{c}.pre_maskveto.npz"
        src = src if src.exists() else work / "mamma" / "ma_2d_native" / f"{c}.npz"
        z = np.load(src)
        lm, vis = z["landmarks"], z["visibilities"]
        n = len(vis)
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(lambda i: _frame(work, c, i, lm[i], vis[i]), range(n)))
        out[c] = {"veto": np.stack([r[0] for r in res]), "dist": np.stack([r[1] for r in res]),
                  "tol": np.stack([r[2] for r in res]), "seen": vis > VIS_MIN, "t": _times(work, c)[:n], "src": src}
        print(f"[maskveto] cam {c}: measured {n} frames", flush=True)
    return out


def summarise(res: dict, parts: np.ndarray, windows: list[tuple[float, float]]) -> dict:
    rep = {}
    for c, r in res.items():
        spans = {"all": np.ones(len(r["t"]), bool)}
        for a, b in windows:
            spans[f"{a:g}-{b:g}s"] = (r["t"] >= a) & (r["t"] <= b)
        rc = {}
        for sname, fm in spans.items():
            rs = {}
            for k, role in enumerate(ROLES):
                rr = {}
                for part in ("arm", "leg", "torso", "head"):
                    pm = parts == part
                    seen = r["seen"][fm, k][:, pm]
                    veto = r["veto"][fm, k][:, pm]
                    rr[part] = {"seen": int(seen.sum()), "vetoed": int(veto.sum()),
                                "pct": round(100.0 * veto.sum() / max(1, seen.sum()), 1)}
                fr = r["veto"][fm, k][:, parts == "arm"].sum(1) >= 5
                rr["frames_with_5plus_arm_vetoes_pct"] = round(100.0 * fr.mean(), 1) if fm.any() else 0.0
                rs[role] = rr
            rc[sname] = rs
        rep[c] = rc
    return rep


def review(work: Path, res: dict, parts: np.ndarray, windows: list[tuple[float, float]], out: Path, per_window: int = 4) -> Path:
    """rows = instants in the windows (the frames with the most arm vetoes), columns = cameras; mask tint per role, kept
    landmarks as small dots (arms bright), vetoed ones as red crosses"""
    cams = list(res)
    rows = []
    col = {0: (255, 190, 60), 1: (120, 120, 255)}
    arm = parts == "arm"
    for a, b in windows:
        c0 = cams[0]
        tt = np.linspace(a + 0.3, b - 0.3, per_window)
        for t in tt:
            tiles = []
            for c in cams:
                r = res[c]
                i = int(np.argmin(np.abs(r["t"] - t)))
                img = _native_frame(work, c, i)
                if img is None:
                    continue
                lm = np.load(r["src"])["landmarks"][i]
                for p in range(2):
                    m = cv2.imread(str(work / "dancers" / c / "masks" / f"mask_{i:04d}_{p + 1:02d}.png"), cv2.IMREAD_GRAYSCALE)
                    if m is not None and m.any():
                        cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(img, cs, -1, col[p], 3)
                    for q in range(512):
                        if not r["seen"][i, p, q]:
                            continue
                        x, y = int(lm[p, q, 0]), int(lm[p, q, 1])
                        if r["veto"][i, p, q]:
                            cv2.drawMarker(img, (x, y), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 16 if arm[q] else 8, 3 if arm[q] else 1)
                        elif arm[q]:
                            cv2.circle(img, (x, y), 5, (60, 255, 60), -1)
                        else:
                            cv2.circle(img, (x, y), 2, col[p], -1)
                cv2.putText(img, f"{c} t={r['t'][i]:.2f}", (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
                h = 420
                tiles.append(cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h)))
            if tiles:
                rows.append(np.hstack(tiles))
    wmax = max(x.shape[1] for x in rows)
    sheet = np.vstack([np.pad(x, ((0, 0), (0, wmax - x.shape[1]), (0, 0))) for x in rows])
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


def _native_frame(work: Path, cam: str, i: int):
    for pat in (f"frames/{cam}/{i:06d}.jpg", f"frames/{cam}/frame_{i:06d}.jpg", f"frames/{cam}/{i:05d}.jpg"):
        p = work / pat
        if p.exists():
            return cv2.imread(str(p))
    fj = work / "frames" / cam / "frames.json"
    meta = json.loads(fj.read_text()) if fj.exists() else {}
    vid = meta.get("video") or meta.get("path")
    if vid:
        cap = cv2.VideoCapture(str(vid if Path(vid).is_absolute() else work / "frames" / cam / vid))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        return img if ok else None
    return None


def apply(work: Path, res: dict) -> dict:
    done = {}
    for c, r in res.items():
        nat = work / "mamma" / "ma_2d_native" / f"{c}.npz"
        pre = nat.with_name(f"{c}.pre_maskveto.npz")
        if not pre.exists():
            shutil.copy2(nat, pre)
        z = dict(np.load(pre))
        z["visibilities"] = np.where(r["veto"], 0.0, z["visibilities"]).astype(z["visibilities"].dtype)
        np.savez(nat, **z)
        done[c] = int(r["veto"].sum())
    return done


def main(argv=None) -> None:
    from .take import Take
    ap = argparse.ArgumentParser(prog="python -m dancecap.dancers_maskveto")
    ap.add_argument("take")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--windows", nargs="*", default=[], help="reference-time spans a:b to report and show")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    take = Take.load(a.take)
    work = take.work
    cams = [s.id for s in take.sources]
    windows = [tuple(float(x) for x in w.split(":")) for w in a.windows]
    parts = landmark_parts()
    res = measure(work, cams, a.workers)
    rep = {"rule": {"vis_min": VIS_MIN, "tol_px": f"max({TOL_MIN_PX}, {TOL_FRAC} x mask height)"},
           "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "by_cam": summarise(res, parts, windows)}
    if a.apply:
        rep["applied"] = apply(work, res)
    (work / "dancers").mkdir(exist_ok=True)
    (work / "dancers" / "mask_veto.json").write_text(json.dumps(rep, indent=1))
    for c, rc in rep["by_cam"].items():
        for sname, rs in rc.items():
            print(f"[maskveto] cam {c} {sname:>12s}: " + "  ".join(
                f"{role} arm {rs[role]['arm']['pct']:5.1f}% leg {rs[role]['leg']['pct']:5.1f}% torso {rs[role]['torso']['pct']:5.1f}%"
                for role in ROLES))
    if windows:
        try:
            p = review(work, res, parts, windows, work / "review" / "mask_veto.jpg")
            print(f"[maskveto] review -> {p}")
        except Exception as e:  # the review never blocks the veto
            print(f"[maskveto] review skipped: {type(e).__name__}: {e}")
    if a.apply:
        print(f"[maskveto] applied: {rep['applied']} landmark visibilities -> 0; re-run `mamma prepare {a.take} --skip-2d`")


if __name__ == "__main__":
    main()
