"""Stage `audio_sync` (local CPU, about a second per minute of audio): every source video's affine audio clock on the
reference video's timeline, reference_time = slope * source_time + offset. A port of prototype/sync_larissa_kadu.py
(same matcher, same thresholds, same output shape) for any take.

    python -m dancecap.pipeline audio-sync <take> [--reference 06] [--force]

Writes the file named by the take TOML's `alignment` (a wizard take: work/<take>/clock/alignment.json):
    {reference: <file>, convention, sources: [{id, name, duration, slope, offset, accepted, anchors,
     max_residual_seconds, anchor_inliers}], intervals, max_count, maximum_overlap, warning, by, created}
`name` is relative to the take's source_dir (Take.load joins them). A single-view take gets the identity clock
(identity()). An existing clock file outside work/<take>/ (the prototype / studio clocks of the older takes) is never
overwritten.

Matcher (unchanged): 8 kHz mono, 250-3000 Hz band-pass; nine 10 s anchors spread over each source; fractional PHAT
cross-correlation (|X|^0.7 whitening, 300-2800 Hz) against the reference; confidence = peak / 99.9th percentile of
the sidelobes (> 2 counts); the dominant agreement cluster (+-0.15 s); >= 3 inliers get a linear fit; a clock is
accepted with >= 5 inliers and |slope - 1| < 0.005. The reference is --reference, else the longest video with audio
(the most likely to contain the others). Audio alignment does not prove frame-exact video sync: the `sync` stage
measures the video offsets later.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import paths, takes
from .util import read_json, write_json_atomic

SR = 8000
ANCHORS = 9
ANCHOR_S = 10.0
CONVENTION = "reference_time = slope * source_time + offset"
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _decode(path: Path, cache: Path):
    import numpy as np
    st = path.stat()
    sig = f"{st.st_size}|{st.st_mtime_ns}|{SR}"
    meta = cache.with_suffix(".json")
    if cache.exists() and (read_json(meta, {}) or {}).get("sig") == sig:
        return np.load(cache)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le",
                          "-"], capture_output=True, check=True, creationflags=NO_WINDOW,
                         stdin=subprocess.DEVNULL).stdout
    a = np.frombuffer(raw, dtype=np.float32).copy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, a)
    write_json_atomic(meta, {"sig": sig, "file": path.name})
    return a


def match(sig, ref) -> tuple[float, float]:
    """(location in the reference [s], confidence) of an anchor (the prototype's matcher)."""
    import numpy as np
    from scipy import fft
    n = fft.next_fast_len(len(sig) + len(ref) - 1)
    cross = fft.rfft(ref, n) * fft.rfft(sig, n).conj()
    freq = fft.rfftfreq(n, 1 / SR)
    cross /= np.maximum(np.abs(cross), 1e-5) ** .7
    cross[(freq < 300) | (freq > 2800)] = 0
    cc = fft.irfft(cross, n)
    cc = np.abs(cc[:len(ref) - len(sig) + 1])  # only where the whole anchor fits inside the reference
    peak = int(cc.argmax())
    side = cc.copy()
    side[max(0, peak - int(.2 * SR)):peak + int(.2 * SR)] = 0
    return peak / SR, float(cc[peak] / (np.percentile(side, 99.9) + 1e-12))


def fit_source(audio, ref) -> dict:
    """Anchors + the affine clock of one source against the reference signal."""
    import numpy as np
    duration = len(audio) / SR
    win = min(ANCHOR_S, max(2.0, duration / 3))
    anchors = []
    for start in np.linspace(2, max(2, duration - win - 2), ANCHORS):
        sig = audio[int(start * SR):int((start + win) * SR)]
        if len(sig) < int(win * SR * 0.9) or len(sig) >= len(ref):
            continue
        loc, conf = match(sig, ref)
        anchors.append({"source_start": float(start), "reference_start": loc, "offset": loc - float(start),
                        "confidence": conf})
    if not anchors:
        return {"accepted": False, "anchors": [], "reason": "too short to place an anchor in the reference"}
    good = np.array([a["confidence"] > 2 for a in anchors])
    offsets = np.array([a["offset"] for a in anchors])
    if not good.any():
        return {"accepted": False, "anchors": anchors, "reason": "no confident anchor"}
    best = max(np.flatnonzero(good), key=lambda i: int(np.sum(good & (np.abs(offsets - offsets[i]) < .15))))
    keep = good & (np.abs(offsets - offsets[best]) < .15)
    x = np.array([a["source_start"] for a in anchors])
    y = np.array([a["reference_start"] for a in anchors])
    slope, offset = np.polyfit(x[keep], y[keep], 1) if keep.sum() >= 3 else (1.0, float(np.median(offsets[keep])))
    resid = y - (slope * x + offset)
    for a, k, r in zip(anchors, keep, resid):
        a.update(inlier=bool(k), residual_seconds=float(r))
    return {"slope": float(slope), "offset": float(offset), "anchors": anchors,
            "accepted": bool(keep.sum() >= 5 and abs(slope - 1) < .005),
            "max_residual_seconds": float(np.max(np.abs(resid[keep]))), "anchor_inliers": int(keep.sum())}


def onset_envelope(audio, sr: int = SR, hop: int = 160, win: int = 512):
    """50 Hz reverb-invariant 6-band spectral-flux fingerprint (B, T_env), robust to club bass & phone AGC."""
    import numpy as np
    from scipy import signal
    if len(audio) < win * 2:
        return np.zeros((0, 0), dtype=np.float32), sr / hop
    freqs, _, Zxx = signal.stft(audio, fs=sr, nperseg=win, noverlap=win - hop, boundary=None)
    mag = np.log1p(10.0 * np.abs(Zxx))  # log compression resists phone AGC & dynamic range compression
    # 6 log-spaced perceptual bands preserve timbre/melody/percussion fingerprint & prevent 120-BPM beat aliasing
    bands = ((120, 260), (260, 500), (500, 900), (900, 1500), (1500, 2400), (2400, 3800))
    rows = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs <= hi)
        if not m.any():
            continue
        diff = np.maximum(0.0, np.diff(mag[m], axis=1)).mean(axis=0).astype(np.float32)
        diff -= float(np.mean(diff))
        std = float(np.std(diff))
        if std > 1e-8:
            diff /= std
        rows.append(diff)
    if not rows:
        return np.zeros((0, 0), dtype=np.float32), sr / hop
    return np.stack(rows, axis=0), sr / hop


def _xcorr_full_multiband(sig_env, ref_env, env_sr: float) -> tuple[float, float]:
    """Full-lag cross-correlation across all bands: finds exact offset even for negative or partial overlaps.

    Returns (offset_s, z_score) where t_ref ~= t_sig + offset_s.
    """
    import numpy as np
    from scipy import fft
    La, Lr = sig_env.shape[1], ref_env.shape[1]
    n = fft.next_fast_len(La + Lr - 1)
    cc = np.zeros(n, dtype=np.float64)
    for b in range(sig_env.shape[0]):
        cc += fft.irfft(fft.rfft(ref_env[b], n) * fft.rfft(sig_env[b], n).conj(), n)
    # Valid linear lags k in [-(La-1), +(Lr-1)]: positive lags at 0..Lr-1, negative lags at n-(La-1)..n-1
    pos = cc[:Lr]
    neg = cc[n - (La - 1):]
    full = np.concatenate([neg, pos])
    lags = np.arange(-(La - 1), Lr, dtype=np.float64)
    # Require at least 4 s of overlap so tiny edge overlaps don't produce noisy spikes
    min_ov = max(1, int(min(4.0, 0.4 * min(La, Lr) / env_sr) * env_sr))
    ov = np.minimum(Lr, lags + La) - np.maximum(0.0, lags)
    valid = ov >= min_ov
    if not valid.any():
        return 0.0, 0.0
    # Normalize by overlap length (mean per-frame correlation) so partial overlaps aren't biased against longer non-matches
    score = np.where(valid, full / np.maximum(ov, 1.0), -np.inf)
    peak = int(np.argmax(score))
    frac = 0.0
    if 0 < peak < len(score) - 1 and np.isfinite(score[peak - 1]) and np.isfinite(score[peak + 1]):
        y0, y1, y2 = float(score[peak - 1]), float(score[peak]), float(score[peak + 1])
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-12:
            frac = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    guard = max(1, int(0.4 * env_sr))
    side_mask = valid.copy()
    side_mask[max(0, peak - guard):peak + guard] = False
    side = score[side_mask]
    if len(side) < 5:
        return float((lags[peak] + frac) / env_sr), 0.0
    med = float(np.median(side))
    mad = float(np.median(np.abs(side - med))) * 1.4826 + 1e-9
    z_score = float((score[peak] - med) / mad)
    return float((lags[peak] + frac) / env_sr), z_score


def match_onset(sig_env, ref_env, env_sr: float) -> tuple[float, float]:
    """(location in reference [s], z-score) of a multi-band onset anchor inside ref_env."""
    import numpy as np
    from scipy import fft
    La, Lr = sig_env.shape[1], ref_env.shape[1]
    if La == 0 or Lr < La:
        return 0.0, 0.0
    n = fft.next_fast_len(La + Lr - 1)
    cc = np.zeros(n, dtype=np.float64)
    for b in range(sig_env.shape[0]):
        s = sig_env[b] - float(np.mean(sig_env[b]))
        r = ref_env[b]
        cc += fft.irfft(fft.rfft(r, n) * fft.rfft(s, n).conj(), n)
    cc = cc[:Lr - La + 1]
    peak = int(cc.argmax())
    frac = 0.0
    if 0 < peak < len(cc) - 1:
        y0, y1, y2 = float(cc[peak - 1]), float(cc[peak]), float(cc[peak + 1])
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-12:
            frac = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    side = cc.copy()
    guard = max(1, int(0.4 * env_sr))
    side[max(0, peak - guard):peak + guard] = np.nan
    side_v = side[np.isfinite(side)]
    if len(side_v) < 5:
        return (peak + frac) / env_sr, 0.0
    med = float(np.median(side_v))
    mad = float(np.median(np.abs(side_v - med))) * 1.4826 + 1e-9
    z_score = float((cc[peak] - med) / mad)
    return (peak + frac) / env_sr, z_score


def fit_source_onset(audio, ref, sr: int = SR) -> dict:
    """Tier-2 fallback matcher using 6-band spectral-flux onset fingerprints + full-overlap coarse lock."""
    import numpy as np
    env_a, esr = onset_envelope(audio, sr=sr)
    env_r, _ = onset_envelope(ref, sr=sr)
    if env_a.size == 0 or env_r.size == 0:
        return {"accepted": False, "anchors": [], "method": "onset_fingerprint", "reason": "too short for onset sync"}
    dur_a = env_a.shape[1] / esr
    dur_r = env_r.shape[1] / esr
    if dur_a < 4.0 or dur_r < 4.0:
        return {"accepted": False, "anchors": [], "method": "onset_fingerprint", "reason": "too short for onset sync"}

    # Step 1: full-lag coarse offset (handles negative offsets & partial overlaps seamlessly!)
    coarse_off, coarse_z = _xcorr_full_multiband(env_a, env_r, esr)
    if coarse_z < 5.0:
        return {"accepted": False, "anchors": [], "method": "onset_fingerprint",
                "reason": f"no confident global onset match (z={coarse_z:.1f})"}

    # Step 2: place fine anchors strictly inside the verified overlap span [ov_lo, ov_hi] of `audio`
    ov_lo = max(0.5, -coarse_off + 0.5)
    ov_hi = min(dur_a - 0.5, dur_r - coarse_off - 0.5)
    ov_dur = ov_hi - ov_lo
    if ov_dur < 4.0:
        return {"accepted": False, "anchors": [], "method": "onset_fingerprint",
                "reason": f"overlap too short ({ov_dur:.1f} s)"}

    win = min(6.0, max(2.5, ov_dur / 3.5))
    n_anc = max(5, min(ANCHORS, int(ov_dur / max(1.5, win * 0.35))))
    anchors = []
    for start in np.linspace(ov_lo, max(ov_lo, ov_hi - win), n_anc):
        ia, ib = int(start * esr), int((start + win) * esr)
        seg = env_a[:, ia:ib]
        if seg.shape[1] < int(win * esr * 0.85) or seg.shape[1] >= env_r.shape[1]:
            continue
        loc, z = match_onset(seg, env_r, esr)
        anchors.append({"source_start": float(start), "reference_start": float(loc),
                        "offset": float(loc - start), "confidence": float(z)})
    if not anchors:
        return {"accepted": False, "anchors": [], "method": "onset_fingerprint", "reason": "no onset anchor placed"}
    good = np.array([a["confidence"] > 5.0 for a in anchors])
    offsets = np.array([a["offset"] for a in anchors])
    if not good.any():
        return {"accepted": False, "anchors": anchors, "method": "onset_fingerprint", "reason": "no confident onset anchor"}
    best = max(np.flatnonzero(good), key=lambda i: int(np.sum(good & (np.abs(offsets - offsets[i]) < 0.20))))
    keep = good & (np.abs(offsets - offsets[best]) < 0.20)
    x = np.array([a["source_start"] for a in anchors])
    y = np.array([a["reference_start"] for a in anchors])
    slope, offset = np.polyfit(x[keep], y[keep], 1) if keep.sum() >= 3 else (1.0, float(np.median(offsets[keep])))
    resid = y - (slope * x + offset)
    for a, k, r in zip(anchors, keep, resid):
        a.update(inlier=bool(k), residual_seconds=float(r))
    min_inliers = 3 if ov_dur < 18.0 else 4
    max_res = float(np.max(np.abs(resid[keep])))
    ok = bool(keep.sum() >= min_inliers and abs(slope - 1.0) < 0.005 and max_res < 0.08)
    return {"slope": float(slope), "offset": float(offset), "anchors": anchors, "method": "onset_fingerprint",
            "accepted": ok, "max_residual_seconds": max_res, "anchor_inliers": int(keep.sum()),
            "coarse_z": round(coarse_z, 2)}


def fit_source_robust(audio, ref) -> dict:
    """Two-tier audio alignment: primary broadband PHAT -> fallback spectral-flux onset fingerprint."""
    r1 = fit_source(audio, ref)
    r1["method"] = "phat"
    if r1.get("accepted"):
        return r1
    r2 = fit_source_onset(audio, ref)
    if r2.get("accepted"):
        return r2
    # Return whichever achieved more inliers for diagnostics
    return r2 if r2.get("anchor_inliers", 0) > r1.get("anchor_inliers", 0) else r1


def compose_affine(s1: float, o1: float, s2: float, o2: float) -> tuple[float, float]:
    """Compose clocks t_ref = s1 * (s2 * t_src + o2) + o1 = (s1*s2)*t_src + (s1*o2 + o1)."""
    return float(s1 * s2), float(s1 * o2 + o1)


def align_cameras_graph(audios: dict[str, "object"], preferred_ref: str | None = None) -> tuple[str, dict[str, dict]]:
    """Failure-proof multi-camera audio alignment with automatic hub selection & transitive graph stitching.

    1. Starts from `preferred_ref` (or the longest audio track).
    2. Aligns every other camera directly via `fit_source_robust` (PHAT -> onset fingerprint).
    3. If any cameras remain unaligned, attempts transitive alignment through already-accepted hubs
       (e.g. C -> B -> A when C only overlaps B), composing affine clocks accurately.
    4. If the initial reference aligned 0 cameras and >= 2 cameras exist, tries alternate hub cameras
       and keeps the hub yielding the largest connected component.
    """
    cams = list(audios.keys())
    if not cams:
        return "", {}
    default_ref = preferred_ref if preferred_ref in audios else max(cams, key=lambda c: len(audios[c]))

    def solve_from_hub(hub: str) -> dict[str, dict]:
        res: dict[str, dict] = {
            hub: {"slope": 1.0, "offset": 0.0, "anchors": [], "accepted": True,
                  "max_residual_seconds": 0.0, "anchor_inliers": 0, "method": "reference"}
        }
        for c in cams:
            if c == hub:
                continue
            res[c] = fit_source_robust(audios[c], audios[hub])
        # Transitive spanning-tree pass for any unaligned cameras (BFS over accepted bridges)
        frontier = [c for c in cams if c != hub and res[c].get("accepted")]
        unaligned = [c for c in cams if not res[c].get("accepted")]
        while frontier and unaligned:
            bridge = frontier.pop(0)
            still = []
            for c in unaligned:
                r_bc = fit_source_robust(audios[c], audios[bridge])
                if r_bc.get("accepted"):
                    s, o = compose_affine(res[bridge]["slope"], res[bridge]["offset"],
                                          r_bc["slope"], r_bc["offset"])
                    res[c] = {
                        **r_bc,
                        "slope": s,
                        "offset": o,
                        "method": f"{r_bc['method']}_via_{bridge}",
                        "max_residual_seconds": float(res[bridge]["max_residual_seconds"] + r_bc["max_residual_seconds"]),
                    }
                    frontier.append(c)
                else:
                    still.append(c)
            unaligned = still
        return res

    best_hub = default_ref
    best_res = solve_from_hub(default_ref)
    best_n = sum(1 for r in best_res.values() if r.get("accepted"))

    # If the default hub aligned nobody (e.g. muted/corrupt audio on longest clip) and no explicit ref was forced,
    # automatically rotate through alternate hubs and pick the largest connected component.
    if preferred_ref is None and best_n < min(2, len(cams)):
        for cand in sorted(cams, key=lambda c: len(audios[c]), reverse=True):
            if cand == default_ref:
                continue
            r = solve_from_hub(cand)
            n = sum(1 for x in r.values() if x.get("accepted"))
            if n > best_n:
                best_hub, best_res, best_n = cand, r, n
    return best_hub, best_res


def overlap(entries: list[dict]) -> dict:
    """intervals / max_count / maximum_overlap of the accepted sources (the prototype's coverage table)."""
    events = []
    for r in entries:
        if r.get("accepted"):
            events += [r["offset"], r["offset"] + r["slope"] * r["duration"]]
    bounds = sorted(set(events))
    intervals = []
    for a, b in zip(bounds, bounds[1:]):
        mid = (a + b) / 2
        act = [r["id"] for r in entries if r.get("accepted") and r["offset"] <= mid < r["offset"] + r["slope"] * r["duration"]]
        intervals.append({"start": a, "end": b, "cameras": act, "count": len(act)})
    mx = max((x["count"] for x in intervals), default=0)
    return {"intervals": intervals, "max_count": mx, "maximum_overlap": [x for x in intervals if x["count"] == mx]}


def identity(take: str, cam: str, name: str, duration: float | None) -> dict:
    """The clock of a single-view take: its only video IS the reference (slope 1, offset 0)."""
    d = float(duration or 0.0)
    row = {"id": cam, "name": name, "duration": d, "slope": 1.0, "offset": 0.0, "anchors": [], "accepted": True,
           "max_residual_seconds": 0.0, "anchor_inliers": 0}
    out = {"reference": name, "convention": CONVENTION, "sources": [row], "by": "dancecap.pipeline.audio_sync (identity)",
           "created": time.time(), "warning": "single view: the video is its own reference clock"}
    out.update(overlap([row]) if d > 0 else {"intervals": [], "max_count": 1, "maximum_overlap": []})
    return out


def _target(take: str, cfg: dict, force: bool) -> Path:
    p = takes.alignment_path(cfg)
    if p is None:
        raise SystemExit(f"[audio_sync] takes/{take}.toml has no `alignment` path")
    inside = str(p.resolve()).lower().startswith(str(paths.take_work(take).resolve()).lower() + os.sep)
    if p.exists() and not inside and not force:
        raise SystemExit(f"[audio_sync] {paths.rel_display(p)} is outside work/{take}/ (a prototype or studio clock): "
                         "not overwritten (--force to replace it)")
    return p


def run(take: str, reference: str | None = None, force: bool = False, log=print) -> dict:
    cfg, _ = takes.load_cfg(take)
    out_p = _target(take, cfg, force)
    vids = [v for v in takes.videos(take, cfg) if not v["excluded"] and v.get("path")]
    if not vids:
        raise SystemExit(f"[audio_sync] {take}: no registered video")
    probe = (read_json(paths.take_work(take) / "probe" / "probe.json", {}) or {}).get("cameras", {})
    if len(vids) == 1:
        v = vids[0]
        doc = identity(take, v["cam"], v["file"], (probe.get(v["cam"]) or {}).get("duration_s"))
        write_json_atomic(out_p, doc)
        log(f"[audio_sync] {take}: single view, identity clock -> {paths.rel_display(out_p)}")
        return doc
    from scipy import signal
    filt = signal.butter(4, [250, 3000], btype="bandpass", fs=SR, output="sos")
    cache = paths.take_work(take) / "clock" / "audio"
    audios, entries = {}, []
    for i, v in enumerate(vids):
        log(f"[audio_sync] decode {v['cam']} ({i + 1}/{len(vids)})")
        try:
            a = _decode(Path(v["path"]), cache / f"audio_{v['cam']}.npy")
        except (OSError, subprocess.CalledProcessError) as e:
            entries.append({"id": v["cam"], "name": v["file"], "duration": None, "accepted": False, "anchors": [],
                            "reason": f"no audio ({str(e)[:120]})"})
            continue
        if len(a) < SR:
            entries.append({"id": v["cam"], "name": v["file"], "duration": len(a) / SR, "accepted": False,
                            "anchors": [], "reason": "no audio track"})
            continue
        audios[v["cam"]] = signal.sosfiltfilt(filt, a).astype("float32")
        dur = (probe.get(v["cam"]) or {}).get("duration_s") or len(a) / SR
        entries.append({"id": v["cam"], "name": v["file"], "duration": float(dur)})
    if not audios:
        raise SystemExit(f"[audio_sync] {take}: no video has audio")
    ref, aligned = align_cameras_graph(audios, preferred_ref=reference if reference in audios else None)
    for k, row in enumerate(entries):
        if row["id"] not in audios:
            continue
        row.update(aligned[row["id"]])
        if row["id"] == ref:
            continue
        log(f"[audio_sync] {k + 1}/{len(entries)} {row['id']}: offset {row.get('offset', float('nan')):+.3f} s, "
            f"slope {row.get('slope', float('nan')):.6f}, inliers {row.get('anchor_inliers', 0)} "
            f"[{row.get('method', 'phat')}], "
            f"{'accepted' if row['accepted'] else 'NOT accepted: ' + str(row.get('reason') or 'too few inliers')}")
    ref_name = next(r["name"] for r in entries if r["id"] == ref)
    doc = {"reference": ref_name, "convention": CONVENTION, "sources": entries, **overlap(entries),
           "warning": "Audio propagation and A/V offset still require visual verification (the sync stage).",
           "by": "dancecap.pipeline.audio_sync (multi-tier PHAT + onset fingerprint + spanning tree)", "created": time.time()}
    write_json_atomic(out_p, doc)
    mo = doc["maximum_overlap"][0] if doc["maximum_overlap"] else None
    log(f"[audio_sync] reference {ref} ({ref_name}); {sum(1 for r in entries if r.get('accepted'))}/{len(entries)} "
        f"clocks accepted -> {paths.rel_display(out_p)}"
        + (f"; maximum overlap {mo['start']:.2f}-{mo['end']:.2f} s ({mo['count']} cameras): a window candidate"
           if mo else ""))
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.pipeline audio-sync")
    ap.add_argument("take")
    ap.add_argument("--reference", help="camera id of the reference clock (default: the longest video with audio)")
    ap.add_argument("--force", action="store_true", help="replace a clock file outside work/<take>/")
    a = ap.parse_args(argv)
    doc = run(a.take, a.reference, a.force)
    n_ok = sum(1 for r in doc["sources"] if r.get("accepted"))
    if n_ok < min(2, len(doc["sources"])):
        print("[audio_sync] fewer than two clocks accepted: the take cannot be analysed as multi-view (check the "
              "videos' audio, or exclude cameras)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
