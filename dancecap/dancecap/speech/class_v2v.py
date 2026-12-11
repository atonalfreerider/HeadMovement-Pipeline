"""The online class re-voiced: every teaching sentence of the iPhone recording, converted audio-to-audio into the speaker's own cloned
ElevenLabs voice ("Larissa", "Kadu"), checked with a transcription, assembled on the compact film clock.

    python -m dancecap.speech.class_v2v spans    <work/take>               splice.json spans = cue windows snapped to whole sentences
    python -m dancecap.speech.class_v2v plan     <work/take>               pieces.json from speech/scribe_iphone.json + splice.json
    python -m dancecap.speech.class_v2v convert  <work/take> [--only ids] [--tries 3]
    python -m dancecap.speech.class_v2v assemble <work/take>               film/audio/class_voices.wav + film/audio/class_voices.json

Pieces are single sentences (2-9 s) of one speaker, cut from the iPhone audio (the cleanest source: close, one mic). Each piece is sent through
speech-to-speech (timing and prosody of the original are kept), transcribed again (ElevenLabs scribe) and compared with the transcript words;
the try with the lowest word error rate wins (up to --tries settings variants). Voices of real people go only to the owner's own ElevenLabs
account (the owner's instruction for this class, 2026-12-10). The key is read from file by narrate_tts._key and never printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import requests

from .narrate_tts import API, _key, synth, voice_id
from .voice_to_voice import cut, duration

STS_MODEL = "eleven_multilingual_sts_v2"
VOICES = {"speaker_0": "Kadu", "speaker_1": "Larissa"}
VARIANTS = [
    {"stability": 0.5, "similarity_boost": 0.85, "style": 0.0, "use_speaker_boost": True},
    {"stability": 0.8, "similarity_boost": 0.9, "style": 0.0, "use_speaker_boost": True},
    {"stability": 0.3, "similarity_boost": 0.8, "style": 0.1, "use_speaker_boost": True},
    {"stability": 0.65, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": False},
]
PAD = 0.15
WER_OK = 0.12


def norm_words(text: str) -> list[str]:
    return [w for w in re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " ")).split() if w]


def wer(ref: list[str], hyp: list[str]) -> float:
    n, m = len(ref), len(hyp)
    d = list(range(m + 1))
    for i in range(1, n + 1):
        prev, d[0] = d[0], i
        for j in range(1, m + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    return d[m] / max(n, 1)


def scribe(path: Path) -> dict:
    with open(path, "rb") as f:
        r = requests.post(f"{API}/v1/speech-to-text", headers={"xi-api-key": _key()},
                          data={"model_id": "scribe_v1", "timestamps_granularity": "word", "tag_audio_events": "false", "language_code": "eng"},
                          files={"file": (path.name, f, "audio/wav")}, timeout=600)
    if r.status_code != 200:
        raise SystemExit(f"[scribe] {path.name}: HTTP {r.status_code}: {r.text[:200]}")
    return r.json()


def sts(vid: str, src: Path, dst: Path, settings: dict, seed: int | None = None) -> int:
    data = {"model_id": STS_MODEL, "voice_settings": json.dumps(settings), "remove_background_noise": "true"}
    if seed is not None:
        data["seed"] = str(seed)
    with open(src, "rb") as f:
        r = requests.post(f"{API}/v1/speech-to-speech/{vid}?output_format=mp3_44100_128", headers={"xi-api-key": _key()}, data=data,
                          files={"audio": (src.name, f, "audio/wav")}, timeout=300)
    if r.status_code != 200:
        raise SystemExit(f"[sts] {src.name}: HTTP {r.status_code}: {r.text[:300]}")
    mp3 = dst.with_suffix(".mp3")
    mp3.write_bytes(r.content)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-ar", "48000", "-ac", "1", str(dst)], check=True)
    mp3.unlink()
    return int(r.headers.get("character-cost", 0) or 0)


def segment_all(words: list[dict]) -> list[dict]:
    """sentence pieces of the whole class: one speaker, split at sentence ends (>= 0.9 s), pauses > 0.8 s, and commas of a piece over 7 s"""
    pieces, cur = [], None
    for w in words:
        end_sentence = bool(re.search(r"[.?!]['\"]?$", w["text"]))
        new = cur is None or cur["speaker"] != w["speaker_id"] or w["start"] - cur["t1"] > 0.8 or (cur["t1"] - cur["t0"] > 7.0 and cur["text"].endswith(","))
        if new:
            if cur:
                pieces.append(cur)
            cur = {"speaker": w["speaker_id"], "t0": w["start"], "t1": w["end"], "text": w["text"], "words": [w["text"]]}
        else:
            cur["t1"] = w["end"]
            cur["text"] += " " + w["text"]
            cur["words"].append(w["text"])
        if end_sentence and cur["t1"] - cur["t0"] >= 0.9:
            pieces.append(cur)
            cur = None
    if cur:
        pieces.append(cur)
    out = []
    for p in sorted(pieces, key=lambda q: q["t0"]):
        dur = p["t1"] - p["t0"]
        overlap = any(o is not p and o["speaker"] != p["speaker"] and o["t0"] < p["t1"] and o["t1"] > p["t0"] for o in pieces)
        p["backchannel"] = dur < 1.6 and overlap
        if out and out[-1]["speaker"] == p["speaker"] and dur < 1.0 and p["t0"] - out[-1]["t1"] < 0.5 and not p["backchannel"]:
            out[-1]["t1"] = p["t1"]
            out[-1]["text"] += " " + p["text"]
            out[-1]["words"] += p["words"]
            continue
        out.append(p)
    return out


def spans_from_cues(work: Path, pre: float = 3.0, post: float = 4.0, gap: float = 30.0) -> None:
    """splice.json spans = the cue windows (cue - pre .. cue + post, merged within gap), snapped outward to whole sentences of the class"""
    sc = json.loads((work / "speech" / "scribe_iphone.json").read_text())
    words = [w for w in sc["words"] if w["type"] == "word"]
    allp = segment_all(words)
    cues = json.loads((work / "speech" / "cues.json").read_text())
    ws = []
    for c in cues:
        a, b = max(0.0, c["t0"] - pre), c["t1"] + post
        if ws and a - ws[-1]["b"] <= gap:
            ws[-1]["b"] = max(ws[-1]["b"], b)
            ws[-1]["cues"].append(c["id"])
        else:
            ws.append({"a": a, "b": b, "cues": [c["id"]]})
    for w in ws:
        for p in allp:
            if p["t0"] - 0.05 <= w["a"] < p["t1"]:
                w["a"] = p["t0"]
            if p["t0"] < w["b"] <= p["t1"] + 0.05:
                w["b"] = p["t1"]
        w["a"], w["b"] = round(max(0.0, w["a"] - 0.35), 2), round(w["b"] + 0.5, 2)
    merged = []
    for w in ws:
        if merged and w["a"] <= merged[-1]["b"]:
            merged[-1]["b"] = max(merged[-1]["b"], w["b"])
            merged[-1]["cues"] += w["cues"]
        else:
            merged.append(w)
    t = 0.0
    for i, w in enumerate(merged):
        w["id"] = "ABCDEFGH"[i]
        w["compact_a"] = round(t, 2)
        t += w["b"] - w["a"]
        w["compact_b"] = round(t, 2)
    spec = json.loads((work / "splice.json").read_text())
    spec["spans"], spec["total_s"] = merged, round(t, 2)
    (work / "splice.json").write_text(json.dumps(spec, indent=1))
    for w in merged:
        print(f"{w['id']} iPhone {w['a']:.1f}-{w['b']:.1f} compact {w['compact_a']:.1f}-{w['compact_b']:.1f} {len(w['cues'])} cues")
    print(f"total {t:.1f} s = {t / 60:.2f} min")


def plan(work: Path) -> None:
    sc = json.loads((work / "speech" / "scribe_iphone.json").read_text())
    spec = json.loads((work / "splice.json").read_text())
    words = [w for w in sc["words"] if w["type"] == "word"]
    out = []
    for p in segment_all(words):
        for sp in spec["spans"]:
            if p["t0"] >= sp["a"] - 0.01 and p["t1"] <= sp["b"] + 0.01:
                p["span"] = sp["id"]
                out.append(p)
                break
    for i, p in enumerate(out):
        p["id"] = f"p{i:03d}"
        p["voice"] = VOICES[p["speaker"]]
        p["dur"] = round(p["t1"] - p["t0"], 2)
    (work / "speech").mkdir(exist_ok=True)
    (work / "speech" / "pieces.json").write_text(json.dumps(out, indent=1))
    secs = sum(p["dur"] for p in out if not p["backchannel"])
    print(f"{len(out)} pieces, {secs:.0f} s to convert ({sum(1 for p in out if p['backchannel'])} back-channel dropped)")


def convert(work: Path, only: list[str] | None, tries: int) -> None:
    sp = work / "speech"
    pieces = json.loads((sp / "pieces.json").read_text())
    out = sp / "v2v"
    out.mkdir(exist_ok=True)
    src_audio = sp / "iphone_audio48k.wav"
    vids = {v: voice_id(v) for v in set(VOICES.values())}
    ledger = sp / "v2v_ledger.jsonl"
    for p in pieces:
        if p["backchannel"] or (only and p["id"] not in only):
            continue
        wj = out / f"{p['id']}.json"
        prev = json.loads(wj.read_text()) if wj.exists() else None
        if prev and prev.get("done") and (prev["ok"] or tries <= prev.get("tries", 3)):
            continue
        a, b = p["t0"] - PAD, p["t1"] + PAD
        srcw = out / f"{p['id']}.src.wav"
        cut(src_audio, a, b, srcw)
        ref = norm_words(p["text"])
        best = None
        for k in range(tries):
            dst = out / f"{p['id']}.t{k}.wav"
            if not dst.exists():
                cost = sts(vids[p["voice"]], srcw, dst, VARIANTS[k % len(VARIANTS)], seed=None if k < len(VARIANTS) else 1000 + k)
                with open(ledger, "a") as lf:
                    lf.write(json.dumps({"id": p["id"], "try": k, "chars": cost}) + "\n")
            tr = scribe(dst)
            hyp = [w for w in tr["words"] if w["type"] == "word"]
            e = wer(ref, norm_words(" ".join(w["text"] for w in hyp)))
            d = duration(dst)
            drift = abs(d - (b - a)) / (b - a)
            print(f"{p['id']} {p['voice']:7s} try{k} wer {e:.2f} dur {d:.2f}/{b - a:.2f}  {p['text'][:60]}", flush=True)
            cand = {"try": k, "wer": e, "dur": d, "drift": drift, "wav": dst.name,
                    "words": [{"text": w["text"], "start": w["start"], "end": w["end"]} for w in hyp]}
            if best is None or (e + 2 * drift) < (best["wer"] + 2 * best["drift"]):
                best = cand
            if e <= WER_OK and drift < 0.04:
                break
        rec = {"id": p["id"], "speaker": p["speaker"], "voice": p["voice"], "text": p["text"], "src_t": [a, b], "best": best,
               "ok": best["wer"] <= 0.25 and best["drift"] < 0.06, "done": True, "tries": tries}
        wj.write_text(json.dumps(rec, indent=1))
        if not rec["ok"]:
            print(f"  !! {p['id']} needs a retake or text-to-speech fallback (wer {best['wer']:.2f}, drift {best['drift']:.2f})", flush=True)


def fallback(work: Path) -> None:
    """pieces the speech-to-speech could not read: text-to-speech of the transcript sentence in the same cloned voice, time-fitted
    (atempo 0.8-1.3) to the sentence's window; pieces under 1.0 s (back-channel 'yeah', 'exactly') are dropped"""
    sp = work / "speech"
    pieces = json.loads((sp / "pieces.json").read_text())
    out = sp / "v2v"
    vids = {v: voice_id(v) for v in set(VOICES.values())}
    for i, p in enumerate(pieces):
        wj = out / f"{p['id']}.json"
        if not wj.exists():
            continue
        rec = json.loads(wj.read_text())
        if rec["ok"]:
            continue
        if p["dur"] < 1.0:
            rec["drop"] = True
            wj.write_text(json.dumps(rec, indent=1))
            print(f"{p['id']} dropped ({p['dur']:.2f} s: {p['text']!r})")
            continue
        same = [q for q in pieces if q["voice"] == p["voice"]]
        k = same.index(p)
        tts = out / "tts"
        tts.mkdir(exist_ok=True)
        r = synth(vids[p["voice"]], {"id": p["id"], "text": p["text"]}, tts, same[k - 1]["text"] if k else None, same[k + 1]["text"] if k + 1 < len(same) else None)
        want = p["t1"] - p["t0"] + 2 * PAD
        ratio = max(0.8, min(1.3, r["duration_s"] / want))
        dst = out / f"{p['id']}.tts.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tts / f"{p['id']}.wav"), "-af", f"atempo={ratio:.4f},apad", "-t", f"{want:.3f}", str(dst)], check=True)
        words = [{"text": w["text"], "start": w["start"] / ratio, "end": w["end"] / ratio} for w in r["words"]]
        rec["best"] = {"try": "tts", "wer": 0.0, "dur": want, "drift": 0.0, "wav": dst.name, "words": words}
        rec["ok"], rec["tts"] = True, True
        wj.write_text(json.dumps(rec, indent=1))
        print(f"{p['id']} {p['voice']} tts fallback x{ratio:.2f}  {p['text'][:60]}", flush=True)


def assemble(work: Path) -> None:
    import numpy as np
    import soundfile as sf
    sp = work / "speech"
    spec = json.loads((work / "splice.json").read_text())
    pieces = {p["id"]: p for p in json.loads((sp / "pieces.json").read_text())}
    spans = {s["id"]: s for s in spec["spans"]}
    sr = 48000
    total = int((spec["total_s"] + 1.0) * sr)
    mix = np.zeros(total, np.float32)
    lines = []
    for pid, p in pieces.items():
        wj = sp / "v2v" / f"{pid}.json"
        if p["backchannel"] or not wj.exists():
            continue
        rec = json.loads(wj.read_text())
        if rec.get("drop"):
            continue
        s = spans[p["span"]]
        x, r = sf.read(sp / "v2v" / rec["best"]["wav"])
        assert r == sr
        t0 = rec["src_t"][0] - s["a"] + s["compact_a"]
        i0 = int(round(t0 * sr))
        mix[i0:i0 + len(x)] += x[: max(0, total - i0)].astype(np.float32)
        ldir = work / "film" / "audio" / "lines"
        ldir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(sp / "v2v" / rec["best"]["wav"]), "-ar", "48000", "-ac", "1", str(ldir / f"{pid}.wav")], check=True)
        lines.append({"id": pid, "speaker": p["voice"], "span": p["span"], "film_t": round(t0, 3), "dur": round(len(x) / sr, 3), "text": p["text"],
                      "iphone_t": [p["t0"], p["t1"]], "wer": round(rec["best"]["wer"], 3), "ok": rec["ok"],
                      "words": [{"text": w["text"], "start": round(t0 + w["start"], 3), "end": round(t0 + w["end"], 3)} for w in rec["best"]["words"]]})
    (work / "film" / "audio").mkdir(parents=True, exist_ok=True)
    raw = work / "film" / "audio" / "class_voices_raw.wav"
    sf.write(raw, mix, sr)
    dst = work / "film" / "audio" / "class_voices.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af", "loudnorm=I=-16:TP=-1.5:LRA=9", "-ar", "48000", str(dst)], check=True)
    (work / "film" / "audio" / "class_voices.json").write_text(json.dumps(sorted(lines, key=lambda l: l["film_t"]), indent=1))
    print(f"{len(lines)} lines -> {dst}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m dancecap.speech.class_v2v")
    ap.add_argument("cmd", choices=["spans", "plan", "convert", "fallback", "assemble"])
    ap.add_argument("work", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--tries", type=int, default=3)
    a = ap.parse_args(argv)
    {"spans": lambda: spans_from_cues(a.work), "plan": lambda: plan(a.work), "convert": lambda: convert(a.work, a.only, a.tries), "fallback": lambda: fallback(a.work), "assemble": lambda: assemble(a.work)}[a.cmd]()


if __name__ == "__main__":
    main()
