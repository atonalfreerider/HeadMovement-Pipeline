"""A real person's words from a noisy recording, re-voiced by ElevenLabs speech-to-speech with that person's own cloned voice
(the owner's rule: take the loudest, cleanest source among the cameras, then voice-to-voice). Timing is kept, so the
transcript's word times still caption it.

    python -m dancecap.speech.voice_to_voice <clips.json> <out_dir> [--only ID ...]

clips.json: {"voice": "<voice id or name>", "source": "<audio file>", "transcript": "<transcript.json>" (optional),
             "transcript_to_source": [slope, offset] (source s = slope * transcript s + offset; default [1, 0]),
             "pad_s": 0.12, "clips": [{"id": "lv01", "t": [a, b] (TRANSCRIPT seconds), "speaker": "Larissa", "text"?: "..."}]}

Per clip: <out_dir>/<id>.src.wav (the cut, loudness-normalised, band-limited), <id>.wav (48 kHz mono, the new voice) and
<id>.words.json ({"text","duration_s","words":[{"text","start","end"}]}, word times from the transcript, relative to the clip).
Cached by a hash of the cut and the settings. The key is read from ELEVEN_API_KEY_FILE (default ~/secrets/eleven-key.txt) and
never printed; everything runs on this PC.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import requests

from .narrate_tts import API, _key, voice_id

STS_MODEL = "eleven_multilingual_sts_v2"
SETTINGS = {"stability": 0.5, "similarity_boost": 0.85, "style": 0.0, "use_speaker_boost": True}


def cut(source: Path, a: float, b: float, dst: Path) -> None:
    """[a, b] of the source as 48 kHz mono: speech band (80 Hz - 9 kHz), light denoise, loudness -20 LUFS"""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(source), "-ac", "1", "-ar", "48000",
                    "-af", "highpass=f=80,lowpass=f=9000,afftdn=nf=-30,loudnorm=I=-20:TP=-2:LRA=11", str(dst)], check=True)


def sts(vid: str, src: Path, dst: Path) -> None:
    with open(src, "rb") as f:
        r = requests.post(f"{API}/v1/speech-to-speech/{vid}?output_format=mp3_44100_128",
                          headers={"xi-api-key": _key()},
                          data={"model_id": STS_MODEL, "voice_settings": json.dumps(SETTINGS), "remove_background_noise": "true"},
                          files={"audio": (src.name, f, "audio/wav")}, timeout=300)
    if r.status_code != 200:
        raise SystemExit(f"[v2v] {src.name}: HTTP {r.status_code}: {r.text[:300]}")
    mp3 = dst.with_suffix(".mp3")
    mp3.write_bytes(r.content)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-ar", "48000", "-ac", "1", str(dst)], check=True)
    mp3.unlink()


def duration(p: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                                capture_output=True, text=True).stdout.strip())


def transcript_words(tr: dict, a: float, b: float) -> list[tuple[str, float, float]]:
    out = []
    for s in tr.get("segments", []):
        for w, ws, we in s.get("words", []):
            if ws >= a - 0.05 and we <= b + 0.05:
                out.append((w.strip(), float(ws), float(we)))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m dancecap.speech.voice_to_voice")
    ap.add_argument("clips")
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    spec_p = Path(a.clips)
    spec = json.loads(spec_p.read_text())
    root = spec_p.parent
    source = (root / spec["source"]).resolve()
    tr = json.loads((root / spec["transcript"]).read_text()) if spec.get("transcript") else {}
    slope, off = spec.get("transcript_to_source", [1.0, 0.0])
    pad = float(spec.get("pad_s", 0.12))
    vid = spec["voice"] if len(spec["voice"]) >= 20 else voice_id(spec["voice"])
    a.out.mkdir(parents=True, exist_ok=True)
    for c in spec["clips"]:
        if a.only and c["id"] not in a.only:
            continue
        t0, t1 = float(c["t"][0]) - pad, float(c["t"][1]) + pad
        s0, s1 = slope * t0 + off, slope * t1 + off
        src = a.out / f"{c['id']}.src.wav"
        h = hashlib.sha1(json.dumps([vid, STS_MODEL, SETTINGS, str(source), round(s0, 3), round(s1, 3)]).encode()).hexdigest()[:16]
        wj = a.out / f"{c['id']}.words.json"
        if wj.exists() and json.loads(wj.read_text()).get("hash") == h and (a.out / f"{c['id']}.wav").exists():
            print(f"{c['id']}: cached", flush=True)
            continue
        cut(source, s0, s1, src)
        sts(vid, src, a.out / f"{c['id']}.wav")
        words = [{"text": w, "start": round(ws - t0, 3), "end": round(we - t0, 3)} for w, ws, we in transcript_words(tr, *c["t"])]
        text = c.get("text") or " ".join(w["text"] for w in words)
        rec = {"id": c["id"], "text": text, "speaker": c.get("speaker", ""), "hash": h, "source": source.name,
               "source_s": [round(s0, 3), round(s1, 3)], "transcript_s": [round(t0, 3), round(t1, 3)],
               "duration_s": round(duration(a.out / f"{c['id']}.wav"), 3), "words": words}
        wj.write_text(json.dumps(rec, indent=1))
        print(f"{c['id']}: {rec['duration_s']:.2f}s  {text}", flush=True)


if __name__ == "__main__":
    main()
