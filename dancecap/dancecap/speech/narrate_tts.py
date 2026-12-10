"""ElevenLabs text-to-speech narration with word timings, for the narrated 2D films.

    python -m dancecap.speech.narrate_tts <script.json> <out_dir> [--voice JohnV4] [--only ID ...]

script.json: {"voice": "JohnV4", "lines": [{"id": "l01", "text": "..."}, ...]}

Per line it writes <out_dir>/<id>.wav (48 kHz mono) and <out_dir>/<id>.words.json
({"text","duration_s","words":[{"text","start","end"}]}), and finally <out_dir>/lines.json.
A line whose text and voice settings are unchanged is not re-synthesised (cache by hash).
The key is read from ELEVEN_API_KEY_FILE (default ~/secrets/eleven-key.txt) and never printed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import urllib.request
from pathlib import Path

API = "https://api.elevenlabs.io"
MODEL = "eleven_multilingual_v2"
SETTINGS = {"stability": 0.5, "similarity_boost": 0.8, "style": 0.15, "use_speaker_boost": True, "speed": 1.0}


def _key() -> str:
    kf = Path(os.environ.get("ELEVEN_API_KEY_FILE", str(Path.home() / "secrets" / "eleven-key.txt")))
    return kf.read_text(encoding="utf-8").strip()


def _req(path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(API + path, data=data, headers={"xi-api-key": _key(), "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=180) as f:
        return json.load(f)


def voice_id(name: str) -> str:
    for v in _req("/v2/voices?page_size=100")["voices"]:
        if v["name"].strip().lower() == name.strip().lower() or v["voice_id"] == name:
            return v["voice_id"]
    raise SystemExit(f"voice {name!r} not found")


def _words(al: dict) -> list[dict]:
    chars, t0s, t1s = al["characters"], al["character_start_times_seconds"], al["character_end_times_seconds"]
    out, cur, s, e = [], "", None, None
    for c, a, b in zip(chars, t0s, t1s):
        if c.isspace():
            if cur:
                out.append({"text": cur, "start": round(s, 3), "end": round(e, 3)})
            cur, s = "", None
            continue
        if s is None:
            s = a
        cur += c
        e = b
    if cur:
        out.append({"text": cur, "start": round(s, 3), "end": round(e, 3)})
    return out


def synth(vid: str, line: dict, out: Path, prev: str | None, nxt: str | None) -> dict:
    settings = {**SETTINGS, **line.get("settings", {})}
    # "say": what the voice speaks when it differs from the caption text (a respelling for stress or a vowel: "Kadú" for ka-DOO); the
    # words keep the caption's spelling when both have the same word count. "take": a new number re-synthesises an unchanged line
    say = line.get("say", line["text"])
    key = [vid, MODEL, settings, line["text"]] + ([say] if say != line["text"] else []) + ([line["take"]] if line.get("take") else [])
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    wj = out / f"{line['id']}.words.json"
    if wj.exists() and json.loads(wj.read_text()).get("hash") == h and (out / f"{line['id']}.wav").exists():
        return json.loads(wj.read_text())
    body = {"text": say, "model_id": MODEL, "voice_settings": settings}
    if prev:
        body["previous_text"] = prev
    if nxt:
        body["next_text"] = nxt
    d = _req(f"/v1/text-to-speech/{vid}/with-timestamps?output_format=mp3_44100_128", body)
    mp3 = out / f"{line['id']}.mp3"
    mp3.write_bytes(base64.b64decode(d["audio_base64"]))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-ar", "48000", "-ac", "1", str(out / f"{line['id']}.wav")], check=True)
    mp3.unlink()
    words = _words(d.get("normalized_alignment") or d["alignment"])
    shown = line["text"].split()
    if say != line["text"] and len(shown) == len(words):
        for w, t in zip(words, shown):
            w["text"] = t
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(out / f"{line['id']}.wav")], capture_output=True, text=True).stdout.strip())
    rec = {"id": line["id"], "text": line["text"], "hash": h, "duration_s": round(dur, 3), "words": words}
    wj.write_text(json.dumps(rec, indent=1))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("out")
    ap.add_argument("--voice")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    sc = json.loads(Path(a.script).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vid = voice_id(a.voice or sc.get("voice", "JohnV4"))
    lines = sc["lines"]
    recs = []
    for i, ln in enumerate(lines):
        if a.only and ln["id"] not in a.only:
            continue
        prev = lines[i - 1].get("say", lines[i - 1]["text"]) if i else None
        nxt = lines[i + 1].get("say", lines[i + 1]["text"]) if i + 1 < len(lines) else None
        r = synth(vid, ln, out, prev, nxt)
        recs.append({k: r[k] for k in ("id", "text", "duration_s")})
        print(f"{r['id']}: {r['duration_s']:.2f}s  {len(r['words'])} words")
    if not a.only:
        (out / "lines.json").write_text(json.dumps({"voice": vid, "model": MODEL, "lines": recs}, indent=1))
        print(f"total {sum(r['duration_s'] for r in recs):.1f}s over {len(recs)} lines")


if __name__ == "__main__":
    main()
