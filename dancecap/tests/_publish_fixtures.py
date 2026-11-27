"""A synthetic class export for the publish / headset-route tests (tmp tree only, never the real work/)."""
import json
import wave
from pathlib import Path

from _pipeline_fixtures import make_take

CAPTURE = "07_Synth"
CONSENT_OK = '\n[consent]\nlead = { publication = true, cloud_processing = true }\n' \
             'follow = { publication = true, cloud_processing = true }\n'
# an explicit "no" for one dancer: informational only, it never blocks publishing (owner decision 2026-11-26)
CONSENT_HALF = '\n[consent]\nlead = { publication = true }\nfollow = { publication = false }\n'


def write_wav(p: Path, seconds: float = 12.0, rate: int = 8000) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(int(seconds * rate) * 2))
    return p


def make_class(root: Path, take: str = "synthclass", consent: str = CONSENT_OK, capture: str = CAPTURE,
               splats: bool = True) -> Path:
    make_take(root, take, extra=consent)
    src = root / "work" / take / "export" / capture
    src.mkdir(parents=True, exist_ok=True)
    (src / "capture.json").write_text(json.dumps({"version": 3, "audio": "audio.wav", "times": "times.json",
                                                  "smplx": {"lead": "smplx_lead.bin"}}))
    (src / "times.json").write_text(json.dumps([round(i / 10, 2) for i in range(100)]))   # 0 .. 9.9 s
    write_wav(src / "audio.wav")
    (src / "smplx_lead.bin").write_bytes(b"\x01" * 4000)
    (src / "smplx_lead_skin.bin").write_bytes(b"\x02" * 1000)
    (src / "figure1.json").write_text("[]")
    (src / "timing.json").write_text("{}")
    (src / "video_meta.json").write_text(json.dumps({"duration": 9.9, "frame_count": 100,
                                                     "location": "+40.7-074.0/"}))
    (src / "capture.json.meta").write_text("unity")
    (src / "take.hmj").write_text("x")
    (src / "clip.mp4").write_bytes(b"\x00" * 100)
    (src / "unknown_extra.txt").write_text("not on the keep list")
    (src / "cameras").mkdir(exist_ok=True)
    (src / "cameras" / "cameras.json").write_text("{}")
    (src / "moves").mkdir(exist_ok=True)
    (src / "moves" / "moves.json").write_text("[]")
    if splats:
        for tier in ("quest_10k", "quest_8k"):
            d = src / "splats" / tier
            d.mkdir(parents=True, exist_ok=True)
            (d / "lead.splatav").write_bytes(tier.encode() * 50)
            (d / "lead.json").write_text(json.dumps({"tier": tier}))
            (d / "lead.json.meta").write_text("unity")
        (src / "splats" / "lead.splatav").write_bytes(b"full" * 500)
        (src / "splats" / "lead.json").write_text("{}")
    return src
