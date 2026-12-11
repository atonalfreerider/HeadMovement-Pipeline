"""A NARRATED story film (vertical 9:16 first) from a shot plan: the dancer's own voice-over (TTS lines from
dancecap.speech.narrate_tts, plus optional clips of real speech), over the capture's song, with directed camera shots,
slow motion and 3D call-outs. Writes everything the viewer's film director and recorder read (docs: film/INTERFACE.md):

    python -m dancecap.film_story build work/<take>/film/plan.json [--install]

  <film dir>/direction.json               segments (film/dance/speed, camera, layers, annotations, chapter cards)
  <film dir>/narration/timeline.json      lines + 9:16 caption chunks with per-word FILM times (speaker colours)
  <film dir>/audio/<name>_mix.wav         48 kHz stereo, sample 0 = film 0: narration over the song; the song is LOCKED to dance
                                          time in 1x shots and free-runs (from the shot's dance start) under slow motion, with
                                          crossfades at every shot change, ducked under speech
  <film dir>/audio/make_film_mix.py       the recorder's freshness hook (re-runs this build)
  --install copies direction + narration + audio into head-movement/Assets/StreamingAssets/<capture>/film/

PLAN (JSON): {name, title, subtitle?, capture, take, voice_dir (TTS out dir, relative to the plan), music (capture audio.wav,
relative to the plan), time_to_audio (capture.json), dance_start, gap_s, lead_in_s, tail_s,
  speakers: {John: "#hex", Larissa: "#hex"}, clips: [{id, wav, text, speaker, words: [[w, s, e], ...]}],
  shots: [{id, chapter?: {title, subtitle?, kind?}, camera: {...}, narration: [line ids], dance?: start (default: continue the
           previous 1x shot), speed?: 1.0, min_s?, layers?: {...}, annotations?: [...] (film_in_segment relative to the shot),
           view_state?}]}
A shot lasts max(min_s, lead_in + its narration + gaps); its dance span is that length x speed.

Camera POV shots (fly_to_camera / camera_tour) follow the owner's rules (memory: pov-film-rules): the splat dancers fade out as
the camera's video fades in (layer avatars_fade_with_video; only the skeletons are drawn over real footage), and the 9:16 view
of a landscape camera pans smoothly with the dancers: camera.crop is planned from the dancers' union box (dancers/roles.json, the
camera's sync delta applied) with dancecap.recap_pov.crop_track, the longest smoothing that keeps them in view (plan "pov_crop":
{smooth_s: [1.4, 1.0, 0.7], fill, top, min_inside}; "crop": false on a shot turns it off).
clip_dirs: [dir, ...] (relative to the plan): every <id>.words.json there (dancecap.speech.voice_to_voice) is a clip with its speaker.
Insert shots ({"insert": {"video": mp4 (relative to the plan), "speaker"?}}) are real footage from another capture (the recap): the
viewer renders a calm placeholder under them; `finish` overlays the clips (0.25 s cross-fades) and burns their captions:

    python -m dancecap.film_story finish <plan.json> <recording.mp4> [--out final.mp4]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .take import WORKSPACE

SR = 48000
STREAMING = WORKSPACE / "head-movement" / "Assets" / "StreamingAssets"
CAP_CHARS, CAP_LINES = 24, 2          # 9:16 caption chunk: 2 lines x 24 characters (film_recap_captions)

BASE_LAYERS = {"skeleton_mode": "rhythm", "room": False, "skeleton_lines": 0.6, "floorcraft": "off", "counterbalance": False,
               "moves": False, "graph_inset": False, "hud": False, "floor": True, "traces": False, "neck": False,
               "beat_counter": False}


def read_wav(path: Path) -> np.ndarray:
    """any audio file -> float32 (n, 2) at 48 kHz (ffmpeg decode)"""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2).copy()


def write_wav(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-", "-c:a", "pcm_s16le",
                        str(path)], input=np.ascontiguousarray(x, "<f4").tobytes(), check=True)
    assert p.returncode == 0


def load_lines(plan: dict, root: Path) -> dict:
    """id -> {text, wav, dur, words [(text, s, e)], speaker}"""
    vdir = root / plan["voice_dir"]
    script = json.loads((vdir / "lines.json").read_text()) if (vdir / "lines.json").exists() else {}
    out = {}
    for f in sorted(vdir.glob("*.words.json")):
        lid = f.name[:-len(".words.json")]
        w = json.loads(f.read_text())
        out[lid] = {"text": w.get("text") or "", "wav": vdir / f"{lid}.wav", "dur": float(w.get("duration_s", w.get("duration", 0.0))),
                    "words": [(x["text"], float(x["start"]), float(x["end"])) for x in w["words"]], "speaker": plan.get("voice_speaker", "John")}
    for d in plan.get("clip_dirs", []):
        for f in sorted((root / d).glob("*.words.json")):
            w = json.loads(f.read_text())
            lid = f.name[:-len(".words.json")]
            out[lid] = {"text": w.get("text") or "", "wav": (root / d / f"{lid}.wav").resolve(), "dur": float(w["duration_s"]),
                        "words": [(x["text"], float(x["start"]), float(x["end"])) for x in w["words"]], "speaker": w.get("speaker", "")}
    for c in plan.get("clips", []):
        wav = (root / c["wav"]).resolve()
        dur = len(read_wav(wav)) / SR
        out[c["id"]] = {"text": c["text"], "wav": wav, "dur": dur, "words": [(w, float(s), float(e)) for w, s, e in c["words"]],
                        "speaker": c.get("speaker", "")}
    if isinstance(script, dict):
        for ln in script.get("lines", []):
            if ln.get("id") in out and not out[ln["id"]]["text"]:
                out[ln["id"]]["text"] = ln.get("text", "")
    return out


def layout_timed(plan: dict, lines: dict) -> tuple[list[dict], list[dict]]:
    """TIMED plans (a recorded class: the teachers' sentences stay where they were spoken): every shot gives its dance span
    "dance": [d0, d1] (consecutive shots tile the dance clock) and its "speed"; a line with "t" (the dance time of its first
    sample, plan.clips[].t) is placed at its shot's film start + (t - d0) / speed. Speech never sits in a slow shot (checked)."""
    shots, placed, film = [], [], 0.0
    for sh in plan["shots"]:
        d0, d1 = (float(x) for x in sh["dance"])
        speed = float(sh.get("speed", 1.0))
        length = (d1 - d0) / speed
        shots.append({**sh, "film": [round(film, 3), round(film + length, 3)], "dance_span": [round(d0, 3), round(d1, 3)], "speed": speed})
        film += length
    for c in plan.get("clips", []):
        t = float(c["t"])
        sh = next((x for x in shots if x["dance_span"][0] - 1e-6 <= t < x["dance_span"][1]), None)
        if sh is None:
            raise SystemExit(f"[film_story] clip {c['id']} at dance time {t:.2f} is outside every shot")
        if abs(sh["speed"] - 1.0) > 1e-6:
            raise SystemExit(f"[film_story] clip {c['id']} (t {t:.2f}) sits in slow-motion shot {sh['id']}: speech must stay at 1x")
        placed.append({"id": c["id"], "film_start": round(sh["film"][0] + (t - sh["dance_span"][0]), 3), "shot": sh["id"]})
    return shots, sorted(placed, key=lambda p: p["film_start"])


def layout(plan: dict, lines: dict) -> tuple[list[dict], list[dict]]:
    """shots with film/dance spans + placed narration [{id, film_start, ...}]"""
    if plan.get("timed"):
        return layout_timed(plan, lines)
    gap, lead = float(plan.get("gap_s", 0.45)), float(plan.get("lead_in_s", 0.6))
    film, dance_next = 0.0, float(plan["dance_start"])   # (timed plans use layout_timed)
    shots, placed = [], []
    for sh in plan["shots"]:
        speed = float(sh.get("speed", 1.0))
        t = film + float(sh.get("lead_in_s", lead))
        for lid in sh.get("narration", []):
            if lid not in lines:
                raise SystemExit(f"[film_story] shot {sh['id']}: narration line {lid!r} has no audio")
            placed.append({"id": lid, "film_start": round(t, 3), "shot": sh["id"]})
            t += lines[lid]["dur"] + gap
        length = max(float(sh.get("min_s", 0.0)), t - film + float(sh.get("tail_s", 0.0)))
        d0 = float(sh["dance"]) if "dance" in sh else dance_next
        d1 = d0 + length * speed
        if abs(speed - 1.0) < 1e-6 and not sh.get("no_advance"):
            dance_next = d1
        shots.append({**sh, "film": [round(film, 3), round(film + length, 3)], "dance_span": [round(d0, 3), round(d1, 3)], "speed": speed})
        film += length
    return shots, placed


def caption_chunks(lid: str, words: list, start: float, speaker: str, colour: str | None, cap_chars: int = CAP_CHARS, cap_lines: int = CAP_LINES) -> list[dict]:
    """greedy 9:16 chunks: words fill lines of <= CAP_CHARS characters, CAP_LINES lines per chunk; times in film seconds"""
    groups, cur, lines_, line = [], [], [], ""
    for w, s, e in words:
        cand = (line + " " + w).strip()
        if len(cand) > cap_chars and line:
            lines_.append(line)
            line = w
            if len(lines_) == cap_lines:
                groups.append((cur, lines_))
                cur, lines_ = [], []
        else:
            line = cand
        cur.append((w, s, e))
    if line:
        lines_.append(line)
    if cur:
        groups.append((cur, lines_))
    chunks = [{"line": lid, "show": round(start + ws[0][1], 3), "hide": round(start + ws[-1][2] + 0.25, 3), "lines": ls,
               "words": [{"text": w, "start": round(start + s, 3), "end": round(start + e, 3)} for w, s, e in ws],
               "speaker": speaker, **({"color": colour} if colour else {})} for ws, ls in groups]
    for a, b in zip(chunks, chunks[1:]):       # a chunk holds until the next one of the same line shows
        a["hide"] = round(max(min(a["hide"], b["show"]), b["show"] - 0.02), 3)
    return chunks


def active_rms(x: np.ndarray) -> float:
    """RMS of the speech frames (50 ms frames within 30 dB of the loudest)"""
    m = x.mean(axis=1) if x.ndim == 2 else x
    k = int(0.05 * SR)
    f = m[: len(m) // k * k].reshape(-1, k)
    r = np.sqrt((f ** 2).mean(axis=1)) + 1e-9
    act = r > r.max() * 10 ** (-30 / 20)
    return float(np.sqrt((r[act] ** 2).mean())) if act.any() else float(r.mean())


def build_mix(plan: dict, root: Path, shots: list, placed: list, lines: dict, film_end: float) -> np.ndarray:
    song = read_wav((root / plan["music"]).resolve()) if plan.get("music") else None
    t2a = float(plan.get("time_to_audio", 0.0))
    n = int(round(film_end * SR))
    music = np.zeros((n, 2), np.float32)
    xf = int(0.35 * SR)
    for sh in shots if song is not None else []:
        f0, f1 = (int(round(x * SR)) for x in sh["film"])
        a0 = int(round((sh["dance_span"][0] + t2a) * SR))
        seg = song[max(a0, 0): max(a0, 0) + (f1 - f0) + xf]   # 1x: locked; slow: free-running bed from the shot's dance start
        if len(seg) < (f1 - f0) + xf:
            seg = np.pad(seg, ((0, (f1 - f0) + xf - len(seg)), (0, 0)))
        env = np.ones(len(seg), np.float32)
        env[:xf] = np.linspace(0, 1, xf) if f0 > 0 else 1.0
        env[-xf:] = np.linspace(1, 0, xf)
        end = min(n, f0 + len(seg))
        music[f0:end] += (seg[:end - f0] * env[:end - f0, None])
    voice = np.zeros((n, 2), np.float32)
    duck = np.zeros(n, np.float32)
    level = {p["id"]: active_rms(read_wav(lines[p["id"]]["wav"])) for p in placed}
    target = float(np.median(list(level.values()))) if level else 1.0
    for p in placed:
        ln = lines[p["id"]]
        x = read_wav(ln["wav"])
        # every line at the same speech level (TTS lines and re-voiced clips differ by a few dB), then any per-line trim
        gain = float(plan.get("clip_gain", {}).get(p["id"], 1.0)) * (target / max(level[p["id"]], 1e-6))
        s0 = int(round(p["film_start"] * SR))
        e0 = min(n, s0 + len(x))
        voice[s0:e0] += x[:e0 - s0] * gain
        duck[max(0, s0 - int(0.25 * SR)): min(n, e0 + int(0.4 * SR))] = 1.0
    # smooth the duck envelope (250 ms ramps)
    k = int(0.25 * SR)
    duck = np.convolve(duck, np.ones(k) / k, mode="same").astype(np.float32)
    g_music = float(plan.get("music_gain", 0.55)) * (1.0 - duck * (1.0 - float(plan.get("music_duck", 0.22))))
    # fade the song in at the start and out at the end
    fi, fo = int(1.0 * SR), int(2.5 * SR)
    g_music[:fi] *= np.linspace(0, 1, fi)
    g_music[-fo:] *= np.linspace(1, 0, fo)
    mix = music * g_music[:, None] + voice * float(plan.get("voice_gain", 1.0))
    peak = float(np.abs(mix).max()) or 1.0
    if plan.get("timed"):    # the class voices only: -16 LUFS-ish speech level instead of peak-normalising a quiet track
        return (mix * min(0.89 / peak, 4.0)).astype(np.float32)
    return (mix * (0.89 / peak)).astype(np.float32)


POV_MODES = ("fly_to_camera", "camera_tour")


class _PovData:
    """per camera of the take: the dancers' union box (fractions of the frame) at dance time, for the 9:16 crop"""

    def __init__(self, work: Path):
        self.work = work
        rp = work / "dancers" / "roles.json"
        self.roles = json.loads(rp.read_text())["cams"] if rp.exists() else {}
        op = work / "sync" / "offsets.json"
        offs = json.loads(op.read_text()).get("offsets", {}) if op.exists() else {}
        self.delta = {c: (float(v.get("delta", 0.0)) if v.get("use", True) else 0.0) for c, v in offs.items()}
        self.cache = {}
        self.head_room = 0.07                                       # headroom above the highest joint (fraction of the frame height): the halo above the head

    def _from_fit(self, cam: str):
        """no per-camera detections on this machine: the dancers' union box from the take's 3D fit projected into the (static) camera -
        both dancers, a dancer marked `absent` (not measured / off screen) left out"""
        from .recap_pov import PhoneData
        import json as _j
        try:
            smd = "smplx_pin" if (self.work / "smplx_pin").exists() else "smplx_k2arm"
            L = np.load(self.work / smd / "lead.npz", allow_pickle=True)
            F = np.load(self.work / smd / "follow.npz", allow_pickle=True)
            c = np.load(self.work / "cameras" / f"{cam}.npz", allow_pickle=True)
            sim = _j.loads((self.work / "cameras" / "world_from_sfm.json").read_text())
        except Exception:
            return None
        sc, Rw, tw = float(sim["s"]), np.asarray(sim["R"], float), np.asarray(sim["t"], float)
        R = (np.asarray(c["R"], float) @ Rw.T)[0]
        tv = (sc * np.asarray(c["tvec"], float) - np.einsum("fij,j->fi", np.asarray(c["R"], float) @ Rw.T, tw))[0]
        K = np.asarray(c["K"], float)[0]
        Wd, Hd = (2 * K[0, 2], 2 * K[1, 2])
        tt = np.asarray(F["t"], float)
        absent = np.asarray(L["absent"], bool) if "absent" in L.files else np.zeros(len(tt), bool)
        LJ, FJ = np.asarray(L["joints"]), np.asarray(F["joints"])
        step = 5                                                     # 6 Hz is plenty for a smoothed crop
        idx = np.arange(0, len(tt), step)
        box = np.zeros((len(idx), 4))
        ok = np.zeros(len(idx), bool)
        for n, i in enumerate(idx):
            pts = [FJ[i][:22]]
            if not absent[i]:
                pts.append(LJ[i][:22])
            P = np.concatenate(pts, axis=0)
            pc = P @ R.T + tv
            if (pc[:, 2] <= 0.1).any():
                continue
            uv = pc[:, :2] / pc[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
            pad = 0.012 * Wd
            box[n] = [(uv[:, 0].min() - pad) / Wd, (uv[:, 1].min() - pad - self.head_room * Hd) / Hd, (uv[:, 0].max() + pad) / Wd, (uv[:, 1].max() + pad) / Hd]
            ok[n] = True
        return PhoneData(cam=cam, t=tt[idx], ok=ok, box=np.clip(box, 0.0, 1.0), size=(int(Wd), int(Hd)))

    def phone(self, cam: str):
        from .recap_pov import PhoneData
        if cam in self.cache:
            return self.cache[cam]
        ph = None
        if cam not in self.roles:
            ph = self._from_fit(cam)
            self.cache[cam] = ph
            return ph
        if cam in self.roles:
            fj = json.loads((self.work / "frames" / cam / "frames.json").read_text())
            W, H = int(fj["width"]), int(fj["height"])
            fr = self.roles[cam]["frames"]
            t = np.array([float(f["t"]) for f in fr]) + self.delta.get(cam, 0.0)
            box = np.zeros((len(fr), 4))
            ok = np.zeros(len(fr), bool)
            for i, f in enumerate(fr):
                bs = [f[r]["box"] for r in ("lead", "follow") if f.get(r) and f[r].get("box") is not None]
                if len(bs) == 2:
                    b = np.array(bs, float)
                    box[i] = [b[:, 0].min() / W, b[:, 1].min() / H, b[:, 2].max() / W, b[:, 3].max() / H]
                    ok[i] = True
            ph = PhoneData(cam=cam, t=t, ok=ok, box=np.clip(box, 0.0, 1.0), size=(W, H))
        self.cache[cam] = ph
        return ph


def pov_crop(pd: _PovData, cam: str, d0: float, d1: float, opts: dict) -> dict | None:
    """the smoothest crop that keeps the dancers in view (crop_track at decreasing smoothing until min_inside holds)"""
    from .recap_pov import PovCfg, crop_track
    ph = pd.phone(cam)
    if ph is None:
        return None
    best = None
    for sm in opts.get("smooth_s", [1.4, 1.0, 0.7]):
        cfg = PovCfg(smooth_s=float(sm), fill=float(opts.get("fill", 0.55)), top=float(opts.get("top", 0.42)), min_zoom=float(opts.get("min_zoom", 1.07)))
        cr = crop_track(ph, d0, d1, cfg)
        cr["smooth_s"] = sm
        if best is None or cr["inside"] > best["inside"] + 0.02:
            best = cr
        if cr["inside"] >= float(opts.get("min_inside", 0.95)):
            return cr
    return best


def build(plan_path: Path, install: bool) -> Path:
    plan = json.loads(plan_path.read_text())
    root = plan_path.parent
    lines = load_lines(plan, root)
    shots, placed = layout(plan, lines)
    film_end = shots[-1]["film"][1] + float(plan.get("tail_s", 1.5))
    shots[-1]["film"][1] = round(film_end, 3)
    sp = shots[-1]
    sp["dance_span"][1] = round(sp["dance_span"][0] + (film_end - sp["film"][0]) * sp["speed"], 3)
    name = plan["name"]

    from .take import Take
    try:
        pd = _PovData(Take.load(plan["take"]).work)
    except Exception:
        pd = _PovData(Path(__file__).resolve().parents[1] / "work" / plan["take"])
    pd.head_room = float(plan.get("pov_crop", {}).get("head_room", 0.07))
    segs, chapters, ci, inserts = [], [], 0, []
    for k, sh in enumerate(shots):
        f0, f1 = sh["film"]
        layers = dict(BASE_LAYERS)
        cam = dict(sh["camera"])
        if cam.get("mode") in POV_MODES:
            layers["avatars_fade_with_video"] = True     # no splats over real footage: skeletons only
        layers.update(sh.get("layers", {}))
        fw = cam.pop("fade_out_at_word", None)
        if cam.get("mode") == "fly_to_camera" and fw:
            # v6 ("removes the background" should show the background disappear): the POV's video fades out on a narration word and the
            # eye stays at the lens (pull_back_s 0) - the rest of the shot is the splats from the phone's point of view
            pl = next(p for p in placed if p["id"] == fw["line"] and p["shot"] == sh["id"])
            wt = pl["film_start"] + next(s_ for w_, s_, e_ in lines[fw["line"]]["words"] if w_.strip(".,!?").lower() == fw["word"].lower())
            wt += float(fw.get("offset_s", 0.0))
            cam["fade_out_s"] = float(fw.get("fade_s", 1.0))
            cam["pull_back_s"] = 0.0
            cam["hold_s"] = round(max(0.2, wt - f0 - float(cam.get("fly_s", 0.0)) - float(cam.get("fade_in_s", 0.0))), 3)
            print(f"  {sh['id']}: video fades out at {fw['word']!r} (film {wt:.2f} s) over {cam['fade_out_s']} s", flush=True)
        elif cam.get("mode") == "fly_to_camera" and cam.get("hold_s") == "auto":   # the POV holds for the rest of the shot
            cam["hold_s"] = round(max(0.5, (f1 - f0) - sum(float(cam.get(k, 0.0)) for k in ("fly_s", "fade_in_s", "fade_out_s", "pull_back_s"))), 3)
        if cam.get("mode") == "fly_to_camera" and cam.get("crop", True) is not False and not isinstance(cam.get("crop"), dict):
            cr = pov_crop(pd, str(cam["camera"]), sh["dance_span"][0] - 1.0, sh["dance_span"][1] + 1.0, plan.get("pov_crop", {}))
            if cr:
                cam["crop"] = cr
                print(f"  crop {sh['id']} cam {cam['camera']}: inside {cr['inside']:.2f} zoom~{cr['zoom_median']:.2f} smooth {cr['smooth_s']}s", flush=True)
        elif cam.get("crop") is False:
            cam.pop("crop")
        if sh.get("insert"):
            ins = sh["insert"]
            inserts.append({"shot": sh["id"], "film": [f0, f1], "video": str((root / ins["video"]).resolve()),
                            "lines": list(sh.get("narration", []))})
        seg = {"id": sh["id"], "film": [f0, f1], "dance": sh["dance_span"], "speed": sh["speed"], "camera": cam,
               "view_state": sh.get("view_state", {"fly_to_camera": "pov", "overhead_floorcraft": "overhead"}.get(sh["camera"]["mode"], "orbit")),
               "layers": layers, "annotations": sh.get("annotations", []), "audio": "locked", "status": "ok"}
        if sh.get("chapter"):
            ci += 1
            ch = sh["chapter"]
            card_len = float(ch.get("card_s", 2.6))
            seg["chapter"] = ch["title"]
            seg["chapter_card"] = {"kind": ch.get("kind", "chapter"), "index": ci, "title": ch["title"],
                                   **({"subtitle": ch["subtitle"]} if ch.get("subtitle") else {}),
                                   "film_in": 0.0, "film_out": round(min(card_len, f1 - f0), 3)}
            chapters.append({"title": ch["title"], "segment": sh["id"], "film_s": f0})
        segs.append(seg)

    dance_lo = min(s["dance_span"][0] for s in shots)
    dance_hi = max(s["dance_span"][1] for s in shots)
    direction = {
        "version": 1, "kind": "direction", "name": name, "title": plan["title"], "capture": plan["capture"], "take": plan["take"],
        "time_base": "FILM seconds; each segment maps film [f0,f1] to dance [d0,d1] (reference seconds) at its speed",
        "dance_range": [round(dance_lo, 3), round(dance_hi, 3)],
        "created": "generated by dancecap.film_story (python -m dancecap.film_story build <plan.json>): edit the plan, not this file",
        "audio": {"film_mix": f"audio/{name}_mix.wav"},
        "avatar_opacity": float(plan.get("avatar_opacity", 1.0)),
        "presets": {"vertical": {"width": 1080, "height": 1920, "fps": 30, "safe": {"top_frac": 0.14, "bottom_frac": 0.2}},
                    "horizontal": {"width": 1920, "height": 1080, "fps": 30, "safe": {"top_frac": 0.1, "bottom_frac": 0.2}, "legend_scale": 1.5}},
        "segments": segs, "chapters": chapters, "post_inserts": inserts,
        **({"camera_names": plan["camera_names"]} if plan.get("camera_names") else {}),
        "timeline": {"film_duration_s": round(film_end, 3), "dance_span_s": round(dance_hi - dance_lo, 3), "inserts": [],
                     "narration_lines": len(placed)},
    }
    out = root
    (out / "direction.json").write_text(json.dumps(direction, indent=1))

    colours = plan.get("speakers", {})
    tl_lines, chunks, chunks_h = [], [], []
    for p in placed:
        ln = lines[p["id"]]
        st = p["film_start"]
        tl_lines.append({"id": p["id"], "text": ln["text"], "audio": str(Path(ln["wav"]).name), "status": "ok",
                         "clip_start": st, "clip_end": round(st + ln["dur"], 3), "film_start": st,
                         "speech_end": round(st + (ln["words"][-1][2] if ln["words"] else ln["dur"]), 3)})
        chunks += caption_chunks(p["id"], ln["words"], st, ln["speaker"], colours.get(ln["speaker"]))
        chunks_h += caption_chunks(p["id"], ln["words"], st, ln["speaker"], colours.get(ln["speaker"]), 36, 2)
    timeline = {"direction": name, "voice": plan.get("voice", ""), "model": plan.get("voice_model", ""), "lines": tl_lines,
                "captions": {"vertical": chunks, "horizontal": chunks_h}}
    (out / "narration").mkdir(exist_ok=True)
    (out / "narration" / "timeline.json").write_text(json.dumps(timeline, indent=1))

    mix = build_mix(plan, root, shots, placed, lines, film_end)
    write_wav(out / "audio" / f"{name}_mix.wav", mix)
    hook = out / "audio" / "make_film_mix.py"
    hook.write_text("# freshness hook for the viewer's FilmRecorder: rebuild direction + timeline + mix from the plan\n"
                    "import subprocess, sys, pathlib\n"
                    f"subprocess.run([sys.executable, '-m', 'dancecap.film_story', 'build', r'{plan_path.resolve()}'], check=True,\n"
                    f"               cwd=r'{Path(__file__).resolve().parents[1]}')\n")
    print(f"[film_story] {name}: {len(segs)} segments, {len(placed)} narration lines, {film_end:.1f} s -> {out}", flush=True)
    for sh in shots:
        print(f"  {sh['id']:12s} film {sh['film'][0]:6.1f}-{sh['film'][1]:6.1f}  dance {sh['dance_span'][0]:6.1f}-{sh['dance_span'][1]:6.1f}"
              f"  x{sh['speed']:.2f}  {sh['camera']['mode']:18s} {','.join(sh.get('narration', []))}", flush=True)
    if install:
        dst = STREAMING / plan["capture"] / "film"
        (dst / "narration").mkdir(parents=True, exist_ok=True)
        (dst / "audio").mkdir(parents=True, exist_ok=True)
        shutil.copy2(out / "direction.json", dst / "direction.json")
        shutil.copy2(out / "narration" / "timeline.json", dst / "narration" / "timeline.json")
        shutil.copy2(out / "audio" / f"{name}_mix.wav", dst / "audio" / f"{name}_mix.wav")
        print(f"[film_story] installed -> {dst}", flush=True)
    return out


FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"   # what the viewer's LegacyRuntime font renders as on this PC


def _caption_filters(chunks: list[dict], W: int, H: int, tmp: Path) -> list[str]:
    """drawbox + drawtext for 9:16 caption chunks in the viewer's style (CaptionsOverlay: 62 px bold at 1080 wide, block bottom at
    79 % of the height, faint dark backing, the spoken word on a yellow box in dark text, the speaker's name in capitals above)"""
    from PIL import ImageFont
    u = W / 1080.0
    fpx, lh, px, py = 62 * u, 62 * u * 1.24, 26 * u, 14 * u
    font = ImageFont.truetype(FONT, int(round(fpx)))
    sp = font.getlength(" ")
    out = []
    for n, c in enumerate(chunks):
        en = f"enable='between(t,{c['show']:.3f},{c['hide']:.3f})'"
        widths = [font.getlength(l) for l in c["lines"]]
        bw, bh = max(widths) + 2 * px, len(c["lines"]) * lh + 2 * py
        bx, by = W / 2 - bw / 2, 0.79 * H - bh
        out.append(f"drawbox=x={bx:.0f}:y={by:.0f}:w={bw:.0f}:h={bh:.0f}:color=black@0.25:t=fill:{en}")
        col = c.get("color", "#FFFFFF").lstrip("#")
        words = list(c.get("words", []))
        wi = 0
        for k, line in enumerate(c["lines"]):
            cy = by + py + k * lh + lh / 2
            x = W / 2 - widths[k] / 2
            for tok in line.split():
                tf = tmp / f"w_{n}_{wi}.txt"
                tf.write_text(tok)
                ww = font.getlength(tok)
                w = words[wi] if wi < len(words) else None
                base = f"drawtext=fontfile={FONT}:textfile={tf}:fontsize={fpx:.0f}:x={x:.0f}:y={cy + fpx * 0.36:.0f}-max_glyph_a"
                if w:
                    on = f"between(t,{w['start']:.3f},{max(w['end'], w['start'] + 0.12):.3f})"
                    out.append(f"drawbox=x={x - 6 * u:.0f}:y={cy - fpx * 0.62:.0f}:w={ww + 12 * u:.0f}:h={fpx * 1.22:.0f}:color=0xFED509:t=fill:"
                               f"enable='{on}'")
                    out.append(f"{base}:fontcolor=0x1A1A1A:enable='{on}'")
                    out.append(f"{base}:fontcolor=0x{col}:borderw={max(1, round(2 * u))}:bordercolor=black@0.6:"
                               f"enable='between(t,{c['show']:.3f},{c['hide']:.3f})*not({on})'")
                else:
                    out.append(f"{base}:fontcolor=0x{col}:borderw={max(1, round(2 * u))}:bordercolor=black@0.6:{en}")
                x += ww + sp
                wi += 1
        if c.get("speaker"):
            tf = tmp / f"tag_{n}.txt"
            tf.write_text(c["speaker"].upper())
            out.append(f"drawtext=fontfile={FONT}:textfile={tf}:fontsize={fpx * 0.42:.0f}:fontcolor=0x{col}:borderw=1:bordercolor=black@0.6:"
                       f"x={bx + px * 0.4:.0f}:y={by - fpx * 0.42 - 6 * u:.0f}:{en}")
    return out


def finish(plan_path: Path, recording: Path, out: Path | None) -> Path:
    """overlay the direction's insert clips (real footage from the recap) on the viewer's recording, 0.25 s cross-fades, and burn
    their captions (the overlay covers the viewer's own); the recording's audio (the film mix) is kept as is"""
    import tempfile
    root = plan_path.parent
    d = json.loads((root / "direction.json").read_text())
    tl = json.loads((root / "narration" / "timeline.json").read_text())
    ins = d.get("post_inserts", [])
    out = out or recording.with_name(recording.stem + "_final.mp4")
    if not ins:
        shutil.copy2(recording, out)
        return out
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                            str(recording)], capture_output=True, text=True).stdout.strip().split(",")
    W, H = int(probe[0]), int(probe[1])
    lines = {l for i in ins for l in i["lines"]}
    chunks = [c for c in tl["captions"]["vertical"] if c["line"] in lines]
    tmp = Path(tempfile.mkdtemp(prefix="film_finish_"))
    xf = 0.25
    fc, last = [], "[0:v]"
    for k, i in enumerate(ins, 1):
        f0, f1 = i["film"]
        # back to back with the next insert (John v5 review, 1:00: the 3D flashed between the Kadu clip and Larissa's): this clip stays
        # opaque xf longer, under the next one's fade-in - a direct cross-fade, no dip to the recording between two recap clips
        joined = k < len(ins) and ins[k]["film"][0] - f1 < 0.05
        if joined:
            f1 = f1 + xf
        L = f1 - f0
        fade_out = "" if joined else f",fade=t=out:st={L - xf:.3f}:d={xf}:alpha=1"
        fc.append(f"[{k}:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},format=yuva420p,"
                  f"tpad=stop_mode=clone:stop_duration=3,trim=duration={L:.3f},"
                  f"fade=t=in:st=0:d={xf}:alpha=1{fade_out},setpts=PTS-STARTPTS+{f0:.3f}/TB[i{k}]")
        fc.append(f"{last}[i{k}]overlay=0:0:eof_action=pass:enable='between(t,{f0:.3f},{f1:.3f})'[v{k}]")
        last = f"[v{k}]"
    caps = _caption_filters(chunks, W, H, tmp)
    fc.append(f"{last}{','.join(caps) if caps else 'null'}[vout]")
    script = tmp / "graph.txt"
    script.write_text(";\n".join(fc))
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(recording)] + sum((["-i", i["video"]] for i in ins), []) + [
        "-filter_complex_script", str(script), "-map", "[vout]", "-map", "0:a?", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    print(f"[film_story] finish: {len(ins)} inserts, {len(chunks)} caption chunks -> {out}", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.film_story")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("plan", type=Path)
    b.add_argument("--install", action="store_true")
    f = sub.add_parser("finish")
    f.add_argument("plan", type=Path)
    f.add_argument("recording", type=Path)
    f.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.plan, a.install)
    elif a.cmd == "finish":
        finish(a.plan, a.recording, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
