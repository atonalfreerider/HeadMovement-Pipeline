"""Publish a class to the headset shelf: only what the Quest viewer plays, stored once by sha256 (docs/REMOTE_AND_HEADSET.md 5).

    python -m dancecap.publish <take|capture> --headset quest3 [--tier quest_10k] [--want]
                               [--target shelf|dir|adb] [--out DIR] [--adb SERIAL] [--dry-run]
    python -m dancecap.publish <class_id> --unpublish

CONSENT: refuses (exit 3) unless the take's [consent] has `publication = true` for BOTH dancers. The intake server
re-checks it on every headset request, so a withdrawn consent hides the class at once; --unpublish removes it for good.

WHAT A CLASS IS (the manifest's paths are relative to the headset's hm_classes/<class_id>/):
  <capture>/capture.json, smplx_*.bin (+ _skin, _face), figure*.json, times/timing/physics/counterbalance/floorcraft/
      zouk-time-analysis/video_meta/hair_groom/rhythm/shoes json, audio.wav, moves/ (if any), and ONE splat set
      <capture>/splats/<tier>/ (the mesh avatar's <role>_albedo.png only when the class has no splat set at all);
  films/<class_id>/direction.json + films/<class_id>/audio/<name>_mix.wav (+ narration/timeline*.json) + chapters.json:
      work/<take>/film/direction.json when it is a film of this capture without camera-video (POV) shots, otherwise a
      generated auto-directed heat film (dancecap.film_heat.build_direction: the capture's own audio is the mix, the
      chapters are the song structure or one chapter over the dance);
  thumbs/<class_id>.jpg: the film's poster re-encoded without metadata, or a plain generated poster (PIL).
  Never: source video, cameras/, full splats, other splat sets, *.hmj, *.mp4, Unity .meta files, location data, the room.
  version = the first 12 hex of sha256(canonical files list).

TARGETS
  shelf (default)  work/publish/blobs/sha256/<h[:2]>/<h> (hard-linked or copied),
                   work/publish/classes/<class_id>/<tier>/<version>/manifest.json, work/publish/shelf.json (written last);
                   --want marks it wanted in work/publish/headsets/<name>.json. The intake server serves it to the headset.
  dir              the class folder tree under --out/<class_id>/ (manifest.json, library_entry.json last).
  adb              the same tree pushed to /sdcard/Android/data/com.headmovement.viewer/files/hm_classes/<class_id>/ over
                   USB (mkdir -p + push + chmod 755/644, as head-movement/Tools/deploy_data.ps1; library_entry.json last).

A run outside `pipeline.local_jobs run` registers itself as a local job, so the Pipeline Monitor shows it.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import paths, takes

SCHEMA = 1
CLASS_RE = re.compile(r"^[a-z0-9_-]{1,64}$")
VERSION_RE = re.compile(r"^[0-9a-f]{12}$")
BLOB_RE = re.compile(r"^[0-9a-f]{64}$")
TIER_RE = re.compile(r"^quest_[0-9]{1,3}k$")
CAPTURE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
DEFAULT_TIER = "quest_10k"
VIEWER_PACKAGE = "com.headmovement.viewer"
HEADSET_CLASSES = f"/sdcard/Android/data/{VIEWER_PACKAGE}/files/hm_classes"

KEEP_NAMES = ("capture.json", "times.json", "timing.json", "physics.json", "counterbalance.json", "floorcraft.json",
              "zouk-time-analysis.json", "video_meta.json", "hair_groom.json", "audio.wav",
              # not in the first list of REMOTE_AND_HEADSET 5.1 but read by the viewer: the rhythm score layer of the
              # heat films and the mesh avatar's shoes (no image, no location)
              "rhythm.json", "shoes.json")
KEEP_GLOBS = ("smplx_*.bin", "figure*.json")
NEVER_SUFFIX = (".meta", ".hmj", ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".3gp", ".heic")
NEVER_DIRS = ("cameras",)
LOCATION_KEYS = re.compile(rb'"(location|gps[a-z_]*|latitude|longitude|com\.apple\.quicktime\.location[^"]*)"\s*:',
                           re.I)
VIDEO_META_KEYS = ("duration", "frame_count", "fps", "width", "height")
EXIT_CONSENT, EXIT_NO_FILM, EXIT_USAGE, EXIT_FAIL = 3, 4, 2, 1


class PublishError(Exception):
    def __init__(self, message: str, code: int = EXIT_FAIL, blocker: str | None = None):
        super().__init__(message)
        self.code, self.blocker = code, blocker


# ---------------------------------------------------------------------------------------------------------- places

def publish_dir() -> Path:
    return paths.work() / "publish"


def blob_path(h: str) -> Path:
    if not BLOB_RE.match(h or ""):
        raise ValueError("bad sha256")
    return publish_dir() / "blobs" / "sha256" / h[:2] / h


def manifest_path(class_id: str, tier: str, version: str) -> Path:
    if not (CLASS_RE.match(class_id or "") and TIER_RE.match(tier or "") and VERSION_RE.match(version or "")):
        raise ValueError("bad class id, tier or version")
    return publish_dir() / "classes" / class_id / tier / version / "manifest.json"


def shelf_path() -> Path:
    return publish_dir() / "shelf.json"


def headset_file(name: str) -> Path:
    if not re.match(r"^[A-Za-z0-9_-]{1,32}$", name or ""):
        raise ValueError("bad headset name")
    return publish_dir() / "headsets" / f"{name}.json"


def jobs_path() -> Path:
    return publish_dir() / "jobs.json"


def viewer_streaming() -> Path:
    return paths.workspace() / "head-movement" / "Assets" / "StreamingAssets"


def _read_json(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_atomic(p: Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _write_json_atomic(p: Path, obj) -> None:
    _write_atomic(p, (json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


@contextlib.contextmanager
def shelf_lock():
    """One writer of shelf.json / headsets/*.json / jobs.json at a time (publish runs and the intake server)."""
    publish_dir().mkdir(parents=True, exist_ok=True)
    with open(publish_dir() / ".lock", "a+") as f:
        try:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        except ImportError:   # not Linux: best effort
            pass
        try:
            yield
        finally:
            try:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except ImportError:
                pass


def read_shelf() -> dict:
    s = _read_json(shelf_path(), {})
    return s if isinstance(s, dict) else {}


def read_wanted(headset: str) -> dict:
    d = _read_json(headset_file(headset), {}) or {}
    w = d.get("wanted") if isinstance(d, dict) else None
    return {k: True for k, v in (w or {}).items() if v is True and CLASS_RE.match(k)}


def set_wanted(headset: str, class_id: str, wanted: bool) -> None:
    if not CLASS_RE.match(class_id or ""):
        raise ValueError("bad class id")
    with shelf_lock():
        w = read_wanted(headset)
        if wanted:
            w[class_id] = True
        else:
            w.pop(class_id, None)
        _write_json_atomic(headset_file(headset), {"wanted": w})


def consent_signature(take: str) -> int | None:
    """The take TOML's mtime_ns (None = no take file): a consent decision cached under it stays right until the file changes."""
    try:
        return paths.take_toml(take).stat().st_mtime_ns if TAKE_OK(take) else None
    except OSError:
        return None


def headset_names() -> list[str]:
    d = publish_dir() / "headsets"
    return sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []


def shelf_blobs(shelf: dict) -> set[str]:
    """Every blob a manifest on the shelf (any class, any tier) references."""
    refs: set[str] = set()
    for cid, tiers in shelf.items():
        for tier, e in (tiers or {}).items() if isinstance(tiers, dict) else []:
            try:
                m = _read_json(manifest_path(cid, tier, str((e or {}).get("version") or "")), {}) or {}
            except ValueError:
                continue
            for f in m.get("files") or []:
                h = str(f.get("sha256") or "")
                if BLOB_RE.match(h):
                    refs.add(h)
    return refs


GC_GRACE_S = 6 * 3600   # a blob linked in the last 6 h may belong to a publish that has not written shelf.json yet


def gc_blobs(log=print, grace_s: float = GC_GRACE_S) -> tuple[int, int]:
    """Delete blobs no shelf manifest references (and older than GC_GRACE_S): (files, bytes) removed. Under shelf_lock."""
    root = publish_dir() / "blobs" / "sha256"
    n = nb = 0
    with shelf_lock():
        keep = shelf_blobs(read_shelf())
        now = time.time()
        for p in sorted(root.glob("??/*")) if root.is_dir() else []:
            if not BLOB_RE.match(p.name) or p.name in keep:
                continue
            try:
                st = p.stat()
                if now - max(st.st_ctime, st.st_mtime) < grace_s:
                    continue
                p.unlink()
            except OSError:
                continue
            n, nb = n + 1, nb + st.st_size
    if n:
        log(f"[publish] gc: removed {n} unreferenced blobs ({nb / 1e6:.1f} MB)")
    return n, nb


def unpublish(class_id: str, log=print) -> bool:
    """Take a class off the shelf: its shelf entry (every tier), 'wanted' on every headset, its publish jobs and its
    manifests go; then unreferenced blobs are collected. A headset deletes its installed copy on its next sync (the
    class is gone from its catalog). Returns whether the class was on the shelf."""
    if not CLASS_RE.match(class_id or ""):
        raise PublishError(f"class id {class_id!r}: [a-z0-9_-]{{1,64}}", EXIT_USAGE)
    with shelf_lock():
        shelf = read_shelf()
        was = shelf.pop(class_id, None) is not None
        if was:
            _write_json_atomic(shelf_path(), shelf)
        for h in headset_names():
            try:
                w = read_wanted(h)
            except ValueError:
                continue
            if w.pop(class_id, None):
                _write_json_atomic(headset_file(h), {"wanted": w})
        jobs = read_jobs()
        gone = [k for k in jobs if k.split("|", 1)[0] == class_id]
        for k in gone:
            jobs.pop(k)
        if gone:
            write_jobs(jobs)
        shutil.rmtree(publish_dir() / "classes" / class_id, ignore_errors=True)
    log(f"[publish] unpublished {class_id}" + ("" if was else " (it was not on the shelf)"))
    gc_blobs(log=log)
    return was


def read_jobs() -> dict:
    j = _read_json(jobs_path(), {})
    return j if isinstance(j, dict) else {}


def write_jobs(j: dict) -> None:
    _write_json_atomic(jobs_path(), j)


# ---------------------------------------------------------------------------------------------------------- sources

def _export_captures(take: str) -> list[Path]:
    d = paths.take_work(take) / "export"
    if not d.is_dir():
        return []
    return sorted((p.parent for p in d.glob("*/capture.json") if CAPTURE_RE.match(p.parent.name)),
                  key=lambda p: ((p / "capture.json").stat().st_mtime, p.name))


def film_direction(take: str) -> Path | None:
    p = paths.take_work(take) / "film" / "direction.json"
    return p if p.is_file() else None


def choose_capture(take: str) -> tuple[str, Path] | None:
    """(capture, source dir): the capture the take's film shows when it has an export, else its newest export,
    else the film's capture in the viewer's StreamingAssets."""
    caps = _export_captures(take)
    fd = film_direction(take)
    fcap = (_read_json(fd, {}) or {}).get("capture") if fd else None
    for c in caps:
        if c.name == fcap:
            return c.name, c
    if caps:
        return caps[-1].name, caps[-1]
    for name in (fcap, takes.last_capture(take) if takes.exists(take) else None):
        if name and CAPTURE_RE.match(str(name)) and (viewer_streaming() / name / "capture.json").is_file():
            return name, viewer_streaming() / name
    return None


def resolve(arg: str) -> tuple[str, str, Path]:
    """<take|capture> -> (take, capture, source dir)."""
    if takes.exists(arg) or (TAKE_OK(arg) and _export_captures(arg)):
        got = choose_capture(arg)
        if not got:
            raise PublishError(f"take {arg} has no export yet (work/{arg}/export/<capture>/capture.json)", EXIT_USAGE,
                               "no export yet")
        return arg, got[0], got[1]
    if CAPTURE_RE.match(arg or ""):
        for p in sorted(paths.work().glob(f"*/export/{arg}/capture.json")):
            return p.parents[2].name, arg, p.parent
        cj = viewer_streaming() / arg / "capture.json"
        if cj.is_file():
            take = str(((_read_json(cj, {}) or {}).get("provenance") or {}).get("take") or "")
            if TAKE_OK(take):
                return take, arg, cj.parent
    raise PublishError(f"{arg}: no such take (takes/{arg}.toml) or capture (work/*/export/{arg}/, "
                       f"head-movement/Assets/StreamingAssets/{arg}/)", EXIT_USAGE)


def TAKE_OK(take: str) -> bool:   # noqa: N802 - reads as a constant check
    from .pipeline.util import TAKE_RE
    return bool(TAKE_RE.match(take or "")) and bool(CLASS_RE.match(take or ""))


def splat_dir(src: Path, capture: str, tier: str) -> Path | None:
    for d in (src / "splats" / tier, viewer_streaming() / capture / "splats" / tier):
        if d.is_dir() and any(d.glob("*.splatav")):
            return d
    return None


def take_cfg(take: str) -> dict:
    try:
        cfg, _ = takes.load_cfg(take)
    except takes.TakeError:
        return {}
    return cfg if "_error" not in cfg else {}


def _presets() -> dict:
    p = paths.takes_dir() / "library" / "films.toml"
    try:
        with open(p, "rb") as f:
            d = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return {k: v for k, v in d.items() if isinstance(v, dict)}


def _ws(p: str | Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else paths.workspace() / q


def preset_for(take: str) -> dict | None:
    """The films.toml preset whose direction is work/<take>/film/direction.json (its title, subtitle and poster)."""
    fd = paths.take_work(take) / "film" / "direction.json"
    for v in _presets().values():
        if v.get("direction") and _ws(v["direction"]).resolve() == fd.resolve():
            return v
    return None


def titles_for(take: str, cfg: dict) -> tuple[str, str]:
    pre = preset_for(take) or {}
    if pre.get("title"):
        return str(pre["title"]), str(pre.get("subtitle") or "")
    if not cfg:
        return take, ""
    t = takes.title(cfg)
    if t.endswith(" x ?"):
        t = t[:-4]
    d = cfg.get("dance") or {}
    sub = ", ".join(str(x).replace("_", " ") for x in (d.get("category"), d.get("level"), d.get("date")) if x)
    return t, sub


def consent_view(cfg: dict) -> dict:
    c = takes.consent(cfg) if cfg else {r: {"publication": "?"} for r in takes.ROLES}
    return {r: {"publication": c[r]["publication"]} for r in takes.ROLES}


def consent_blockers(take: str, cfg: dict) -> list[str]:
    if not takes.exists(take):
        return [f"no take file takes/{take}.toml (consent unknown)"]
    pc = takes.publication_consent(cfg)
    return [f"publication consent missing for {r}" for r in takes.ROLES if not pc["publication"][r]]


def film_plan(take: str, capture: str, src: Path) -> dict:
    """{kind: "direction"|"auto"|None, direction, mix, why}: which film the class gets (no files written)."""
    fd = film_direction(take)
    why = None
    if fd:
        d = _read_json(fd, {}) or {}
        mix = _direction_mix(fd, d)
        if d.get("capture") != capture:
            why = f"work/{take}/film/direction.json shows {d.get('capture')}, not {capture}"
        elif _has_pov(d):
            why = "the film has camera-video (POV) shots, which are never published"
        elif not mix:
            why = "the film's mix (film/audio/<name>_mix.wav) is missing"
        else:
            return {"kind": "direction", "direction": fd, "mix": mix, "why": None}
    cap = _read_json(src / "capture.json", {}) or {}
    audio = src / str(cap.get("audio") or "audio.wav")
    times = src / str(cap.get("times") or "times.json")
    if audio.is_file() and times.is_file():
        return {"kind": "auto", "direction": None, "mix": audio, "why": why}
    return {"kind": None, "direction": None, "mix": None,
            "why": (why + "; " if why else "") + "the capture has no audio.wav/times.json for an auto film"}


def _direction_mix(fd: Path, d: dict) -> Path | None:
    name = str(d.get("name") or "")
    if name:
        p = fd.parent / "audio" / f"{name}_mix.wav"
        if p.is_file():
            return p
    m = sorted((fd.parent / "audio").glob("*_mix.wav")) if (fd.parent / "audio").is_dir() else []
    return m[0] if m else None


def _has_pov(d: dict) -> bool:
    for s in d.get("segments") or []:
        cam = s.get("camera") if isinstance(s.get("camera"), dict) else {}
        if s.get("view_state") == "pov" or "camera" in str(cam.get("mode") or "") or cam.get("video"):
            return True
    return False


def no_film_message(take: str, capture: str) -> str:
    return (f"no film: {capture} has no usable film and no audio for an auto film. Make one with a [{take}] preset plus "
            f"a [{take}.heat] block in takes/library/films.toml (capture = \"{capture}\", direction = "
            f"\"dancecap/work/{take}/film/direction.json\"), then run: "
            f"python -m dancecap.film_library build --heat {take}")


def source_mtime(take: str, capture: str, src: Path, tier: str = DEFAULT_TIER) -> float:
    """The newest input of a class (to tell whether the shelf copy is current)."""
    ts = [0.0]
    for p in list(src.iterdir()) if src.is_dir() else []:
        if p.is_file():
            ts.append(p.stat().st_mtime)
    sd = splat_dir(src, capture, tier)
    for p in (list(sd.iterdir()) if sd else []):
        ts.append(p.stat().st_mtime)
    fd = film_direction(take)
    if fd:
        ts.append(fd.stat().st_mtime)
    tt = paths.take_toml(take)
    if tt.is_file():
        ts.append(tt.stat().st_mtime)
    return max(ts)


def discover() -> list[dict]:
    """Every class the PC can publish: takes with work/<take>/export/<capture>/capture.json, newest first.
    [{class_id, take, capture, src, created, title, subtitle, consent, blockers, has_splats, film}]"""
    out = []
    w = paths.work()
    for d in sorted(w.iterdir()) if w.is_dir() else []:
        take = d.name
        if not d.is_dir() or not TAKE_OK(take) or not _export_captures(take):
            continue
        got = choose_capture(take)
        if not got:
            continue
        capture, src = got
        cfg = take_cfg(take)
        title, subtitle = titles_for(take, cfg)
        blockers = consent_blockers(take, cfg)
        fp = film_plan(take, capture, src)
        if fp["kind"] is None:
            blockers.append("no film")
        try:
            created = (src / "capture.json").stat().st_mtime
        except OSError:
            created = 0.0
        out.append({"class_id": take, "take": take, "capture": capture, "src": src, "created": created,
                    "title": title, "subtitle": subtitle, "consent": consent_view(cfg), "blockers": blockers,
                    "has_splats": splat_dir(src, capture, DEFAULT_TIER) is not None, "film": fp["kind"],
                    "intake": (d / "intake.json").is_file()})
    out.sort(key=lambda c: c["created"], reverse=True)
    return out


# ---------------------------------------------------------------------------------------------------------- the plan

@dataclass
class Entry:
    path: str
    sha256: str
    size: int
    src: Path | None = None
    data: bytes | None = None


@dataclass
class Plan:
    class_id: str
    take: str
    capture: str
    tier: str
    files: list[Entry] = field(default_factory=list)
    library_entry: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def files_list(self) -> list[dict]:
        return [{"path": e.path, "sha256": e.sha256, "size": e.size} for e in sorted(self.files, key=lambda e: e.path)]

    @property
    def version(self) -> str:
        return canonical_version(self.files_list())

    @property
    def bytes(self) -> int:
        return sum(e.size for e in self.files)

    def manifest(self) -> dict:
        return {"schema": SCHEMA, "class_id": self.class_id, "version": self.version, "capture": self.capture,
                "tier": self.tier, "files": self.files_list(), "library_entry": self.library_entry}


def canonical_version(files: list[dict]) -> str:
    canon = json.dumps(sorted(({"path": f["path"], "sha256": f["sha256"], "size": int(f["size"])} for f in files),
                              key=lambda f: f["path"]), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]


def manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def _safe_rel(path: str) -> str:
    if not path or path.startswith("/") or "\\" in path or any(p in ("", ".", "..") for p in path.split("/")):
        raise PublishError(f"unsafe path in the class: {path!r}")
    low = path.lower()
    if low.endswith(NEVER_SUFFIX) or any(f"/{d}/" in f"/{low}" for d in NEVER_DIRS):
        raise PublishError(f"refusing to publish {path}")
    return path


def _add_file(plan: Plan, rel: str, p: Path) -> None:
    plan.files.append(Entry(_safe_rel(rel), _sha_file(p), p.stat().st_size, src=p))


def _add_data(plan: Plan, rel: str, data: bytes) -> None:
    plan.files.append(Entry(_safe_rel(rel), hashlib.sha256(data).hexdigest(), len(data), data=data))


def _capture_files(plan: Plan, src: Path, capture: str, tier: str) -> None:
    sd = splat_dir(src, capture, tier)
    names = set()
    for n in KEEP_NAMES:
        if (src / n).is_file():
            names.add(n)
    for g in KEEP_GLOBS:
        names.update(p.name for p in src.glob(g) if p.is_file())
    cap = _read_json(src / "capture.json", {}) or {}
    if cap.get("audio") and (src / str(cap["audio"])).is_file() and "/" not in str(cap["audio"]):
        names.add(str(cap["audio"]))
    if sd is None:   # mesh avatars until the splat step ran (their texture; never next to splats, owner rule 10-23)
        names.update(p.name for p in src.glob("*_albedo.png") if p.is_file())
        plan.notes.append(f"no splats/{tier} for {capture}: published with mesh avatars")
    for n in sorted(names):
        p = src / n
        if n.lower().endswith(NEVER_SUFFIX):
            continue
        if n.endswith(".json") and p.stat().st_size <= (4 << 20):
            raw = p.read_bytes()
            if LOCATION_KEYS.search(raw):
                if n == "video_meta.json":
                    d = json.loads(raw)
                    _add_data(plan, f"{capture}/{n}", (json.dumps({k: d[k] for k in VIDEO_META_KEYS if k in d})
                                                       + "\n").encode())
                    plan.notes.append("video_meta.json: location fields dropped")
                else:
                    plan.notes.append(f"{n}: left out (it carries location fields)")
                continue
        _add_file(plan, f"{capture}/{n}", p)
    mv = src / "moves"
    if mv.is_dir():
        for p in sorted(mv.rglob("*")):
            if p.is_file() and not p.name.lower().endswith(NEVER_SUFFIX):
                _add_file(plan, f"{capture}/moves/{p.relative_to(mv).as_posix()}", p)
    if sd is not None:
        for p in sorted(sd.iterdir()):
            if p.is_file() and not p.name.lower().endswith(NEVER_SUFFIX):
                _add_file(plan, f"{capture}/splats/{tier}/{p.name}", p)


def _wav_seconds(p: Path) -> float:
    import wave
    with wave.open(str(p), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def _songs(take: str, cap: dict) -> dict | None:
    s = _read_json(paths.take_work(take) / "song" / "segments.json", None)
    if isinstance(s, dict) and isinstance(s.get("timeline"), list) and s["timeline"]:
        return s
    s = (cap.get("provenance") or {}).get("song")
    if isinstance(s, dict) and isinstance(s.get("timeline"), list) and s["timeline"]:
        return s
    return None


def auto_direction(class_id: str, take: str, capture: str, src: Path, title: str) -> dict:
    """A heat film of the capture (film time = dance time, the capture's audio is the mix)."""
    from . import film_heat
    cap = _read_json(src / "capture.json", {}) or {}
    times = _read_json(src / str(cap.get("times") or "times.json"), None)
    if not isinstance(times, list) or not times:
        raise PublishError(no_film_message(take, capture), EXIT_NO_FILM, "no film")
    first, last = float(times[0]), float(times[-1])
    audio_s = _wav_seconds(src / str(cap.get("audio") or "audio.wav"))
    film_end = round(min(last + 0.1, audio_s), 3)
    songs = _songs(take, cap)
    if songs is None:
        songs = {"timeline": [{"from_s": 0.0, "to_s": film_end, "state": "dance"}]}
    rows = [t for t in songs.get("timeline") or [] if t.get("songs")]
    try:
        return film_heat.build_direction(
            name=class_id, title=title, capture=capture, take=take, songs=songs, dance_range=[first, last],
            film_end=film_end, titles={"dance": "The dance", "music": "The dance", "outro": "Final pose"},
            cfg={"room": False}, beat_start_s=float(rows[0]["from_s"]) if rows else None,
            beat_end_s=float(rows[-1]["to_s"]) if rows else None)
    except (film_heat.HeatError, StopIteration, KeyError, ValueError) as e:
        raise PublishError(f"{no_film_message(take, capture)} (auto film: {e})", EXIT_NO_FILM, "no film") from None


def _poster(take: str, title: str) -> tuple[bytes | None, str]:
    """(jpeg bytes, note): the film's own poster without metadata, or a generated plain one; None without PIL."""
    cands = []
    pre = preset_for(take) or {}
    if pre.get("thumbnail"):
        cands.append(_ws(pre["thumbnail"]))
    cands.append(paths.take_work(take) / "film" / "review" / "card_thumb.jpg")
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None, "no PIL: the card shows the viewer's placeholder poster"
    for c in cands:
        if c.is_file():
            try:
                with Image.open(c) as im:
                    im = im.convert("RGB")
                    im.thumbnail((720, 1280))
                    buf = io.BytesIO()
                    im.save(buf, "JPEG", quality=88)   # no exif / no metadata is written
                    return buf.getvalue(), f"poster from {c.name}"
            except OSError:
                continue
    im = Image.new("RGB", (540, 960), (18, 22, 38))
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=40)
    except TypeError:
        font = ImageFont.load_default()
    words, lines, cur = title.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > 18 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    y = 480 - 26 * len(lines)
    for ln in lines[:6]:
        dr.text((40, y), ln, fill=(235, 235, 245), font=font)
        y += 52
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue(), "generated a plain poster"


def build_plan(take: str, capture: str, src: Path, tier: str = DEFAULT_TIER) -> Plan:
    if not CLASS_RE.match(take or ""):
        raise PublishError(f"class id {take!r}: [a-z0-9_-]{{1,64}}", EXIT_USAGE)
    if not TIER_RE.match(tier or ""):
        raise PublishError(f"tier {tier!r}: quest_<N>k", EXIT_USAGE)
    cid = take
    plan = Plan(class_id=cid, take=take, capture=capture, tier=tier)
    cfg = take_cfg(take)
    title, subtitle = titles_for(take, cfg)
    _capture_files(plan, src, capture, tier)
    if not any(e.path == f"{capture}/capture.json" for e in plan.files):
        raise PublishError(f"{src} has no capture.json", EXIT_FAIL, "no export yet")

    fp = film_plan(take, capture, src)
    fdir = f"films/{cid}"
    pre = preset_for(take) or {}
    if fp["kind"] == "direction":
        direction = _read_json(fp["direction"], {})
        _add_file(plan, f"{fdir}/direction.json", fp["direction"])
        _add_file(plan, f"{fdir}/audio/{fp['mix'].name}", fp["mix"])
        narr = fp["direction"].parent / "narration"
        for p in sorted(narr.glob("timeline*.json")) if narr.is_dir() else []:
            _add_file(plan, f"{fdir}/narration/{p.name}", p)
        plan.notes.append(f"film: work/{take}/film/direction.json")
    elif fp["kind"] == "auto":
        direction = auto_direction(cid, take, capture, src, title)
        _add_data(plan, f"{fdir}/direction.json",
                  (json.dumps(direction, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
        _add_file(plan, f"{fdir}/audio/{cid}_mix.wav", fp["mix"])   # the same bytes as audio.wav: one blob
        plan.notes.append("film: generated an auto-directed heat film" + (f" ({fp['why']})" if fp["why"] else ""))
    else:
        raise PublishError(no_film_message(take, capture) + (f" ({fp['why']})" if fp.get("why") else ""),
                           EXIT_NO_FILM, "no film")

    from . import film_library
    try:
        chapters = film_library.derive_chapters(direction, pre.get("chapters") if isinstance(pre.get("chapters"), list)
                                                else None)
    except film_library.LibraryError as e:
        plan.notes.append(f"chapters: {e}")
        chapters = []
    _add_data(plan, f"{fdir}/chapters.json",
              (json.dumps({"version": 1, "chapters": chapters}, ensure_ascii=False, indent=1) + "\n").encode())
    poster, note = _poster(take, title)
    plan.notes.append(note)
    thumb = None
    if poster:
        thumb = f"thumbs/{cid}.jpg"
        _add_data(plan, thumb, poster)
    slowmo = str(pre.get("slowmo_audio") or "pitch")
    plan.library_entry = {
        "id": cid, "title": title, "subtitle": subtitle, "capture": capture, "thumbnail": thumb,
        "direction": f"{fdir}/direction.json", "chaptersFile": f"{fdir}/chapters.json",
        "durationS": round(film_library.film_duration(direction), 3), "available": True,
        "dialogue": bool(pre.get("dialogue") is True),
        "slowmoAudio": slowmo if slowmo in film_library.SLOWMO_AUDIO_MODES else "pitch",
        "chapters": chapters,   # also inline, the shape library.json already has
    }
    paths_seen = [e.path for e in plan.files]
    if len(paths_seen) != len(set(paths_seen)):
        raise PublishError("two files of the class have the same path")
    return plan


# ---------------------------------------------------------------------------------------------------------- targets

def _materialise(e: Entry, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if e.data is not None:
        dest.write_bytes(e.data)
    else:
        shutil.copyfile(e.src, dest)


def write_blob(e: Entry) -> None:
    dest = blob_path(e.sha256)
    if dest.is_file() and dest.stat().st_size == e.size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp{os.getpid()}")
    tmp.unlink(missing_ok=True)
    if e.data is not None:
        tmp.write_bytes(e.data)
    else:
        try:
            os.link(e.src, tmp)
        except OSError:
            shutil.copyfile(e.src, tmp)
    if (e.data is None and _sha_file(tmp) != e.sha256):   # the source changed under us
        tmp.unlink(missing_ok=True)
        raise PublishError(f"{e.path} changed while it was published: run again")
    os.replace(tmp, dest)


def to_shelf(plan: Plan, headset: str | None = None, want: bool = False, log=print) -> dict:
    """Blobs, then the manifest, then shelf.json (last): the headset never sees a version whose files are missing."""
    n = len(plan.files)
    for i, e in enumerate(sorted(plan.files, key=lambda e: e.path), 1):
        write_blob(e)
        log(f"[publish] blob {i}/{n} {e.path}")
    man = plan.manifest()
    mb = manifest_bytes(man)
    mp = manifest_path(plan.class_id, plan.tier, man["version"])
    _write_atomic(mp, mb)
    with shelf_lock():
        shelf = read_shelf()
        ent = {"version": man["version"], "title": plan.library_entry["title"],
               "subtitle": plan.library_entry["subtitle"], "capture": plan.capture, "bytes": plan.bytes,
               "manifest_sha256": hashlib.sha256(mb).hexdigest(), "published_at": time.time()}
        shelf.setdefault(plan.class_id, {})[plan.tier] = ent
        _write_json_atomic(shelf_path(), shelf)
    if headset and want:
        set_wanted(headset, plan.class_id, True)
    return ent


def to_dir(plan: Plan, out: Path) -> Path:
    final = Path(out) / plan.class_id
    tmp = Path(out) / f".tmp_{plan.class_id}_{plan.version}"
    shutil.rmtree(tmp, ignore_errors=True)
    for e in plan.files:
        _materialise(e, tmp / e.path)
    (tmp / "manifest.json").write_bytes(manifest_bytes(plan.manifest()))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    (final / "library_entry.json").write_text(json.dumps(plan.library_entry, ensure_ascii=False, indent=1) + "\n",
                                              encoding="utf-8")
    return final


def find_adb() -> str | None:
    p = shutil.which("adb")
    if p:
        return p
    q = Path.home() / "Android" / "Sdk" / "platform-tools" / "adb"
    return str(q) if q.is_file() else None


def adb_run(adb: str, serial: str | None, *args: str, check: bool = True, timeout: float = 600) -> str:
    cmd = [adb] + (["-s", serial] if serial else []) + list(args)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise PublishError(f"adb {' '.join(args[:2])} failed: {(r.stderr or r.stdout).strip()[:300]}")
    return r.stdout


def _sh_quote(s: str) -> str:
    return "'" + s.replace("'", "'\\''") + "'"


def to_adb(plan: Plan, serial: str | None, log=print) -> str:
    adb = find_adb()
    if not adb:
        raise PublishError("adb not found (PATH or ~/Android/Sdk/platform-tools/adb)")
    stage = Path(tempfile.mkdtemp(prefix="hm_publish_"))
    try:
        final = to_dir(plan, stage)
        lib = final / "library_entry.json"
        lib_bytes = lib.read_bytes()
        lib.unlink()
        target = f"{HEADSET_CLASSES}/{plan.class_id}"
        tmp = f"{HEADSET_CLASSES}/.tmp_{plan.class_id}_{plan.version}"
        dirs = sorted({str(Path(e.path).parent.as_posix()) for e in plan.files} - {"."})
        adb_run(adb, serial, "shell", f"rm -rf {_sh_quote(tmp)} && mkdir -p {_sh_quote(tmp)}")
        # Android 11+ scoped storage: adb push cannot create folders under Android/data/<package>; the shell can
        for i in range(0, len(dirs), 40):
            adb_run(adb, serial, "shell", "mkdir -p " + " ".join(_sh_quote(f"{tmp}/{d}") for d in dirs[i:i + 40]))
        log(f"[publish] adb push {plan.bytes / 1e6:.1f} MB -> {target}")
        adb_run(adb, serial, "push", f"{final}/.", tmp, timeout=3600)
        adb_run(adb, serial, "shell", f"find {_sh_quote(tmp)} -type d -exec chmod 755 {{}} + ; "
                                      f"find {_sh_quote(tmp)} -type f -exec chmod 644 {{}} +")
        adb_run(adb, serial, "shell", f"rm -rf {_sh_quote(target)} && mv {_sh_quote(tmp)} {_sh_quote(target)}")
        lib.write_bytes(lib_bytes)   # the card last: the viewer lists a class only when library_entry.json exists
        adb_run(adb, serial, "push", str(lib), f"{target}/library_entry.json")
        adb_run(adb, serial, "shell", f"chmod 644 {_sh_quote(target + '/library_entry.json')}")
        return target
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------- CLI

def headset_tier(headset: str | None) -> str | None:
    if not headset:
        return None
    try:
        from .intake_server.auth import Devices
        from .intake_server.store import default_root
        rec = Devices(default_root()).record(headset)
    except Exception:  # noqa: BLE001 - no intake root yet
        return None
    return rec.get("tier") if rec and rec.get("kind") == "headset" else None


def run(a) -> int:
    if a.unpublish:
        try:
            unpublish(a.target_name, log=lambda m: print(m, flush=True))
        except PublishError as e:
            print(f"publish: {e}", file=sys.stderr)
            return e.code
        return 0
    try:
        take, capture, src = resolve(a.target_name)
    except PublishError as e:
        print(f"publish: {e}", file=sys.stderr)
        return e.code
    cfg = take_cfg(take)
    blockers = consent_blockers(take, cfg)
    if blockers:
        print(f"publish: refused, {'; '.join(blockers)}. Publication needs both dancers' consent: set it in "
              f"takes/{take}.toml under [consent], e.g. lead = {{ ..., publication = true }} and "
              f"follow = {{ ..., publication = true }}, only once both dancers agreed.", file=sys.stderr)
        return EXIT_CONSENT
    tier = a.tier or headset_tier(a.headset) or DEFAULT_TIER
    label = f"publish {take} -> {a.headset or a.target}"

    def body(log) -> int:
        plan = build_plan(take, capture, src, tier)
        for n in plan.notes:
            log(f"[publish] note: {n}")
        log(f"[publish] {plan.class_id} {tier} version {plan.version}: {len(plan.files)} files, "
            f"{plan.bytes / 1e6:.1f} MB (capture {capture}, from {src})")
        if a.dry_run:
            for f in plan.files_list():
                log(f"  {f['size']:>12}  {f['path']}")
            return 0
        if a.target == "shelf":
            to_shelf(plan, a.headset, a.want, log=log)
            log(f"[publish] on the shelf: work/publish/classes/{plan.class_id}/{tier}/{plan.version}/"
                + (f"; wanted by {a.headset}" if a.headset and a.want else ""))
        elif a.target == "dir":
            if not a.out:
                raise PublishError("--target dir needs --out DIR", EXIT_USAGE)
            log(f"[publish] wrote {to_dir(plan, Path(a.out))}")
        else:
            log(f"[publish] pushed to {to_adb(plan, a.adb, log=log)}")
        return 0

    try:
        if a.dry_run or os.environ.get("DANCECAP_LOCAL_JOB"):
            return body(lambda s: print(s, flush=True))
        from .pipeline import local_jobs
        with local_jobs.job(label, take=take) as j:
            def log(s):
                print(s, flush=True)
                j.line(s)
            rc = body(log)
        return rc
    except PublishError as e:
        print(f"publish: {e}", file=sys.stderr)
        return e.code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.publish", description=__doc__.split("\n\n")[0])
    ap.add_argument("target_name", metavar="take|capture")
    ap.add_argument("--headset", help="the paired headset (its tier, and --want)")
    ap.add_argument("--tier", help=f"the splat set (default: the headset's tier, else {DEFAULT_TIER})")
    ap.add_argument("--want", action="store_true", help="mark the class wanted by --headset")
    ap.add_argument("--target", choices=("shelf", "dir", "adb"), default="shelf")
    ap.add_argument("--out", help="--target dir: the folder that gets <class_id>/")
    ap.add_argument("--adb", metavar="SERIAL", help="--target adb: the headset's adb serial")
    ap.add_argument("--dry-run", action="store_true", help="list the files and the version, write nothing")
    ap.add_argument("--unpublish", action="store_true",
                    help="take <class_id> off the shelf (every tier), un-want it on every headset, collect its blobs; "
                         "headsets delete their copy on the next sync")
    a = ap.parse_args(argv)
    if a.want and not a.headset:
        ap.error("--want needs --headset")
    if a.tier and not TIER_RE.match(a.tier):
        ap.error("--tier: quest_<N>k, e.g. quest_10k")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
