"""The pod's live status for the phone: hm/jobs/<job_id>/status.json every 15 s (docs/PHONE_CLOUD_JOBS.md 9.5).

StatusWriter runs a thread that, every STATUS_EVERY_S:
  * builds the status from the analysis run (analysis.json: the steps, analyze.live()'s ETA), the running step's frame
    counters (work/runpod/sessions/*/progress/frames.json of the sessions tagged with that step), cost = price_hr x elapsed,
    the hard ceiling and the last 60 log lines (scrubbed: tokens, keys, home paths; the progress_pull.py redact rules plus a
    few more);
  * copies each step's log to hm/jobs/<id>/log/<step>.log (only when it grew) and appends to hm/jobs/<id>/events.log;
  * looks for hm/jobs/<id>/cancel: when it appears the on_cancel callback stops the job (entry.py kills the analyze process
    group) and the state becomes cancelled, reason cancel.
Every write is atomic (a tmp name in the same folder, then rename); `heartbeat` changes on every write. The final status is
written by finish() (after result.json and the shelf), and nothing is written after it.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from . import FINAL_STATES, STATUS_EVERY_S, STEP_NAMES, job_dir
from . import schema as S

LOG_TAIL = 60
LOG_COPY_MAX = 4 << 20          # a step log copied to the volume keeps its last 4 MB
STEP_STATE = {"pending": "pending", "running": "running", "done": "ok", "skipped": "skipped", "failed": "failed",
              "blocked": "blocked", "waiting_agent": "waiting", "cancelled": "cancelled"}

# ------------------------------------------------------------------------------------------------ scrubbing

_HOME = re.compile(r"(/home/|/Users/|[A-Za-z]:\\Users\\|[A-Za-z]:/Users/)[^/\\\s'\"]+")
_ROOT_HOME = re.compile(r"/root(?=/|\b)")
_BEARER = re.compile(r"(?i)(authorization:\s*bearer\s+|bearer\s+)\S+")
_KEYVAL = re.compile(r"(?i)\b((?:[a-z_]*?)(?:token|secret|password|passwd|api[_-]?key|access[_-]?key)[a-z_]*\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|\S+)")
_PREFIXED = re.compile(r"\b(?:rpa|rps|user|hmq|hf|sk|ghp|gho|xox[abp])_[A-Za-z0-9_\-]{8,}")
_URL_CRED = re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@")


def scrub(line: str) -> str:
    """One log line with credentials, tokens and home paths masked (progress.redact + key=value, Bearer, prefixed keys,
    URL credentials, /home/<user>, /root). Never raises."""
    try:
        from .. import progress
        s = str(line).rstrip("\r\n")
        s = _URL_CRED.sub(r"\1[redacted]@", s)
        s = _BEARER.sub(lambda m: m.group(1) + "[redacted]", s)
        s = _KEYVAL.sub(lambda m: m.group(1) + "[redacted]", s)
        s = _PREFIXED.sub("[redacted]", s)
        s = progress.redact(s)
        s = _HOME.sub(lambda m: m.group(1) + "~", s)
        s = _ROOT_HOME.sub("~", s)
        return s[:400]
    except Exception:  # noqa: BLE001
        return ""


def tail_lines(path: Path, n: int = LOG_TAIL, max_bytes: int = 256 << 10) -> list[str]:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            data = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = [x for x in data.replace("\r", "\n").split("\n") if x.strip()]
    return [scrub(x) for x in lines[-n:]]


# ------------------------------------------------------------------------------------------------ atomic files

def write_json_atomic(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}.{threading.get_ident()}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def copy_atomic(src: Path, dst: Path, max_bytes: int | None = None, *, scrub_lines: bool = True) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}.{threading.get_ident()}")
    try:
        if scrub_lines:
            with open(src, "rb") as fi:
                if max_bytes:
                    fi.seek(0, os.SEEK_END)
                    fi.seek(max(0, fi.tell() - max_bytes))
                raw = fi.read().decode("utf-8", errors="replace")
            with open(tmp, "w", encoding="utf-8", newline="\n") as fo:
                for ln in raw.splitlines():
                    fo.write(scrub(ln) + "\n")
        else:
            with open(src, "rb") as fi, open(tmp, "wb") as fo:
                if max_bytes:
                    fi.seek(0, os.SEEK_END)
                    fi.seek(max(0, fi.tell() - max_bytes))
                while True:
                    b = fi.read(1 << 20)
                    if not b:
                        break
                    fo.write(b)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ progress from the run

def _frames_progress(sessions: Path, run: str | None, step: str) -> float | None:
    """done / total over the frame counters of the sessions tagged with this run and step (None: nothing counted)."""
    if not sessions.is_dir():
        return None
    done = total = 0.0
    for sd in sessions.iterdir():
        try:
            st = json.loads((sd / "state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        tag = st.get("analysis") or {}
        if tag.get("step") != step or (run and tag.get("run") != run):
            continue
        try:
            fr = json.loads((sd / "progress" / "frames.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for e in (fr.get("jobs") or {}).values():
            if isinstance(e, dict) and e.get("total"):
                done += min(float(e.get("done") or 0), float(e["total"]))
                total += float(e["total"])
    return (done / total) if total > 0 else None


def run_progress(doc: dict | None, sessions: Path | None = None, now: float | None = None) -> dict:
    """{step, steps, progress, eta_s} from an analysis.json document (None: nothing yet)."""
    now = time.time() if now is None else now
    if not doc:
        return {"step": "intake", "steps": [], "progress": 0.0, "eta_s": None}
    from ..pipeline import analyze
    try:
        lv = analyze.live(doc, now)
    except Exception:  # noqa: BLE001
        lv = {}
    rows, w_all, w_done, cur = [], 0.0, 0.0, None
    for s in doc.get("steps") or []:
        if s["id"] not in STEP_NAMES:
            continue
        st = STEP_STATE.get(s.get("status"), "pending")
        row = {"name": s["id"], "state": st}
        if s.get("started"):
            row["started"] = round(float(s["started"]), 1)
        if s.get("ended") and st not in ("pending", "running"):
            row["ended"] = round(float(s["ended"]), 1)
        w = float(s.get("p50_min") or 1.0)
        w_all += w
        if st in ("ok", "skipped"):
            w_done += w
        elif st == "running":
            cur = cur or s["id"]
            p = _frames_progress(sessions, doc.get("run"), s["id"]) if sessions else None
            left = ((lv.get("left") or {}).get(s["id"]) or {}).get("p50")
            if p is None and left is not None and s.get("started"):
                el = now - float(s["started"])
                p = el / (el + float(left)) if el + float(left) > 0 else None
            if p is not None:
                row["progress"] = round(min(0.99, max(0.0, p)), 3)
                w_done += w * row["progress"]
            if left is not None:
                row["eta_s"] = int(max(0, left))
        rows.append(row)
    if cur is None:
        pend = [r["name"] for r in rows if r["state"] in ("pending", "waiting", "blocked")]
        failed = [r["name"] for r in rows if r["state"] == "failed"]
        cur = failed[0] if failed else (pend[0] if pend else (rows[-1]["name"] if rows else None))
    eta = (lv.get("eta_s") or {}).get("p50")
    return {"step": cur, "steps": rows, "progress": (w_done / w_all) if w_all else 0.0,
            "eta_s": None if eta is None else int(max(0, eta))}


def find_run(take: str, analyses: Path | None = None) -> str | None:
    """The newest analysis run of this take (analyze names it <YYYYmmdd-HHMMSS>-<take>)."""
    from ..pipeline import analyze
    d = analyses or analyze.analyses_dir()
    if not d.is_dir():
        return None
    runs = sorted(p.name for p in d.iterdir() if p.is_dir() and p.name.endswith(f"-{take}") and (p / "analysis.json").exists())
    return runs[-1] if runs else None


# ------------------------------------------------------------------------------------------------ the writer

class StatusWriter:
    """status.json of one job. info: pod_id, gpu (label), gpu_count, price_hr, hard_ceil. source() -> run_progress-like dict
    (or None); logs() -> {step: Path} of the step logs to mirror; tail_source() -> Path of the log the tail comes from."""

    def __init__(self, job_id: str, root: str | Path | None = None, *, started: float | None = None, info: dict | None = None,
                 source=None, logs=None, tail_source=None, on_cancel=None, clock=time.time, every_s: float = STATUS_EVERY_S):
        self.job_id = job_id
        self.dir = job_dir(job_id, root)
        self.path = self.dir / "status.json"
        self.clock = clock
        self.started = float(started if started is not None else clock())
        self.info = dict(info or {})
        self.source, self.logs, self.tail_source, self.on_cancel = source, logs, tail_source, on_cancel
        self.every_s = float(every_s)
        self.state, self.reason, self.message, self.result = "preparing", None, None, None
        self.extra_tail: list[str] = []
        self.cancelled = False
        self._final = False
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._copied: dict[str, tuple[int, float]] = {}
        self._last: dict | None = None

    # -------------------------------------------------------------------------------------------- state
    def set_state(self, state: str) -> None:
        with self._lock:
            if not self._final and state in S.STATES and state not in FINAL_STATES:
                self.state = state

    def note(self, line: str) -> None:
        """A line for log_tail and events.log (the pod's own lines: entry, prepared, cancel...)."""
        ln = scrub(f"[cloudjob {time.strftime('%H:%M:%S', time.gmtime(self.clock()))}] {line}")
        with self._lock:
            self.extra_tail = (self.extra_tail + [ln])[-LOG_TAIL:]
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.dir / "events.log", "a", encoding="utf-8") as fh:
                fh.write(f"{int(self.clock())} {ln}\n")
        except OSError:
            pass

    def cost(self, now: float | None = None) -> float:
        now = self.clock() if now is None else now
        price = float(self.info.get("price_hr") or 0.0)
        return max(0.0, price * (now - self.started) / 3600.0)

    def cancel_requested(self) -> bool:
        try:
            return (self.dir / "cancel").exists()
        except OSError:
            return False

    # -------------------------------------------------------------------------------------------- building
    def build(self, now: float | None = None) -> dict:
        now = self.clock() if now is None else now
        prog = None
        if self.source is not None:
            try:
                prog = self.source()
            except Exception:  # noqa: BLE001 - a status never fails the job
                prog = None
        prog = prog or {"step": None, "steps": [], "progress": 0.0, "eta_s": None}
        tail = []
        if self.tail_source is not None:
            try:
                p = self.tail_source()
                tail = tail_lines(p) if p else []
            except Exception:  # noqa: BLE001
                tail = []
        with self._lock:
            tail = (tail + self.extra_tail)[-LOG_TAIL:] if tail else list(self.extra_tail)
            state, reason, message, result = self.state, self.reason, self.message, self.result
        progress = float(prog.get("progress") or 0.0)
        eta = prog.get("eta_s")
        if state == "done":
            progress, eta = 1.0, 0
        return S.status_doc(self.job_id, state, self.started, max(now, (self._last or {}).get("heartbeat", 0) + 1),
                            reason=reason, message=message, step=prog.get("step"), steps=prog.get("steps"),
                            progress=progress, eta_s=eta, pod_id=self.info.get("pod_id"), gpu=self.info.get("gpu"),
                            gpu_count=self.info.get("gpu_count"), price_hr=self.info.get("price_hr"),
                            hard_ceil=self.info.get("hard_ceil"), cost_usd=self.cost(now), log_tail=tail, result=result)

    def _mirror_logs(self) -> None:
        if self.logs is None:
            return
        try:
            items = self.logs() or {}
        except Exception:  # noqa: BLE001
            return
        for step, p in items.items():
            if step not in STEP_NAMES or not p:
                continue
            try:
                st = Path(p).stat()
            except OSError:
                continue
            key = (st.st_size, st.st_mtime)
            if self._copied.get(step) == key:
                continue
            try:
                copy_atomic(Path(p), self.dir / "log" / f"{step}.log", LOG_COPY_MAX)
                self._copied[step] = key
            except OSError:
                pass

    def write(self, now: float | None = None) -> dict | None:
        with self._lock:
            if self._final:
                return None
            doc = self.build(now)
            self._mirror_logs()
            write_json_atomic(self.path, doc)
            self._last = doc
            return doc

    # -------------------------------------------------------------------------------------------- the thread
    def tick(self) -> None:
        """One cycle: the cancel check, then a write."""
        if not self.cancelled and self.cancel_requested():
            self.cancelled = True
            self.note("cancel requested by the phone: stopping the job")
            if self.on_cancel is not None:
                try:
                    self.on_cancel()
                except Exception:  # noqa: BLE001
                    pass
        try:
            self.write()
        except OSError:
            pass

    def start(self) -> "StatusWriter":
        self.write()

        def loop():
            while not self._stop.wait(self.every_s):
                self.tick()
        self._thread = threading.Thread(target=loop, daemon=True, name=f"status-{self.job_id}")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)

    def finish(self, state: str, reason: str | None = None, message: str | None = None, result: dict | None = None,
               now: float | None = None) -> dict:
        """The final status (done | failed | cancelled): written once, last; the thread stops first."""
        if state not in FINAL_STATES:
            raise ValueError(state)
        self.stop()
        with self._lock:
            if self._final:
                return self._last or {}
            self.state, self.reason, self.message, self.result = state, (reason if state != "done" else None), \
                (message if state != "done" else None), result
            self._mirror_logs()
            doc = self.build(now)
            write_json_atomic(self.path, doc)
            self._last = doc
            self._final = True
            return doc


def read_status(job_id: str, root=None) -> dict | None:
    try:
        return json.loads((job_dir(job_id, root) / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_failed_if_not_final(job_id: str, root=None, reason: str = "internal", message: str = "the pod script failed",
                              info: dict | None = None, started: float | None = None) -> bool:
    """The entry script's trap: a final 'failed' status unless the job already wrote a final one. -> True when it wrote."""
    cur = read_status(job_id, root)
    if cur and cur.get("state") in FINAL_STATES:
        return False
    info = dict(info or {})
    for k in ("pod_id", "gpu", "gpu_count", "price_hr", "hard_ceil"):
        if cur and cur.get(k) is not None and info.get(k) is None:
            info[k] = cur[k]
    st = started if started is not None else float((cur or {}).get("started") or time.time())
    w = StatusWriter(job_id, root, started=st, info=info)
    if cur:
        w.extra_tail = list(cur.get("log_tail") or [])[-LOG_TAIL:]
    w.note(f"failed: {message}")
    w.finish("failed", reason if S.is_reason(reason) else "internal", message)
    return True
