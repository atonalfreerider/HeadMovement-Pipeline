"""Local jobs on the Pipeline Monitor: any video processing that is not an analysis run or a pod session (benchmarks,
parity checks, E5 arms, one-off scoring) registers here so the monitor shows it while it runs.

Owner, 2026-11-26: "I should always see a pipeline monitor when video processing is ongoing." Before this, the
sam31_parity / e5_masks post-processing ran for tens of minutes on this PC and appeared nowhere on the monitor.

One JSON record per job under work/monitor/jobs/<id>.json:
    {schema, id, label, take, pid, cmd, log, started, heartbeat, ended, state, done, total, unit, phase, last_line, cost_usd}
A job is "running" while its pid is alive; a dead pid with no `ended` is "lost".

Ways in:
  * wrap any command (no code change in the tool):
        python -m dancecap.pipeline.local_jobs run --label "SAM 3.1 parity post" --take larissa_kadu_38 -- <cmd ...>
    stdout+stderr are teed to work/monitor/jobs/<id>.log; the last line and any "n/N" progress are picked up.
  * attach to a process already running:
        python -m dancecap.pipeline.local_jobs attach --pid 1234 --log some.log --label ...
  * from Python: `with local_jobs.job("label", take=..., total=8) as j: ... j.update(done=3, phase="phone 04")`

Standard library only (imported by the monitor at request time).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import paths

SCHEMA = "dancecap.monitor.localjob/1"
RECENT_S = 24 * 3600
HEARTBEAT_S = 5.0
PROGRESS_RE = re.compile(r"(?<![\d.])(\d{1,6})\s*/\s*(\d{1,6})(?![\d.])")


def jobs_dir() -> Path:
    d = paths.monitor_dir() / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.is_file():   # a zombie is not running
        try:
            return stat.read_text().split(")")[-1].split()[0] != "Z"
        except OSError:
            return True
    return True


class Job:
    def __init__(self, label: str, take: str | None = None, total: int | None = None, unit: str = "",
                 pid: int | None = None, cmd: list[str] | None = None, log: str | None = None):
        now = time.time()
        self.id = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + "-" + uuid.uuid4().hex[:6]
        self.path = jobs_dir() / f"{self.id}.json"
        self.rec = {"schema": SCHEMA, "id": self.id, "label": label, "take": take, "pid": pid or os.getpid(),
                    "cmd": cmd, "log": log, "started": now, "heartbeat": now, "ended": None, "state": "running",
                    "done": None, "total": total, "unit": unit, "phase": None, "last_line": None, "cost_usd": None}
        self._lock = threading.Lock()
        self._write()

    def _write(self) -> None:
        with self._lock:
            self.rec["heartbeat"] = time.time()
            tmp = self.path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(self.rec, indent=1))
            os.replace(tmp, self.path)

    def update(self, **kw) -> None:
        self.rec.update({k: v for k, v in kw.items() if k in self.rec})
        self._write()

    def line(self, text: str) -> None:
        text = text.rstrip()
        if not text:
            return
        self.rec["last_line"] = text[-300:]
        m = None
        for m in PROGRESS_RE.finditer(text):
            pass
        if m and 0 < int(m.group(2)) and int(m.group(1)) <= int(m.group(2)):
            self.rec["done"], self.rec["total"] = int(m.group(1)), int(m.group(2))
        if time.time() - self.rec["heartbeat"] >= 1.0:
            self._write()

    def end(self, state: str = "ok", rc: int | None = None) -> None:
        self.rec.update(state=state, ended=time.time(), rc=rc)
        self._write()


@contextmanager
def job(label: str, take: str | None = None, total: int | None = None, unit: str = ""):
    j = Job(label, take=take, total=total, unit=unit)
    try:
        yield j
    except BaseException:
        j.end("failed")
        raise
    else:
        j.end("ok")


def _effective_state(r: dict) -> str:
    st = r.get("state") or "running"
    if st == "running" and not pid_alive(r.get("pid")):
        return "lost"
    return st


def listing(now: float | None = None) -> dict:
    """{running: [...], recent: [...]} for GET /api/activity. Records older than 24 h (ended) are left out."""
    now = time.time() if now is None else now
    d = paths.monitor_dir() / "jobs"
    running, recent = [], []
    if not d.is_dir():
        return {"running": running, "recent": recent}
    for p in sorted(d.glob("*.json"), reverse=True)[:200]:
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        st = _effective_state(r)
        r = dict(r, state=st, elapsed_s=((r.get("ended") or now) - (r.get("started") or now)))
        r.pop("cmd", None) if not isinstance(r.get("cmd"), list) else None
        if r.get("done") and r.get("total") and st == "running":
            rate = r["elapsed_s"] / max(r["done"], 1)
            r["eta_s"] = rate * (r["total"] - r["done"])
        if st == "running":
            running.append(r)
        elif now - (r.get("ended") or r.get("heartbeat") or 0) < RECENT_S:
            recent.append(r)
    return {"running": running, "recent": recent[:30]}


# ------------------------------------------------------------------------------------------------ CLI

def _tail_into(j: Job, log: Path, stop: threading.Event) -> None:
    pos = 0
    while True:
        final = stop.is_set()   # one last read after the process ends, so its final lines are never lost
        try:
            with log.open("rb") as f:
                f.seek(pos)
                chunk = f.read()
                pos = f.tell()
            for ln in re.split(rb"[\r\n]+", chunk):
                j.line(ln.decode("utf-8", "replace"))
        except OSError:
            pass
        j._write()
        if final:
            return
        stop.wait(HEARTBEAT_S)


def cmd_run(a, cmd: list[str]) -> int:
    j = Job(a.label, take=a.take, total=a.total, unit=a.unit or "", cmd=cmd)
    log = jobs_dir() / f"{j.id}.log"
    j.update(log=str(log))
    with log.open("ab") as lf:
        # DANCECAP_LOCAL_JOB tells a wrapped tool that the monitor already shows it (dancecap.publish then does not
        # register a second job for itself)
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, DANCECAP_LOCAL_JOB=j.id))
    j.update(pid=proc.pid)
    stop = threading.Event()
    t = threading.Thread(target=_tail_into, args=(j, log, stop), daemon=True)
    t.start()
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        rc = proc.wait()
    stop.set()
    t.join(10)
    j.end("ok" if rc == 0 else "failed", rc=rc)
    return rc


def cmd_attach(a) -> int:
    j = Job(a.label, take=a.take, total=a.total, unit=a.unit or "", pid=a.pid, log=a.log)
    stop = threading.Event()
    if a.log:
        threading.Thread(target=_tail_into, args=(j, Path(a.log), stop), daemon=True).start()
    while pid_alive(a.pid):
        time.sleep(HEARTBEAT_S)
        j._write()
    stop.set()
    time.sleep(0.5)
    j.end("ended")   # the attached process's exit code is not ours to read
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="python -m dancecap.pipeline.local_jobs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "attach"):
        p = sub.add_parser(name)
        p.add_argument("--label", required=True)
        p.add_argument("--take")
        p.add_argument("--total", type=int)
        p.add_argument("--unit")
        if name == "attach":
            p.add_argument("--pid", type=int, required=True)
            p.add_argument("--log")
    sub.add_parser("list")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if not cmd:
            ap.error("run: give the command after --")
        return cmd_run(a, cmd)
    if a.cmd == "attach":
        return cmd_attach(a)
    print(json.dumps(listing(), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
