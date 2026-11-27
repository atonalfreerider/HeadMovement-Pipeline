"""Start the analysis of a submitted batch: `analyze <media> --take <take> --spec spec.json --detach`, wrapped in
local_jobs so the monitor shows it. Never --yes, never --max-cost: pod steps park until the owner approves them on the
PC (`python -m dancecap.pipeline analysis resume <run> --yes`).

A launcher is a callable (argv, cwd, log_path) -> {"pid": int|None, "launched": bool}. `detached` starts the process;
`record_only` (serve --no-launch, tests) starts nothing and only reports the argv it would have run."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ..pipeline import paths

FORBIDDEN = ("--yes", "--max-cost")
CODE_DIR = Path(__file__).resolve().parents[2]   # .../dancecap: where `python -m dancecap...` imports from


def build_argv(take: str, media_dir: Path, spec_path: Path, speech: bool = False) -> list[str]:
    argv = [sys.executable, "-m", "dancecap.pipeline.local_jobs", "run", "--label", f"class {take}", "--take", take,
            "--", sys.executable, "-m", "dancecap.pipeline", "analyze", str(media_dir), "--take", take,
            "--spec", str(spec_path), "--detach"]
    if speech:
        argv.append("--speech")
    bad = [a for a in argv if a in FORBIDDEN or a.startswith("--max-cost")]
    if bad:   # belt and braces: the phone can never approve pod spending
        raise ValueError(f"refusing to launch with {bad}")
    return argv


def build_publish_argv(class_id: str, take: str, headset: str) -> list[str]:
    """`publish <take> --headset <h> --want`, wrapped in local_jobs (the monitor shows it). Builds the class's
    shelf copy only: no pod, no spending."""
    argv = [sys.executable, "-m", "dancecap.pipeline.local_jobs", "run", "--label", publish_label(class_id, headset),
            "--take", take, "--", sys.executable, "-m", "dancecap.publish", take, "--headset", headset, "--want"]
    bad = [a for a in argv if a in FORBIDDEN or a.startswith("--max-cost")]
    if bad:
        raise ValueError(f"refusing to launch with {bad}")
    return argv


def publish_label(class_id: str, headset: str) -> str:
    return f"publish {class_id} -> {headset}"


def detached(argv: list[str], cwd: Path, log_path: Path) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as lf:
        p = subprocess.Popen(argv, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                             start_new_session=True, close_fds=True)
    return {"pid": p.pid, "launched": True}


def record_only(argv: list[str], cwd: Path, log_path: Path) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[intake] --no-launch: would run (cwd {cwd}):\n  {json.dumps(argv)}\n")
    return {"pid": None, "launched": False}


def find_job(take: str, since: float, wait_s: float = 10.0, poll_s: float = 0.25) -> str | None:
    """The local_jobs record the wrapper wrote: the newest work/monitor/jobs/*.json labelled "class <take>" that
    started at or after `since` (waits up to wait_s for it to appear)."""
    return find_job_label(f"class {take}", since, wait_s, poll_s)


def find_job_label(label: str, since: float, wait_s: float = 10.0, poll_s: float = 0.25) -> str | None:
    """The newest local_jobs record with this label that started at or after `since`."""
    d = paths.monitor_dir() / "jobs"
    deadline = time.time() + wait_s
    while True:
        best = None
        if d.is_dir():
            for p in d.glob("*.json"):
                try:
                    r = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if r.get("label") == label and float(r.get("started") or 0) >= since - 1.0:
                    if best is None or r["started"] > best["started"]:
                        best = r
        if best or time.time() >= deadline:
            return best.get("id") if best else None
        time.sleep(poll_s)


def job_record(job_id: str | None) -> dict | None:
    if not job_id:
        return None
    try:
        r = json.loads((paths.monitor_dir() / "jobs" / f"{job_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    from ..pipeline import local_jobs
    return dict(r, state=local_jobs._effective_state(r))


def cwd() -> Path:
    return CODE_DIR if (CODE_DIR / "dancecap").is_dir() else Path(os.getcwd())
