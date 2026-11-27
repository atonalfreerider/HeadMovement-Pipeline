"""`python -m dancecap.cloudjob run`: one phone cloud job inside its pod (cloudjob_entry.sh calls it once the pinned env and
code are unpacked). docs/PHONE_CLOUD_JOBS.md 9.

    1. status preparing (status.json every 15 s from here on; hm/jobs/<id>/cancel is watched)
    2. spec.json read and validated: route "mono" (else reason route), exactly one input (else inputs); the deploy pin
       (hm/cloudjob/deploys/<deploy_id>.json must exist and name the spec's code_key, which must be the unpacked code)
    3. the video copied to local disk and its sha256 checked (reason inputs)
    4. the deploy's weight tar on local disk, the workspace's model / weight folders as local links (inpod.prepare_links)
    5. `python -m dancecap.pipeline analyze <video> --take T --spec <dancers/dance> --no-upload --no-film --yes --max-cost $`
       with DANCECAP_INPOD=1: every step in this pod, then splats and publish (result.json + hm/shelf/)
    6. the watchdog: the job stops (reason timeout) at max_minutes x 1.25 + 5 min, never later than 90 s before hard_ceil;
       (reason budget) when price_hr x elapsed reaches max_usd; (cancelled, reason cancel) when the phone writes cancel
    7. the final status - done (with the result), failed or cancelled - in a finally: always written, always last.
Exit code 0 = done, 1 = failed, 2 = cancelled.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import LOCAL_OPT, POD_WS, hm_root, job_dir
from . import schema as S
from .status import StatusWriter, find_run, run_progress, write_json_atomic

WATCH_EVERY_S = 5.0
HARD_MARGIN_S = 90          # the job ends this long before the pod's hard stop, so the final status gets written


class JobFailed(Exception):
    def __init__(self, reason: str, message: str):
        from .status import scrub
        super().__init__(scrub(message))
        self.reason, self.message = reason, scrub(" ".join(str(message).split()))[:300]


def pipeline_take(take: str) -> str:
    """The spec's take (hyphens allowed) as a pipeline take name (^[a-z0-9][a-z0-9_]{0,47}$): '-' -> '_'."""
    t = take.replace("-", "_")
    if not re.match(r"^[a-z0-9][a-z0-9_]{0,47}\Z", t):
        raise JobFailed("inputs", f"take {take!r} cannot be a pipeline take name")
    return t


def analyze_spec(spec: dict) -> dict:
    """spec.json -> the `analyze --spec` file (pipeline intake format: dancers + dance)."""
    d = spec["dancers"]
    return {"dancers": {r: {"name": str(d[r]["name"]).strip(), "stature_m": float(d[r]["stature_m"])} for r in ("lead", "follow")},
            "dance": {"level": spec["dance"]["level"], "category": spec["dance"]["category"]}}


def analyze_argv(spec: dict, video: Path, spec_file: Path, python: str = sys.executable) -> list[str]:
    return [python, "-m", "dancecap.pipeline", "analyze", str(video), "--take", pipeline_take(spec["take"]), "--spec",
            str(spec_file), "--no-upload", "--no-film", "--yes", "--max-cost", f"{float(spec['limits']['max_usd']):.2f}"]


def analyze_env(spec: dict, job_id: str, base: dict | None = None) -> dict:
    skip = [n for n, on in (("avatars", spec["options"].get("avatars")), ("splats", spec["options"].get("splats"))) if not on]
    src = base if base is not None else os.environ
    # never pass pod-scoped RUNPOD_API_KEY or raw HM_CRED_* env vars into the ML subprocess tree
    clean = {k: v for k, v in src.items() if k != "RUNPOD_API_KEY" and not k.startswith("HM_CRED_")}
    inpod_flag = "0" if clean.get("HM_EXEC") == "router" else "1"
    env = {**clean, "DANCECAP_INPOD": inpod_flag, "DANCECAP_SNAPSHOTS": "0", "HM_JOB": job_id,
           "HM_PUBLISH_TIER": spec["publish"]["tier"], "HM_CLASS_TITLE": spec["title"],
           "HM_CLASS_SUBTITLE": spec.get("subtitle") or "", "HM_PRICE_HR": str(spec["limits"]["price_hr"]),
           "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg", "PYOPENGL_PLATFORM": "egl"}
    if skip:
        env["HM_SKIP_STEPS"] = ",".join(skip)
    else:
        env.pop("HM_SKIP_STEPS", None)
    return env


def watchdog_deadline(start: float, max_minutes: float, hard_ceil: float | None) -> float:
    """max_minutes x 1.25 + 5 min after the start, never later than HARD_MARGIN_S before the hard ceiling."""
    d = float(start) + (float(max_minutes) * 1.25 + 5.0) * 60.0
    if hard_ceil:
        d = min(d, float(hard_ceil) - HARD_MARGIN_S)
    return d


def sha256_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    h = hashlib.sha256()
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        for b in iter(lambda: fi.read(1 << 22), b""):
            h.update(b)
            fo.write(b)
    os.replace(tmp, dst)
    return h.hexdigest()


def descendants(pid: int) -> list[int]:
    """Every process below pid (through /proc; the in-pod commands run in their own sessions, so a process-group kill misses
    them)."""
    kids: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir() if Path("/proc").is_dir() else []:
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        for c in kids.get(p, []):
            out.append(c)
            todo.append(c)
    return out


def kill_tree(proc: subprocess.Popen, grace_s: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    pids = descendants(proc.pid) + [proc.pid]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for p in pids:
            try:
                os.kill(p, sig)
            except (ProcessLookupError, PermissionError):
                pass
        t0 = time.time()
        while time.time() - t0 < grace_s and proc.poll() is None:
            time.sleep(0.2)
        pids = [p for p in pids if Path(f"/proc/{p}").exists()] + descendants(proc.pid)
        if proc.poll() is not None and not pids:
            return


class Job:
    """One job: its folder on the volume, its spec, the status writer, the analyze process."""

    def __init__(self, job_id: str, root=None, ws: str | Path | None = None, opt: str | Path = LOCAL_OPT,
                 python: str = sys.executable, clock=time.time, pod_id: str | None = None):
        self.job_id, self.root = job_id, hm_root(root)
        self.dir = job_dir(job_id, self.root)
        self.ws = Path(ws or os.environ.get("HM_WS") or POD_WS)
        self.pkg = self.ws / "dancecap"
        self.opt = Path(opt)
        self.python, self.clock = python, clock
        self.pod_id = pod_id or os.environ.get("RUNPOD_POD_ID")
        self.started = clock()
        self.spec: dict | None = None
        self.take: str | None = None
        self.proc: subprocess.Popen | None = None
        self.writer: StatusWriter | None = None
        self.local = self.pkg / "work" / "cloudjob" / job_id
        self.cancel_now = False

    # -------------------------------------------------------------------------------------------- status sources
    def _info(self, raw: dict | None) -> dict:
        raw = raw or {}
        g = raw.get("gpu") or {}
        lim = raw.get("limits") or {}
        pod = {}
        try:
            pod = json.loads((self.dir / "pod.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        hc = os.environ.get("HM_HARD_CEIL")
        ceils = [c for c in (int(hc) if hc and hc.isdigit() else None, pod.get("hard_ceil"), lim.get("hard_ceil"))
                 if isinstance(c, (int, float)) and c > 0]
        gid = pod.get("gpu_id") or g.get("id")
        return {"pod_id": self.pod_id or pod.get("pod_id"), "gpu": S.GPU_TYPES.get(gid, gid),
                "gpu_count": pod.get("gpu_count") or g.get("count"),
                "price_hr": float(pod.get("price_hr") or lim.get("price_hr") or 0) or None,
                "hard_ceil": int(min(ceils)) if ceils else None}

    def _run_name(self) -> str | None:
        if not self.take:
            return None
        try:
            from ..pipeline import analyze
            return find_run(self.take, analyze.analyses_dir())
        except Exception:  # noqa: BLE001
            return None

    def progress(self) -> dict | None:
        run = self._run_name()
        if not run:
            return None
        from ..pipeline import analyze, paths
        doc = analyze.load(run)
        pr = run_progress(doc, paths.sessions_dir(), self.clock())
        w = self.writer
        if w is not None and w.state in ("running", "publishing"):
            w.set_state("publishing" if pr.get("step") == "publish" else "running")
        return pr

    def step_logs(self) -> dict:
        run = self._run_name()
        if not run:
            return {}
        from ..pipeline import analyze
        d = analyze.run_dir(run) / "logs"
        return {p.stem: p for p in d.glob("*.log")} if d.is_dir() else {}

    def tail_source(self) -> Path | None:
        pr = None
        try:
            pr = self.progress()
        except Exception:  # noqa: BLE001
            pass
        logs = self.step_logs()
        if pr and pr.get("step") in logs:
            return logs[pr["step"]]
        drv = self.local / "analyze.log"
        return drv if drv.exists() else None

    def on_cancel(self) -> None:
        self.cancel_now = True
        if self.proc is not None:
            kill_tree(self.proc)

    # -------------------------------------------------------------------------------------------- steps
    def read_spec(self) -> dict:
        p = self.dir / "spec.json"
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise JobFailed("inputs", f"spec.json unreadable: {type(e).__name__}: {e}") from None
        if not isinstance(raw, dict):
            raise JobFailed("inputs", "spec.json is not an object")
        if raw.get("route") != "mono":
            raise JobFailed("route", f"route {raw.get('route')!r}: schema 1 runs only the mono route")
        if not isinstance(raw.get("inputs"), list) or len(raw["inputs"]) != 1:
            raise JobFailed("inputs", "exactly one input is needed (the mono route)")
        errs = S.validate_spec(raw)
        if errs:
            raise JobFailed("inputs", "spec.json invalid: " + "; ".join(errs)[:250])
        if raw["job_id"] != self.job_id:
            raise JobFailed("inputs", f"spec.json is for {raw['job_id']}, this pod runs {self.job_id}")
        return raw

    def check_pin(self, spec: dict) -> dict:
        p = self.root / "cloudjob" / "deploys" / f"{spec['deploy_id']}.json"
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise JobFailed("prepare", f"deploy {spec['deploy_id']} is not on the volume") from None
        if rec.get("code_key") != spec["code_key"]:
            raise JobFailed("prepare", f"deploy {spec['deploy_id']} has code {rec.get('code_key')}, the spec pins "
                                       f"{spec['code_key']}")
        here = self.ws / ".code_key"
        if here.exists() and here.read_text().strip() != spec["code_key"]:
            raise JobFailed("prepare", f"the unpacked code is {here.read_text().strip()}, the spec pins {spec['code_key']}")
        self.local.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.local / "deploy.json", rec)
        os.environ["HM_DEPLOY_JSON"] = str(self.local / "deploy.json")
        return rec

    def fetch_input(self, spec: dict) -> Path:
        x = spec["inputs"][0]
        src = self.root.parent / x["key"]
        if not src.is_file():
            raise JobFailed("inputs", f"{x['key']} is not on the volume")
        if src.stat().st_size != int(x["bytes"]):
            raise JobFailed("inputs", f"{x['name']}: {src.stat().st_size} bytes on the volume, the spec says {x['bytes']}")
        dst = self.local / "in" / x["name"]
        t0 = self.clock()
        h = sha256_copy(src, dst)
        if h != x["sha256"]:
            dst.unlink(missing_ok=True)
            raise JobFailed("inputs", f"{x['name']}: sha256 {h[:12]} differs from the spec's {x['sha256'][:12]}")
        self.writer.note(f"input {x['name']} ({int(x['bytes']) / 1e6:.0f} MB) copied and checked in {self.clock() - t0:.0f} s")
        return dst

    def prepare_local(self, rec: dict) -> None:
        from . import inpod
        w = (rec.get("weights") or {}).get("main") or {}
        try:
            if w.get("key"):
                inpod.unpack_tar(w["key"], w.get("sha256"), self.opt / "weights", self.root)
            rep = inpod.prepare_links(self.ws, self.root, self.opt)
        except Exception as e:  # noqa: BLE001
            raise JobFailed("prepare", f"weights / links: {type(e).__name__}: {e}") from None
        self.writer.note(f"links ready: {json.dumps({k: v for k, v in rep.items() if isinstance(v, int)})}")

    def run_analyze(self, spec: dict, video: Path) -> None:
        sf = self.local / "analyze_spec.json"
        write_json_atomic(sf, analyze_spec(spec))
        argv = analyze_argv(spec, video, sf, self.python)
        env = analyze_env(spec, self.job_id)
        lim = spec["limits"]
        info = self.writer.info
        deadline = watchdog_deadline(self.started, lim["max_minutes"], info.get("hard_ceil"))
        price = float(info.get("price_hr") or lim["price_hr"])
        self.writer.note(f"analyze {self.take}: {' '.join(argv[3:6])} ... (stops at {time.strftime('%H:%M', time.gmtime(deadline))} UTC "
                         f"or ${float(lim['max_usd']):.2f})")
        self.writer.set_state("running")
        logf = open(self.local / "analyze.log", "ab")
        try:
            self.proc = subprocess.Popen(argv, cwd=str(self.pkg), env=env, stdout=logf, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
            while self.proc.poll() is None:
                time.sleep(WATCH_EVERY_S)
                now = self.clock()
                if self.cancel_now or self.writer.cancelled:
                    kill_tree(self.proc)
                    raise JobFailed("cancel", "cancelled from the phone")
                if now >= deadline:
                    kill_tree(self.proc)
                    raise JobFailed("timeout", f"the job ran past its time limit ({lim['max_minutes']} min x 1.25 + 5, or "
                                               "the hard ceiling)")
                if price * (now - self.started) / 3600.0 >= float(lim["max_usd"]):
                    kill_tree(self.proc)
                    raise JobFailed("budget", f"the job reached its ${float(lim['max_usd']):.2f} limit")
        finally:
            logf.close()
        if self.cancel_now or self.writer.cancelled:
            raise JobFailed("cancel", "cancelled from the phone")

    def outcome(self) -> dict:
        """After analyze: the result (done) or JobFailed with the step that failed."""
        from ..pipeline import analyze
        run = self._run_name()
        doc = analyze.load(run) if run else None
        if doc is None:
            tail = self._tail_text(self.local / "analyze.log")
            raise JobFailed("internal", f"analyze made no run: {tail}")
        bad = [s for s in doc["steps"] if s.get("status") in ("failed", "blocked", "waiting_agent")]
        failed = next((s for s in doc["steps"] if s.get("status") == "failed"), None) or (bad[0] if bad else None)
        try:
            res = json.loads((self.dir / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            res = None
        if failed is None and res and not S.validate_result(res) and res.get("job_id") == self.job_id:
            return res
        if failed is None:
            running = next((s for s in doc["steps"] if s.get("status") == "running"), None)
            if running is not None:
                return self._fail(f"step:{running['id']}", f"{running['id']}: exited before finishing ({self._tail_text(self.local / 'analyze.log')})")
            pub = next((s for s in doc["steps"] if s["id"] == "publish"), None)
            if pub is None or pub.get("status") != "done" or not res:
                if doc.get("status") not in ("done", "ok") and (pub is None or pub.get("status") == "pending"):
                    raise JobFailed("internal", f"analyze ended early ({doc.get('status')}): {self._tail_text(self.local / 'analyze.log')}")
                raise JobFailed("publish", f"no result.json after the run ({doc.get('status')})")
            raise JobFailed("publish", "result.json invalid: " + "; ".join(S.validate_result(res))[:200])
        reason = "publish" if failed["id"] == "publish" else f"step:{failed['id']}"
        return self._fail(reason, f"{failed['id']}: {failed.get('message') or failed.get('status')}")

    def _fail(self, reason, message):
        raise JobFailed(reason if S.is_reason(reason) else "internal", message)

    @staticmethod
    def _tail_text(p: Path, n: int = 4) -> str:
        from .status import tail_lines
        return " | ".join(tail_lines(p, n)) or "(no output)"

    # -------------------------------------------------------------------------------------------- the whole job
    def run(self) -> int:
        raw = None
        try:
            raw = json.loads((self.dir / "spec.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        self.writer = StatusWriter(self.job_id, self.root, started=self.started, info=self._info(raw), source=self.progress,
                                   logs=self.step_logs, tail_source=self.tail_source, on_cancel=self.on_cancel,
                                   clock=self.clock)
        final = ("failed", "internal", "the job ended without a final state", None)
        try:
            self.writer.start()
            self.writer.note(f"job {self.job_id} on pod {self.writer.info.get('pod_id')} "
                             f"({self.writer.info.get('gpu_count')}x {self.writer.info.get('gpu')})")
            if self.writer.cancel_requested():
                raise JobFailed("cancel", "cancelled from the phone before the job started")
            spec = self.spec = self.read_spec()
            self.take = pipeline_take(spec["take"])
            rec = self.check_pin(spec)
            video = self.fetch_input(spec)
            self.prepare_local(rec)
            self.run_analyze(spec, video)
            res = self.outcome()
            final = ("done", None, None, res)
        except JobFailed as e:
            final = ("cancelled" if e.reason == "cancel" else "failed", e.reason, e.message, None)
        except BaseException as e:  # noqa: BLE001 - always a final status, whatever happened
            final = ("failed", "internal", f"{type(e).__name__}: {str(e)[:250]}", None)
            if isinstance(e, KeyboardInterrupt):
                final = ("failed", "internal", "interrupted", None)
        finally:
            if self.proc is not None and self.proc.poll() is None:
                kill_tree(self.proc)
            state, reason, message, res = final
            try:
                self.writer.note(f"final: {state}" + (f" ({reason}: {message})" if reason else ""))
                self.writer.finish(state, reason, message, res)
            except Exception as e:  # noqa: BLE001
                print(f"[cloudjob] could not write the final status: {e}", file=sys.stderr, flush=True)
        return {"done": 0, "failed": 1, "cancelled": 2}[final[0]]


def main_run(job_id: str | None = None, root=None) -> int:
    job_id = job_id or os.environ.get("HM_JOB") or ""
    if not S.JOB_ID_RE.match(job_id):
        print(f"[cloudjob] bad or missing job id {job_id!r} (HM_JOB)", file=sys.stderr)
        return 1
    return Job(job_id, root).run()

