"""Run pod jobs INSIDE this pod (DANCECAP_INPOD=1): what `python -m dancecap remote run` does on a fresh pod per session, done
on the pod the phone started, with every GPU of it.

    run_jobs(jobs, parallel, max_minutes)   pipeline/mono_route Ctx.remote calls it instead of `remote run`

Reused from remote_jobs: load_job / order_jobs / components / effective_inputs / command_script (so each command keeps its
.done marker, timeout, tee'd log under work/runpod/sessions/<sid>/pod_logs/<job> and progress env) and FrameProgress (the
frame counters in <session>/progress/frames.json). Per call one synthetic session: runner.json when it starts, state.json,
result.json ({sid, jobs: {name: {status, commands, ...}}, pod, ...}) when it ends, so session_failure, mono_route._result /
_session_jobs, jl_sam3db.do_import / _session_meta and lhmpp_generic.import_ read it as a remote session's.

Differences from a remote session, all deliberate:
  * inputs: nothing is uploaded; an input whose pod path differs from its local path is symlinked (pod path -> local file);
  * setup: GENDER_LINKS is dropped (prepare_links() made mamma/data a LOCAL folder whose SMPLX_MALE / FEMALE already point at
    SMPLX_NEUTRAL: a link written through a volume-linked mamma/data would land on the shared volume); a pip setup is skipped
    when the deploy's env already ran exactly that command (its sha1 in /opt/hm/env/.cloudjob_setups), else it runs against
    /opt/hm/env (first on PATH);
  * SAM 3D Body / LHM++ `install.sh` commands become a check of the cached venv unpacked from the deploy's tars
    (/opt/hm/sam3d, /opt/hm/lhmpp, linked at the paths the jobs use);
  * job secrets are dropped (the gated weights are in the deploy's tars; no key ever reaches a pod);
  * parallel=True: independent job groups (components) run side by side, one GPU each (CUDA_VISIBLE_DEVICES from a pool of
    this pod's GPUs); a group whose jobs are all cpu:true runs alongside without a GPU.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import queue
import re
import select
import shlex
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from . import LOCAL_OPT, POD_WS, hm_root

SETUPS_MARKER = "env/.cloudjob_setups"          # under LOCAL_OPT: sha1 of every setup command the deploy ran in the env
VENVS = {   # name -> (the path the job uses, the install command it replaces, the file that proves the cache)
    "sam3d": ("/workspace/s3db_cand", "bash remote/cand_sam3d_body/install.sh", "venv/bin/python"),
    "lhmpp": ("/workspace/lhmpp_cand", "bash remote/cand_lhmpp/install.sh", "venv/bin/python"),
}
GENDER_MARK = "SMPLX_$g.npz"
_PRINT_LOCK = threading.Lock()


def log(msg: str) -> None:
    with _PRINT_LOCK:
        print(f"[inpod {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_sha(cmd: str) -> str:
    return hashlib.sha1(cmd.strip().encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ the guard

class VolumeWriteError(RuntimeError):
    pass


def _under(p: Path, root: Path) -> bool:
    try:
        Path(os.path.realpath(p)).relative_to(os.path.realpath(root))
        return True
    except ValueError:
        return False


def guard_local(p: Path, vol: Path) -> None:
    """Refuse to create anything whose folder resolves onto the volume."""
    if _under(Path(p).parent, vol):
        raise VolumeWriteError(f"refusing to write {p}: its folder resolves onto the volume ({vol})")


def _link(dst: Path, target: str | Path, vol: Path) -> None:
    dst = Path(dst)
    guard_local(dst, vol)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_dir() and not dst.is_symlink():
        shutil.rmtree(dst)
    tmp = dst.with_name(f".{dst.name}.lnk{os.getpid()}.{threading.get_ident()}")
    tmp.unlink(missing_ok=True)
    try:
        os.symlink(str(target), tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _local_dir(d: Path, vol: Path) -> Path:
    """d as a real folder on local disk (a symlink there - e.g. the farm's volume-linked mamma/data - is replaced)."""
    d = Path(d)
    if d.is_symlink():
        d.unlink()
    guard_local(d / "x", vol)
    d.mkdir(parents=True, exist_ok=True)
    return d


def mirror_files(src: Path, dst: Path, vol: Path, skip_dirs: tuple[str, ...] = ()) -> int:
    """Recreate src's folder tree under dst as REAL local folders holding one symlink per file (-> the file in src). Symlinked
    folders inside src are not followed. -> files linked."""
    n = 0
    if not Path(src).is_dir():
        return 0
    _local_dir(dst, vol)
    for d, dirs, files in os.walk(src, followlinks=False):
        rel = Path(d).relative_to(src)
        dirs[:] = [x for x in dirs if not (rel == Path(".") and x in skip_dirs) and not os.path.islink(os.path.join(d, x))]
        here = _local_dir(Path(dst) / rel, vol)
        for f in files:
            sp = Path(d) / f
            if sp.is_symlink() and not sp.exists():
                continue
            _link(here / f, sp, vol)
            n += 1
    return n


def prepare_links(ws: str | Path = POD_WS, root=None, opt: str | Path = LOCAL_OPT, top: str | Path | None = None,
                  home: str | Path | None = None, scratch: str | Path | None = None) -> dict:
    """The workspace's model / weight folders as LOCAL folders of per-file links (never a link to a volume folder):

        <ws>/mamma/data/body_models/...   -> hm/models/mamma_data/body_models/... (SMPLX_MALE / FEMALE -> SMPLX_NEUTRAL.npz)
        <ws>/mamma/data/weights/...       -> hm/weights/mamma/... (+ the deploy's sam2/ when the volume has none)
        <ws>/smplx/...                    -> hm/models/smplx/...
        <ws>/dancecap/weights/...         -> hm/weights/dancecap/... (+ the deploy's yolo/*.pt)
        <top>/hf_home, <top>/torch_home   -> <opt>/weights/hf, <opt>/weights/torch_home   (local -> local)
        ~/.cache/rtmlib                   -> <opt>/weights/rtmlib
    top = the folder holding the workspace (/workspace). Returns counts."""
    ws, hm, opt = Path(ws), hm_root(root), Path(opt)
    vol = hm.parent
    top = Path(top) if top else ws.parent
    rep = {}
    md = _local_dir(ws / "mamma" / "data", vol)
    rep["body_models"] = mirror_files(hm / "models" / "mamma_data" / "body_models", md / "body_models", vol)
    for x in sorted((hm / "models" / "mamma_data").iterdir()) if (hm / "models" / "mamma_data").is_dir() else []:
        if x.name in ("body_models", "weights") or x.is_symlink():
            continue
        if x.is_dir():
            rep[f"mamma_data/{x.name}"] = mirror_files(x, md / x.name, vol)
        elif x.is_file():
            _link(md / x.name, x, vol)
    smx = md / "body_models" / "smplx_locked_head" / "smplx"
    if (smx / "SMPLX_NEUTRAL.npz").exists() or (smx / "SMPLX_NEUTRAL.npz").is_symlink():
        for g in ("MALE", "FEMALE"):
            _link(smx / f"SMPLX_{g}.npz", "SMPLX_NEUTRAL.npz", vol)   # relative: the neutral link next to it
        rep["genders"] = "MALE, FEMALE -> SMPLX_NEUTRAL.npz (local links)"
    rep["mamma_weights"] = mirror_files(hm / "weights" / "mamma", md / "weights", vol)
    wl = opt / "weights"
    sam2 = wl / "sam2" / "sam2.1_hiera_large.pt"
    if sam2.is_file() and not (md / "weights" / "sam2" / sam2.name).exists():
        _link(md / "weights" / "sam2" / sam2.name, sam2, vol)
    rep["smplx"] = mirror_files(hm / "models" / "smplx", ws / "smplx", vol)
    dw = ws / "dancecap" / "weights"
    rep["dancecap_weights"] = mirror_files(hm / "weights" / "dancecap", dw, vol)
    for pt in sorted((wl / "yolo").glob("*.pt")) if (wl / "yolo").is_dir() else []:
        if not (dw / pt.name).exists():
            _local_dir(dw, vol)
            _link(dw / pt.name, pt, vol)
            rep.setdefault("yolo", []).append(pt.name)
    for name, sub in (("hf_home", "hf"), ("torch_home", "torch_home")):
        (wl / sub).mkdir(parents=True, exist_ok=True) if not _under(wl, vol) else None
        _link(top / name, wl / sub, vol)
    rt = Path(home or os.path.expanduser("~")) / ".cache" / "rtmlib"
    if (wl / "rtmlib").is_dir() and not _under(rt.parent, vol):
        _link(rt, wl / "rtmlib", vol)
    yo = Path(scratch or "/tmp/people_mono/weights")   # people_mono detect: a bare weights name is looked up in its scratch cwd
    for pt in sorted((wl / "yolo").glob("*.pt")) if (wl / "yolo").is_dir() else []:
        try:
            yo.mkdir(parents=True, exist_ok=True)
            if not (yo / pt.name).exists():
                _link(yo / pt.name, pt, vol)
        except OSError:
            pass
    return rep


# ------------------------------------------------------------------------------------------------ cached environments

def deploy_record() -> dict:
    """The job's pinned deploy record (entry.py writes its path into HM_DEPLOY_JSON)."""
    p = os.environ.get("HM_DEPLOY_JSON")
    if not p:
        return {}
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


_ENV_LOCK = threading.Lock()


_TAR_KEY_RE = re.compile(r"^hm/(?:env|weights)/[A-Za-z0-9_.-]+\.tar\Z")


def unpack_tar(key: str, sha: str | None, dest: Path, root=None) -> Path:
    """hm/<...>.tar (a volume key) -> dest (local), once per sha (dest/.tar_id). The .sha256 sidecar must match `sha`."""
    if not isinstance(key, str) or ".." in key or not _TAR_KEY_RE.match(key):
        raise ValueError(f"bad tar key: {key!r}")
    hm = hm_root(root)
    src = hm.parent / key
    with _ENV_LOCK:
        idf = dest / ".tar_id"
        if sha and idf.is_file() and idf.read_text().strip() == sha:
            return dest
        if not src.is_file():
            raise FileNotFoundError(f"{key} is not on the volume")
        side = src.with_name(src.name + ".sha256")
        if sha:
            if not side.is_file():
                raise RuntimeError(f"{key}: its .sha256 sidecar is missing")
            parts = side.read_text().split()
            if not parts or parts[0].strip() != sha:
                raise RuntimeError(f"{key}: its .sha256 sidecar does not match the deploy's pin")
        guard_local(dest / "x", hm.parent)
        tmp = dest.with_name(dest.name + ".unpacking")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        t0 = time.time()
        rc = subprocess.run(["tar", "-xf", str(src), "-C", str(tmp)]).returncode
        if rc != 0:
            raise RuntimeError(f"{key}: tar rc={rc}")
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(tmp, dest)
        (dest / ".tar_id").write_text(sha or "")
        log(f"unpacked {key} -> {dest} in {time.time() - t0:.0f} s")
        return dest


def ensure_venv(name: str, root=None, opt: str | Path = LOCAL_OPT, link_at: str | Path | None = None) -> Path:
    """A cached venv (sam3d | lhmpp) from the deploy's tar on local disk, linked at the path its jobs use."""
    rec = deploy_record()
    ent = (rec.get("env") or {}).get(name) or {}
    dest = Path(opt) / name
    if ent.get("key"):
        unpack_tar(ent["key"], ent.get("sha256"), dest, root)
    wkey = ((rec.get("weights") or {}).get(name) or {})
    if wkey.get("key"):
        unpack_tar(wkey["key"], wkey.get("sha256"), dest / "_weights", root)
        _merge_weights(dest / "_weights", dest)
    at = Path(link_at or VENVS[name][0])
    # venv/bin/python is a symlink to the uv python built INSIDE the folder at its build path (/workspace/s3db_cand/uv_python/...):
    # it resolves only once `at` links here, so the presence check is lexists before the link and a real exists after it
    if not os.path.lexists(dest / VENVS[name][2]):
        raise FileNotFoundError(f"{name}: no cached venv at {dest} (deploy env '{name}')")
    if not (at.is_symlink() and os.readlink(at) == str(dest)):
        _link(at, dest, hm_root(root).parent)
    if not (at / VENVS[name][2]).exists():
        raise FileNotFoundError(f"{name}: the cached venv's python does not resolve through {at} (deploy env '{name}')")
    return dest


def _merge_weights(src: Path, dest: Path) -> None:
    """The weight tar of a venv holds paths relative to the venv root: link each file into place (local -> local)."""
    for d, _dirs, files in os.walk(src):
        rel = Path(d).relative_to(src)
        for f in files:
            if rel == Path(".") and f == ".tar_id":
                continue
            to = dest / rel / f
            if not to.exists():
                to.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(Path(d) / f, to)


def env_setups(opt: str | Path = LOCAL_OPT) -> set[str]:
    try:
        return {ln.split()[0] for ln in (Path(opt) / SETUPS_MARKER).read_text().splitlines() if ln.strip()}
    except OSError:
        return set()


def filter_setup(setup: list[str], done: set[str]) -> tuple[list[str], list[str]]:
    """-> (commands to run, notes). GENDER_LINKS is never run; a pip setup the deploy already ran is skipped."""
    run, notes = [], []
    for c in setup:
        if GENDER_MARK in c:
            notes.append("GENDER_LINKS dropped: mamma/data is local, MALE / FEMALE already link to NEUTRAL")
            continue
        if ("pip install" in c or "pip uninstall" in c) and setup_sha(c) in done:
            notes.append(f"setup {setup_sha(c)} skipped: the deploy's env already ran it")
            continue
        run.append(c)
    return run, notes


def rewrite_commands(job, opt: str | Path = LOCAL_OPT):
    """install.sh commands of the cached venvs -> a check of the cache (and which venvs the job needs)."""
    need, cmds = [], []
    for c in job.commands:
        hit = next((n for n, (_at, inst, _chk) in VENVS.items() if c.cmd.strip() == inst), None)
        if hit:
            at, _inst, chk = VENVS[hit]
            at = job.env.get("S3DB_ROOT", at) if hit == "sam3d" else at
            need.append(hit)
            msg = f"[inpod] {hit}: the cached venv of the deploy at {at}"   # shlex-quoted: an apostrophe here broke bash -c (rc 2)
            c = replace(c, cmd=f"test -x {shlex.quote(at + '/' + chk)} && echo {shlex.quote(msg)}")
        cmds.append(c)
    return replace(job, commands=cmds, secrets={}), need


# ------------------------------------------------------------------------------------------------ GPUs

def local_gpus() -> list[tuple[str, str]]:
    """[(index, name)] of this pod's GPUs (HM_INPOD_GPUS="0,1" overrides the indices)."""
    if os.environ.get("HM_INPOD_GPUS") is not None:
        ids = [x for x in os.environ["HM_INPOD_GPUS"].split(",") if x.strip()]
        return [(i, os.environ.get("HM_GPU_NAME", "GPU")) for i in ids]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [(a.strip(), b.strip()) for a, b in (ln.split(",", 1) for ln in out.splitlines() if "," in ln)]


class GpuPool:
    """Per-GPU allocator backed by both an in-process queue and cross-process flock files under /tmp so parallel
    mono_route subprocesses (e.g. camera + people) never double-allocate the same GPU."""

    def __init__(self, ids: list[str], lock_dir: Path | None = None):
        self.ids = [str(i) for i in ids]
        self.q: queue.Queue = queue.Queue()
        for i in self.ids:
            self.q.put(i)
        self.n = len(self.ids)
        self._lock_dir = lock_dir or (Path(tempfile.gettempdir()) / "hm_inpod_gpu_locks")
        self._held: dict[str, object] = {}
        self._mu = threading.Lock()

    def _try_flock(self, gid: str):
        try:
            self._lock_dir.mkdir(parents=True, exist_ok=True)
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", gid)
            fh = open(self._lock_dir / f"gpu_{safe}.lock", "a+")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except BlockingIOError:
            try:
                fh.close()
            except Exception:
                pass
            return None
        except OSError:
            return True   # non-lockable fs: fall back to in-process queue only

    def acquire(self, timeout: float | None = None) -> str | None:
        if self.n == 0:
            return None
        end = (time.time() + timeout) if timeout is not None else None
        while True:
            rem = None if end is None else max(0.01, end - time.time())
            gid = self.q.get(timeout=rem)
            fh = self._try_flock(gid)
            if fh is not None:
                with self._mu:
                    self._held[gid] = fh
                return gid
            self.q.put(gid)
            if end is not None and time.time() >= end:
                raise queue.Empty
            time.sleep(0.25)

    def release(self, gid: str | None) -> None:
        if gid is None:
            return
        with self._mu:
            fh = self._held.pop(gid, None)
        if fh is not None and fh is not True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                fh.close()
            except OSError:
                pass
        self.q.put(gid)


# ------------------------------------------------------------------------------------------------ one job

def _relocate(s: str, ws: Path) -> str:
    """Pod commands name /workspace/HeadMovement; a workspace elsewhere (tests) gets its own path."""
    return s if str(ws) == POD_WS else s.replace(POD_WS, str(ws))


def link_inputs(job, batch, ws: Path, vol: Path) -> list[str]:
    from .. import remote_jobs as RJ
    out = []
    for local, pod in RJ.effective_inputs(job, batch):
        dst = ws / pod.rstrip("/")
        src = RJ._local(local) if str(ws) == POD_WS else (Path(local) if Path(local).is_absolute() else ws / local)
        if os.path.abspath(dst) == os.path.abspath(src):
            continue
        if dst.exists():
            continue                                    # already in place (prepared, or an earlier job's output)
        if not src.exists():
            raise FileNotFoundError(f"{job.name}: input {local} is missing")
        _link(dst, Path(src).resolve(), vol)
        out.append(pod)
    for a, dest in job.archives:
        mk = ws / RJ.archive_arc(job, a)
        if (Path(str(mk) + ".extracted")).exists():
            continue
        with tarfile.open(a, "r:*") as t:
            members = [m for m in t.getmembers() if not any(m.name.lstrip("./").startswith(x) for x in RJ.ARCHIVE_CODE_EXCLUDE)
                       and not m.name.startswith("/") and not m.issym() and not m.islnk() and not m.isdev()
                       and ".." not in Path(m.name).parts]
            t.extractall(ws / dest, members=members)   # noqa: S202 - filtered above
        mk.parent.mkdir(parents=True, exist_ok=True)
        Path(str(mk) + ".extracted").touch()
    return out


def _run_shell(script: str, cwd: Path, env: dict, timeout_s: float, on_line=None) -> int | str:
    p = subprocess.Popen(["bash", "-c", script], cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    killer = threading.Timer(max(1.0, timeout_s), lambda: _kill(p))
    killer.start()

    def _emit(raw: bytes) -> None:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        with _PRINT_LOCK:
            print(line, flush=True)
        if on_line:
            on_line(line)

    fd = p.stdout.fileno()
    buf = b""
    exited_at: float | None = None
    signalled = False
    try:
        while True:
            ready, _, _ = select.select([fd], [], [], 0.25)
            if ready:
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    _emit(raw)
                continue
            # Calling p.poll() reaps the main bash process as soon as it exits, so watchers using
            # `kill -0 $$` or `tail --pid=$$` don't stay alive forever watching a zombie PID.
            if p.poll() is not None:
                now = time.monotonic()
                if exited_at is None:
                    exited_at = now
                elif not signalled and now - exited_at >= 2.0:
                    signalled = True
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
                elif signalled and now - exited_at >= 4.0:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
                    break
        if buf:
            _emit(buf)
        rc = p.wait()
    finally:
        killer.cancel()
        try:
            p.stdout.close()
        except OSError:
            pass
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    return rc


def _kill(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, 15)
        time.sleep(5)
        os.killpg(p.pid, 9)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_job(ses, job, batch, ws: Path, gpu: tuple[str, str] | None, deadline: float, opt: Path, root=None) -> dict:
    from .. import remote_jobs as RJ
    vol = hm_root(root).parent
    st = ses.state["jobs"].setdefault(job.name, {})
    st.update(status="running", commands={}, started=time.time(), gpu=gpu[1] if gpu else None,
              cuda_visible_devices=gpu[0] if gpu else "")
    ses.save()
    log_rel = ses.log_rel(job.name)
    failed = None
    job, venvs = rewrite_commands(job, opt)
    env_extra = {"CUDA_VISIBLE_DEVICES": gpu[0] if gpu else ""}
    job = replace(job, env={**job.env, **env_extra})
    # no HM_ROOT for the job's commands: with it set, the farm code paths read their sources from the volume
    # ($HM_ROOT/src/<take>/..., recap_people.video_path) instead of the job's own inputs (dances/<take>/...), as in a
    # one-pod session where HM_ROOT is unset (first live job: fits/frames ffprobe on /hmvol/hm/src/<take>/<video>)
    base_env = {**{k: v for k, v in os.environ.items() if k not in ("HM_ROOT", "RUNPOD_API_KEY") and not k.startswith("HM_CRED_")},
                "DANCECAP_POD": "1", "DANCECAP_INPOD": "1"}
    try:
        for v in venvs:
            ensure_venv(v, root, opt)
        made = link_inputs(job, batch, ws, vol)
        if made:
            ses.log(f"{job.name}: linked {len(made)} input(s) to their pod paths")
    except Exception as e:  # noqa: BLE001
        failed = f"inputs: {type(e).__name__}: {e}"
    setups, notes = filter_setup(job.setup, env_setups(opt))
    for n in notes:
        ses.log(f"{job.name}: {n}")
    for i, c in enumerate(setups if not failed else []):
        left = deadline - time.time()
        rc = _run_shell(_relocate(f"set -o pipefail; {c}", ws), ws / job.cwd, {**base_env, **env_extra}, left)
        ses.state["timings"].append({"step": f"{job.name}/setup{i + 1}", "ok": rc == 0})
        if rc != 0:
            failed = f"setup{i + 1} rc={rc}"
            break
    for c in job.commands if not failed else []:
        left = deadline - time.time()
        if left <= 30:
            st["commands"][c.name] = "timeout: the in-pod session's max minutes"
            failed = f"{c.name}: out of time"
            break
        st["current"] = c.name
        ses.save()
        fp = RJ.FrameProgress(ses, job, c, gpu[1] if gpu else None)
        rc = None
        t0 = time.time()
        ses.event("start", f"{job.name}/{c.name}", job=job.name)
        try:
            script = _relocate(RJ.command_script(job, c, log_rel), ws)
            rc = _run_shell(script, ws, base_env, min(c.timeout_min * 60 + 120, left), on_line=fp.feed)
        finally:
            fp.close(rc)
        dt = round(time.time() - t0, 1)
        ses.state["timings"].append({"step": f"{job.name}/{c.name}", "seconds": dt, "ok": rc == 0, "start": round(t0, 1)})
        ses.event("end" if rc == 0 else "fail", f"{job.name}/{c.name}", seconds=dt, job=job.name)
        st["commands"][c.name] = rc
        ses.save()
        if rc != 0 and not c.optional:
            failed = f"{c.name} rc={rc}"
            break
    st["current"] = None
    missing = [v for v in job.verify if not (ws / v.rstrip("/")).exists()]
    st.update(missing_verify=missing, missing_on_pod=missing, outputs_root=str(ws), logs=str(ws / log_rel), files=None,
              download_mb=0.0)
    if not failed and missing:
        failed = f"outputs missing: {missing}"
    st["status"] = "ok" if not failed else f"failed: {failed}"
    st["seconds"] = round(time.time() - st["started"], 1)
    ses.log(f"{job.name}: {st['status']} ({st['seconds']:.0f}s)")
    ses.save()
    return st


# ------------------------------------------------------------------------------------------------ the batch

def run_jobs(jobs: list, parallel: bool = False, max_minutes: float | None = None, *, ws: str | Path | None = None,
             root=None, opt: str | Path = LOCAL_OPT, gpus: list[tuple[str, str]] | None = None, label: str = "inpod",
             tag: dict | None = None, sid: str | None = None) -> list[dict]:
    """Run pod job files (paths or JobSpecs) here. -> [the synthetic session's result.json] (the shape `remote run` leaves)."""
    from .. import remote_jobs as RJ
    ws = Path(ws or os.environ.get("HM_WS") or POD_WS)
    opt = Path(opt)
    specs = [j if isinstance(j, RJ.JobSpec) else RJ.load_job(j) for j in jobs]
    specs = RJ.order_jobs(specs)
    groups = RJ.components(specs) if parallel else [specs]
    gl = local_gpus() if gpus is None else list(gpus)
    names = {i: n for i, n in gl}
    pool = GpuPool([i for i, _ in gl])
    ses = RJ.Session(sid or f"{datetime.now():%Y%m%d-%H%M%S}-{label}", label)
    _locked_save(ses)
    for k in ("error", "bootstrap_rc"):
        ses.state.pop(k, None)
    if tag:
        ses.state["analysis"] = tag
    price = float(os.environ.get("HM_PRICE_HR") or 0)
    ses.state["pod"] = {"id": os.environ.get("RUNPOD_POD_ID") or "local", "gpu": (gl[0][1] if gl else "cpu"),
                        "gpu_count": len(gl), "cost_per_hr": price, "started": time.time(), "inpod": True}
    ses.state["inpod"] = {"groups": [[j.name for j in g] for g in groups], "gpus": [i for i, _ in gl], "parallel": parallel}
    mm = float(max_minutes or sum(j.max_minutes for j in specs) + 20)
    if parallel and max_minutes is not None and len(groups) > max(1, len(gl)):
        # max_minutes from mono_route.step_fits is for one chunk: scale by parallel rounds so queued chunks never time out
        mm *= math.ceil(len(groups) / max(1, len(gl)))
    ses.state["max_minutes"] = mm
    ses.state.setdefault("jobs", {})
    for j in specs:
        ses.state["jobs"][j.name] = {"status": "pending", "fingerprint": j.fingerprint()}
    ses.write_runner_info(label, [j.name for j in specs])
    ses.save()
    deadline = time.time() + mm * 60
    ses.log(f"in-pod session: {len(specs)} job(s) in {len(groups)} group(s), {len(gl)} GPU(s), max {mm:.0f} min")
    t_start = time.time()
    err_lock = threading.Lock()

    def run_group(g):
        cpu = all(j.cpu is True for j in g)
        gid = None if cpu else pool.acquire()
        gpu = (gid, names.get(gid, "GPU")) if gid is not None else None
        try:
            for j in g:
                st = run_job(ses, j, specs, ws, gpu, deadline, opt, root)
                if st["status"] != "ok":
                    for rest in g[g.index(j) + 1:]:
                        ses.state["jobs"][rest.name].update(status=f"failed: skipped, {j.name} failed first", commands={})
                    break
        except Exception as e:  # noqa: BLE001
            with err_lock:
                ses.state["error"] = f"{type(e).__name__}: {e}"[:2000]
                ses.log(f"in-pod group error: {ses.state['error']}")
                ses.save()
        finally:
            pool.release(gid)

    try:
        if parallel and len(groups) > 1:
            ths = [threading.Thread(target=run_group, args=(g,), name=f"inpod-{k}") for k, g in enumerate(groups)]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
        else:
            for g in groups:
                run_group(g)
    except Exception as e:  # noqa: BLE001
        ses.state["error"] = f"{type(e).__name__}: {e}"[:2000]
        ses.log(f"in-pod session error: {ses.state['error']}")
    return [finish(ses, t_start, price)]


def _locked_save(ses) -> None:
    """Groups run in threads: one lock around every state.json write (json.dumps of a dict another thread changes fails)."""
    lock = threading.RLock()
    plain = ses.save

    def save():
        with lock:
            for k in range(5):       # another group's thread may add a key mid-dump: dump again
                try:
                    return plain()
                except RuntimeError:
                    time.sleep(0.05 * (k + 1))
    ses.save = save


def finish(ses, t_start: float, price: float) -> dict:
    secs = time.time() - t_start
    res = {"sid": ses.sid, "dir": str(ses.dir), "inpod": True, "jobs": {k: {x: v.get(x) for x in (
        "status", "commands", "seconds", "download_mb", "files", "missing_on_pod", "missing_verify", "outputs_root", "logs")}
        for k, v in ses.state["jobs"].items()}, "timings": ses.state.get("timings", []), "bundle": {},
        "estimate_min": None, "max_minutes": ses.state.get("max_minutes"), "error": ses.state.get("error"),
        "bootstrap_rc": None,
        "pod": {**ses.state.get("pod", {}), "ledger_cost": round(price * secs / 3600.0, 4), "lifetime_s": round(secs, 1),
                "deleted_reason": None}}
    ses.save()
    from ..pipeline.util import write_json_atomic
    write_json_atomic(ses.dir / "result.json", res)
    ses.event("fail" if res.get("error") else "end", "session", msg=f"in-pod session ended: {res.get('error') or 'ok'}")
    return res
