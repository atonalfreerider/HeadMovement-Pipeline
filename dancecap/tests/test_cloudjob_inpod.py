"""cloudjob.inpod: pod jobs run inside the job's pod. The synthetic session must read like a `remote run` session to every
reader (session_failure, mono_route._result / _session_jobs, jl_sam3db._session_meta, lhmpp_generic._session_meta), the
model folders must be LOCAL (no link or write ever lands on the volume, GENDER_LINKS included), and parallel groups get
their own GPU."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from _cloudjob_fixtures import make_volume, make_ws, snapshot
from dancecap.cloudjob import inpod as IP
from dancecap.pipeline import mono_route as M

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _job(d: Path, name: str, cmds, **kw) -> Path:
    doc = {"schema": "dancecap.pod_job/1", "name": name, "take": "t1", "max_minutes": 5, "cwd": "dancecap",
           "commands": [{"name": f"c{i}", "cmd": c, "timeout_min": 1} for i, c in enumerate(cmds)],
           "outputs": [f"dancecap/work/t1/{name}/"], "verify": [f"dancecap/work/t1/{name}/done.txt"], **kw}
    p = d / f"{name}.json"
    p.write_text(json.dumps(doc))
    return p


def _out(name: str) -> str:
    return f"mkdir -p work/t1/{name} && echo ok > work/t1/{name}/done.txt"


@pytest.fixture
def pod(tmp_path, monkeypatch):
    tmp = tmp_path.resolve()
    hm = make_volume(tmp)
    ws = make_ws(tmp, monkeypatch)
    opt = tmp / "opt"
    opt.mkdir()
    monkeypatch.setenv("HM_ROOT", str(hm))
    monkeypatch.setenv("HM_PRICE_HR", "0.89")
    monkeypatch.delenv("HM_DEPLOY_JSON", raising=False)
    jobs = tmp / "jobs"
    jobs.mkdir()
    return {"tmp": tmp, "hm": hm, "ws": ws, "opt": opt, "jobs": jobs}


def test_prepare_links_makes_local_folders_and_never_touches_the_volume(pod):
    hm, ws, tmp = pod["hm"], pod["ws"], pod["tmp"]
    os.makedirs(ws / "mamma")
    os.symlink(hm / "models" / "mamma_data", ws / "mamma" / "data")      # what the farm's pod_prepare links does
    before = snapshot(tmp / "hmvol")
    rep = IP.prepare_links(ws, hm, pod["opt"], top=tmp, home=tmp / "home", scratch=tmp / "scratch")
    md = ws / "mamma" / "data"
    assert md.is_dir() and not md.is_symlink()
    smx = md / "body_models" / "smplx_locked_head" / "smplx"
    for g in ("MALE", "FEMALE"):
        assert os.readlink(smx / f"SMPLX_{g}.npz") == "SMPLX_NEUTRAL.npz"
        assert (smx / f"SMPLX_{g}.npz").read_bytes() == b"NEUTRAL"
    assert not (md / "body_models").is_symlink() and not smx.is_symlink()
    assert (md / "weights" / "ma_2d" / "mamma_mask_full_cvpr.ckpt").read_bytes() == b"ckpt"
    assert not (md / "weights").is_symlink()
    assert (ws / "dancecap" / "weights" / "yolo11x-seg.pt").read_bytes() == b"yolo"
    assert (ws / "smplx" / "SMPLX_NEUTRAL.npz").read_bytes() == b"n"
    assert rep["body_models"] == 4
    # the mono route's GENDER_LINKS, run as a pod job would (relocated to this workspace): only local links change
    import subprocess
    subprocess.run(["bash", "-c", IP._relocate(M.GENDER_LINKS, ws)], check=True)
    assert snapshot(tmp / "hmvol") == before
    assert (smx / "SMPLX_MALE.npz").read_bytes() == b"NEUTRAL"


def test_gender_links_through_a_volume_linked_folder_would_write_the_volume(pod):
    """Why the guard exists: with the farm's link (mamma/data -> the volume) GENDER_LINKS rewrites the shared files."""
    hm, ws, tmp = pod["hm"], pod["ws"], pod["tmp"]
    os.makedirs(ws / "mamma")
    os.symlink(hm / "models" / "mamma_data", ws / "mamma" / "data")
    before = snapshot(tmp / "hmvol")
    import subprocess
    subprocess.run(["bash", "-c", IP._relocate(M.GENDER_LINKS, ws)], check=True)
    assert snapshot(tmp / "hmvol") != before
    with pytest.raises(IP.VolumeWriteError):
        IP.guard_local(ws / "mamma" / "data" / "body_models" / "x", hm.parent)


def test_run_jobs_never_writes_under_the_volume(pod):
    hm, ws, tmp = pod["hm"], pod["ws"], pod["tmp"]
    IP.prepare_links(ws, hm, pod["opt"], top=tmp, home=tmp / "home", scratch=tmp / "scratch")
    before = snapshot(tmp / "hmvol")
    j = _job(pod["jobs"], "fit", [_out("fit") + " && ls ../mamma/data/body_models/smplx_locked_head/smplx > /dev/null"],
             setup=[M.GENDER_LINKS, "echo setup-ran > /dev/null"])
    res = IP.run_jobs([j], ws=ws, root=hm, opt=pod["opt"], gpus=[("0", "RTX 4090")], sid="20261126-140000-inpod-t")
    assert res[0]["jobs"]["fit"]["status"] == "ok", res
    assert snapshot(tmp / "hmvol") == before
    log = (ws / "dancecap" / "work" / "runpod" / "sessions" / "20261126-140000-inpod-t" / "runner.log").read_text()
    assert "GENDER_LINKS dropped" in log


def test_synthetic_session_reads_like_a_remote_session(pod, monkeypatch):
    ws, hm = pod["ws"], pod["hm"]
    a = _job(pod["jobs"], "t1_sam3db", [_out("t1_sam3db"), "echo second"])
    b = _job(pod["jobs"], "t1_after", [_out("t1_after")], after=["t1_sam3db"])
    sid = "20261126-140001-inpod-sam3d_body"
    res = IP.run_jobs([b, a], ws=ws, root=hm, opt=pod["opt"], gpus=[("0", "RTX 4090")], sid=sid,
                      tag={"run": "20261126-140000-t1", "step": "sam3d_body"})
    r = res[0]
    assert r["sid"] == sid and r["error"] is None
    assert {k: v["status"] for k, v in r["jobs"].items()} == {"t1_sam3db": "ok", "t1_after": "ok"}
    assert r["jobs"]["t1_sam3db"]["commands"] == {"c0": 0, "c1": 0}
    sd = ws / "dancecap" / "work" / "runpod" / "sessions" / sid
    assert json.loads((sd / "runner.json").read_text())["jobs"] == ["t1_sam3db", "t1_after"]   # ordered by `after`
    assert json.loads((sd / "state.json").read_text())["analysis"] == {"run": "20261126-140000-t1", "step": "sam3d_body"}
    logd = sd / "pod_logs" / "t1_sam3db"
    assert (logd / "c0.done").exists() and (logd / "c0.rc").read_text().strip() == "0" and "start t1_sam3db/c0" in (logd / "c0.log").read_text()
    # the readers
    assert M.session_failure(res, 0)["retry"] is False
    assert M._result(sid)["jobs"]["t1_after"]["status"] == "ok"
    assert M._session_jobs(sid) == {"t1_sam3db", "t1_after"}
    from dancecap.mono4d import jl_sam3db as S3
    monkeypatch.setattr(S3, "PACKAGE_ROOT", ws / "dancecap")
    monkeypatch.setattr(S3, "JOB_NAME", "t1_sam3db")
    meta = S3._session_meta(sid)
    assert meta["session"] == sid and meta["gpu"] == "RTX 4090" and meta["job_status"] == "ok"
    assert meta["cost_per_hr"] == 0.89 and meta["cost_usd"] is not None and meta["commands_rc"] == {"c0": 0, "c1": 0}
    from dancecap.mono4d import lhmpp_generic as LG
    monkeypatch.setattr(LG, "job_name", lambda take: "t1_after")
    lm = LG._session_meta("t1", sid)
    assert lm["job_status"] == "ok" and lm["gpu"] == "RTX 4090"
    assert LG._session_meta("t1", None)["session"] == sid        # the newest session that ran the job
    # a .done marker makes a rerun of the same session skip the command
    res2 = IP.run_jobs([a], ws=ws, root=hm, opt=pod["opt"], gpus=[("0", "RTX 4090")], sid=sid)
    assert res2[0]["jobs"]["t1_sam3db"]["status"] == "ok"
    assert (logd / "c0.log").read_text().count("start t1_sam3db/c0") == 1       # not run again


def test_a_failed_command_is_a_real_failure_and_later_jobs_are_skipped(pod):
    ws, hm = pod["ws"], pod["hm"]
    a = _job(pod["jobs"], "a", ["echo boom; exit 7"])
    b = _job(pod["jobs"], "b", [_out("b")], after=["a"])
    res = IP.run_jobs([a, b], ws=ws, root=hm, opt=pod["opt"], gpus=[("0", "G")], sid="20261126-140002-inpod-x")
    assert res[0]["jobs"]["a"]["status"] == "failed: c0 rc=7"
    assert res[0]["jobs"]["b"]["status"].startswith("failed: skipped")
    why = M.session_failure(res, 1)
    assert why["retry"] is False and "boom" in why["msg"]


def test_a_failed_pip_setup_asks_for_a_retry(pod):
    ws, hm = pod["ws"], pod["hm"]
    a = _job(pod["jobs"], "a", [_out("a")], setup=["false"])
    res = IP.run_jobs([a], ws=ws, root=hm, opt=pod["opt"], gpus=[("0", "G")], sid="20261126-140003-inpod-x")
    assert res[0]["jobs"]["a"]["status"] == "failed: setup1 rc=1"


def test_parallel_groups_get_their_own_gpu_and_cpu_jobs_none(pod):
    ws, hm = pod["ws"], pod["hm"]
    jobs = [_job(pod["jobs"], n, [f"{_out(n)} && echo \"$CUDA_VISIBLE_DEVICES\" > work/t1/{n}/gpu.txt && sleep 1"],
                 **({"cpu": True} if n == "c" else {})) for n in ("a", "b", "c")]
    res = IP.run_jobs(jobs, parallel=True, ws=ws, root=hm, opt=pod["opt"], gpus=[("0", "G"), ("1", "G")],
                      sid="20261126-140004-inpod-fits")
    assert all(v["status"] == "ok" for v in res[0]["jobs"].values())
    got = {n: (ws / "dancecap" / "work" / "t1" / n / "gpu.txt").read_text().strip() for n in ("a", "b", "c")}
    assert {got["a"], got["b"]} == {"0", "1"} and got["c"] == ""


def test_inputs_are_linked_to_their_pod_paths(pod):
    ws, hm, tmp = pod["ws"], pod["hm"], pod["tmp"]
    vid = tmp / "local" / "IMG.MOV"
    vid.parent.mkdir()
    vid.write_bytes(b"movie")
    j = _job(pod["jobs"], "cam", [f"{_out('cam')} && cat ../dances/t1/IMG.MOV > work/t1/cam/copy.bin"],
             inputs=[{"local": str(vid), "pod": "dances/t1/IMG.MOV"}])
    res = IP.run_jobs([j], ws=ws, root=hm, opt=pod["opt"], gpus=[("0", "G")], sid="20261126-140005-inpod-camera")
    assert res[0]["jobs"]["cam"]["status"] == "ok"
    assert (ws / "dances" / "t1" / "IMG.MOV").is_symlink()
    assert (ws / "dancecap" / "work" / "t1" / "cam" / "copy.bin").read_bytes() == b"movie"
    missing = _job(pod["jobs"], "m", [_out("m")], inputs=[{"local": str(tmp / "nope.mov"), "pod": "dances/t1/nope.mov"}])
    res = IP.run_jobs([missing], ws=ws, root=hm, opt=pod["opt"], gpus=[("0", "G")], sid="20261126-140006-inpod-camera")
    assert res[0]["jobs"]["m"]["status"].startswith("failed: inputs")


def test_pip_setups_the_deploy_ran_are_skipped(pod):
    done = {IP.setup_sha(M.ULTRALYTICS), IP.setup_sha(M.MOGE)}
    run, notes = IP.filter_setup([M.CONSTRAINTS, M.ULTRALYTICS, M.MOGE, M.RTMW, M.GENDER_LINKS], done)
    assert run == [M.CONSTRAINTS, M.RTMW]
    assert len(notes) == 3 and "GENDER_LINKS" in notes[2]
    (pod["opt"] / "env").mkdir()
    (pod["opt"] / "env" / ".cloudjob_setups").write_text(f"{IP.setup_sha(M.RTMW)} ok\n")
    assert IP.env_setups(pod["opt"]) == {IP.setup_sha(M.RTMW)}


def test_install_commands_become_a_check_of_the_cached_venv(pod, monkeypatch):
    from dancecap import remote_jobs as RJ
    from dancecap.mono4d import jl_sam3db as S3
    monkeypatch.setattr(S3, "JOB_DIR", pod["tmp"] / "s3jobs")
    monkeypatch.setattr(S3, "JOB", pod["tmp"] / "s3jobs" / "job.json")
    job = RJ.parse_job({"schema": "dancecap.pod_job/1", "name": "s", "take": "t1", "max_minutes": 5,
                        "commands": [{"name": "install", "cmd": "bash remote/cand_sam3d_body/install.sh"},
                                     {"name": "infer", "cmd": "echo hi"}], "outputs": ["dancecap/x/"],
                        "env": {"S3DB_ROOT": "/workspace/s3db_cand"}, "secrets": {"HF_TOKEN": "/nonexistent"}})
    j2, need = IP.rewrite_commands(job)
    assert need == ["sam3d"] and j2.secrets == {}
    assert j2.commands[0].cmd.startswith("test -x /workspace/s3db_cand/venv/bin/python")
    assert j2.commands[1].cmd == "echo hi"
    # the check runs as `bash -c <cmd>` in-pod: it must be valid bash (an apostrophe in its echo gave rc 2 on the first live job)
    import subprocess
    venv = pod["tmp"] / "cand" / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").write_text("#!/bin/sh\n")
    (venv / "python").chmod(0o755)
    cmd = j2.commands[0].cmd.replace("/workspace/s3db_cand", str(pod["tmp"] / "cand"))
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    assert r.returncode == 0 and "[inpod] sam3d" in r.stdout, r.stderr


def test_ensure_venv_unpacks_the_pinned_tar_once_and_links_it(pod, monkeypatch, tmp_path):
    import hashlib
    import tarfile
    hm, opt = pod["hm"], pod["opt"]
    src = pod["tmp"] / "build" / "venv" / "bin"
    src.mkdir(parents=True)
    (src / "python").write_text("#!/bin/sh\n")
    tar = hm / "env" / "cloudjob-sam3d-abc.tar"
    tar.parent.mkdir(parents=True)
    with tarfile.open(tar, "w") as t:
        t.add(pod["tmp"] / "build", arcname=".")
    sha = hashlib.sha256(tar.read_bytes()).hexdigest()
    Path(str(tar) + ".sha256").write_text(f"{sha}  {tar.name}\n")
    dep = pod["tmp"] / "deploy.json"
    dep.write_text(json.dumps({"env": {"sam3d": {"key": "hm/env/cloudjob-sam3d-abc.tar", "sha256": sha}}}))
    monkeypatch.setenv("HM_DEPLOY_JSON", str(dep))
    at = pod["tmp"] / "workspace" / "s3db_cand"
    d = IP.ensure_venv("sam3d", hm, opt, link_at=at)
    assert (at / "venv" / "bin" / "python").exists() and at.is_symlink() and os.readlink(at) == str(d)
    assert (d / ".tar_id").read_text() == sha
    IP.ensure_venv("sam3d", hm, opt, link_at=at)                      # second call: already there
    dep.write_text(json.dumps({"env": {"sam3d": {"key": "hm/env/cloudjob-sam3d-abc.tar", "sha256": "0" * 64}}}))
    with pytest.raises(RuntimeError, match="sidecar"):
        IP.ensure_venv("sam3d", hm, opt, link_at=at)


def test_mono_route_ctx_remote_uses_the_in_pod_runner(pod, monkeypatch):
    calls = []

    def fake_run_jobs(jobs, parallel=False, max_minutes=None, tag=None, label=""):
        calls.append((list(jobs), parallel, max_minutes, tag))
        return [{"sid": "s1", "jobs": {"t1_x": {"status": "ok", "commands": {"c0": 0}}}}]
    monkeypatch.setattr(IP, "run_jobs", fake_run_jobs)
    monkeypatch.setenv("DANCECAP_INPOD", "1")
    j = _job(pod["jobs"], "t1_x", ["true"])
    ctx = M.Ctx.__new__(M.Ctx)
    ctx.run, ctx.step, ctx.dry_run = "20261126-140000-t1", "camera", False
    out = M.Ctx.remote(ctx, [j], parallel=True)
    assert out[0]["sid"] == "s1"
    assert calls[0][1] is True and calls[0][3] == {"run": "20261126-140000-t1", "step": "camera"}


def test_gpu_pool_hands_out_each_gpu_once():
    p = IP.GpuPool(["0", "1"])
    a, b = p.acquire(), p.acquire()
    assert {a, b} == {"0", "1"}
    p.release(a)
    assert p.acquire() == a
    assert IP.GpuPool([]).acquire() is None


def test_job_commands_do_not_see_hm_root(pod):
    """HM_ROOT set makes the farm code read sources from the volume ($HM_ROOT/src/<take>/...) instead of the job's inputs: the
    first live cloud job failed in fits/frames on /hmvol/hm/src/<take>/<video>. The in-pod runner itself still uses it."""
    ws, hm = pod["ws"], pod["hm"]
    j = _job(pod["jobs"], "e", ['[ -z "${HM_ROOT:-}" ] || { echo "HM_ROOT leaked"; exit 9; }; ' + _out("e")])
    res = IP.run_jobs([j], ws=ws, root=hm, opt=pod["opt"], gpus=[("0", "G")], sid="20261126-140009-inpod-env")
    assert res[0]["jobs"]["e"]["status"] == "ok", res[0]["jobs"]["e"]


def test_run_shell_does_not_hang_on_background_watcher_inheriting_stdout(tmp_path):
    """Regression: watch_script spawns `while kill -0 $$` + `tail --pid=$$` inheriting stdout. Without reaping
    the exited bash process via p.poll() inside the read loop, bash stays a zombie so `kill -0 $$` stays true
    and `_run_shell` hangs until timeout_s."""
    import time
    lines: list[str] = []
    t0 = time.monotonic()
    script = "( while kill -0 $$ 2>/dev/null; do sleep 5; done ) & echo done-now; exit 3"
    rc = IP._run_shell(script, tmp_path, os.environ.copy(), timeout_s=30, on_line=lines.append)
    dt = time.monotonic() - t0
    assert rc == 3 and "done-now" in lines and dt < 6.0, (rc, lines, dt)
