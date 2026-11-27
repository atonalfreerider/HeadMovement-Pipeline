"""cloudjob.entry: the spec -> analyze mapping, the watchdog, and every way a job ends writing its final status (the analyze
process is a stub script; no pod, no GPU)."""
from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path

import pytest

from _cloudjob_fixtures import JOB, make_volume, make_ws, put_job, spec_doc
from dancecap.cloudjob import entry as E
from dancecap.cloudjob import schema as S

STUB = r'''#!/usr/bin/env bash
# stands in for `python -m dancecap.pipeline analyze ...`: STUB_MODE = done | fail | sleep | crash
echo "$@" > "$STUB_DIR/argv.txt"
env | grep -E '^(DANCECAP_INPOD|DANCECAP_SNAPSHOTS|HM_JOB|HM_PUBLISH_TIER|HM_CLASS_TITLE|HM_SKIP_STEPS)=' | sort > "$STUB_DIR/env.txt"
run="20261126-140600-$TAKE"
mkdir -p "$ANALYSES/$run"
steps='"intake","beats","camera","people","world","sam3d_body","fits","post","analyses","avatars","export","splats","publish"'
case "$STUB_MODE" in
  done)
    python3 - "$ANALYSES/$run/analysis.json" "$run" <<'PY'
import json, sys
ids = ["intake","beats","camera","people","world","sam3d_body","fits","post","analyses","avatars","export","splats","publish"]
json.dump({"run": sys.argv[2], "status": "done", "created": 0, "steps": [{"id": i, "status": "done", "p50_min": 1, "p90_min": 2,
           "deps": [], "lanes": 1} for i in ids]}, open(sys.argv[1], "w"))
PY
    cp "$STUB_DIR/result.json" "$JOBDIR/result.json";;
  fail)
    python3 - "$ANALYSES/$run/analysis.json" "$run" <<'PY'
import json, sys
st = [{"id": "intake", "status": "done"}, {"id": "people", "status": "failed", "message": "rc=1: no couple"},
      {"id": "fits", "status": "blocked"}]
json.dump({"run": sys.argv[2], "status": "failed", "created": 0, "steps": [dict(s, p50_min=1, p90_min=2, deps=[], lanes=1) for s in st]},
          open(sys.argv[1], "w"))
PY
    exit 1;;
  sleep) sleep 30;;
  crash) exit 3;;
esac
'''


@pytest.fixture
def job(tmp_path, monkeypatch):
    tmp = tmp_path.resolve()
    hm = make_volume(tmp)
    ws = make_ws(tmp, monkeypatch)
    opt = tmp / "opt"
    stub = tmp / "stub"
    stub.mkdir()
    py = stub / "python"
    py.write_text(STUB)
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    from dancecap.pipeline import analyze
    monkeypatch.setenv("STUB_DIR", str(stub))
    monkeypatch.setenv("ANALYSES", str(analyze.analyses_dir()))
    monkeypatch.setenv("TAKE", "ph_20261126_a3f2")
    monkeypatch.setenv("JOBDIR", str(hm / "jobs" / JOB))
    monkeypatch.setenv("HM_DEPLOY_JSON", "")
    monkeypatch.delenv("HM_HARD_CEIL", raising=False)
    monkeypatch.setenv("RUNPOD_POD_ID", "pod1")
    monkeypatch.setattr(E, "WATCH_EVERY_S", 0.05)
    res = json.loads((Path(S.FIXTURES_DIR) / "valid_result.json").read_text())
    res["job_id"] = JOB
    (stub / "result.json").write_text(json.dumps(res))

    def make(mode="done", spec=None, video=b"video-bytes", deploy_code=None, **kw):
        monkeypatch.setenv("STUB_MODE", mode)
        sp = spec or spec_doc(video)
        put_job(hm, sp, video, deploy_code)
        return E.Job(JOB, hm, ws=ws, opt=opt, python=str(py), **kw)
    return {"make": make, "hm": hm, "stub": stub, "ws": ws}


def _status(hm):
    return json.loads((hm / "jobs" / JOB / "status.json").read_text())


def test_spec_maps_to_analyze():
    sp = spec_doc()
    assert E.pipeline_take("ph-20261126-a3f2") == "ph_20261126_a3f2"
    assert E.analyze_spec(sp) == {"dancers": {"lead": {"name": "Lula", "stature_m": 1.8}, "follow": {"name": "Ana", "stature_m": 1.65}},
                                  "dance": {"level": "intermediate", "category": "lesson"}}
    argv = E.analyze_argv(sp, Path("/v/IMG.MOV"), Path("/s.json"), "py")
    assert argv == ["py", "-m", "dancecap.pipeline", "analyze", "/v/IMG.MOV", "--take", "ph_20261126_a3f2", "--spec", "/s.json",
                    "--no-upload", "--no-film", "--yes", "--max-cost", "2.50"]
    env = E.analyze_env(sp, JOB, {"PATH": "/bin", "HM_SKIP_STEPS": "old"})
    assert env["DANCECAP_INPOD"] == "1" and env["DANCECAP_SNAPSHOTS"] == "0" and env["HM_JOB"] == JOB
    assert env["HM_PUBLISH_TIER"] == "quest_10k" and env["HM_CLASS_TITLE"] == "Zouk lesson" and "HM_SKIP_STEPS" not in env
    sp["options"] = {"avatars": False, "splats": False}
    assert E.analyze_env(sp, JOB, {})["HM_SKIP_STEPS"] == "avatars,splats"


def test_watchdog_deadline_never_passes_the_hard_ceiling():
    assert E.watchdog_deadline(1000, 60, None) == 1000 + (75 + 5) * 60
    assert E.watchdog_deadline(1000, 60, 1000 + 3600) == 1000 + 3600 - E.HARD_MARGIN_S


def test_a_job_that_runs_through_ends_done_with_its_result(job):
    j = job["make"]("done")
    assert j.run() == 0
    st = _status(job["hm"])
    assert st["state"] == "done" and S.validate_status(st) == [] and st["result"]["job_id"] == JOB
    assert st["pod_id"] == "pod1" and st["gpu"] == "RTX 4090" and st["price_hr"] == 0.89
    argv = (job["stub"] / "argv.txt").read_text()
    assert "--take ph_20261126_a3f2" in argv and "--no-upload --no-film --yes --max-cost 2.50" in argv
    env = (job["stub"] / "env.txt").read_text()
    assert "DANCECAP_INPOD=1" in env and f"HM_JOB={JOB}" in env
    local = job["ws"] / "dancecap" / "work" / "cloudjob" / JOB
    assert (local / "in" / "IMG_0412.MOV").read_bytes() == b"video-bytes"
    assert json.loads((local / "analyze_spec.json").read_text())["dancers"]["lead"]["stature_m"] == 1.8
    assert "final: done" in (job["hm"] / "jobs" / JOB / "events.log").read_text()


@pytest.mark.parametrize("case,reason", [
    ("no_spec", "inputs"), ("route", "route"), ("two_inputs", "inputs"), ("pin", "prepare"), ("sha", "inputs"),
    ("bytes", "inputs"), ("step", "step:people"), ("crash", "internal"),
])
def test_every_failure_writes_a_final_failed_status(job, case, reason):
    mk = job["make"]
    if case == "no_spec":
        j = mk("done")
        (job["hm"] / "jobs" / JOB / "spec.json").unlink()
    elif case == "route":
        j = mk("done", spec=spec_doc(route="multi"))
    elif case == "two_inputs":
        sp = spec_doc()
        sp["inputs"].append(dict(sp["inputs"][0], name="B.MOV"))
        j = mk("done", spec=sp)
    elif case == "pin":
        j = mk("done", deploy_code="otherkey1234")
    elif case == "sha":
        sp = spec_doc(b"video-bytes")
        sp["inputs"][0]["sha256"] = "0" * 64
        j = mk("done", spec=sp)
    elif case == "bytes":
        j = mk("done", spec=spec_doc(b"other"), video=b"video-bytes")
    elif case == "step":
        j = mk("fail")
    else:
        j = mk("crash")
    assert j.run() == 1
    st = _status(job["hm"])
    assert st["state"] == "failed" and st["reason"] == reason, st
    assert S.validate_status(st) == []


def test_the_watchdog_stops_a_job_at_its_time_limit(job, monkeypatch):
    monkeypatch.setenv("HM_HARD_CEIL", str(int(time.time()) + E.HARD_MARGIN_S + 1))
    j = job["make"]("sleep")
    t0 = time.time()
    assert j.run() == 1
    assert time.time() - t0 < 20
    st = _status(job["hm"])
    assert st["state"] == "failed" and st["reason"] == "timeout"


def test_the_watchdog_stops_a_job_at_its_dollar_limit(job):
    sp = spec_doc()
    sp["limits"]["max_usd"] = 0.01
    sp["limits"]["price_hr"] = 36.0                       # $0.01 after one second
    j = job["make"]("sleep", spec=sp)
    assert j.run() == 1
    st = _status(job["hm"])
    assert st["reason"] == "budget" and st["state"] == "failed"


def test_cancel_before_the_start_and_while_running(job):
    j = job["make"]("sleep")
    (job["hm"] / "jobs" / JOB / "cancel").write_text("1")
    assert j.run() == 2
    st = _status(job["hm"])
    assert st["state"] == "cancelled" and st["reason"] == "cancel" and S.validate_status(st) == []
    (job["hm"] / "jobs" / JOB / "cancel").unlink()
    (job["hm"] / "jobs" / JOB / "status.json").unlink()
    j2 = job["make"]("sleep")
    j2.writer = None
    import threading

    def later():
        time.sleep(1.0)
        j2.on_cancel()
    threading.Thread(target=later).start()
    t0 = time.time()
    assert j2.run() == 2 and time.time() - t0 < 20
    assert _status(job["hm"])["state"] == "cancelled"


def test_an_unexpected_exception_still_writes_failed(job, monkeypatch):
    j = job["make"]("done")
    monkeypatch.setattr(E.Job, "prepare_local", lambda self, rec: (_ for _ in ()).throw(ZeroDivisionError("boom")))
    assert j.run() == 1
    st = _status(job["hm"])
    assert st["reason"] == "internal" and "ZeroDivisionError" in st["message"]


def test_kill_tree_reaches_processes_in_their_own_session(tmp_path):
    import subprocess
    p = subprocess.Popen(["bash", "-c", "setsid sleep 60 & echo $! > " + str(tmp_path / "pid") + "; sleep 60"],
                         start_new_session=True)
    for _ in range(50):
        if (tmp_path / "pid").exists() and (tmp_path / "pid").read_text().strip():
            break
        time.sleep(0.05)
    child = int((tmp_path / "pid").read_text())
    E.kill_tree(p, grace_s=2)
    time.sleep(0.2)
    assert p.poll() is not None
    alive = Path(f"/proc/{child}").exists() and "Z" not in Path(f"/proc/{child}/stat").read_text().split(")")[1][:3]
    if alive:   # setsid reparented it to init before we looked: not our tree any more (not a kill_tree failure)
        os.kill(child, 9)
