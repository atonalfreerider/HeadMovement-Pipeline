"""analyze / mono_route with DANCECAP_INPOD=1 (a phone cloud job's pod): the splats + publish steps, no monitor / heartbeat /
snapshot processes, no per-step limit parking, best-effort optional steps, the job's skipped options."""
from __future__ import annotations

import json
import time

import pytest

from _cloudjob_fixtures import make_ws
from dancecap.pipeline import analyze as A
from dancecap.pipeline import mono_route as M

F = {"duration_s": 20.0, "size_mb": 30.0, "fps": 30.0, "frames": 600, "n": 1, "probed": True}


def test_in_pod_plan_adds_splats_and_publish(monkeypatch):
    monkeypatch.delenv("DANCECAP_INPOD", raising=False)
    plain = [s["id"] for s in A.route_plan("mono", F, {"film": False, "upload": False})]
    assert "splats" not in plain and "publish" not in plain
    monkeypatch.setenv("DANCECAP_INPOD", "1")
    steps = {s["id"]: s for s in A.route_plan("mono", F, {"film": False, "upload": False})}
    assert list(steps)[-2:] == ["splats", "publish"]
    assert steps["splats"]["optional"] and steps["splats"]["deps"] == ["export", "avatars"]
    assert not steps["publish"]["optional"] and steps["publish"]["deps"] == ["export", "splats"]
    assert steps["publish"]["executor"] == "cmd" and steps["publish"]["cmd"][:3] == ["-m", "dancecap.pipeline.mono_route", "publish"]
    assert all(s["executor"] in ("builtin", "cmd") for s in steps.values())     # the mono route runs unattended


def test_driver_in_pod_starts_no_heartbeat_snapshot_or_limit_parking(tmp_path, monkeypatch):
    make_ws(tmp_path.resolve(), monkeypatch)
    monkeypatch.setenv("DANCECAP_INPOD", "1")
    called = []
    monkeypatch.setattr(A, "ensure_heartbeat", lambda run, spawn=None: called.append("heartbeat"))
    from dancecap.pipeline import snapshots
    monkeypatch.setattr(snapshots, "request", lambda *a, **k: called.append("snapshot"))
    monkeypatch.setattr(A, "budget_left", lambda run: called.append("budget") or 0.0)
    run = "20261126-140000-t1"
    steps = A.route_plan("mono", F, {"film": False, "upload": False})
    for s in steps:
        s["status"] = "done"
    pub = next(s for s in steps if s["id"] == "camera")
    pub.update(status="pending", cmd=["-c", "print('RESULT: ok')"])   # a pod step: would be parked at a $0 limit outside a pod
    doc = {"schema": A.SCHEMA, "run": run, "take": "t1", "created": time.time(), "status": "planned", "steps": steps,
           "max_cost_usd": 1.0, "allow_pods": True}
    A.run_dir(run).mkdir(parents=True)
    A.save(doc)
    assert A.Driver(run, allow_pods=True, poll_s=0.05).loop() == 0
    d = A.load(run)
    assert d["status"] == "done" and next(s for s in d["steps"] if s["id"] == "camera")["status"] == "done"
    assert called == []


def test_skip_steps_and_best_effort_steps(monkeypatch):
    monkeypatch.setenv("HM_SKIP_STEPS", "avatars,splats")
    with pytest.raises(M.SkipStep, match="off in the job's options"):
        M.run_step("splats", "t1")
    monkeypatch.delenv("HM_SKIP_STEPS")

    class Boom(Exception):
        pass

    def boom(ctx):
        raise Boom("pod failed")
    monkeypatch.setitem(M.STEPS, "avatars", boom)
    monkeypatch.setattr(M, "Ctx", lambda *a, **k: object())
    monkeypatch.delenv("DANCECAP_INPOD", raising=False)
    with pytest.raises(Boom):
        M.run_step("avatars", "t1")
    monkeypatch.setenv("DANCECAP_INPOD", "1")
    with pytest.raises(M.SkipStep, match="ships without it"):
        M.run_step("avatars", "t1")
    monkeypatch.setitem(M.STEPS, "fits", boom)
    with pytest.raises(Boom):                                   # a required step still fails the job
        M.run_step("fits", "t1")


def test_class_warnings_name_the_skipped_steps(tmp_path, monkeypatch):
    make_ws(tmp_path.resolve(), monkeypatch)
    run = "20261126-140000-t1"
    A.run_dir(run).mkdir(parents=True)
    A.save({"schema": A.SCHEMA, "run": run, "take": "t1", "created": 0, "status": "running", "steps": [
        {"id": "avatars", "status": "skipped", "message": "LHM++ avatars: no usable frame\nof the follow"},
        {"id": "film", "status": "skipped", "message": "no editor"}, {"id": "beats", "status": "done"}]})
    w = M.class_warnings(run, ["no splats/quest_10k for Cap: published with mesh avatars", "film: auto"])
    assert w == ["avatars: LHM++ avatars: no usable frame of the follow",
                 "no splats/quest_10k for Cap: published with mesh avatars"]
    assert json.dumps(w)
