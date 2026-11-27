"""cloudjob.status (the 15 s status.json: fake clock, atomic writes, scrubbing, cancel, the final write) and
cloudjob.publish_shelf (blobs, then manifest, then entry.json, then result.json; never a shelf.json)."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import pytest

from _cloudjob_fixtures import JOB
from dancecap.cloudjob import publish_shelf as PS
from dancecap.cloudjob import schema as S
from dancecap.cloudjob import status as ST


class Clock:
    def __init__(self, t=1795010100.0):
        self.t = t

    def __call__(self):
        return self.t


# ------------------------------------------------------------------------------------------------ scrubbing

@pytest.mark.parametrize("line,gone", [
    ("export RUNPOD_API_KEY=rpa_ABCDEFGHIJKLMNOP1234567890", "rpa_ABCDEFGH"),
    ("Authorization: Bearer abcdefghijklmnop", "abcdefghijklmnop"),
    ("HF_TOKEN=hf_aaaaaaaaaaaaaaaaaaaaaa downloading", "hf_aaaaaaaa"),
    ("s3 secret rps_0123456789abcdefXYZ in a line", "rps_0123456789"),
    ("user_2abcdefghijk access key", "user_2abcdefghijk"),
    ("token: hmq_QWERTYUIOPASDFGHJKL", "hmq_QWERTY"),
    ("git clone https://bob:pa55word@github.com/x/y", "pa55word"),
    ("open /home/john/Projects/x.npz failed", "/home/john/"),
    ("C:\\Users\\john\\Desktop\\key.txt", "\\john\\"),
    ("cd /root/.cache", "/root/"),
    ("Zq9" * 14, "Zq9" * 14),
])
def test_scrub_masks_keys_tokens_and_home_paths(line, gone):
    assert gone not in ST.scrub(line)


def test_scrub_keeps_progress_lines_and_hashes():
    s = "Iter. 120 of 500 sha256 " + "ab" * 32
    assert ST.scrub(s) == s


# ------------------------------------------------------------------------------------------------ the writer

def _writer(tmp, clock, **kw):
    info = {"pod_id": "pod1", "gpu": "RTX 4090", "gpu_count": 1, "price_hr": 0.9, "hard_ceil": 1795016000}
    return ST.StatusWriter(JOB, tmp / "hm", started=clock(), info=info, clock=clock, **kw)


def test_status_is_valid_atomic_and_heartbeat_moves(tmp_path):
    clock = Clock()
    log = tmp_path / "fits.log"
    log.write_text("\n".join(f"line {i} token=abcdefghijklmnopqrst" for i in range(100)) + "\n")
    w = _writer(tmp_path, clock, source=lambda: {"step": "fits", "steps": [{"name": "fits", "state": "running",
                                                                            "progress": 0.5}], "progress": 0.4, "eta_s": 600},
                tail_source=lambda: log)
    d1 = w.write()
    assert S.validate_status(d1) == []
    assert d1["state"] == "preparing" and d1["step"] == "fits" and d1["cost_usd"] == 0.0
    assert len(d1["log_tail"]) == 60 and d1["log_tail"][-1].startswith("line 99") and "abcdefghij" not in d1["log_tail"][-1]
    clock.t += 3600
    w.set_state("running")
    d2 = w.write()
    assert d2["heartbeat"] == d1["heartbeat"] + 3600 and d2["cost_usd"] == pytest.approx(0.9)
    d3 = w.write()                                           # same clock: the heartbeat still changes
    assert d3["heartbeat"] > d2["heartbeat"]
    jd = tmp_path / "hm" / "jobs" / JOB
    assert json.loads((jd / "status.json").read_text())["heartbeat"] == d3["heartbeat"]
    assert [p.name for p in jd.iterdir() if p.name.startswith(".")] == []       # no tmp file left


def test_writes_are_atomic_under_concurrent_readers(tmp_path):
    clock = Clock()
    w = _writer(tmp_path, clock)
    p = tmp_path / "hm" / "jobs" / JOB / "status.json"
    w.write()
    stop, bad = threading.Event(), []

    def reader():
        while not stop.is_set():
            try:
                json.loads(p.read_text())
            except ValueError as e:
                bad.append(e)
    t = threading.Thread(target=reader)
    t.start()
    for _ in range(300):
        clock.t += 1
        w.write()
    stop.set()
    t.join()
    assert bad == []


def test_cancel_file_stops_the_job_and_the_final_state_is_cancelled(tmp_path):
    clock = Clock()
    hit = []
    w = _writer(tmp_path, clock, on_cancel=lambda: hit.append(1))
    w.write()
    w.tick()
    assert hit == []
    (tmp_path / "hm" / "jobs" / JOB / "cancel").write_text("x")
    w.tick()
    w.tick()
    assert hit == [1] and w.cancelled
    d = w.finish("cancelled", "cancel", "cancelled from the phone")
    assert S.validate_status(d) == [] and d["reason"] == "cancel"
    assert w.write() is None                                 # nothing after the final status
    assert "cancel requested" in (tmp_path / "hm" / "jobs" / JOB / "events.log").read_text()


def test_thread_writes_every_period_and_stops_at_finish(tmp_path):
    clock = Clock()
    w = _writer(tmp_path, clock, every_s=0.05)
    w.start()
    import time
    time.sleep(0.4)
    d = w.finish("failed", "step:fits", "fits: rc=1")
    n = d["heartbeat"]
    time.sleep(0.2)
    assert json.loads((tmp_path / "hm" / "jobs" / JOB / "status.json").read_text())["heartbeat"] == n
    assert S.validate_status(d) == [] and d["state"] == "failed"


def test_done_needs_and_carries_the_result_and_step_logs_are_mirrored(tmp_path):
    clock = Clock()
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "beats.log").write_text("beats ok\n")
    w = _writer(tmp_path, clock, logs=lambda: {"beats": logs / "beats.log", "junk": logs / "beats.log"})
    w.write()
    jd = tmp_path / "hm" / "jobs" / JOB
    assert (jd / "log" / "beats.log").read_text() == "beats ok\n" and not (jd / "log" / "junk.log").exists()
    res = json.loads((Path(S.FIXTURES_DIR) / "valid_result.json").read_text())
    d = w.finish("done", result=res)
    assert S.validate_status(d) == [] and d["progress"] == 1.0 and d["result"]["class_id"] == res["class_id"]
    assert d["reason"] is None


def test_write_failed_if_not_final_keeps_a_final_status(tmp_path):
    clock = Clock()
    w = _writer(tmp_path, clock)
    w.finish("done", result=json.loads((Path(S.FIXTURES_DIR) / "valid_result.json").read_text()))
    assert ST.write_failed_if_not_final(JOB, tmp_path / "hm") is False
    jd2 = "j20261126-140501-aaaa"
    assert ST.write_failed_if_not_final(jd2, tmp_path / "hm", "prepare", "env did not unpack") is True
    d = json.loads((tmp_path / "hm" / "jobs" / jd2 / "status.json").read_text())
    assert d["state"] == "failed" and d["reason"] == "prepare" and S.validate_status(d) == []


def test_run_progress_from_an_analysis_document(tmp_path):
    from dancecap.pipeline import analyze
    f = {"duration_s": 20.0, "size_mb": 30.0, "fps": 30.0, "frames": 600, "n": 1, "probed": True}
    steps = analyze.route_plan("mono", f, {"film": False, "upload": False, "cloud": True})
    ids = [s["id"] for s in steps]
    assert ids[-2:] == ["splats", "publish"] and set(ids) <= set(S.STEP_NAMES)
    now = 1795010100.0
    for s in steps:
        s["status"] = "done" if s["id"] in ("intake", "beats", "camera") else "pending"
        if s["status"] == "done":
            s.update(started=now - 100, ended=now - 50)
    nxt = next(s for s in steps if s["id"] == "people")
    nxt.update(status="running", started=now - 60)
    doc = {"run": "20261126-140000-t1", "steps": steps, "status": "running", "created": now - 200}
    pr = ST.run_progress(doc, tmp_path / "none", now)
    assert pr["step"] == "people"
    row = next(r for r in pr["steps"] if r["name"] == "people")
    assert row["state"] == "running" and 0 < row["progress"] < 1
    assert 0 < pr["progress"] < 1 and pr["eta_s"] > 0
    assert next(r for r in pr["steps"] if r["name"] == "beats")["state"] == "ok"


# ------------------------------------------------------------------------------------------------ publish_shelf

def _local_shelf(tmp: Path) -> tuple[Path, Path, dict]:
    blobs = tmp / "local" / "blobs"
    files = []
    for name, data in (("Cap/capture.json", b"{}"), ("Cap/audio.wav", b"RIFF" * 100), ("films/c/direction.json", b"[]")):
        h = hashlib.sha256(data).hexdigest()
        p = blobs / "sha256" / h[:2] / h
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        files.append({"path": name, "sha256": h, "size": len(data)})
    man = {"schema": 1, "class_id": "ph_20261126_a3f2", "version": "4ae5f763e6d2", "capture": "Cap", "tier": "quest_10k",
           "files": files, "library_entry": {"title": "Zouk", "subtitle": "s"}}
    mp = tmp / "local" / "classes" / "ph_20261126_a3f2" / "quest_10k" / "4ae5f763e6d2" / "manifest.json"
    mp.parent.mkdir(parents=True)
    mp.write_bytes((json.dumps(man, indent=1, sort_keys=True) + "\n").encode())
    return mp, blobs, man


def test_publish_shelf_order_blobs_manifest_entry_result(tmp_path, monkeypatch):
    mp, blobs, man = _local_shelf(tmp_path)
    order = []
    real_copy, real_bytes, real_json = PS.copy_blob, PS.write_bytes_atomic, PS.write_json_atomic
    monkeypatch.setattr(PS, "copy_blob", lambda s, d, h, n: (order.append(("blob", h)), real_copy(s, d, h, n))[1])
    monkeypatch.setattr(PS, "write_bytes_atomic", lambda p, b: (order.append(("bytes", p.name)), real_bytes(p, b))[1])
    monkeypatch.setattr(PS, "write_json_atomic", lambda p, o: (order.append(("json", p.name)), real_json(p, o))[1])
    hm = tmp_path / "hm"
    res = PS.publish(mp, blobs, JOB, hm, warnings=["splats: skipped"], created=1795013000, log=lambda m: None)
    kinds = [k for k, _ in order]
    assert kinds == ["blob"] * 3 + ["bytes", "json", "json"]
    assert [n for k, n in order if k != "blob"] == ["manifest.json", "entry.json", "result.json"]
    assert S.validate_result(res) == [] and res["warnings"] == ["splats: skipped"] and res["title"] == "Zouk"
    cdir = hm / "shelf" / "classes" / "ph_20261126_a3f2" / "quest_10k" / "4ae5f763e6d2"
    assert (cdir / "manifest.json").read_bytes() == mp.read_bytes()
    assert res["manifest_sha256"] == hashlib.sha256(mp.read_bytes()).hexdigest()
    entry = json.loads((cdir / "entry.json").read_text())
    assert S.validate_entry(entry) == [] and entry["created"] == 1795013000
    assert json.loads((hm / "jobs" / JOB / "result.json").read_text()) == res
    assert not list(hm.rglob("shelf.json"))
    assert res["bytes"] == sum(f["size"] for f in man["files"])


def test_publish_shelf_skips_blobs_already_there_and_refuses_a_bad_one(tmp_path):
    mp, blobs, man = _local_shelf(tmp_path)
    hm = tmp_path / "hm"
    msgs = []
    PS.publish(mp, blobs, JOB, hm, log=msgs.append)
    PS.publish(mp, blobs, JOB, hm, log=msgs.append)
    assert "0 copied, 3 already on the volume" in msgs[-2]
    h = man["files"][0]["sha256"]
    shutil_target = hm / "shelf" / "blobs" / "sha256" / h[:2] / h
    os.remove(shutil_target)
    (blobs / "sha256" / h[:2] / h).write_bytes(b"XX")          # same size, other bytes
    with pytest.raises(PS.ShelfError, match="hashes to"):
        PS.publish(mp, blobs, JOB, hm, log=msgs.append)
    assert not shutil_target.exists() and not list(shutil_target.parent.glob(".*tmp*"))
