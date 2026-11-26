import sys

from dancecap.pipeline import local_jobs, paths


def test_run_records_progress_and_end(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "monitor_dir", lambda: tmp_path)
    rc = local_jobs.main(["run", "--label", "t", "--take", "x", "--",
                          sys.executable, "-c", "print('phone 3/8'); print('done')"])
    assert rc == 0
    ls = local_jobs.listing()
    assert not ls["running"]
    (r,) = ls["recent"]
    assert r["state"] == "ok" and r["done"] == 3 and r["total"] == 8 and r["last_line"] == "done"


def test_context_manager_and_lost(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "monitor_dir", lambda: tmp_path)
    with local_jobs.job("a", total=2) as j:
        j.update(done=1, phase="p")
        assert local_jobs.listing()["running"][0]["phase"] == "p"
    assert local_jobs.listing()["recent"][0]["state"] == "ok"
    k = local_jobs.Job("dead", pid=2 ** 22 + 12345)
    assert any(r["id"] == k.id and r["state"] == "lost" for r in local_jobs.listing()["recent"])
