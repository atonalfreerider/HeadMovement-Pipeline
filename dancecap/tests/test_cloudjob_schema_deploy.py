"""cloudjob.schema (the four documents, the fixture set the app's tests copy) and cloudjob.deploy (the plan, the records, the
build script's tar rules, the deploy flow with a fake volume link and a fake pod list: no Runpod call)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from dancecap.cloudjob import deploy as D
from dancecap.cloudjob import schema as S


# ------------------------------------------------------------------------------------------------ schema + fixtures

def test_fixture_files_are_the_generated_set_byte_for_byte():
    files = sorted(p.stem for p in Path(S.FIXTURES_DIR).glob("*.json"))
    assert files == sorted(S.fixture_set())
    for name, doc in S.fixture_set().items():
        assert (Path(S.FIXTURES_DIR) / f"{name}.json").read_text() == json.dumps(doc, indent=1, sort_keys=True) + "\n"


@pytest.mark.parametrize("name", sorted(S.fixture_set()))
def test_each_fixture_validates_as_its_name_says(name):
    doc = json.loads((Path(S.FIXTURES_DIR) / f"{name}.json").read_text())
    errs = S.VALIDATORS[S.fixture_kind(name)](doc)
    if name.startswith("valid_"):
        assert errs == []
    else:
        assert len(errs) == 1, errs                         # exactly the rule the name says


def test_job_id_take_headset_rules():
    assert S.JOB_ID_RE.match("j20261126-140501-3fa2") and not S.JOB_ID_RE.match("j20261126-140501-3FA2")
    assert S.TAKE_RE.match("ph-20261126-a3f2") and not S.TAKE_RE.match("ab") and not S.TAKE_RE.match("-abc")
    assert S.HEADSET_RE.match("quest3") and not S.HEADSET_RE.match("Quest3")


def test_gpu_count_and_hard_ceiling():
    assert [S.gpu_count_for(d) for d in (0, 20, 26, 27, 60, 153, 1000)] == [1, 1, 1, 2, 3, 4, 4]
    # min(start + max_minutes, start + max_usd / price x 60 min) + 10 min
    assert S.hard_ceil_for(1000, 90, 2.5, 0.89) == 1000 + int(min(90 * 60, 2.5 / 0.89 * 3600)) + 600
    assert S.hard_ceil_for(1000, 30, 100, 0.89) == 1000 + 30 * 60 + 600


def test_allowlist_is_the_five_types_speed_first():
    al = S.gpu_allowlist({"NVIDIA GeForce RTX 4090": 0.69, "NVIDIA L40S": 0.86, "NVIDIA RTX 6000 Ada Generation": 0.77,
                          "NVIDIA RTX A6000": 0.49, "NVIDIA H100 80GB HBM3": 2.69})
    assert {g["id"] for g in al} == set(S.GPU_TYPES) and all(g["max_count"] == 4 for g in al)
    assert al[-1]["label"] == "RTX A6000"                    # 2x slower: the $20/h of waiting outweighs its price
    assert al[0]["label"] == "H100"                          # speed first: 1.2x for $2.69 beats a 4090 at $0.69 + waiting


def test_status_reason_rules():
    ok = S.status_doc("j20261126-140501-3fa2", "failed", 1, 2, reason="step:fits", message="x")
    assert S.validate_status(ok) == []
    assert S.validate_status(dict(ok, reason="step:nope")) != []
    run = S.status_doc("j20261126-140501-3fa2", "running", 1, 2)
    assert S.validate_status(dict(run, reason="timeout")) != []


# ------------------------------------------------------------------------------------------------ deploy: pure parts

def test_dry_run_plan_needs_no_api_and_fits_the_budget(monkeypatch, capsys):
    from dancecap import remote
    for name in ("gpu_price", "listed_pods", "_ctl", "_ctl_rc"):
        monkeypatch.setattr(remote, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError("no API in a dry run")))
    assert D.main(["--dry-run", "--max-usd", "4"]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["fits"] and p["worst_case_usd"] <= 4.0 and p["estimate_usd"] < p["worst_case_usd"]
    assert sorted(p["builds"]) == ["lhmpp", "main", "sam3d"]
    assert set(p["keys"]["env"]) == {"main", "sam3d", "lhmpp"}
    for k in list(p["keys"]["env"].values()) + list(p["keys"]["weights"].values()):
        assert k.startswith(("hm/env/cloudjob-", "hm/weights/cloudjob-")) and k.endswith(".tar")
    assert p["setups"] == D.mono_setups()
    assert D.plan("k", None, 0.89, 0.5)["fits"] is False      # $0.50 cannot cover the builds


def test_recipes_are_stable_and_code_only_releases_reuse_the_tars():
    assert D.recipes() == D.recipes()
    p = D.plan("k", {"env": [], "weights": []})
    assert p["builds"] == [] and p["pods"] == ["gateway (CPU, ~25 min)"] and p["fits"]


def test_records_validate_and_current_is_a_subset_of_the_record():
    shas = {n: "ab" * 32 for n in S.ENV_NAMES}
    cur, rec = D.deploy_record("d20261126-120000", {"key": "8c23610d0470", "git_sha": "x"}, shas, shas, now=1795000000)
    assert S.validate_deploy(cur) == []
    assert {k: rec[k] for k in cur} == cur
    assert set(rec["weights"]) == set(S.ENV_NAMES) and rec["setups"][1]["cmd"] == D.mono_setups()[1]
    assert cur["entry"] == ["bash", "/hmvol/hm/bin/cloudjob_entry.sh"] and cur["limits"] == {
        "max_gpus": 4, "max_hours": 6, "max_usd_per_job": 15}


def test_build_inputs_flag_only_the_missing_tars():
    bi = D.build_inputs(D.tar_keys(), {"env": ["lhmpp"], "weights": ["main"]}, "codekey")
    e = bi["env"]
    assert e["NEED_ENV_LHMPP"] == "1" and e["NEED_ENV_MAIN"] == "0" and e["NEED_W_MAIN"] == "1" and e["NEED_W_SAM3D"] == "0"
    assert e["KEY_ENV_MAIN"].startswith("env/cloudjob-main-") and e["CODE_KEY"] == "codekey"
    assert "LHMPP_ARCH_LIST='8.6;8.9;9.0'" in bi["files"]["lhmpp.env"]
    assert "UV_PYTHON_INSTALL_DIR=/workspace/s3db_cand/uv_python" in bi["files"]["sam3d.env"]
    assert "HF_TOKEN" not in json.dumps(bi)                   # the key never travels in the build's env or files


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_build_script_tar_rules(tmp_path):
    """put_tar: per-writer temp + sidecar + no-clobber; good(): a bad pair is dropped (rebuilt)."""
    assert subprocess.run(["bash", "-n"], input=D.BUILD_SH.encode()).returncode == 0
    funcs = D.BUILD_SH.split("rc=0\n", 1)[0]
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("hello")
    script = funcs + f'''
put_tar env/x.tar -C {src} . | tail -1
good env/x.tar && echo GOOD1
echo junk > "$HM/env/x.tar"
good env/x.tar || echo DROPPED
[ -e "$HM/env/x.tar" ] || echo GONE
put_tar env/x.tar -C {src} . > /dev/null && good env/x.tar && echo GOOD2
ls -a "$HM/env" | grep -c part || true
'''
    out = subprocess.run(["bash", "-c", script], env={"HM_ROOT": str(tmp_path / "hm"), "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True).stdout
    assert "BUILT env/x.tar" in out and "GOOD1" in out and "DROPPED" in out and "GONE" in out and "GOOD2" in out
    assert out.strip().splitlines()[-1] == "0"                # no temp file left


def test_hf_key_is_read_from_the_first_key_file(tmp_path, monkeypatch):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    b.write_text("  hf_secret_value \n")
    monkeypatch.setattr(D, "HF_KEY_FILES", (a, b))
    assert D.hf_key() == b"hf_secret_value"
    monkeypatch.setattr(D, "HF_KEY_FILES", (a,))
    assert D.hf_key() is None


# ------------------------------------------------------------------------------------------------ deploy: the flow, faked

class FakeLink:
    def __init__(self, files: dict):
        self.files = files
        self.writes = []
        self.pod = type("P", (), {"id": "gw1"})()

    def state(self, rels, hash_equal_size=None):
        return {r: (len(self.files[r]), None) for r in rels if r in self.files}

    def read_text(self, rel, default=None):
        return self.files.get(rel, default)

    def read_json(self, rel, default=None):
        t = self.files.get(rel)
        return json.loads(t) if t else default

    def write_text(self, rel, text):
        self.writes.append(rel)
        self.files[rel] = text

    def exists(self, rel):
        return rel in self.files

    def abs(self, rel):
        return f"/workspace/hm/{rel}"

    def sh(self, cmd, timeout=60):
        rel = cmd.split("/workspace/hm/", 1)[1].split()[0].strip("'")
        return self.files.get("sha:" + rel, "") + "\n"


def _fake_volume(monkeypatch, files):
    import contextlib
    from dancecap.farm import launch, volume
    link = FakeLink(files)

    @contextlib.contextmanager
    def vl(dance, backend=None, keep=False):
        yield link
    monkeypatch.setattr(launch, "volume_link", vl)
    monkeypatch.setattr(volume, "sync_code", lambda lk, make_current=True: {"key": "8c23610d0470", "git_sha": "g"})
    return link


def test_deploy_writes_the_record_then_current_last_and_verifies_the_pods(monkeypatch):
    from dancecap import remote
    keys = D.tar_keys()
    files = {}
    for kind in ("env", "weights"):
        for n, k in keys[kind].items():
            r = k.removeprefix("hm/")
            files[r] = "x"
            files[r + ".sha256"] = f"{'cd' * 32}  {Path(r).name}\n"
    link = _fake_volume(monkeypatch, files)
    monkeypatch.setattr(D, "run_build", lambda *a, **k: pytest.fail("nothing is missing: no build pod"))
    monkeypatch.setattr(remote, "gpu_price", lambda g, c="SECURE": 0.69 if "4090" in g else None)
    monkeypatch.setattr(remote, "listed_pods", lambda: {"other": {"id": "other", "name": "someone-else", "desiredStatus": "RUNNING"}})
    monkeypatch.setattr(remote, "spent", lambda: 0.0)
    monkeypatch.setattr(remote, "cap", lambda: 100.0)
    r = D.deploy(4.0)
    assert r["left"] == [] and r["pods"] == []
    assert link.writes == [f"cloudjob/deploys/{r['deploy_id']}.json", "cloudjob/CURRENT.json"]
    cur = json.loads(link.files["cloudjob/CURRENT.json"])
    assert S.validate_deploy(cur) == [] and cur["env"]["main"]["sha256"] == "cd" * 32


def test_deploy_builds_what_is_missing_and_flags_a_pod_still_listed(monkeypatch):
    from dancecap import remote
    keys = D.tar_keys()
    files = {}
    link = _fake_volume(monkeypatch, files)

    def fake_build(lk, keys_, missing, code_key, max_usd, gw):
        assert sorted(missing["env"]) == ["lhmpp", "main", "sam3d"] and code_key == "8c23610d0470"
        for kind in ("env", "weights"):
            for k in keys_[kind].values():
                r = k.removeprefix("hm/")
                files[r], files[r + ".sha256"] = "x", "ef" * 32 + "  t\n"
        return ["build1"]
    monkeypatch.setattr(D, "run_build", fake_build)
    monkeypatch.setattr(remote, "gpu_price", lambda g, c="SECURE": None)
    monkeypatch.setattr(remote, "listed_pods", lambda: {"build1": {"id": "build1", "name": "hm-farm-cloudjob-build",
                                                                   "desiredStatus": "RUNNING"}})
    monkeypatch.setattr(remote, "spent", lambda: 0.0)
    monkeypatch.setattr(remote, "cap", lambda: 100.0)
    r = D.deploy(4.0)
    assert r["pods"] == ["build1"] and r["left"] == ["build1"]
    assert link.writes[-1] == "cloudjob/CURRENT.json"


def test_deploy_never_writes_current_when_a_build_failed(monkeypatch):
    _fake_volume(monkeypatch, {})
    monkeypatch.setattr(D, "run_build", lambda *a, **k: ["b"])
    with pytest.raises(SystemExit, match="CURRENT.json not written"):
        D.deploy(4.0)


def test_check_verifies_every_sha(monkeypatch):
    keys = D.tar_keys()
    shas = {n: "ab" * 32 for n in S.ENV_NAMES}
    cur, rec = D.deploy_record("d20261126-120000", {"key": "8c23610d0470"}, shas, shas)
    files = {"cloudjob/CURRENT.json": json.dumps(cur), f"cloudjob/deploys/{cur['deploy_id']}.json": json.dumps(rec),
             "code/8c23610d0470.tar.gz": "c", "bin/cloudjob_entry.sh": "s", "bin/orch_entry.sh": "s",
             "bin/pod_prepare.sh": "s", "bin/hm_killswitch.sh": "s"}
    for kind in ("env", "weights"):
        for k in keys[kind].values():
            r = k.removeprefix("hm/")
            files[r], files[r + ".sha256"], files["sha:" + r] = "x", "ab" * 32 + "  t\n", "ab" * 32
    _fake_volume(monkeypatch, files)
    assert D.check()["ok"] is True
    files["sha:" + keys["env"]["lhmpp"].removeprefix("hm/")] = "00" * 32
    out = D.check()
    assert out["ok"] is False and "env.lhmpp" in out["problems"][0]
