from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dancecap.credentials import bundle as B
from test_credentials_helpers import CLIENT_SECRET, DECOY, SECRET_VALUES, cred_env

ALL_SECRETS = SECRET_VALUES + (CLIENT_SECRET,)


def run(env, *args, input=None, pass_fds=()):
    return subprocess.run([sys.executable, "-m", "dancecap.credentials", *args], env=env, input=input,
                          capture_output=True, timeout=120, pass_fds=pass_fds,
                          cwd=str(Path(__file__).resolve().parents[1]))


def assert_clean(*texts):
    for t in texts:
        t = t.decode() if isinstance(t, bytes) else t
        for v in ALL_SECRETS:
            assert v not in t, f"secret leaked: fp {B.fingerprint(v)}"
        assert DECOY not in t


def adb_calls(env) -> list[list[str]]:
    p = Path(env["FAKE_ADB_DIR"]) / "argv.log"
    if not p.exists():
        return []
    calls, cur = [], []
    for line in p.read_text().splitlines():
        if line == "---":
            calls.append(cur)
            cur = []
        else:
            cur.append(line)
    return calls


def test_check_names_only(tmp_path):
    env = cred_env(tmp_path)
    r = run(env, "check")
    assert r.returncode == 0, r.stderr
    assert_clean(r.stdout, r.stderr)
    for n in ("runpod_api_key", "hf_token", "colab_oauth", "rclone_drive", "ssh_key"):
        assert n in r.stdout.decode()
    os.unlink(Path(env["HM_CRED_HOME"]) / ".secrets/api-keys/sam3d-body-key-hf.txt")
    r = run(env, "check")
    assert r.returncode == 2 and b"MISSING" in r.stdout


def test_provision_dry_run_lists_names_only(tmp_path):
    env = cred_env(tmp_path)
    r = run(env, "provision-phone", "--dry-run")
    assert r.returncode == 0, r.stderr
    assert_clean(r.stdout, r.stderr)
    assert b"ssh_key" in r.stdout and b"fp=" not in r.stdout
    assert adb_calls(env) == []  # dry run never touches adb


def test_provision_pushes_bundle_through_stdin(tmp_path, caplog):
    env = cred_env(tmp_path)
    with caplog.at_level(logging.DEBUG):
        r = run(env, "provision-phone")
    assert r.returncode == 0, r.stderr
    assert_clean(r.stdout, r.stderr, caplog.text)
    calls = adb_calls(env)
    flat = "\n".join("\n".join(c) for c in calls)
    assert_clean(flat)
    assert calls[0] == ["devices"]
    push = calls[1]
    assert push[:7] == ["-s", "PIXEL123", "shell", "-T", "run-as", "dev.hm.intake", "sh"]
    assert push[7] == "-c" and "umask 077" in push[8] and "bundle.json.part" in push[8]
    assert push[8].startswith("'") and push[8].endswith("'")  # one device-shell word
    assert calls[2][2:4] == ["shell", "-T"] and "stat -c %a" in calls[2][-1]
    assert calls[3][2:] == ["shell", "am", "start", "-n", "dev.hm.intake/.MainActivity"]
    data = (Path(env["FAKE_ADB_DIR"]) / "stdin.bin").read_bytes()
    d = B.from_bytes(data)  # intact: validates every fingerprint
    assert {s["name"] for s in d["secrets"]} == {"runpod_api_key", "hf_token", "colab_oauth", "rclone_drive", "ssh_key"}
    assert DECOY.encode() not in data


def test_provision_only_and_no_launch(tmp_path):
    env = cred_env(tmp_path)
    r = run(env, "provision-phone", "--only", "hf_token,colab_oauth", "--no-launch")
    assert r.returncode == 0, r.stderr
    d = B.from_bytes((Path(env["FAKE_ADB_DIR"]) / "stdin.bin").read_bytes())
    assert [s["name"] for s in d["secrets"]] == ["hf_token", "colab_oauth"]
    assert all("am" not in c for c in adb_calls(env)[1:])


def test_multi_device_needs_serial(tmp_path):
    env = cred_env(tmp_path, devices="AAA BBB")
    r = run(env, "provision-phone")
    assert r.returncode == 3 and b"--serial" in r.stderr
    assert not (Path(env["FAKE_ADB_DIR"]) / "stdin.bin").exists()
    r = run(env, "provision-phone", "--serial", "BBB", "--no-launch")
    assert r.returncode == 0, r.stderr
    assert adb_calls(env)[-2][:2] == ["-s", "BBB"]
    env["ANDROID_SERIAL"] = "AAA"
    r = run(env, "provision-phone", "--no-launch")
    assert r.returncode == 0 and adb_calls(env)[-2][:2] == ["-s", "AAA"]


def test_no_device_and_adb_failure_are_scrubbed(tmp_path):
    env = cred_env(tmp_path, devices="")
    r = run(env, "provision-phone")
    assert r.returncode == 3 and b"no device" in r.stderr
    env = cred_env(tmp_path / "b")
    env["FAKE_ADB_FAIL"] = SECRET_VALUES[0]  # a device error that echoes a secret back
    r = run(env, "provision-phone")
    assert r.returncode == 3 and b"not debuggable" in r.stderr
    assert_clean(r.stdout, r.stderr)
    env = cred_env(tmp_path / "c")
    env["FAKE_ADB_MODE"] = "644"
    r = run(env, "provision-phone")
    assert r.returncode == 3 and b"mode check" in r.stderr


def test_missing_source_exit_2_and_skip(tmp_path):
    env = cred_env(tmp_path)
    os.unlink(Path(env["HM_CRED_HOME"]) / ".ssh/runpod_dancecap")
    r = run(env, "provision-phone", "--dry-run")
    assert r.returncode == 2 and b"ssh_key" in r.stderr
    r = run(env, "provision-phone", "--dry-run", "--skip-missing")
    assert r.returncode == 0 and b"warning: skipping ssh_key" in r.stderr
    assert_clean(r.stdout, r.stderr)
    r = run(env, "provision-phone", "--dry-run", "--only", "nope")
    assert r.returncode == 1


def test_export_has_no_plain_stdout_mode(tmp_path):
    env = cred_env(tmp_path)
    for fd in ("1", "2"):
        r = run(env, "export", "--stdout-json-to-fd", fd)
        assert r.returncode == 1
        assert_clean(r.stdout, r.stderr)
    r = run(env, "export")
    assert r.returncode != 0
    r = run(env, "export", "--dry-run")
    assert r.returncode == 0 and b"fp=" in r.stdout
    assert_clean(r.stdout, r.stderr)


def test_export_fd_then_materialize_and_wipe(tmp_path):
    env = cred_env(tmp_path)
    rfd, wfd = os.pipe()
    r = run(env, "export", "--stdout-json-to-fd", str(wfd), pass_fds=(wfd,))
    os.close(wfd)
    with os.fdopen(rfd, "rb") as f:
        data = f.read()
    assert r.returncode == 0, r.stderr
    assert_clean(r.stdout, r.stderr)
    assert len(B.from_bytes(data)["secrets"]) == 5
    pod = tmp_path / "pod"
    r = run(env, "materialize", "--from-stdin", "--home", str(pod), input=data)
    assert r.returncode == 0, r.stderr
    assert_clean(r.stdout, r.stderr)
    assert (pod / ".config/hm/cred.env").exists()
    env2 = dict(env, HM_CRED_BUNDLE=data.decode())
    pod2 = tmp_path / "pod2"
    r = run(env2, "materialize", "--from-env", "--home", str(pod2))
    assert r.returncode == 0, r.stderr
    assert_clean(r.stdout, r.stderr)
    assert (pod2 / ".ssh/runpod_dancecap").read_bytes() == (pod / ".ssh/runpod_dancecap").read_bytes()
    r = run(env, "wipe", "--home", str(pod))
    assert r.returncode == 0 and b"wiped 9 files" in r.stdout
    assert [p for p in pod.rglob("*") if p.is_file()] == []
