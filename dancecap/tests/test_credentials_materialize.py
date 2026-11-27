from __future__ import annotations

import io
import json
import os
import stat

import pytest

from dancecap.credentials import bundle as B
from dancecap.credentials import materialize as M
from dancecap.credentials import sources as S
from test_credentials_helpers import (CLIENT_SECRET, HF, PRIV, PUB, REFRESH, RUNPOD, SECRET_VALUES, make_home,
                                      make_keyring_cmd)


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    home = make_home(tmp_path)
    monkeypatch.setenv("HM_CRED_HOME", str(home))
    monkeypatch.setenv("HM_CRED_COLAB_CMD", make_keyring_cmd(tmp_path))
    monkeypatch.setenv("HM_CRED_RCLONE", "/nonexistent/rclone")
    return B.build(S.ALLOWLIST)


def _mode(p):
    return stat.S_IMODE(os.stat(p).st_mode)


def test_write_all_modes_and_contents(bundle, tmp_path):
    pod = tmp_path / "pod"
    res = M.write_all(bundle, pod)
    assert {r["name"] for r in res} == set(S.NAMES)
    files = {
        ".config/hm/colab_adc.json": 0o600, ".config/colab-cli/token.json": 0o600,
        ".config/rclone/rclone.conf": 0o600, ".ssh/runpod_dancecap": 0o600, ".ssh/runpod_dancecap.pub": 0o644,
        ".config/hm/hf_token": 0o600, ".config/hm/runpod_api_key": 0o600, ".config/hm/cred.env": 0o600,
        ".config/hm/materialized.json": 0o600,
    }
    for rel, mode in files.items():
        assert _mode(pod / rel) == mode, rel
    for d in (".config/hm", ".config/colab-cli", ".config/rclone", ".ssh"):
        assert _mode(pod / d) == 0o700, d
    adc = json.loads((pod / ".config/hm/colab_adc.json").read_text())
    assert adc["type"] == "authorized_user" and adc["refresh_token"] == REFRESH
    assert (pod / ".config/colab-cli/token.json").read_text() == (pod / ".config/hm/colab_adc.json").read_text()
    assert (pod / ".ssh/runpod_dancecap").read_text() == PRIV
    assert (pod / ".ssh/runpod_dancecap.pub").read_text() == PUB + "\n"
    assert (pod / ".config/hm/hf_token").read_text() == HF
    assert (pod / ".config/hm/runpod_api_key").read_text() == RUNPOD
    assert "type = drive" in (pod / ".config/rclone/rclone.conf").read_text()
    for r in res:
        assert "value" not in r


def test_cred_env_holds_paths_only(bundle, tmp_path):
    pod = tmp_path / "pod"
    M.write_all(bundle, pod)
    env = (pod / ".config/hm/cred.env").read_text()
    for v in SECRET_VALUES + (CLIENT_SECRET,):
        assert v not in env
    for k in ("GOOGLE_APPLICATION_CREDENTIALS", "PYTHON_KEYRING_BACKEND=keyring.backends.fail.Keyring",
              "RCLONE_CONFIG", "HF_TOKEN_FILE", "RUNPOD_ACCOUNT_KEY_FILE", "HM_COLAB_CLI_ARGS='--auth adc'"):
        assert f"export {k}" in env
    assert f"GOOGLE_APPLICATION_CREDENTIALS={pod}/.config/hm/colab_adc.json" in env


def test_wipe_removes_everything(bundle, tmp_path):
    pod = tmp_path / "pod"
    M.write_all(bundle, pod)
    removed = M.wipe(pod)
    assert len(removed) == 9
    left = [p for p in pod.rglob("*") if p.is_file()]
    assert left == []
    assert not (pod / M.MANIFEST).exists()
    assert M.wipe(pod) == []  # idempotent


def test_existing_owner_files_are_not_clobbered_nor_wiped(bundle, tmp_path):
    home = tmp_path / "_cred" / "home"  # the source home: same key already there
    M.write_all(B.validate({**bundle, "secrets": [s for s in bundle["secrets"] if s["name"] == "ssh_key"]}), home)
    M.wipe(home)
    assert (home / ".ssh/runpod_dancecap").read_text() == PRIV  # identical pre-existing file: not owned, kept
    # rclone.conf with another remote: hmdrive goes to a private file instead of replacing the shared one
    res = M.write_all(B.validate({**bundle, "secrets": [s for s in bundle["secrets"] if s["name"] == "rclone_drive"]}),
                      home)
    assert res[0]["paths"] == [str(home / ".config/hm/rclone.conf")]
    assert "OTHER_REMOTE_SECRET" in (home / ".config/rclone/rclone.conf").read_text()
    M.wipe(home)
    other = tmp_path / "other"
    (other / ".config/hm").mkdir(parents=True)
    (other / ".config/hm/hf_token").write_text("different")
    with pytest.raises(M.MaterializeError):
        M.write_all(bundle, other)
    assert (other / ".config/hm/hf_token").read_text() == "different"


def test_load_from_env_bundle_unsets(bundle, monkeypatch):
    monkeypatch.setenv("HM_CRED_BUNDLE", B.to_bytes(bundle).decode())
    monkeypatch.setenv("HM_CRED_HF_TOKEN", HF)
    d = M.load_from_env()
    assert B.summary(d) == B.summary(bundle)
    assert "HM_CRED_BUNDLE" not in os.environ and "HM_CRED_HF_TOKEN" not in os.environ


def test_load_from_env_per_secret(bundle, monkeypatch):
    for s in bundle["secrets"]:
        monkeypatch.setenv(M.env_key(s["name"]), s["value"])
    monkeypatch.setenv("HM_CRED_SSH_KEY", "{{ RUNPOD_SECRET_hm_ssh_key }}")  # unsubstituted template: skipped
    warnings = []
    d = M.load_from_env(warn=warnings.append)
    assert {s["name"] for s in d["secrets"]} == set(S.NAMES) - {"ssh_key"}
    assert all(s["source"].startswith("env:HM_CRED_") for s in d["secrets"])
    assert warnings and "HM_CRED_SSH_KEY" in warnings[0]
    for n in S.NAMES:
        assert M.env_key(n) not in os.environ
    with pytest.raises(M.MaterializeError):
        M.load_from_env()


def test_load_from_env_rejects_damaged_bundle(bundle, monkeypatch):
    bad = json.loads(json.dumps(bundle))
    bad["secrets"][0]["value"] += "x"
    monkeypatch.setenv("HM_CRED_BUNDLE", json.dumps(bad))
    with pytest.raises(B.BundleError):
        M.load_from_env()
    assert "HM_CRED_BUNDLE" not in os.environ


def test_load_from_stdin(bundle):
    assert M.load_from_stdin(io.BytesIO(B.to_bytes(bundle))) == bundle
