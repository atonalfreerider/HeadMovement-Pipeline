from __future__ import annotations

import json

import pytest

from dancecap.credentials import bundle as B
from dancecap.credentials import sources as S
from dancecap.credentials.redact import fingerprint
from test_credentials_helpers import (CLIENT_SECRET, DECOY, HF, PRIV, PUB, REFRESH, RUNPOD, make_home,
                                      make_keyring_cmd)


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = make_home(tmp_path)
    monkeypatch.setenv("HM_CRED_HOME", str(home))
    monkeypatch.setenv("HM_CRED_COLAB_CMD", make_keyring_cmd(tmp_path))
    monkeypatch.setenv("HM_CRED_RCLONE", "/nonexistent/rclone")
    return home


def test_allowlist_only_decoy_never_read(env):
    d = B.build(S.ALLOWLIST)
    raw = B.to_bytes(d).decode()
    assert DECOY not in raw
    assert [s["name"] for s in d["secrets"]] == ["runpod_api_key", "hf_token", "colab_oauth", "rclone_drive", "ssh_key"]
    assert "OTHER_REMOTE_SECRET" not in raw  # only the [hmdrive] section of rclone.conf


def test_values_sources_and_fingerprints(env):
    d = B.build(S.ALLOWLIST)
    by = {s["name"]: s for s in d["secrets"]}
    assert by["runpod_api_key"]["value"] == RUNPOD and by["hf_token"]["value"] == HF  # stripped
    assert by["runpod_api_key"]["source"] == "~/.secrets/api-keys/runpod-key.txt"
    assert by["colab_oauth"]["source"] == "keyring:google-colab-cli/oauth_token"
    assert by["rclone_drive"]["source"] == "~/.config/rclone/rclone.conf#hmdrive"
    for s in d["secrets"]:
        assert isinstance(s["value"], str)
        assert s["fingerprint"] == fingerprint(s["value"]) and len(s["fingerprint"]) == 8
        assert s["created"].endswith("Z")
    assert d["schema"] == "hm-credentials" and d["version"] == 1 and len(d["source_host"]) == 12
    assert B.summary(d)[0] == ("runpod_api_key", "runpod_api_key", fingerprint(RUNPOD))


def test_colab_is_authorized_user(env):
    d = B.build(S.select("colab_oauth"))
    doc = json.loads(d["secrets"][0]["value"])
    assert doc["type"] == "authorized_user"
    assert doc["refresh_token"] == REFRESH and doc["client_secret"] == CLIENT_SECRET


def test_rclone_and_ssh_values(env):
    d = B.build(S.select(["rclone_drive", "ssh_key"]))
    rc, ssh = (s["value"] for s in d["secrets"])
    assert rc.startswith("[hmdrive]\n") and "type = drive" in rc
    doc = json.loads(ssh)
    assert doc == {"private": PRIV, "public": PUB + "\n"}
    assert d["secrets"][1]["kind"] == "ssh_private_key"


def test_real_rclone_binary_if_available(env, monkeypatch):
    import shutil
    rclone = shutil.which("rclone")
    if not rclone:
        pytest.skip("rclone not installed")
    monkeypatch.setenv("HM_CRED_RCLONE", rclone)
    v = S.read_one(S.select("rclone_drive")[0]).secret.value
    assert v.startswith("[hmdrive]\n") and "type = drive" in v and "OTHER_REMOTE_SECRET" not in v


def test_missing_and_malformed_sources(env, tmp_path, monkeypatch):
    (env / ".secrets/api-keys/runpod-key.txt").unlink()
    with pytest.raises(S.MissingSource) as e:
        S.load(S.ALLOWLIST)
    assert e.value.name == "runpod_api_key"
    loaded, missing = S.load(S.ALLOWLIST, skip_missing=True)
    assert [m.name for m in missing] == ["runpod_api_key"] and len(loaded) == 4
    monkeypatch.setenv("HM_CRED_COLAB_CMD", make_keyring_cmd(tmp_path / "y", {"token": "abcdefgh-short-lived"}))
    with pytest.raises(S.MissingSource) as e:
        S.read_one(S.select("colab_oauth")[0])
    assert "refresh_token" in e.value.reason and "abcdefgh" not in str(e.value)
    monkeypatch.setenv("HM_CRED_COLAB_CMD", make_keyring_cmd(tmp_path / "z", "not json SECRETISH_VALUE_1"))
    with pytest.raises(S.MissingSource) as e:
        S.read_one(S.select("colab_oauth")[0])
    assert "SECRETISH" not in str(e.value)


def test_select_unknown():
    with pytest.raises(ValueError):
        S.select("runpod_api_key,whatever")
    assert [s.name for s in S.select("hf_token, ssh_key")] == ["hf_token", "ssh_key"]


def _good(env):
    return B.build(S.select("runpod_api_key,hf_token"))


@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d.update(schema="x"), "schema"),
    (lambda d: d.update(version=2), "version"),
    (lambda d: d["secrets"].append(dict(d["secrets"][0])), "duplicate"),
    (lambda d: d["secrets"][0].update(name="Bad-Name"), "name"),
    (lambda d: d["secrets"][0].update(name="a" * 65), "name"),
    (lambda d: d["secrets"][0].update(kind="aws_key"), "kind"),
    (lambda d: d["secrets"][0].update(fingerprint="00000000"), "fingerprint"),
    (lambda d: d["secrets"][0].update(value=5), "value"),
])
def test_validate_rejects_without_values(env, mutate, needle):
    d = _good(env)
    mutate(d)
    with pytest.raises(B.BundleError) as e:
        B.validate(d)
    assert needle in str(e.value)
    assert RUNPOD not in str(e.value) and HF not in str(e.value)


def test_bytes_roundtrip_and_size_limit(env):
    d = _good(env)
    data = B.to_bytes(d)
    assert b" " not in data.split(b'"secrets"')[0]  # compact
    assert B.from_bytes(data) == d
    with pytest.raises(B.BundleError):
        B.from_bytes(b"{" + b" " * (B.MAX_BYTES + 1))
