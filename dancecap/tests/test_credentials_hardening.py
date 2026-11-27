"""Regression tests for the adversarial review of dancecap.credentials: scrub-before-truncate, PEM lines from a
bundle-form ssh_key, symlink-safe materialize/wipe, manifest confinement, stricter bundle shapes, no raw tracebacks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dancecap.credentials import adb, bundle as B, materialize as M
from dancecap.credentials.redact import Redactor
from test_credentials_cli import adb_calls, run
from test_credentials_helpers import HF, PRIV, PRIV_BODY, PUB, RUNPOD, cred_env

SSH_VALUE = json.dumps({"private": PRIV, "public": PUB + "\n"}, separators=(",", ":"), sort_keys=True)


def _bundle(*entries) -> dict:
    return {"schema": B.SCHEMA, "version": B.VERSION, "created": "2026-11-26T12:00:00Z", "source_host": "x",
            "secrets": [B.entry(n, k, "test", v) for n, k, v in entries]}


def test_pem_line_scrubbed_when_key_only_seen_in_bundle_form():
    r = Redactor()
    r.register(SSH_VALUE)  # what materialize --from-env / the phone sees: the JSON, never the raw PEM file
    assert PRIV_BODY not in r.scrub(f"ssh: invalid format near {PRIV_BODY}")
    assert "FAKEPRIVATEKEYLINE2abcdefghijklmnop" not in r.scrub("FAKEPRIVATEKEYLINE2abcdefghijklmnop")


def test_adb_error_scrubbed_before_truncation():
    adb.REDACTOR.register(RUNPOD)
    # an echo where cutting to the last 800 chars first would split the value and defeat the exact-match scrub
    stderr = ("E" * 5 + RUNPOD + "Z" * 790).encode()
    msg = adb._err(subprocess.CompletedProcess([], 1, b"", stderr))
    for i in range(0, len(RUNPOD) - 8):
        assert RUNPOD[i:] not in msg or len(RUNPOD[i:]) < 8, "a tail of the value survived truncation"
    assert len(msg) <= 800


def test_failed_push_removes_partial_bundle(tmp_path):
    env = cred_env(tmp_path)
    env["FAKE_ADB_FAIL"] = "1"
    r = run(env, "provision-phone", "--no-launch")
    assert r.returncode == 3
    scripts = [c[-1] for c in adb_calls(env) if "run-as" in c]
    assert any("rm -f files/secrets-import/bundle.json.part" in s for s in scripts), scripts


def test_materialize_refuses_symlinked_target(tmp_path):
    home = tmp_path / "home"
    victim = tmp_path / "elsewhere.txt"
    victim.write_text("owner data\n")
    (home / ".config/hm").mkdir(parents=True)
    (home / ".config/hm/hf_token").symlink_to(victim)
    with pytest.raises(M.MaterializeError, match="symlink"):
        M.write_all(_bundle(("hf_token", "hf_token", HF)), home, force=True)
    assert victim.read_text() == "owner data\n"


def test_wipe_only_touches_files_under_home(tmp_path):
    home = tmp_path / "home"
    M.write_all(_bundle(("hf_token", "hf_token", HF)), home)
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me\n")
    linked = tmp_path / "linked.txt"
    linked.write_text("keep me too\n")
    (home / ".config/hm/evil_link").symlink_to(linked)
    mp = home / M.MANIFEST
    m = json.loads(mp.read_text())
    m["written"] += [{"path": str(outside), "name": "x"}, {"path": str(home / ".config/hm/../../../outside.txt"),
                     "name": "y"}, {"path": "relative/path", "name": "z"},
                     {"path": str(home / ".config/hm/evil_link"), "name": "l"}]
    mp.write_text(json.dumps(m))
    removed = M.wipe(home)
    assert outside.read_text() == "keep me\n"
    assert linked.read_text() == "keep me too\n"  # the link was unlinked, its target never zeroed
    assert not (home / ".config/hm/evil_link").exists()
    assert str(outside) not in removed
    assert not (home / ".config/hm/hf_token").exists()


@pytest.mark.parametrize("name,kind,value,msg", [
    ("rclone_drive", "rclone_drive", "type = drive\ntoken = x\n", "rclone.conf section"),
    ("hf_token", "hf_token", "hf_abc def", "single token"),
    ("ssh_key", "ssh_private_key", json.dumps({"private": "not a key", "public": PUB}), "private key"),
    ("ssh_key", "ssh_private_key", json.dumps({"private": ["x"], "public": PUB}), "lacks private"),
])
def test_validate_rejects_bad_shapes_without_values(name, kind, value, msg):
    d = {"schema": B.SCHEMA, "version": 1, "created": "c", "source_host": "h",
         "secrets": [{"name": name, "kind": kind, "created": "c", "source": "s",
                      "fingerprint": B.fingerprint(value), "value": value}]}
    with pytest.raises(B.BundleError, match=msg) as ei:
        B.validate(d)
    assert value not in str(ei.value)


def test_unexpected_error_is_scrubbed_not_a_traceback(tmp_path):
    env = cred_env(tmp_path)
    env["HM_CRED_HF_TOKEN"] = HF
    # --home pointing at a regular file makes write_all fail with an OSError deep inside; no traceback may print
    home_file = tmp_path / "not_a_dir"
    home_file.write_text("x")
    r = run(env, "materialize", "--from-env", "--home", str(home_file))
    assert r.returncode == 1
    assert b"Traceback" not in r.stderr
    assert HF.encode() not in r.stdout + r.stderr
