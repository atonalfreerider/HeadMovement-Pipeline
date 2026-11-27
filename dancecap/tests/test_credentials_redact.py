from __future__ import annotations

import json
import logging

from dancecap.credentials.redact import Redactor, Secret, fingerprint, install_redacting_handler
from test_credentials_helpers import COLAB_RECORD, PRIV, PRIV_BODY, REFRESH, RCLONE_CONF, DRIVE_SECRET


def test_fingerprint():
    assert fingerprint("abc") == "ba7816bf" and len(fingerprint("x" * 1000)) == 8


def test_secret_never_renders():
    s = Secret("hf_token", "hf_supersecretvalue")
    for text in (str(s), repr(s), f"{s}", f"{s!r}", "%s" % s, "{}".format(s), str([s])):
        assert "supersecret" not in text
    assert repr(s) == f"<secret hf_token fp={fingerprint('hf_supersecretvalue')}>"
    assert s.value == "hf_supersecretvalue"


def test_scrub_plain_json_escaped_and_double_escaped():
    r = Redactor()
    r.register(PRIV)
    r.register("short")  # < 6 characters: not scrubbed (would mangle ordinary text)
    once = json.dumps({"v": PRIV})
    twice = json.dumps({"outer": json.dumps({"v": PRIV})})
    for text in (PRIV, once, twice, "line: " + PRIV_BODY):
        assert PRIV_BODY not in r.scrub(text)
        assert "***" in r.scrub(text)
    assert r.scrub("a short word") == "a short word"


def test_scrub_json_leaves_and_rclone_section():
    r = Redactor()
    r.register(json.dumps(COLAB_RECORD))
    assert r.scrub(f"refresh failed for {REFRESH}") == "refresh failed for ***"
    r.register(RCLONE_CONF)
    out = r.scrub(f"rclone: bad secret {DRIVE_SECRET} / 1//drive-fake-refresh")
    assert DRIVE_SECRET not in out and "drive-fake-refresh" not in out
    assert "type = drive" in r.scrub("type = drive")


def test_logging_filter(caplog):
    r = Redactor()
    r.register("tok_abcdef123456")
    log = logging.getLogger("hm.cred.test")
    f = install_redacting_handler(log, r)
    try:
        with caplog.at_level(logging.INFO, logger="hm.cred.test"):
            log.info("token is %s", "tok_abcdef123456")
            log.info("json %s", json.dumps({"t": "tok_abcdef123456"}))
            log.info("direct tok_abcdef123456")
        assert "tok_abcdef123456" not in caplog.text
        assert caplog.text.count("***") == 3
    finally:
        log.removeFilter(f)
