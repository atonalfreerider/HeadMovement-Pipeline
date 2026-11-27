"""The pod scripts' kill paths, run with bash and stub curl / runpodctl / sleep / nvidia-smi (nothing reaches Runpod):

* cloudjob_entry.sh: the hard stop is armed from HM_HARD_CEIL before the volume is touched (entry + 1 h when missing), a
  failed preparation still writes a final failed status, a job's own final status is never overwritten, the pod deletes
  itself after the final status, and the key reaches curl on stdin only;
* every self-delete (cloudjob_entry.sh, pod_entry.sh, hm_killswitch.sh) tries REST v2 DELETE, then REST v2 POST
  .../action terminate, then runpodctl."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

from _cloudjob_fixtures import JOB, spec_doc

BOOT = Path(__file__).resolve().parents[1] / "dancecap" / "farm" / "bootstrap"
KEY = "rpa_testkeyNOTREAL0123456789"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("python3") is None, reason="needs bash + python3")

STUBS = {
    "curl": r'''#!/usr/bin/env bash
hdr=$(cat)
method=GET; for a in "$@"; do case "$prev" in -X) method=$a;; esac; prev=$a; done
url="${@: -1}"
st=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('state'))" "$STUB_STATUS" 2>/dev/null || echo none)
echo "curl $method $url status=$st argv=$*" >> "$STUB_LOG"
echo "$hdr" >> "$STUB_LOG.stdin"
case "${CURL_FAIL:-}" in ALL) exit 22;; *"$method"*) exit 22;; esac
exit 0
''',
    "runpodctl": '#!/usr/bin/env bash\necho "runpodctl $*" >> "$STUB_LOG"\nexit ${RUNPODCTL_RC:-0}\n',
    "sleep": r'''#!/usr/bin/env bash
echo "sleep $1" >> "$STUB_LOG"
n=${1%.*}
if [ "${n:-0}" -ge 300 ] 2>/dev/null || [[ " ${STUB_SLEEP_KILL:-} " == *" $1 "* ]]; then kill -9 $PPID 2>/dev/null; exit 0; fi
exit 0
''',
    "nvidia-smi": '#!/usr/bin/env bash\ncase "$*" in *-L*) echo "GPU 0: NVIDIA GeForce RTX 4090";; *) echo "NVIDIA GeForce RTX 4090";; esac\n',
}


@pytest.fixture
def sh(tmp_path):
    tmp = tmp_path.resolve()
    stubs = tmp / "stubs"
    stubs.mkdir()
    for n, body in STUBS.items():
        p = stubs / n
        p.write_text(body)
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    hm = tmp / "hmvol" / "hm"
    (hm / "jobs" / JOB).mkdir(parents=True)
    log = tmp / "calls.log"
    base = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(tmp), "STUB_LOG": str(log), "HM_ROOT": str(hm),
            "HM_OPT": str(tmp / "opt"), "HM_WS": str(tmp / "ws"), "HM_RUNLOG": str(tmp / "run.log"),
            "RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": KEY, "STUB_STATUS": str(hm / "jobs" / JOB / "status.json")}

    def run(script: str, env: dict, wait_for: str | None = None, timeout: float = 60, args: tuple = ()):
        e = {**base, **env}
        p = subprocess.run(["bash", str(BOOT / script), *args], env=e, capture_output=True, text=True, timeout=timeout)
        t0 = time.time()
        while wait_for and time.time() - t0 < 10 and wait_for not in (log.read_text() if log.exists() else ""):
            time.sleep(0.1)
        time.sleep(0.3)
        return p, (log.read_text() if log.exists() else ""), (Path(str(log) + ".stdin").read_text()
                                                              if Path(str(log) + ".stdin").exists() else "")
    return {"run": run, "hm": hm, "tmp": tmp, "log": log}


def _status(hm):
    return json.loads((hm / "jobs" / JOB / "status.json").read_text())


def _calls(log: str, what: str) -> list[str]:
    return [ln for ln in log.splitlines() if ln.startswith(what)]


def test_entry_failed_preparation_writes_failed_then_deletes_itself_with_the_key_on_stdin(sh):
    now = int(time.time())
    p, log, stdin = sh["run"]("cloudjob_entry.sh", {"HM_JOB": JOB, "HM_HARD_CEIL": str(now + 7200), "HM_ENTRY_TEST_EXIT": "1"},
                              wait_for="curl DELETE")
    st = _status(sh["hm"])
    assert st["state"] == "failed" and st["reason"] == "prepare" and st["pod_id"] == "pod1" and st["hard_ceil"] == now + 7200
    from dancecap.cloudjob import schema as S
    assert S.validate_status(st) == []
    dels = _calls(log, "curl DELETE")
    assert dels and dels[0].startswith("curl DELETE https://api.runpod.io/v2/pods/pod1 status=failed")
    assert KEY not in log and f"Authorization: Bearer {KEY}" in stdin
    assert not _calls(log, "runpodctl") and not _calls(log, "curl POST")
    sleeps = _calls(log, "sleep")
    assert any(abs(int(s.split()[1]) - 7200) <= 3 for s in sleeps)       # the hard stop: the ceiling, armed first
    assert "sleep 20" in sleeps
    events = (sh["hm"] / "jobs" / JOB / "events.log").read_text()
    assert events.index("entry: pod pod1") < events.index("self-delete")


def test_entry_hard_stop_defaults_to_one_hour_and_fires(sh):
    p, log, _ = sh["run"]("cloudjob_entry.sh", {"HM_JOB": JOB, "HM_ENTRY_TEST_EXIT": "1"})
    assert "sleep 3600" in _calls(log, "sleep")                       # missing ceiling: entry + 1 h, never unlimited
    p, log, _ = sh["run"]("cloudjob_entry.sh", {"HM_JOB": JOB, "HM_HARD_CEIL": str(int(time.time()) - 50),
                                                 "HM_ENTRY_TEST_EXIT": "1"})
    assert log.count("sleep 3600") == 2                               # past: entry + 1 h too
    sh["log"].unlink()
    p, log, _ = sh["run"]("cloudjob_entry.sh", {"HM_JOB": JOB, "HM_HARD_CEIL": str(int(time.time()) + 2),
                                                 "HM_ENTRY_TEST_EXIT": "1"}, wait_for="sleep 120")
    assert any(s in _calls(log, "sleep") for s in ("sleep 1", "sleep 2", "sleep 3"))
    assert len(_calls(log, "curl DELETE")) >= 2                       # the hard stop's delete + the final one


def _install_job(sh, python_body: str):
    """A spec, its deploy record and a stub pod_prepare.sh that 'unpacks' a python which runs python_body."""
    hm = sh["hm"]
    sp = spec_doc()
    (hm / "jobs" / JOB / "spec.json").write_text(json.dumps(sp))
    dd = hm / "cloudjob" / "deploys"
    dd.mkdir(parents=True)
    (dd / f"{sp['deploy_id']}.json").write_text(json.dumps({"deploy_id": sp["deploy_id"], "code_key": sp["code_key"],
                                                             "env": {"main": {"key": "hm/env/cloudjob-main-abc.tar",
                                                                              "sha256": "ab" * 32}}}))
    (hm / "bin").mkdir()
    py = python_body.replace("'", "'\"'\"'")
    (hm / "bin" / "pod_prepare.sh").write_text(f'''#!/usr/bin/env bash
echo "prepare $* tar=${{HM_ENV_TAR:-}} sha=${{HM_ENV_SHA:-}} code=${{HM_CODE_KEY:-}} root=$HM_ROOT" >> "$STUB_LOG"
for s in "$@"; do case "$s" in
  env) mkdir -p "$HM_ENV_LOCAL/bin"; printf '#!/usr/bin/env bash\\n%s\\n' '{py}' > "$HM_ENV_LOCAL/bin/python"; chmod +x "$HM_ENV_LOCAL/bin/python";;
  code) mkdir -p "$HM_WS/dancecap";;
esac; done
''')
    return sp


def test_entry_runs_the_job_with_the_pins_and_keeps_its_final_status(sh):
    done = ('python3 -c "import json,os; json.dump({\'schema\': \'dancecap.cloudjob.status/1\', \'state\': \'done\', '
            '\'job_id\': os.environ[\'HM_JOB\']}, open(os.environ[\'HM_ROOT\'] + \'/jobs/\' + os.environ[\'HM_JOB\'] + '
            '\'/status.json\', \'w\'))"; echo "job ran inpod=$DANCECAP_INPOD" >> "$STUB_LOG"')
    sp = _install_job(sh, done)
    p, log, _ = sh["run"]("cloudjob_entry.sh", {"HM_JOB": JOB, "HM_HARD_CEIL": str(int(time.time()) + 7200),
                                                 "HM_ENTRY_TEST_EXIT": "1"}, wait_for="curl DELETE")
    prep = _calls(log, "prepare env")[0]
    assert "tar=cloudjob-main-abc.tar" in prep and f"sha={'ab' * 32}" in prep and str(sh["hm"]) in prep
    assert f"code={sp['code_key']}" in _calls(log, "prepare code")[0]
    assert "job ran inpod=1" in log
    assert _status(sh["hm"])["state"] == "done"                        # the trap never overwrites a final status
    assert "status=done" in _calls(log, "curl DELETE")[0]                # deleted only after the final status
    assert (sh["hm"] / "jobs" / JOB / "log" / "pod.log").exists()


def test_entry_job_that_dies_without_a_final_status_is_marked_failed(sh):
    _install_job(sh, "exit 1")
    p, log, _ = sh["run"]("cloudjob_entry.sh", {"HM_JOB": JOB, "HM_HARD_CEIL": str(int(time.time()) + 7200),
                                                 "HM_ENTRY_TEST_EXIT": "1"}, wait_for="curl DELETE")
    st = _status(sh["hm"])
    assert st["state"] == "failed" and st["reason"] == "internal" and "rc 1" in st["message"]


def test_entry_with_a_bad_job_id_still_deletes_itself(sh):
    p, log, _ = sh["run"]("cloudjob_entry.sh", {"HM_JOB": "nope", "HM_ENTRY_TEST_EXIT": "1"}, wait_for="curl DELETE")
    assert _calls(log, "curl DELETE") and not (sh["hm"] / "jobs" / "nope").exists()


@pytest.mark.parametrize("fail,expect", [
    ("", ["curl DELETE"]),
    ("DELETE", ["curl DELETE", "curl POST"]),
    ("ALL", ["curl DELETE", "curl POST", "runpodctl pod delete pod1"]),
])
def test_self_delete_order_in_every_script(sh, fail, expect):
    def order(log):
        return [ln.split(" https")[0].split(" status")[0] if ln.startswith("curl") else ln
                for ln in log.splitlines() if ln.startswith(("curl", "runpodctl"))]
    # cloudjob_entry.sh (its final self-delete)
    p, log, _ = sh["run"]("cloudjob_entry.sh", {"HM_JOB": JOB, "HM_HARD_CEIL": str(int(time.time()) + 7200),
                                                 "HM_ENTRY_TEST_EXIT": "1", "CURL_FAIL": fail},
                          wait_for=expect[-1])
    assert order(log)[:len(expect)] == expect
    post = next((ln for ln in log.splitlines() if ln.startswith("curl POST")), None)
    if post:
        assert "https://api.runpod.io/v2/pods/pod1/action" in post and '{"action":"terminate"}' in post
    sh["log"].unlink()
    # hm_killswitch.sh: a deadline in the past
    dl = sh["tmp"] / "kill_at"
    dl.write_text(str(int(time.time()) - 5))
    p, log, _ = sh["run"]("hm_killswitch.sh", {"CURL_FAIL": fail, "STUB_SLEEP_KILL": "120"}, wait_for=expect[-1],
                          args=(str(dl),))
    assert order(log)[:len(expect)] == expect
    sh["log"].unlink()
    # pod_entry.sh in gateway mode: the creation-time deadline (HM_KILL_AT) already passed, no volume script
    p, log, _ = sh["run"]("pod_entry.sh", {"HM_AUTOSTART": "0", "HM_KILL_AT": str(int(time.time()) - 100),
                                           "HM_HARD_CEIL": str(int(time.time()) + 50000), "CURL_FAIL": fail,
                                           "STUB_SLEEP_KILL": "60"}, wait_for=expect[-1])
    assert order(log)[:len(expect)] == expect


def test_scripts_parse_and_keep_no_runpodctl_first():
    for n in ("cloudjob_entry.sh", "pod_entry.sh", "hm_killswitch.sh", "pod_prepare.sh", "hm_env.sh"):
        assert subprocess.run(["bash", "-n", str(BOOT / n)]).returncode == 0, n
    for n in ("cloudjob_entry.sh", "pod_entry.sh", "hm_killswitch.sh"):
        body = (BOOT / n).read_text()
        fn = body[body.index("hm_self_delete() {"):]
        fn = fn[:fn.index("\n}\n")]
        assert fn.index("-X DELETE") < fn.index("-X POST") < fn.index("runpodctl pod delete")
        rest = body.replace(fn, "")
        assert "runpodctl pod delete" not in rest and "runpodctl remove pod" not in rest     # every delete goes through it
    src = (Path(__file__).resolve().parents[1] / "dancecap" / "remote.py").read_text()
    ks = src[src.index("def arm_killswitch"):src.index("def _record")]
    assert ks.index("-X DELETE") < ks.index("-X POST") < ks.index("runpodctl pod delete")
