#!/usr/bin/env bash
# Container main process of a COLAB-FIRST CPU ORCHESTRATOR pod (docs/CREDENTIALS_AND_COLAB_FIRST.md):
#   cmd ["bash", "/hmvol/hm/bin/orch_entry.sh"]
#   env HM_ROOT=/hmvol/hm HM_WS=/workspace/HeadMovement HM_JOB=<job_id> HM_HARD_CEIL=<unix> HM_EXEC=router
#       HM_CRED_COLAB_OAUTH={{ RUNPOD_SECRET_hm_colab_oauth }}
#       HM_CRED_HF_TOKEN={{ RUNPOD_SECRET_hm_hf_token }}
#       HM_CRED_RCLONE_DRIVE={{ RUNPOD_SECRET_hm_rclone_drive }}
#
# Materializes credentials to local 0600 files (never on /hmvol), sources ~/.config/hm/cred.env (paths only),
# wipes all materialized credential files in an EXIT trap, sets DANCECAP_CLOUD_STATE & DANCECAP_RUNPOD_LEDGER
# locally, and delegates to cloudjob_entry.sh in HM_EXEC=router mode (Colab G4/A100/L4 first, Runpod GPU fallback).
set -u
HM=${HM_ROOT:-/hmvol/hm}
WS=${HM_WS:-/workspace/HeadMovement}
OPT=${HM_OPT:-/opt/hm}
JOB=${HM_JOB:-}

export HM_EXEC=router
export DANCECAP_CLOUD_STATE="${DANCECAP_CLOUD_STATE:-$OPT/cloud_state}"
export DANCECAP_RUNPOD_LEDGER="${DANCECAP_RUNPOD_LEDGER:-$OPT/cloud_state/runpod_ledger.json}"
mkdir -p "$DANCECAP_CLOUD_STATE"

cleanup_creds() {
  if [ -x "$OPT/env/bin/python" ] && [ -d "$WS/dancecap/dancecap/credentials" ]; then
    PYTHONPATH="$WS/dancecap" "$OPT/env/bin/python" -m dancecap.credentials wipe >/dev/null 2>&1 || true
  else
    python3 -c '
import json, os, pathlib
m = pathlib.Path.home() / ".config/hm/materialized.json"
if m.is_file():
    for w in json.loads(m.read_text()).get("written", []):
        p = pathlib.Path(w.get("path", ""))
        if p.is_file():
            try: p.write_bytes(b"\0" * p.stat().st_size)
            except OSError: pass
            p.unlink(missing_ok=True)
    m.unlink(missing_ok=True)
' >/dev/null 2>&1 || true
  fi
}
trap cleanup_creds EXIT

# Unpack pinned code first if credentials module isn't unpacked yet so materialize --from-env can run cleanly.
if [ -n "$JOB" ] && [ -f "$HM/jobs/$JOB/spec.json" ] && [ ! -d "$WS/dancecap/dancecap/credentials" ]; then
  CODE_KEY=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("code_key",""))' "$HM/jobs/$JOB/spec.json" 2>/dev/null)
  if [ -n "$CODE_KEY" ]; then
    HM_ROOT=$HM HM_WS=$WS HM_CODE_KEY=$CODE_KEY bash "$HM/bin/pod_prepare.sh" code >/tmp/orch_code.log 2>&1 || true
  fi
fi

if [ -d "$WS/dancecap/dancecap/credentials" ]; then
  if PYTHONPATH="$WS/dancecap" python3 -m dancecap.credentials materialize --from-env --force >/tmp/orch_cred.log 2>&1; then
    [ -f "$HOME/.config/hm/cred.env" ] && . "$HOME/.config/hm/cred.env"
  fi
fi
# Strip raw HM_CRED_* from the environment regardless of whether materialize succeeded
for v in HM_CRED_BUNDLE HM_CRED_RUNPOD_API_KEY HM_CRED_HF_TOKEN HM_CRED_COLAB_OAUTH HM_CRED_RCLONE_DRIVE HM_CRED_SSH_KEY; do
  unset "$v"
done

exec bash "$HM/bin/cloudjob_entry.sh"
