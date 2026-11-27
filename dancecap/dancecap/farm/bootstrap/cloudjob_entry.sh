#!/usr/bin/env bash
# Container main process of a PHONE CLOUD JOB pod (docs/PHONE_CLOUD_JOBS.md 9.4): ClassCap creates the pod with
#   cmd ["bash", "/hmvol/hm/bin/cloudjob_entry.sh"]
#   env HM_ROOT=/hmvol/hm HM_WS=/workspace/HeadMovement HM_JOB=<job_id> HM_HARD_CEIL=<unix> DANCECAP_INPOD=1   (no secrets)
#
#   0. FIRST, before anything touches the volume: the hard stop at HM_HARD_CEIL (missing / not a number / already past:
#      entry + 1 h, never "no limit"). It needs nothing but the container's RUNPOD_* variables, curl and runpodctl.
#   1. the job's pins: spec.json -> hm/cloudjob/deploys/<deploy_id>.json -> the env tar + code key (never CURRENT)
#   2. pod_prepare.sh env (pinned tar -> /opt/hm/env) and libs side by side, then code (pinned key -> $HM_WS)
#   3. /opt/hm/env/bin/python -m dancecap.cloudjob run (the job; it writes status.json every 15 s and the final status)
#   4. a trap on EXIT / ERR of steps 1-3 writes a final "failed" status unless the job wrote a final one
#   5. 20 s after the final status: the pod deletes itself (REST v2 DELETE, REST v2 terminate, runpodctl), then sleeps for
#      ever (PID 1 never exits: an exiting container would restart, and a restart would run the job again)
# Timeline: $HM/jobs/<job>/events.log (epoch seconds), the run's own log in $HM/jobs/<job>/log/pod.log at the end.
set -u
T_ENTRY=$(date +%s)
HM=${HM_ROOT:-/hmvol/hm}
WS=${HM_WS:-/workspace/HeadMovement}
OPT=${HM_OPT:-/opt/hm}
JOB=${HM_JOB:-}
JD=$HM/jobs/$JOB
RUNLOG=${HM_RUNLOG:-/tmp/cloudjob_run.log}

# Self-delete, in this order (REST v1 is retired: runpodctl alone may call it): 1. REST v2 DELETE /pods/<id>, 2. REST v2 POST
# /pods/<id>/action {"action":"terminate"}, 3. runpodctl. The pod-scoped key comes from the environment or PID 1's, and goes to
# curl on stdin (never on a command line).
hm_load_runpod_env() {
  if [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then return 0; fi
  [ -r /proc/1/environ ] || return 0
  local kv k v
  while IFS= read -r -d '' kv; do
    k=${kv%%=*}; v=${kv#*=}
    case "$k" in
      RUNPOD_API_KEY) [ -z "${RUNPOD_API_KEY:-}" ] && export RUNPOD_API_KEY="$v" ;;
      RUNPOD_POD_ID)  [ -z "${RUNPOD_POD_ID:-}" ]  && export RUNPOD_POD_ID="$v" ;;
    esac
  done < /proc/1/environ
}
hm_self_delete() {
  hm_load_runpod_env
  [ -n "${RUNPOD_POD_ID:-}" ] || return 1
  local api=https://api.runpod.io/v2
  if [ -n "${RUNPOD_API_KEY:-}" ]; then
    printf 'Authorization: Bearer %s\n' "$RUNPOD_API_KEY" | curl -fsS -m 60 -X DELETE -H @- "$api/pods/$RUNPOD_POD_ID" && return 0
    printf 'Authorization: Bearer %s\n' "$RUNPOD_API_KEY" | curl -fsS -m 60 -X POST -H @- -H 'Content-Type: application/json' \
      -d '{"action":"terminate"}' "$api/pods/$RUNPOD_POD_ID/action" && return 0
  fi
  runpodctl pod delete "$RUNPOD_POD_ID" && return 0
  runpodctl remove pod "$RUNPOD_POD_ID"
}

# 0. the hard stop: before ANY volume access
_hard=${HM_HARD_CEIL:-0}
case "$_hard" in ''|*[!0-9]*) _hard=0;; esac
if [ "$_hard" -le "$T_ENTRY" ]; then _hard=$(( T_ENTRY + 3600 )); fi
if [ "$_hard" -gt $(( T_ENTRY + 25200 )) ]; then _hard=$(( T_ENTRY + 25200 )); fi   # cap at 7 h (6 h max + 1 h slack)
( sleep $(( _hard - T_ENTRY )); while true; do hm_self_delete && break; sleep 120; done ) > /tmp/hardstop.log 2>&1 < /dev/null &
echo "[cloudjob_entry $(date -u +%T)] hard stop armed for $_hard ($(( (_hard - T_ENTRY) / 60 )) min)"

JOB_OK=0
if [[ "$JOB" =~ ^j[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$ ]]; then JOB_OK=1; fi
ev() { echo "[cloudjob_entry $(date -u +%T)] $*"; [ "$JOB_OK" = 1 ] && echo "$(date +%s) [entry] $*" >> "$JD/events.log" 2>/dev/null; return 0; }

# a final "failed" status unless the job already wrote a final one (stdlib python3: the job's env may be what failed)
write_failed() {  # write_failed <reason> <message>
  [ "$JOB_OK" = 1 ] || return 0
  python3 - "$JD/status.json" "$JOB" "$1" "$2" "$T_ENTRY" "${HM_HARD_CEIL:-}" "${RUNPOD_POD_ID:-}" <<'PY' || echo "[cloudjob_entry] could not write the failed status"
import json, os, re, sys, time
p, job, reason, msg, t0, hard, pod = sys.argv[1:8]
def scrub(s):
    s = re.sub(r"(https?://)[^/\s:@]+:[^/\s@]+@", r"\1[redacted]@", str(s))
    s = re.sub(r"(?i)(authorization:\s*bearer\s+|bearer\s+)\S+", r"\1[redacted]", s)
    s = re.sub(r"(?i)\b((?:[a-z_]*?)(?:token|secret|password|passwd|api[_-]?key|access[_-]?key)[a-z_]*\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|\S+)", r"\1[redacted]", s)
    s = re.sub(r"\b(?:rpa|rps|user|hmq|hf|sk|ghp|gho|xox[abp])_[A-Za-z0-9_\-]{8,}", "[redacted]", s)
    return s
try:
    cur = json.load(open(p))
except Exception:
    cur = {}
if cur.get("state") in ("done", "failed", "cancelled"):
    sys.exit(0)
now = int(time.time())
started = int(cur.get("started") or int(t0))
price = cur.get("price_hr")
smsg = scrub(" ".join(msg.split()))[:300] or reason
d = {"schema": "dancecap.cloudjob.status/1", "job_id": job, "state": "failed", "reason": reason,
     "message": smsg, "step": cur.get("step"), "steps": cur.get("steps") or [],
     "progress": cur.get("progress") or 0.0, "eta_s": None, "pod_id": cur.get("pod_id") or (pod or None),
     "gpu": cur.get("gpu"), "gpu_count": cur.get("gpu_count"), "price_hr": price, "started": started,
     "heartbeat": max(now, int(cur.get("heartbeat") or 0) + 1),
     "hard_ceil": cur.get("hard_ceil") or (int(hard) if hard.isdigit() else None),
     "cost_usd": round(float(price or 0) * (now - started) / 3600.0, 4),
     "log_tail": (list(cur.get("log_tail") or []) + ["[cloudjob_entry] failed: " + smsg[:200]])[-60:],
     "result": None}
os.makedirs(os.path.dirname(p), exist_ok=True)
tmp = p + ".tmp%d" % os.getpid()
with open(tmp, "w") as f:
    json.dump(d, f, indent=1)
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError:
        pass
os.replace(tmp, p)
PY
}

run_job() {
  REASON=internal; MSG="the pod script ended early"
  trap 'write_failed "$REASON" "$MSG (line $LINENO)"' EXIT
  trap 'MSG="the pod script failed at line $LINENO"' ERR
  [ "$JOB_OK" = 1 ] || { REASON=inputs; MSG="HM_JOB is missing or not a job id"; echo "$MSG"; exit 3; }
  mkdir -p "$JD/log" "$OPT" || { REASON=prepare; MSG="cannot create $JD/log"; exit 3; }
  ev "entry: pod ${RUNPOD_POD_ID:-?} gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) x$(nvidia-smi -L 2>/dev/null | wc -l)"
  # 1. pins: spec.json -> deploys/<deploy_id>.json
  local pins
  pins=$(python3 - "$JD/spec.json" "$HM" <<'PY'
import json, re, sys
spec_p, hm = sys.argv[1:3]
spec = json.load(open(spec_p))
dep = spec["deploy_id"]
if not isinstance(dep, str) or not re.match(r"^d\d{8}-\d{6}\Z", dep):
    raise SystemExit("bad deploy id")
rec = json.load(open(f"{hm}/cloudjob/deploys/{dep}.json"))
ck = rec.get("code_key")
if not isinstance(ck, str) or ck != spec.get("code_key") or ".." in ck or not re.match(r"^[A-Za-z0-9_.-]{4,64}\Z", ck):
    raise SystemExit("the spec's code_key is not its deploy's or invalid")
key = rec["env"]["main"]["key"]
sha = rec["env"]["main"]["sha256"]
if not isinstance(key, str) or ".." in key or not re.match(r"^hm/env/[A-Za-z0-9_.-]+\.tar\Z", key):
    raise SystemExit("bad main env key")
if not isinstance(sha, str) or not re.match(r"^[0-9a-f]{64}\Z", sha):
    raise SystemExit("bad main env sha256")
print(ck, key[7:], sha)
PY
) || { REASON=prepare; MSG="the job's spec or deploy record is missing or does not match"; exit 4; }
  read -r CODE_KEY ENV_TAR ENV_SHA <<< "$pins"
  ev "pins: code $CODE_KEY env $ENV_TAR"
  # 2. env + libs side by side, then code (pinned; the local disk, never the volume)
  HM_ROOT=$HM HM_WS=$WS HM_ENV_LOCAL=$OPT/env HM_ENV_TAR=$ENV_TAR HM_ENV_SHA=$ENV_SHA \
    bash "$HM/bin/pod_prepare.sh" env > "$OPT/prepare_env.log" 2>&1 & local p_env=$!
  HM_ROOT=$HM bash "$HM/bin/pod_prepare.sh" libs > "$OPT/prepare_libs.log" 2>&1 & local p_libs=$!
  HM_ROOT=$HM HM_WS=$WS HM_CODE_KEY=$CODE_KEY bash "$HM/bin/pod_prepare.sh" code > "$OPT/prepare_code.log" 2>&1; local rc_code=$?
  wait $p_env; local rc_env=$?
  wait $p_libs; local rc_libs=$?
  ev "prepared env rc=$rc_env code rc=$rc_code libs rc=$rc_libs"
  cat "$OPT"/prepare_*.log >> "$RUNLOG" 2>/dev/null
  if [ "$rc_env" != 0 ] || [ "$rc_code" != 0 ] || [ ! -x "$OPT/env/bin/python" ]; then
    REASON=prepare; MSG="the pinned env / code did not unpack (env rc $rc_env, code rc $rc_code)"; exit 5
  fi
  # 3. the job (RUNPOD_API_KEY stripped from the ML subprocess tree; only PID 1 keeps it for hm_self_delete)
  cd "$WS/dancecap" || { REASON=prepare; MSG="no $WS/dancecap"; exit 5; }
  export PATH="$OPT/env/bin:$PATH" PYTHONPATH="$WS/dancecap" DANCECAP_POD=1 DANCECAP_INPOD=1 DANCECAP_SNAPSHOTS=0 \
         PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 MPLBACKEND=Agg HM_ROOT="$HM" HM_WS="$WS" HM_JOB="$JOB"
  ev "job start"
  env -u RUNPOD_API_KEY "$OPT/env/bin/python" -u -m dancecap.cloudjob run >> "$RUNLOG" 2>&1
  local rc=$?
  ev "job exit rc=$rc"
  REASON=internal; MSG="the job process exited with rc $rc without a final status"
  exit "$rc"
}

( run_job )
RC=$?
ev "final status written (rc $RC); the pod deletes itself in 20 s"
if [ "$JOB_OK" = 1 ] && [ -f "$RUNLOG" ]; then
  python3 - "$RUNLOG" "$JD/log/pod.log" <<'PY' 2>/dev/null
import os, re, sys
src, dst = sys.argv[1:3]
def scrub(s):
    s = re.sub(r"(https?://)[^/\s:@]+:[^/\s@]+@", r"\1[redacted]@", s)
    s = re.sub(r"(?i)(authorization:\s*bearer\s+|bearer\s+)\S+", r"\1[redacted]", s)
    s = re.sub(r"(?i)\b((?:[a-z_]*?)(?:token|secret|password|passwd|api[_-]?key|access[_-]?key)[a-z_]*\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|\S+)", r"\1[redacted]", s)
    s = re.sub(r"\b(?:rpa|rps|user|hmq|hf|sk|ghp|gho|xox[abp])_[A-Za-z0-9_\-]{8,}", "[redacted]", s)
    return s
tmp = dst + f".tmp.{os.getpid()}"
with open(src, "r", encoding="utf-8", errors="replace") as fi, open(tmp, "w", encoding="utf-8", newline="\n") as fo:
    for ln in fi:
        fo.write(scrub(ln))
os.replace(tmp, dst)
PY
fi
sleep 20
ev "self-delete"
if [ "${HM_ENTRY_TEST_EXIT:-0}" = 1 ]; then
  hm_self_delete || { ev "self-delete failed; the hard stop and the phone's watchdog remain"; sleep 60; hm_self_delete; }
  exit 0
fi
while true; do
  hm_self_delete && break
  ev "self-delete failed; retrying in 60 s (hard stop and phone watchdog remain)"
  sleep 60
done
# never exit PID 1 (an exit restarts the container and would run the job again)
while true; do sleep 3600; done
