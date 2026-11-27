#!/usr/bin/env bash
# Container main process of a farm pod (FARM.md section 5/6): pods.create() passes it as the docker command, so a pod is
# useful the moment the container is up, with or without the local watcher:
#
#   1. Runpod's own /start.sh in the background (sshd with the account's keys)
#   2. kill switch (hm_killswitch.sh) armed from HM_KILL_AT / HM_HARD_CEIL, deadline file on the volume
#   3. pod_prepare.sh: venv tar (env/CURRENT) -> /opt/hm/env, code bundle (code/CURRENT) -> /opt/hm/ws, cached system .debs,
#      links (models/weights/scratch)  -- the volume is a network FS, so big tars in, never thousands of small files
#   4. the worker (dancecap.farm.worker): claims jobs from queue/, exits when the queue is empty for HM_IDLE_MIN minutes
#   5. after the worker exits: the deadline is pulled in to now + HM_POST_GRACE_MIN (the local watcher normally deletes the
#      pod first, after pulling; the grace only guards against a dead watcher) and the container stays up for ssh
#
# Environment (set by pods.create): HM_ROOT (/workspace/hm), HM_AUTOSTART (1), HM_KINDS, HM_MAX_JOBS, HM_IDLE_MIN,
# HM_POST_GRACE_MIN, HM_KILL_AT, HM_HARD_CEIL, HM_POD_NAME, HM_PRICE_HR. HM_AUTOSTART=0: kill switch + ssh only (gateway).
# Timeline of one start is written to $HM/pods/<id>/events.log (epoch seconds): entry, prepared, worker, first job.
set -u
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
HM=${HM_ROOT:-/workspace/hm}
ID=${RUNPOD_POD_ID:-local}
PD=$HM/pods/$ID
T_ENTRY=$(date +%s)

# 0. FIRST, before anything touches the volume: a self-contained hard stop from HM_HARD_CEIL (set by pods.create). The volume-based switch
#    below can be extended but never past this ceiling; this one needs nothing but the container's own RUNPOD_* variables, curl and runpodctl, so
#    a missing / truncated bin/hm_killswitch.sh or a hung volume read cannot leave a pod billing for ever (review 2026-10-08).
_hard=${HM_HARD_CEIL:-0}
case "$_hard" in ''|*[!0-9]*) _hard=0;; esac
if [ "$_hard" -le "$T_ENTRY" ]; then _hard=$(( T_ENTRY + 14400 )); fi   # unset or already past: 4 h from entry, never "no limit"
if [ "$_hard" -gt $(( T_ENTRY + 28800 )) ]; then _hard=$(( T_ENTRY + 28800 )); fi
( sleep $(( _hard - T_ENTRY + 30 )); while true; do hm_self_delete && break; sleep 120; done ) > /tmp/hardstop.log 2>&1 < /dev/null &

mkdir -p "$PD" 2>/dev/null
ev() { echo "$(date +%s) $*" >> "$PD/events.log"; echo "[entry $(date -u +%T)] $*"; }

( /start.sh > /tmp/start_sh.log 2>&1 & )
ev "entry container up pod=$ID name=${HM_POD_NAME:-} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"

[ -z "${HM_KILL_AT:-}" ] && HM_KILL_AT=$(( T_ENTRY + 3600 ))
export HM_KILL_AT
[ -s "$PD/kill_at" ] || echo "$HM_KILL_AT" > "$PD/kill_at"
if [ -x "$HM/bin/hm_killswitch.sh" ]; then
  # supervised: if the switch dies (OOM kill, a crash) it is started again; the hard stop above is the floor under it
  ( while true; do "$HM/bin/hm_killswitch.sh" "$PD/kill_at" "${HM_HARD_CEIL:-0}" >> "$PD/killswitch.log" 2>&1 < /dev/null; sleep 5; done ) &
else
  # no volume script: the creation-time deadline (HM_KILL_AT, +100 min) as an inline timer, on top of the hard stop
  ev "WARNING: $HM/bin/hm_killswitch.sh missing; inline deadline $HM_KILL_AT only"
  ( sleep $(( HM_KILL_AT - T_ENTRY + 30 )); hm_self_delete ) > /tmp/killswitch_inline.log 2>&1 < /dev/null &
fi

if [ "${HM_AUTOSTART:-1}" != "1" ]; then
  ev "gateway mode (HM_AUTOSTART=${HM_AUTOSTART:-}): no worker"
else
  export HM_ROOT="$HM"
  # env (8 GB tar unpack, ~20 s) and libs (cached .debs, 10-60 s) in parallel, then code + links; `wait` names the PIDs
  # (a bare `wait` would block forever on the kill switch loop, also a child of this shell)
  bash "$HM/bin/pod_prepare.sh" env >> "$PD/prepare.log" 2>&1 & P_ENV=$!
  bash "$HM/bin/pod_prepare.sh" libs >> "$PD/prepare.log" 2>&1 & P_LIBS=$!
  bash "$HM/bin/pod_prepare.sh" code links >> "$PD/prepare.log" 2>&1
  wait $P_ENV; rc_env=$?
  wait $P_LIBS; rc_libs=$?
  ev "prepared env rc=$rc_env libs rc=$rc_libs (env/code/libs/links)"
  WS=${HM_WS:-/opt/hm/ws}
  export PATH="/opt/hm/env/bin:$PATH" PYTHONPATH="$WS/dancecap" DANCECAP_POD=1 PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 \
         TORCH_HOME="$HM/weights/torch_home" HF_HOME="$HM/weights/hf" MPLBACKEND=Agg HM_ROOT="$HM"
  if [ -x /opt/hm/env/bin/python ] && [ -d "$WS/dancecap/dancecap/farm" ]; then
    cd "$WS/dancecap" || exit 1
    ev "worker start kinds=${HM_KINDS:-all} idle=${HM_IDLE_MIN:-5}"
    python -u -m dancecap.farm.worker --volume "$HM" ${HM_KINDS:+--kinds "$HM_KINDS"} \
        ${HM_MAX_JOBS:+--max-jobs "$HM_MAX_JOBS"} --idle-exit-min "${HM_IDLE_MIN:-5}" --pod-id "$ID" \
        >> "$PD/worker.log" 2>&1
    rc=$?
    ev "worker exit rc=$rc"
    echo "$rc" > "$PD/worker_exit"
    grace=$(( $(date +%s) + ${HM_POST_GRACE_MIN:-15} * 60 ))
    cur=$(cat "$PD/kill_at" 2>/dev/null | tr -dc '0-9'); cur=${cur:-$HM_KILL_AT}
    if [ "$grace" -lt "$cur" ]; then echo "$grace" > "$PD/kill_at"; ev "deadline pulled in to $grace (post-worker grace)"; fi
  else
    ev "NO WORKER: env=$([ -x /opt/hm/env/bin/python ] && echo yes || echo no) code=$([ -d "$WS/dancecap/dancecap/farm" ] && echo yes || echo no) (see prepare.log)"
  fi
fi
# keep the container alive for ssh / pulls until the kill switch or the watcher deletes the pod
while true; do sleep 60; done
