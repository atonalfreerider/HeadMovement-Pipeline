#!/usr/bin/env bash
# On-pod dead-man switch (farm): deletes THIS pod when the deadline in <deadline_file> (epoch seconds) has passed.
#
#   hm_killswitch.sh <deadline_file> [hard_ceiling_epoch]
#
# * The deadline file lives on the network volume (/workspace/hm/pods/<pod id>/kill_at), so the local side can extend
#   it over ssh while a pod is healthy; it can never be extended past the hard ceiling (given at creation).
# * A missing or unreadable file falls back to HM_KILL_AT (the creation-time deadline), never to "now": a flaky
#   volume read must not kill a working pod.
# * Runpod injects a pod-scoped RUNPOD_API_KEY and runpodctl into the container; when this runs from an ssh session
#   the variables are taken from PID 1.
set -u
DL=${1:?deadline file}
HARD=${2:-${HM_HARD_CEIL:-0}}
case "$HARD" in ''|*[!0-9]*) HARD=0;; esac
INIT=${HM_KILL_AT:-0}
case "$INIT" in ''|*[!0-9]*) INIT=0;; esac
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
hm_load_runpod_env
log() { echo "[killswitch $(date -u +%T)] $*"; }
# Self-delete, in this order (REST v1 is retired: runpodctl alone may call it): 1. REST v2 DELETE /pods/<id>, 2. REST v2 POST
# /pods/<id>/action {"action":"terminate"}, 3. runpodctl. The pod-scoped key comes from the environment or PID 1's, and goes to
# curl on stdin (never on a command line).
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

log "armed: pod=${RUNPOD_POD_ID:-?} file=$DL init=$INIT hard=$HARD"
# the deadline is read with a timeout (a hung network-volume read must not freeze the guard) and the last good value is kept locally: a
# read that fails or returns nothing uses it, then the creation-time deadline - never "now"
MIRROR=/tmp/hm_kill_at.mirror
while true; do
  now=$(date +%s)
  dl=$(timeout 8 cat "$DL" 2>/dev/null | tr -dc '0-9')
  if [ -n "$dl" ]; then echo "$dl" > "$MIRROR" 2>/dev/null; else dl=$(cat "$MIRROR" 2>/dev/null | tr -dc '0-9'); fi
  [ -z "$dl" ] && dl=$INIT
  [ -z "$dl" ] && dl=0
  if [ "$HARD" -gt 0 ] && [ "$dl" -gt "$HARD" ]; then dl=$HARD; fi
  if [ "$dl" -gt 0 ] && [ "$now" -ge "$dl" ]; then
    log "deadline $dl reached: deleting pod ${RUNPOD_POD_ID:-?}"
    hm_self_delete
    sleep 120
  fi
  sleep 20
done
