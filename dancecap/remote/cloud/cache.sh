#!/usr/bin/env bash
# Persistent cache helpers for cloud jobs (dancecap/cloud/cache.py), the same on Runpod and Colab. Source it:
#   . cache.sh
#   hm_cache_get env/e5-sam31.tar /tmp/env.tar && tar -xf /tmp/env.tar -C /   # 0 = restored, 1 = not cached
#   ... build the venv ...
#   tar -cf /tmp/env.tar -C / opt/e5/venv && hm_cache_put /tmp/env.tar env/e5-sam31.tar
# Backends (exported by the session):
#   HM_CACHE_MODE=dir     HM_CACHE_DIR=/hmvol/hm/cache            (Runpod network volume hm-farm, EU-RO-1)
#   HM_CACHE_MODE=rclone  HM_CACHE_REMOTE=hmdrive:hm-farm/cache   (Google Drive; rclone.conf placed by the session, 0600)
#   HM_CACHE_MODE=none    (a plain pod: every get misses, every put is a no-op)
# Writes go to <key>.part.<writer> first and are renamed, so a killed upload never leaves a truncated cache entry.

hm_cache_get() {  # key dest
  local key=$1 dest=$2
  mkdir -p "$(dirname "$dest")"
  case "${HM_CACHE_MODE:-none}" in
    dir)    [ -f "$HM_CACHE_DIR/$key" ] && cp "$HM_CACHE_DIR/$key" "$dest" ;;
    rclone) rclone lsf "$HM_CACHE_REMOTE/$key" 2>/dev/null | grep -q . &&
              rclone copyto --transfers 8 --drive-chunk-size 128M "$HM_CACHE_REMOTE/$key" "$dest" ;;
    *)      return 1 ;;
  esac
}

hm_cache_put() {  # src key
  # a per-writer temp name: two pods on one volume never write into the same .part (the last complete rename wins)
  local src=$1 key=$2 part="part.${RUNPOD_POD_ID:-$(hostname)}.$$"
  case "${HM_CACHE_MODE:-none}" in
    dir)    mkdir -p "$(dirname "$HM_CACHE_DIR/$key")" && cp "$src" "$HM_CACHE_DIR/$key.$part" &&
              mv -f "$HM_CACHE_DIR/$key.$part" "$HM_CACHE_DIR/$key" || { rm -f "$HM_CACHE_DIR/$key.$part"; return 1; } ;;
    rclone) rclone copyto --drive-chunk-size 128M "$src" "$HM_CACHE_REMOTE/$key.$part" &&
              rclone moveto "$HM_CACHE_REMOTE/$key.$part" "$HM_CACHE_REMOTE/$key" ;;
    *)      return 0 ;;
  esac
}

hm_cache_has() {  # key
  case "${HM_CACHE_MODE:-none}" in
    dir)    [ -f "$HM_CACHE_DIR/$1" ] ;;
    rclone) rclone lsf "$HM_CACHE_REMOTE/$1" 2>/dev/null | grep -q . ;;
    *)      return 1 ;;
  esac
}
