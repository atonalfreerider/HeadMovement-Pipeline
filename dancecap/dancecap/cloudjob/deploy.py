"""`python -m dancecap.cloudjob deploy`: put what a phone cloud job needs onto the hm-farm volume (PC, once per release;
docs/PHONE_CLOUD_JOBS.md 3.1). It is a release step, not job execution.

    python -m dancecap.cloudjob deploy --dry-run           the plan: code key, tar names, pods, worst-case cost (no API call)
    python -m dancecap.cloudjob deploy [--max-usd 4]       build what is missing, write deploys/<id>.json, then CURRENT.json
    python -m dancecap.cloudjob deploy --check             read everything back (CURRENT.json, the deploy record, every tar's
                                                           .sha256 against the bytes on the volume, the pod scripts)

What it writes (keys under the volume's hm/):
    code/<key>.tar.gz (+ .json), bin/{cloudjob_entry.sh, pod_prepare.sh, hm_killswitch.sh, ...}   farm.volume.sync_code
    env/cloudjob-main-<r>.tar      /opt/hm/env: hm_env.sh with the mono route's features (mamma dancers cameras ma2d detect
                                   analysis audio + gsplat for the Quest distill) + the mono route's per-session pip setups
                                   (MoGe-2, ultralytics, rtmlib / onnxruntime-gpu: their sha1 in env/.cloudjob_setups, so the
                                   in-pod runner skips exactly those)
    env/cloudjob-sam3d-<r>.tar     /workspace/s3db_cand without its checkpoint (remote/cand_sam3d_body/install.sh, uv python
                                   inside the folder)
    env/cloudjob-lhmpp-<r>.tar     /workspace/lhmpp_cand without its weights (remote/cand_lhmpp/install.sh, CUDA extensions
                                   for sm 8.6 / 8.9 / 9.0)
    weights/cloudjob-main-<r>.tar  hf/ (MoGe-2), torch_home/, rtmlib/ (RTMW-x onnx), yolo/ (YOLO11 seg + pose), sam2/ (2.1 large)
    weights/cloudjob-sam3d-<r>.tar ckpt/ (SAM 3D Body, gated: the Hugging Face key is read on THIS PC from its key file and sent
                                   to the build pod over ssh stdin into a 0600 file that the build removes; never in pod env,
                                   argv or a log)
    weights/cloudjob-lhmpp-<r>.tar LHM-plusplus/pretrained_models/
    each tar with a .sha256 sidecar; written under a per-writer temp name and renamed without clobbering; a tar whose sidecar
    is missing or wrong is dropped and rebuilt (the remote/sam_env/install.sh rules)
    cloudjob/deploys/<deploy_id>.json   the full record (CURRENT's fields + weights + code info + setups)
    cloudjob/CURRENT.json               LAST: the pointer the phone reads (schema dancecap.cloudjob.deploy/1)
<r> = a recipe key: the first 12 hex of a hash over the scripts and pins that make the tar, so a release that changes only
code reuses every tar. Pods: a small CPU gateway for the volume (farm.launch.volume_link) and, when a tar is missing, one GPU
pod (RTX 4090 first) for the builds; both are deleted at the end and the deletion is verified against the pod list. Their
spend goes into the ledger (work/runpod/ledger.json) like every pod's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
import time
from pathlib import Path

from ..take import PACKAGE_ROOT
from . import schema as S

IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
MAIN_FEATURES = ("mamma", "dancers", "cameras", "ma2d", "detect", "analysis", "audio", "gsplat", "check")
BUILD_GPUS = ("NVIDIA GeForce RTX 4090", "NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA RTX A6000")
LHMPP_ARCHS = "8.6;8.9;9.0"
BUILD_MIN = {"main": 35, "weights_main": 6, "sam3d": 12, "lhmpp": 25}    # minutes on a 4090 (sam3d 4.4, lhmpp 2-9 measured)
GATEWAY_MIN = 25
DEFAULT_PRICE = {"gpu": 0.89, "cpu_gw": 0.07}
HF_KEY_FILES = (Path.home() / ".secrets" / "api-keys" / "sam3d-body-key-hf.txt",
                Path.home() / "Desktop" / "sam3d-body-key-hf.txt")
YOLO_FILES = ("yolo11x-seg.pt", "yolo11x-pose.pt")
RTMW_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
MOGE_MODEL = "Ruicheng/moge-2-vitl-normal"


def log(msg: str) -> None:
    print(f"[cloudjob deploy {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ recipes (pure)

def _sha_file(p: Path) -> str:
    try:
        return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    except OSError:
        return "missing"


def mono_setups() -> list[str]:
    """The mono route's per-session pip setups, exactly as its jobs carry them (inpod skips them by sha1)."""
    from ..pipeline import mono_route as M
    return [M.CONSTRAINTS, M.ULTRALYTICS, M.MOGE, M.RTMW]


def sam3d_env() -> dict:
    """The pins SAM 3D Body's install.sh reads (the job's env, jl_sam3db.job)."""
    return {"S3DB_ROOT": "/workspace/s3db_cand", "S3DB_COMMIT": "b5c765a0d89d789985e186d396315e7590887b94",
            "S3DB_HF_REPO": "facebook/sam-3d-body-dinov3", "S3DB_HF_REV": "11aaa346c7204874a1cbafe3d39a979080b2c55a",
            "DINOV3_COMMIT": "5aa7e93ab42ae3526291f6b4e3fcd22637e03326", "MHR_COMMIT": "877cba5ee61a5f77d1457bf4de93a66695132bd9",
            "MHR_ASSETS_RELEASE": "v1.0.1", "TORCH_HOME": "/workspace/s3db_cand/torch_home",
            "HF_HOME": "/workspace/s3db_cand/hf_home", "UV_PYTHON_INSTALL_DIR": "/workspace/s3db_cand/uv_python"}


def lhmpp_env() -> dict:
    from ..mono4d import lhmpp_generic as LG
    return {**LG.POD_ENV, "LHMPP_ARCH_LIST": LHMPP_ARCHS}


def recipes() -> dict[str, str]:
    """name -> 12 hex: what makes each tar (scripts, pins, features)."""
    rem = PACKAGE_ROOT / "remote"
    boot = PACKAGE_ROOT / "dancecap" / "farm" / "bootstrap"

    def key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]
    main = key("main/1", MAIN_FEATURES, mono_setups(), _sha_file(boot / "hm_env.sh"), _sha_file(rem / "bootstrap.sh"))
    from ..front_pod import SAM2_SHA256
    from ..front_full import YOLO
    return {
        "main": main,
        "weights_main": key("weights/1", MOGE_MODEL, RTMW_URL, SAM2_SHA256, {n: YOLO[n][1] for n in YOLO_FILES}, mono_setups()),
        "sam3d": key("sam3d/1", sam3d_env(), _sha_file(rem / "cand_sam3d_body" / "install.sh")),
        "lhmpp": key("lhmpp/1", lhmpp_env(), _sha_file(rem / "cand_lhmpp" / "install.sh")),
    }


def tar_keys(rk: dict[str, str] | None = None) -> dict:
    rk = rk or recipes()
    return {"env": {"main": f"hm/env/cloudjob-main-{rk['main']}.tar", "sam3d": f"hm/env/cloudjob-sam3d-{rk['sam3d']}.tar",
                    "lhmpp": f"hm/env/cloudjob-lhmpp-{rk['lhmpp']}.tar"},
            "weights": {"main": f"hm/weights/cloudjob-main-{rk['weights_main']}.tar",
                        "sam3d": f"hm/weights/cloudjob-sam3d-{rk['sam3d']}.tar",
                        "lhmpp": f"hm/weights/cloudjob-lhmpp-{rk['lhmpp']}.tar"}}


def deploy_id(now: float | None = None) -> str:
    return "d" + time.strftime("%Y%m%d-%H%M%S", time.gmtime(now if now is not None else time.time()))


def plan(code_key: str | None = None, missing: dict | None = None, price_gpu: float | None = None,
         max_usd: float = 4.0, now: float | None = None) -> dict:
    """What a deploy would do. missing: {"env": [names], "weights": [names]} on the volume (None = assume all missing: the
    worst case, what --dry-run shows)."""
    keys = tar_keys()
    if missing is None:
        missing = {"env": list(S.ENV_NAMES), "weights": list(S.ENV_NAMES)}
    builds = sorted(set(missing.get("env", [])) | set(missing.get("weights", [])))
    minutes = sum(BUILD_MIN[n] for n in builds if n in BUILD_MIN)
    if "main" in missing.get("weights", []):
        minutes += BUILD_MIN["weights_main"]
    minutes = minutes + 10 if builds else 0          # pod start, code unpack, packing
    pg = float(price_gpu or DEFAULT_PRICE["gpu"])
    gpu_cost = pg * minutes / 60.0
    gw_cost = DEFAULT_PRICE["cpu_gw"] * GATEWAY_MIN / 60.0
    hard_min = min(180.0, max(0.0, (max_usd - gw_cost) / pg * 60.0)) if builds else 0.0
    return {"deploy_id": deploy_id(now), "code_key": code_key, "keys": keys, "missing": missing, "builds": builds,
            "pods": (["gateway (CPU, ~%d min)" % GATEWAY_MIN] + ([f"build GPU pod ({BUILD_GPUS[0]} first), ~{minutes} min, "
                                                                f"hard stop {hard_min:.0f} min"] if builds else [])),
            "estimate_usd": round(gw_cost + gpu_cost, 2), "worst_case_usd": round(gw_cost + pg * hard_min / 60.0, 2),
            "max_usd": max_usd, "build_minutes": minutes, "gpu_hard_minutes": round(hard_min),
            "fits": builds == [] or hard_min >= minutes * 1.2}


def deploy_record(did: str, code: dict, env_shas: dict, weight_shas: dict, prices: dict | None = None,
                  now: float | None = None) -> tuple[dict, dict]:
    """(CURRENT.json, deploys/<id>.json). env_shas / weight_shas: name -> sha256 of the tar on the volume."""
    keys = tar_keys()
    env = {n: {"key": keys["env"][n], "sha256": env_shas[n]} for n in S.ENV_NAMES}
    cur = S.deploy_doc(did, int(now if now is not None else time.time()), code["key"], IMAGE, env, prices)
    S.check_deploy(cur)
    from .inpod import setup_sha
    rec = {**cur, "weights": {n: {"key": keys["weights"][n], "sha256": weight_shas[n]} for n in S.ENV_NAMES},
           "code": {k: code.get(k) for k in ("key", "git_sha", "dirty", "mamma_sha", "n_files", "bytes", "bundle_sha256")},
           "setups": [{"sha1": setup_sha(c), "cmd": c} for c in mono_setups()], "recipes": recipes()}
    return cur, rec


# ------------------------------------------------------------------------------------------------ the build pod's script

BUILD_SH = r'''#!/usr/bin/env bash
# cloudjob deploy: build the missing tars on this GPU pod (the volume at $HM). Status line in /opt/hm/build.status.
set -uo pipefail
HM=${HM_ROOT:-/hmvol/hm}; OPT=/opt/hm; WS=/opt/hm/ws
mkdir -p "$OPT"
trap 'rm -f /tmp/hm_hf_token' EXIT
st() { echo "$*" > "$OPT/build.status"; echo "[build $(date -u +%T)] $*"; }
good() {  # good <key under hm/>: the tar and a matching sidecar exist; a bad pair is dropped (rebuilt)
  local f="$HM/$1"
  if [ -f "$f" ] && [ -f "$f.sha256" ] && [ "$(cut -d' ' -f1 < "$f.sha256")" = "$(sha256sum "$f" | cut -d' ' -f1)" ]; then return 0; fi
  [ -e "$f" ] || [ -e "$f.sha256" ] && { echo "[build] dropping bad $1"; rm -f "$f" "$f.sha256"; }
  return 1
}
put_tar() {  # put_tar <key under hm/> <tar args...>: per-writer temp, sha256 sidecar, no-clobber rename
  local rel=$1; shift
  local dst="$HM/$rel" tmp="$HM/$rel.part.$$"
  mkdir -p "$(dirname "$dst")"
  tar -cf "$tmp" "$@" || { rm -f "$tmp"; return 1; }
  local sha; sha=$(sha256sum "$tmp" | cut -d' ' -f1)
  if good "$rel"; then rm -f "$tmp"; echo "BUILT $rel $(cut -d' ' -f1 < "$dst.sha256")"; return 0; fi   # another writer won
  echo "$sha  $(basename "$dst")" > "$dst.sha256.part.$$"
  mv -n "$tmp" "$dst"; rm -f "$tmp"
  [ "$(sha256sum "$dst" | cut -d' ' -f1)" = "$sha" ] || { echo "[build] $rel changed under us"; rm -f "$dst.sha256.part.$$"; return 1; }
  mv -f "$dst.sha256.part.$$" "$dst.sha256"
  echo "BUILT $rel $sha"
}
rc=0
st "code"
HM_ROOT=$HM HM_WS=$WS HM_CODE_KEY=$CODE_KEY bash "$HM/bin/pod_prepare.sh" code libs || { st "FAILED code"; exit 2; }
cd "$WS/dancecap" || exit 2
if [ "$NEED_ENV_MAIN" = 1 ] && ! good "$KEY_ENV_MAIN"; then
  st "env main"
  rc_main=0
  HM=$HM HM_WS=$WS HM_ENV_LOCAL=$OPT/env HM_NO_PACK=1 bash "$HM/bin/hm_env.sh" $MAIN_FEATURES || { echo "[build] hm_env.sh rc=$?"; rc_main=1; }
  : > "$OPT/env/.cloudjob_setups"
  while IFS=$'\t' read -r sha cmd; do
    [ -z "$sha" ] && continue
    ( export PATH="$OPT/env/bin:$PATH"; bash -c "$cmd" ) && echo "$sha ok" >> "$OPT/env/.cloudjob_setups" || { echo "[build] setup $sha failed"; rc_main=1; }
  done < "$OPT/setups.tsv"
  [ $rc_main = 0 ] && put_tar "$KEY_ENV_MAIN" -C "$OPT" env || { st "FAILED env main"; rc=1; }
fi
if [ "$NEED_W_MAIN" = 1 ] && ! good "$KEY_W_MAIN"; then
  st "weights main"
  rc_wmain=0
  [ -x "$OPT/env/bin/python" ] || tar -xf "$HM/$KEY_ENV_MAIN" -C "$OPT" || { st "FAILED no main env for the weights"; exit 3; }
  W=$OPT/weights; mkdir -p "$W/hf" "$W/torch_home" "$W/yolo" "$W/sam2" "$OPT/wtmp"
  PY=$OPT/env/bin/python
  HF_HOME=$W/hf "$PY" -c "from moge.model.v2 import MoGeModel; MoGeModel.from_pretrained('$MOGE_MODEL'); print('[build] MoGe-2 cached')" || rc_wmain=1
  while read -r name sha; do
    [ -z "$name" ] && continue
    curl -fsSL --retry 5 -o "$W/yolo/$name" "https://github.com/ultralytics/assets/releases/download/v8.3.0/$name" || rc_wmain=1
    [ "$(sha256sum "$W/yolo/$name" | cut -d' ' -f1)" = "$sha" ] || { echo "[build] $name sha256 differs"; rc_wmain=1; }
  done < "$OPT/yolo.txt"
  HOME=$OPT/wtmp TORCH_HOME=$W/torch_home "$PY" -c "import torch; from rtmlib import RTMPose; RTMPose('$RTMW_URL', model_input_size=(288, 384), backend='onnxruntime', device='cpu'); print('[build] RTMW cached')" || rc_wmain=1
  [ -d "$OPT/wtmp/.cache/rtmlib" ] && { rm -rf "$W/rtmlib"; mv "$OPT/wtmp/.cache/rtmlib" "$W/rtmlib"; }
  ( PATH=$OPT/env/bin:$PATH python -m dancecap.front_pod fetch-sam2 ) && mv -f "$WS/mamma/data/weights/sam2/sam2.1_hiera_large.pt" "$W/sam2/" || rc_wmain=1
  [ $rc_wmain = 0 ] && put_tar "$KEY_W_MAIN" -C "$W" . || { st "FAILED weights main"; rc=1; }
fi
if { [ "$NEED_ENV_SAM3D" = 1 ] && ! good "$KEY_ENV_SAM3D"; } || { [ "$NEED_W_SAM3D" = 1 ] && ! good "$KEY_W_SAM3D"; }; then
  st "sam3d"
  rc_s3d=0
  set -a; . "$OPT/sam3d.env"; set +a
  if [ -s /tmp/hm_hf_token ]; then
    ( HF_TOKEN=$(cat /tmp/hm_hf_token) bash remote/cand_sam3d_body/install.sh ) || { st "FAILED sam3d install"; rc_s3d=1; }
  else
    echo "[build] no Hugging Face key file was sent: SAM 3D Body cannot be cached"; rc_s3d=1
  fi
  rm -f /tmp/hm_hf_token
  if [ $rc_s3d = 0 ] && [ -x /workspace/s3db_cand/venv/bin/python ]; then
    good "$KEY_ENV_SAM3D" || put_tar "$KEY_ENV_SAM3D" -C /workspace/s3db_cand --exclude=./ckpt --exclude=./uv-cache . || rc_s3d=1
    good "$KEY_W_SAM3D" || put_tar "$KEY_W_SAM3D" -C /workspace/s3db_cand ./ckpt || rc_s3d=1
  fi
  [ $rc_s3d = 0 ] || rc=1
fi
rm -f /tmp/hm_hf_token
if { [ "$NEED_ENV_LHMPP" = 1 ] && ! good "$KEY_ENV_LHMPP"; } || { [ "$NEED_W_LHMPP" = 1 ] && ! good "$KEY_W_LHMPP"; }; then
  st "lhmpp"
  rc_lhm=0
  set -a; . "$OPT/lhmpp.env"; set +a
  bash remote/cand_lhmpp/install.sh || { st "FAILED lhmpp install"; rc_lhm=1; }
  if [ $rc_lhm = 0 ] && [ -x /workspace/lhmpp_cand/venv/bin/python ]; then
    good "$KEY_ENV_LHMPP" || put_tar "$KEY_ENV_LHMPP" -C /workspace/lhmpp_cand --exclude=./uv_cache --exclude=./dgr \
      --exclude=./LHM-plusplus/pretrained_models . || rc_lhm=1
    good "$KEY_W_LHMPP" || put_tar "$KEY_W_LHMPP" -C /workspace/lhmpp_cand ./LHM-plusplus/pretrained_models || rc_lhm=1
  fi
  [ $rc_lhm = 0 ] || rc=1
fi
st "BUILD_DONE rc=$rc"
exit $rc
'''


def build_inputs(keys: dict, missing: dict, code_key: str) -> dict:
    """The files the build script reads (sent next to it) and its environment."""
    from ..front_full import YOLO
    from .inpod import setup_sha
    rel = lambda k: k.removeprefix("hm/")   # noqa: E731
    env = {"HM_ROOT": "/hmvol/hm", "CODE_KEY": code_key, "MAIN_FEATURES": " ".join(MAIN_FEATURES), "MOGE_MODEL": MOGE_MODEL, "RTMW_URL": RTMW_URL,
           "KEY_ENV_MAIN": rel(keys["env"]["main"]), "KEY_ENV_SAM3D": rel(keys["env"]["sam3d"]),
           "KEY_ENV_LHMPP": rel(keys["env"]["lhmpp"]), "KEY_W_MAIN": rel(keys["weights"]["main"]),
           "KEY_W_SAM3D": rel(keys["weights"]["sam3d"]), "KEY_W_LHMPP": rel(keys["weights"]["lhmpp"])}
    for kind, short in (("env", "ENV"), ("weights", "W")):
        for n in S.ENV_NAMES:
            env[f"NEED_{short}_{n.upper()}"] = "1" if n in missing.get(kind, []) else "0"
    files = {"setups.tsv": "".join(f"{setup_sha(c)}\t{c}\n" for c in mono_setups()),
             "yolo.txt": "".join(f"{n} {YOLO[n][1]}\n" for n in YOLO_FILES),
             "sam3d.env": "".join(f"{k}={shlex.quote(v)}\n" for k, v in sam3d_env().items()),
             "lhmpp.env": "".join(f"{k}={shlex.quote(str(v))}\n" for k, v in lhmpp_env().items()),
             "build.env": "".join(f"{k}={shlex.quote(v)}\n" for k, v in env.items())}
    return {"env": env, "files": files}


def hf_key() -> bytes | None:
    """The Hugging Face key's bytes from the first key file that exists (never printed)."""
    for p in HF_KEY_FILES:
        try:
            b = p.read_bytes().strip()
        except OSError:
            continue
        if b:
            return b
    return None


# ------------------------------------------------------------------------------------------------ live steps

def _missing(link, keys: dict) -> dict:
    """Which tars are not on the volume with a sidecar (sizes only: --check verifies the bytes)."""
    rels = [k.removeprefix("hm/") for kind in ("env", "weights") for k in keys[kind].values()]
    have = link.state(rels + [r + ".sha256" for r in rels])
    out = {"env": [], "weights": []}
    for kind in ("env", "weights"):
        for n, k in keys[kind].items():
            r = k.removeprefix("hm/")
            if r not in have or r + ".sha256" not in have:
                out[kind].append(n)
    return out


def _sidecar(link, key: str) -> str:
    t = link.read_text(key.removeprefix("hm/") + ".sha256") or ""
    return t.split()[0].strip() if t.split() else ""


def _verify_gone(pod_ids: list[str]) -> list[str]:
    """GET /v2/pods: the ids still listed (empty = all gone). Raises when the list cannot be read."""
    from .. import remote
    live = remote.listed_pods()
    if live is None:
        raise RuntimeError("the pod list could not be read: check the pods by hand")
    return [p for p in pod_ids if remote._pod_present(live.get(p))]


def run_build(link, keys: dict, missing: dict, code_key: str, max_usd: float, gw_cost: float) -> list[str]:
    """One GPU pod builds the missing tars; always deleted. -> the ids of the pods it made."""
    from .. import remote
    from ..farm import pods, volume
    made: list[str] = []
    price = None
    for g in BUILD_GPUS:
        try:
            price = remote.gpu_price(g, "SECURE")
        except Exception:  # noqa: BLE001
            price = None
        p = price or DEFAULT_PRICE["gpu"]
        hard = min(180.0, (max_usd - gw_cost) / p * 60.0)
        need = plan(code_key, missing, p, max_usd)["build_minutes"]
        if hard < need:
            log(f"{remote.short_gpu(g)} at ${p:.2f}/h: {hard:.0f} min of budget < {need} min of builds; next type")
            continue
        pods.gate(p * (hard + pods.START_TIMEOUT_MIN) / 60.0)
        try:
            # the volume at /hmvol (as on a job pod): /workspace stays the pod's LOCAL disk, where install.sh builds
            # /workspace/s3db_cand and /workspace/lhmpp_cand (never on the network volume)
            info = pods.create("hm-farm-cloudjob-build", gpu=g, minutes=hard, hard_minutes=hard, entry=False, autostart=False,
                               disk_gb=150, price=p, owner="cloudjob:deploy", mount="/hmvol",
                               extra_env={"HM_ROOT": "/hmvol/hm"})
        except (pods.PodError, RuntimeError) as e:   # runpodctl's no-stock 400 comes up as a RuntimeError from remote._ctl
            if not isinstance(e, pods.PodError) and "no longer any instances" not in str(e):
                raise
            log(f"{remote.short_gpu(g)}: {e}; next type")
            continue
        made.append(info["pod_id"])
        try:
            pods.arm_killswitch(pods.pod_handle(info), hard)
            bl = volume.Link(pods.pod_handle(info))
            bi = build_inputs(keys, missing, code_key)
            for name, text in bi["files"].items():
                bl._send(f"mkdir -p /opt/hm && cat > /opt/hm/{name}", text.encode(), compress=False)
            bl._send("cat > /opt/hm/build.sh && chmod +x /opt/hm/build.sh", BUILD_SH.encode(), compress=False)
            if any(n == "sam3d" for kind in ("env", "weights") for n in missing.get(kind, [])):
                tok = hf_key()
                if tok:
                    bl._send("umask 077; cat > /tmp/hm_hf_token", tok, compress=False)   # stdin only; the build removes it
                else:
                    log("WARNING: no Hugging Face key file: SAM 3D Body cannot be cached")
            # setsid -f: the build detaches and the ssh call returns (a trailing `&` on the && list kept the ssh pipe open: 60 s timeout)
            bl.sh("cd /opt/hm && set -a && . ./build.env && set +a && setsid -f bash build.sh > build.log 2>&1 < /dev/null; echo started", 60)
            t0 = time.time()
            while True:
                time.sleep(60)
                try:
                    stt = (bl.sh("cat /opt/hm/build.status 2>/dev/null; true", 60) or "").strip()
                except RuntimeError as e:
                    stt = f"(ssh: {e})"
                log(f"build: {stt} ({(time.time() - t0) / 60:.0f} min)")
                if stt.startswith("BUILD_DONE"):
                    break
                if time.time() - t0 > hard * 60 - 120:
                    raise RuntimeError("the build ran out of its pod time")
            tail = bl.sh("tail -40 /opt/hm/build.log", 60)
            from .status import scrub
            for ln in tail.splitlines():
                log("  " + scrub(ln))
            if stt != "BUILD_DONE rc=0":
                raise RuntimeError(f"build script failed ({stt})")
        finally:
            pods.delete(info["pod_id"], reason="cloudjob deploy build finished")
        return made
    raise RuntimeError("no build GPU type fits the budget or has stock")


def deploy(max_usd: float = 4.0) -> dict:
    from ..farm import launch, volume
    if max_usd > 10:
        raise SystemExit("--max-usd above $10 needs a reason: the expected one-off cost is $1-3")
    made: list[str] = []
    gw_cost = DEFAULT_PRICE["cpu_gw"] * GATEWAY_MIN / 60.0
    keys = tar_keys()
    with launch.volume_link("cloudjob") as link:
        log("code + pod scripts -> the volume (farm.volume.sync_code; code/CURRENT untouched)")
        code = volume.sync_code(link, make_current=False)
        missing = _missing(link, keys)
        log(f"missing tars: {json.dumps(missing)}")
        if missing["env"] or missing["weights"]:
            made += run_build(link, keys, missing, code["key"], max_usd, gw_cost)
            missing = _missing(link, keys)
            if missing["env"] or missing["weights"]:
                raise SystemExit(f"the build left tars missing: {json.dumps(missing)} (CURRENT.json not written)")
        env_shas = {n: _sidecar(link, keys["env"][n]) for n in S.ENV_NAMES}
        w_shas = {n: _sidecar(link, keys["weights"][n]) for n in S.ENV_NAMES}
        prices = {}
        try:
            from .. import remote
            prices = {g: remote.gpu_price(g, "SECURE") for g in S.GPU_TYPES}
            prices = {g: p for g, p in prices.items() if p}
        except Exception:  # noqa: BLE001
            prices = {}
        did = deploy_id()
        cur, rec = deploy_record(did, code, env_shas, w_shas, prices)
        link.write_text(f"cloudjob/deploys/{did}.json", json.dumps(rec, indent=1) + "\n")
        link.write_text("cloudjob/CURRENT.json", json.dumps(cur, indent=1) + "\n")      # last
        log(f"deploy {did}: code {code['key']}, CURRENT.json written")
    left = _verify_gone(made)
    from .. import remote
    live = remote.listed_pods() or {}
    left += [i for i, p in live.items() if str(p.get("name", "")).startswith(("hm-farm-cloudjob", "hm-farm-gateway"))
             and remote._pod_present(p) and i not in left]
    if left:
        log(f"WARNING: still listed after the deploy: {left} (their kill switches remove them; check by hand)")
    else:
        log(f"verified with the pod list: no pod of this deploy is left ({len(made)} build pod(s) + the volume gateway)")
    log(f"ledger: spent ${remote.spent():.2f} of ${remote.cap():.2f} in total")
    return {"deploy_id": did, "code_key": code["key"], "pods": made, "left": left}


def check() -> dict:
    """Read CURRENT.json, its deploy record and every tar back; verify each sha256 against the bytes (on the gateway)."""
    from ..farm import launch
    out = {"ok": True, "problems": []}
    with launch.volume_link("cloudjob") as link:
        cur = link.read_json("cloudjob/CURRENT.json")
        errs = S.validate_deploy(cur) if cur else ["CURRENT.json missing"]
        if errs:
            out["problems"] += errs
        rec = link.read_json(f"cloudjob/deploys/{(cur or {}).get('deploy_id')}.json") if cur else None
        if cur and not rec:
            out["problems"].append("the deploy record is missing")
        if rec:
            if any(rec.get(k) != cur.get(k) for k in ("code_key", "env", "gpu_allowlist", "limits")):
                out["problems"].append("CURRENT.json and its deploy record differ")
            ents = [(f"env.{n}", rec["env"][n]) for n in S.ENV_NAMES] + [(f"weights.{n}", rec["weights"][n]) for n in S.ENV_NAMES]
            for what, ent in ents:
                r = ent["key"].removeprefix("hm/")
                got = link.sh(f"sha256sum {shlex.quote(link.abs(r))} 2>/dev/null | cut -d' ' -f1; true", 3600).strip()
                side = _sidecar(link, ent["key"])
                ok = got == ent["sha256"] == side
                out[what] = {"key": ent["key"], "ok": ok}
                if not ok:
                    out["problems"].append(f"{what}: {ent['key']} sha256 {got[:12] or 'missing'} / sidecar {side[:12] or '-'} / "
                                           f"pinned {ent['sha256'][:12]}")
            code_rel = f"code/{rec['code_key']}.tar.gz"
            if not link.exists(code_rel):
                out["problems"].append(f"{code_rel} missing")
            for s in ("cloudjob_entry.sh", "orch_entry.sh", "pod_prepare.sh", "hm_killswitch.sh"):
                if not link.exists(f"bin/{s}"):
                    out["problems"].append(f"bin/{s} missing")
    out["ok"] = not out["problems"]
    log("check: " + ("OK" if out["ok"] else "PROBLEMS: " + "; ".join(out["problems"])))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dancecap.cloudjob deploy", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print the plan (worst case: nothing built yet); no API call")
    ap.add_argument("--check", action="store_true", help="read everything back and verify the sha256 of every tar")
    ap.add_argument("--max-usd", type=float, default=4.0, help="the deploy's pod budget (default $4)")
    a = ap.parse_args(argv)
    if a.dry_run:
        from ..farm import volume
        info = volume.code_info()
        p = plan(info["key"], None, None, a.max_usd)
        p["code"] = {k: info[k] for k in ("key", "git_sha", "dirty", "n_files", "bytes")}
        p["setups"] = mono_setups()
        print(json.dumps(p, indent=1))
        return 0 if p["fits"] else 3
    if a.check:
        return 0 if check()["ok"] else 1
    r = deploy(a.max_usd)
    print(json.dumps(r, indent=1))
    return 0 if not r["left"] else 1
