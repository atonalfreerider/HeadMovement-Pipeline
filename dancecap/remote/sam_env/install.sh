#!/usr/bin/env bash
# Shared SAM pod environment (dancecap.sam_pod): SAM 2.1 AND SAM 3.1 in one venv on the pod's LOCAL disk, cached on the hm-farm
# network volume so a pod there unpacks it in seconds instead of reinstalling (FARM.md section 4: the volume holds big files,
# the environment runs from local disk). Used by production SAM pod jobs (dancers backend sam31) and dancecap.sam31_parity.
#
#   VROOT=/hmvol/hm HF_TOKEN=... bash install.sh       # VROOT empty = no volume (build locally, weights to $PREFIX/weights)
#
# Layout on the volume ($VROOT):
#   env/sam/hmsam-<key>-<cu>.tar   tar of $PREFIX (uv python 3.12, venv, sam3 clone); <key> = sha256 of this file (pins live here)
#   weights/sam3.1/{sam3.1_multiplex.pt,config.json}   facebook/sam3.1 (GATED: HF_TOKEN from the environment, never printed)
#   weights/sam2/sam2.1_hiera_large.pt                 Meta CDN, sha256-checked (SAM2_URL / SAM2_SHA256 from dancecap.front_pod)
# Writes $PREFIX/env.sh (SAM_PY, DANCECAP_SAM31_CKPT, DANCECAP_SAM2_CKPT, SAM3_COMMIT) for the callers to source.
#
# Pins: python 3.12 (uv-managed, inside $PREFIX so the tar is self-contained), torch 2.10.0 / torchvision 0.25.0 on cu128 when the
# driver is >= 570 else cu126 (the E5 rule), facebookresearch/sam3 @ 7f473cf (mamma-turing/requirements pin), facebookresearch/sam2
# @ 2b90b9f (the production commit, remote/bootstrap.sh feature_dancers; built without its optional CUDA extension: torch 2.10 needs
# a newer nvcc than the image's, and the extension only fills tiny mask holes), numpy 1.26 (sam3: < 2), setuptools < 81.
set -uo pipefail
PREFIX=${SAM_PREFIX:-/opt/hmsam}
VROOT=${VROOT:-}
SAM3_COMMIT=7f473cfd983d5eb43040ff608f66bff0d7bdcb53
SAM2_COMMIT=2b90b9f5ceec907a1c18123530e92e794ad901a4
SAM2_URL=${SAM2_URL:-https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt}
SAM2_SHA256=${SAM2_SHA256:-2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318}
HERE=$(cd "$(dirname "$0")" && pwd)
KEY=$(sha256sum "$HERE/install.sh" | cut -c1-12)
t0=$(date +%s)
el() { echo "$(( $(date +%s) - t0 ))s"; }
log() { echo "[sam_env $(el)] $*"; }
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONNOUSERSITE=1
export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/.cache/uv-hmsam} UV_LINK_MODE=copy UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-60}
export UV_PYTHON_INSTALL_DIR=$PREFIX/python
GPU=0; nvidia-smi -L > /dev/null 2>&1 && GPU=1
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)
CU=${SAM_ENV_CU:-cu126}; [ -z "${SAM_ENV_CU:-}" ] && [ "${DRV:-0}" -ge 570 ] 2>/dev/null && CU=cu128
[ "$GPU" = 1 ] || CU=${SAM_ENV_CU:-cu128}
TARNAME=hmsam-$KEY-$CU.tar
log "key $KEY $CU; volume ${VROOT:-none}; gpu $GPU driver ${DRV:-none}; $(nproc) cpus"
WDIR=${VROOT:+$VROOT/weights}
WDIR=${WDIR:-$PREFIX/weights}

# 1. weights (in the background: they download while the environment unpacks / builds)
fetch_weights() {
  mkdir -p "$WDIR/sam3.1" "$WDIR/sam2" || return 1
  local ok=0
  if [ ! -s "$WDIR/sam2/sam2.1_hiera_large.pt" ]; then
    curl -fsSL --retry 3 -o "$WDIR/sam2/sam2.1_hiera_large.pt.part" "$SAM2_URL" &&
      [ "$(sha256sum "$WDIR/sam2/sam2.1_hiera_large.pt.part" | cut -c1-64)" = "$SAM2_SHA256" ] &&
      mv "$WDIR/sam2/sam2.1_hiera_large.pt.part" "$WDIR/sam2/sam2.1_hiera_large.pt" || { echo "[sam_env] SAM 2.1 checkpoint fetch/sha256 failed"; ok=1; }
  fi
  if [ ! -s "$WDIR/sam3.1/sam3.1_multiplex.pt" ]; then
    if [ -z "${HF_TOKEN:-}" ]; then echo "[sam_env] HF_TOKEN not set: SAM 3.1 checkpoint not fetched"; return 1; fi
    python3 -m pip install -q "huggingface_hub==0.36.0" || return 1
    python3 - "$WDIR/sam3.1" <<'PY' || ok=1
import sys, time
from huggingface_hub import hf_hub_download   # reads HF_TOKEN from the environment; never printed
t = time.time()
try:
    for f in ("config.json", "sam3.1_multiplex.pt"):
        hf_hub_download("facebook/sam3.1", f, local_dir=sys.argv[1])
except Exception as e:
    print(f"[sam_env] facebook/sam3.1: {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
    sys.exit(1)
print(f"[sam_env] facebook/sam3.1 sam3.1_multiplex.pt in {time.time() - t:.0f} s", flush=True)
PY
  fi
  return $ok
}
( fetch_weights ) > /tmp/hmsam_weights.log 2>&1 &
W_PID=$!

# 2. the environment: unpack the volume's tar, else build it (and store it there)
if [ -x "$PREFIX/venv/bin/python" ] && [ -f "$PREFIX/.key" ] && [ "$(cat "$PREFIX/.key")" = "$KEY-$CU" ]; then
  log "environment already at $PREFIX"
elif [ -n "$VROOT" ] && [ -s "$VROOT/env/sam/$TARNAME" ]; then
  rm -rf "$PREFIX"; tar xf "$VROOT/env/sam/$TARNAME" -C / || { log "unpack failed"; exit 4; }
  log "unpacked $TARNAME from the volume ($(du -sh "$PREFIX" | cut -f1))"
else
  log "building the environment ($TARNAME not on the volume)"
  rm -rf "$PREFIX"; mkdir -p "$PREFIX"
  command -v uv > /dev/null || python3 -m pip install -q uv || exit 5
  uv python install -q 3.12 || exit 6
  uv venv -q --python 3.12 "$PREFIX/venv" || exit 6
  PY=$PREFIX/venv/bin/python
  UVI() { uv pip install -q --python "$PY" "$@"; }
  git init -q "$PREFIX/sam3" && git -C "$PREFIX/sam3" remote add origin https://github.com/facebookresearch/sam3.git &&
    git -C "$PREFIX/sam3" fetch -q --depth 1 origin "$SAM3_COMMIT" && git -C "$PREFIX/sam3" checkout -q FETCH_HEAD || exit 7
  rm -rf "$PREFIX/sam3/.git"
  DEPS=("numpy==1.26.4" "timm==1.0.20" "tqdm" "ftfy==6.1.1" "regex" "iopath==0.1.10" "typing_extensions" "setuptools<81"
        "hydra-core==1.3.2" "omegaconf==2.3.0" "opencv-python-headless==4.10.0.84" "scipy==1.14.1" "scikit-image==0.24.0"
        "psutil" "einops==0.8.1" "pycocotools==2.0.8" "pillow" "huggingface_hub==0.36.0")
  UVI --extra-index-url "https://download.pytorch.org/whl/$CU" --index-strategy unsafe-best-match \
      "torch==2.10.0+$CU" "torchvision==0.25.0+$CU" "${DEPS[@]}" || exit 8
  UVI --no-deps -e "$PREFIX/sam3" || exit 9
  SAM2_BUILD_CUDA=0 UVI --no-deps --no-build-isolation "git+https://github.com/facebookresearch/sam2@$SAM2_COMMIT" || exit 10
  echo "$KEY-$CU" > "$PREFIX/.key"
  uv pip freeze --python "$PY" > "$PREFIX/pip_freeze.txt" 2>/dev/null
  log "built ($(du -sh "$PREFIX" | cut -f1))"
  if [ -n "$VROOT" ]; then
    mkdir -p "$VROOT/env/sam" && tar cf "$VROOT/env/sam/$TARNAME.tmp" -C / "${PREFIX#/}" &&
      mv "$VROOT/env/sam/$TARNAME.tmp" "$VROOT/env/sam/$TARNAME" && log "stored $TARNAME on the volume"
  fi
fi
PY=$PREFIX/venv/bin/python

# 3. imports (+ CUDA when there is a GPU)
"$PY" - "$GPU" <<'PY' || { echo "[sam_env] import check failed"; exit 13; }
import sys
import numpy, cv2, torch
import sam2
from sam2.build_sam import build_sam2_video_predictor  # noqa: F401
import sam3
from sam3.model_builder import build_sam3_multiplex_video_predictor  # noqa: F401
from sam3.model.video_tracking_multiplex_demo import Sam3VideoTrackingMultiplexDemo
assert hasattr(Sam3VideoTrackingMultiplexDemo, "add_new_masks")
msg = f"[sam_env] torch {torch.__version__} numpy {numpy.__version__} cv2 {cv2.__version__}"
if sys.argv[1] == "1":
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    msg += f" cuda {torch.version.cuda} {torch.cuda.get_device_name(0)} bf16 matmul {bool(torch.isfinite((x @ x).float()).all())}"
print(msg, flush=True)
PY

# 4. weights
wait "$W_PID"; wrc=$?
cat /tmp/hmsam_weights.log
cat > "$PREFIX/env.sh" <<ENV
export SAM_PY=$PY SAM3_COMMIT=$SAM3_COMMIT SAM_ENV_KEY=$KEY-$CU
export DANCECAP_SAM31_CKPT=$WDIR/sam3.1/sam3.1_multiplex.pt DANCECAP_SAM2_CKPT=$WDIR/sam2/sam2.1_hiera_large.pt
ENV
ls -la "$WDIR/sam3.1" "$WDIR/sam2" 2>/dev/null | grep -v '^total'
[ $wrc -eq 0 ] || { echo "[sam_env] weights incomplete (rc $wrc)"; exit 14; }
log "done"
