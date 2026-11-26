#!/usr/bin/env bash
# Pod setup for E5 arm A2 (dancecap.e5_masks run-sam31: SAM 3.1 Object Multiplex, forward from our masks). Reads nothing
# but this directory, the network and HF_TOKEN (the job secret /workspace/.secrets/HF_TOKEN, exported by the driver;
# never printed).
#   - a uv python 3.12 venv ($E5_ROOT/venv) with torch 2.10.0 / torchvision 0.25.0 (sam3's README pins torch 2.10.0 on
#     cu128; cu128 needs driver >= 570, so cu126 below that - the same rule the other candidate pods follow)
#   - facebookresearch/sam3 at the commit mamma-turing/requirements/requirements.txt pins (7f473cf), pip install --no-deps
#     plus its pyproject dependencies at fixed versions (numpy < 2, setuptools < 81 for the pkg_resources import of
#     sam3/model_builder.py) and what its import chain needs (hydra-core, opencv headless, scipy, scikit-image, psutil,
#     einops, pycocotools). No flash-attn-3 (Hopper only: sam31_pod.py builds with use_fa3=False on the 4090), no
#     cc_torch, no torch.compile.
#   - the GATED checkpoint facebook/sam3.1 sam3.1_multiplex.pt (+ config.json) at $SAM31_HF_REV in the background, with
#     HF_TOKEN from the environment (a 401/403 = access not granted yet: exit 14, nothing else runs)
#   - checks: imports, CUDA matmul, and `sam31_pod.py check` = the multiplex predictor built from the checkpoint
set -uo pipefail
ROOT=${E5_ROOT:-/workspace/e5}
SAM3_COMMIT=${SAM3_COMMIT:-7f473cfd983d5eb43040ff608f66bff0d7bdcb53}
SAM31_HF_REV=${SAM31_HF_REV:-main}
REPO=$ROOT/sam3
VENV=$ROOT/venv
PY=$VENV/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
export HF_HOME=${HF_HOME:-$ROOT/hf_home} PYTHONNOUSERSITE=1
export UV_CACHE_DIR=$ROOT/uv-cache UV_LINK_MODE=hardlink UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-60}
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$ROOT" "$HF_HOME"
cd "$ROOT" || exit 2
t0=$(date +%s)
el() { echo "$(( $(date +%s) - t0 ))s"; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "[install] cpus $(nproc); disk $(df -h /workspace | tail -1 | awk '{print $4}') free"
if [ -z "${HF_TOKEN:-}" ]; then echo "[install] HF_TOKEN is not set (job secret missing)"; exit 3; fi
echo "[install] HF_TOKEN is set (value not shown)"

# 1. sam3 at the pin (GitHub serves a commit by hash at --depth 1; a full clone is the fallback)
clone() {  # url dir rev
  if [ ! -d "$2/.git" ]; then
    { mkdir -p "$2" && git -C "$2" init -q && git -C "$2" remote add origin "$1" &&
      git -C "$2" fetch -q --depth 1 origin "$3" && git -C "$2" checkout -q FETCH_HEAD; } ||
      { rm -rf "$2"; git clone -q "$1" "$2" && git -C "$2" checkout -q "$3"; } || return 1
  fi
  [ "$(git -C "$2" rev-parse HEAD)" = "$3" ] && echo "[install] $(basename "$2") $(git -C "$2" log -1 --format='%H %cI')"
}
clone https://github.com/facebookresearch/sam3.git "$REPO" "$SAM3_COMMIT" || { echo "[install] sam3 clone failed"; exit 4; }

# 2. venv + huggingface_hub (first: the checkpoint download starts while torch installs)
command -v uv > /dev/null || python -m pip install -q uv || exit 5
[ -x "$PY" ] || uv venv -q --python 3.12 "$VENV" || exit 6
UVI() { uv pip install -q --python "$PY" "$@"; }
UVI "huggingface_hub==0.36.0" || exit 7
echo "[install] venv $("$PY" -V 2>&1) at $(el)"

# 3. the gated checkpoint in the background (HF_TOKEN from the environment; the message never holds the token)
( "$PY" - "$SAM31_HF_REV" <<'EOF'
import sys, time
from huggingface_hub import hf_hub_download
rev = sys.argv[1]
t = time.time()
try:
    for f in ("config.json", "sam3.1_multiplex.pt"):
        p = hf_hub_download("facebook/sam3.1", f, revision=rev)
    print(f"[install] facebook/sam3.1@{rev} sam3.1_multiplex.pt in {time.time() - t:.0f} s -> {p}", flush=True)
except Exception as e:
    print(f"[install] facebook/sam3.1: {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
    sys.exit(1)
EOF
) > "$ROOT/weights.log" 2>&1 &
W_PID=$!

# 4. torch (cu128 when the driver allows it, else cu126) + sam3's dependencies in ONE uv call
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)
CU=cu126; [ "${DRV:-0}" -ge 570 ] 2>/dev/null && CU=cu128
DEPS=("numpy==1.26.4" "timm==1.0.20" "tqdm" "ftfy==6.1.1" "regex" "iopath==0.1.10" "typing_extensions"
      "setuptools<81" "hydra-core==1.3.2" "omegaconf==2.3.0" "opencv-python-headless==4.10.0.84" "scipy==1.14.1"
      "scikit-image==0.24.0" "psutil" "einops==0.8.1" "pycocotools==2.0.8" "pillow")
if UVI --extra-index-url "https://download.pytorch.org/whl/$CU" --index-strategy unsafe-best-match \
     "torch==2.10.0+$CU" "torchvision==0.25.0+$CU" "${DEPS[@]}"; then
  echo "[install] torch 2.10.0+$CU + deps at $(el)"
else
  echo "[install] torch 2.10.0+$CU failed at $(el); torch 2.9.1+cu126"
  UVI --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
      "torch==2.9.1+cu126" "torchvision==0.24.1+cu126" "${DEPS[@]}" || exit 8
fi
UVI --no-deps -e "$REPO" || exit 9
echo "[install] sam3 installed at $(el)"

# 5. import checks: torch + CUDA (bf16 matmul), the sam3 builder chain
"$PY" - <<'EOF' || { echo "[install] import check failed"; exit 13; }
import torch, numpy, cv2
import sam3
from sam3.model_builder import build_sam3_multiplex_video_predictor  # noqa: F401
from sam3.model.video_tracking_multiplex_demo import Sam3VideoTrackingMultiplexDemo
assert hasattr(Sam3VideoTrackingMultiplexDemo, "add_new_masks")
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
print("[install] torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0), "numpy",
      numpy.__version__, "cv2", cv2.__version__, "bf16 matmul", bool(torch.isfinite((x @ x).float()).all()), flush=True)
EOF
echo "[install] imports at $(el)"

# 6. the checkpoint, then the predictor built from it (the API sam31_pod.py run uses)
wait "$W_PID"; rc=$?
cat "$ROOT/weights.log"
[ $rc -eq 0 ] || { echo "[install] the gated SAM 3.1 checkpoint was not downloaded (access not granted?)"; exit 14; }
"$PY" "$HERE/sam31_pod.py" check || { echo "[install] sam31_pod.py check failed"; exit 15; }
uv pip freeze --python "$PY" > "$ROOT/pip_freeze.txt" 2>/dev/null
echo "[install] done in $(el)"
