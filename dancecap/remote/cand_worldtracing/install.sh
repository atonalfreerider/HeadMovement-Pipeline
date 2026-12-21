#!/usr/bin/env bash
# Pod setup for mono4d track "worldtracing" (dancecap.mono4d.cand_worldtracing; remote/cand_worldtracing/pod_job.json).
#   - a uv python 3.12 venv ($WT_ROOT/venv) with torch 2.8.0+cu126 (WT asks for torch >= 2.2 on CUDA 12; the image's
#     python 3.11 / torch 2.5.1 is not used), the same recipe as cand_sam3d_body (proven on these pods);
#   - World Tracing code (haoz19/world-tracing, CC BY-NC-ND 4.0) at a pinned commit, installed unmodified (pip -e);
#   - the r91b checkpoint (gated on Hugging Face: the owner's token, after accepting the terms) (haoz19/dynamic-model-v2 model.pt, 7.8 GB) at a pinned revision, downloaded in the
#     background next to the package install. Weights never leave the pod.
set -uo pipefail
ROOT=${WT_ROOT:-/workspace/wt_cand}
WT_REPO=${WT_REPO:-https://github.com/haoz19/world-tracing.git}
WT_COMMIT=${WT_COMMIT:-aa387688f759a3527cd93405b7fb24ef6c910d6c}
HF_REPO=${WT_HF_REPO:-haoz19/dynamic-model-v2}
HF_REV=${WT_HF_REV:-655f1865943911a37a7ce3f3417d7f70f2de0bdf}
HF_FILE=${WT_HF_FILE:-model.pt}
HF_SIZE=${WT_HF_SIZE:-7799056428}
VENV=$ROOT/venv
PY=$VENV/bin/python
CK=$ROOT/ckpt
export HF_HOME=${HF_HOME:-$ROOT/hf_home}
export UV_CACHE_DIR=$ROOT/uv-cache UV_LINK_MODE=hardlink UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-60}
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
mkdir -p "$CK" "$HF_HOME"
cd "$ROOT" || exit 2
t0=$(date +%s)
el() { echo "$(( $(date +%s) - t0 ))s"; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "[install] cpus $(nproc) system python $(python -V 2>&1); disk $(df -h /workspace | tail -1 | awk '{print $4}') free"

# 1. uv + python 3.12 venv
command -v uv > /dev/null || python -m pip install -q uv || exit 4
[ -x "$PY" ] || uv venv -q --python 3.12 "$VENV" || exit 5
UVI() { uv pip install -q --python "$PY" "$@"; }
UVI "huggingface_hub>=0.30" || exit 6
echo "[install] venv $("$PY" -V 2>&1) at $(el)"

# 2. checkpoint in the background (GATED repo, auto-approved per account: HF_TOKEN pushed by the runner, never printed)
if [ -z "${HF_TOKEN:-}" ]; then echo "[install] HF_TOKEN is not set (job secret missing)"; exit 3; fi
echo "[install] HF_TOKEN is set (value not shown)"
if [ "$(stat -c %s "$CK/$HF_FILE" 2>/dev/null || echo 0)" != "$HF_SIZE" ]; then
  ( HF_HUB_DISABLE_PROGRESS_BARS=1 "$PY" - "$HF_REPO" "$HF_REV" "$HF_FILE" "$CK" <<'EOF'
import sys, time
from huggingface_hub import hf_hub_download
repo, rev, fname, dst = sys.argv[1:5]
t = time.time()
p = hf_hub_download(repo_id=repo, filename=fname, revision=rev, local_dir=dst)
print(f"[install] {repo}@{rev[:7]}/{fname} downloaded to {p} in {time.time() - t:.0f} s", flush=True)
EOF
  ) > "$ROOT/hf_download.log" 2>&1 &
  HF_PID=$!
else
  HF_PID=""
fi

# 3. code at the pinned commit
if [ ! -d "$ROOT/world-tracing/.git" ]; then
  { mkdir -p "$ROOT/world-tracing" && git -C "$ROOT/world-tracing" init -q &&
    git -C "$ROOT/world-tracing" fetch -q --depth 1 "$WT_REPO" "$WT_COMMIT" &&
    git -C "$ROOT/world-tracing" checkout -q FETCH_HEAD; } ||
    { rm -rf "$ROOT/world-tracing"; git clone -q "$WT_REPO" "$ROOT/world-tracing" &&
      git -C "$ROOT/world-tracing" checkout -q "$WT_COMMIT"; } || exit 7
fi
[ "$(git -C "$ROOT/world-tracing" rev-parse HEAD)" = "$WT_COMMIT" ] || { echo "[install] wrong WT commit"; exit 8; }
echo "[install] world-tracing $(git -C "$ROOT/world-tracing" log -1 --format='%H %cI') at $(el)"

# 4. torch 2.8.0 cu126 + WT (its own dependencies; viz extra for rerun-sdk + scipy so every module imports)
if UVI --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
     torch==2.8.0+cu126 "numpy<2.3" "opencv-python-headless<4.13" -e "$ROOT/world-tracing[viz]"; then
  echo "[install] torch + wt at $(el)"
else
  echo "[install] one uv call failed at $(el); step by step"
  UVI torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126 || exit 10
  printf 'torch==2.8.0\n' > "$ROOT/constraints.txt"
  UVI -c "$ROOT/constraints.txt" "numpy<2.3" "opencv-python-headless<4.13" -e "$ROOT/world-tracing[viz]" || exit 11
fi
"$PY" - <<'EOF' || exit 12
import torch, numpy, cv2, wt
from wt.checkpoint import DEFAULT_CONFIGS
from wt.long_video import infer_long_video
x = torch.randn(256, 256, device="cuda")
print("[install] torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB", "numpy", numpy.__version__, "cv2", cv2.__version__,
      "wt configs", DEFAULT_CONFIGS, "matmul ok", bool(torch.isfinite(x @ x).all()), flush=True)
EOF
echo "[install] imports at $(el)"

# 5. checkpoint
if [ -n "$HF_PID" ]; then wait "$HF_PID"; rc=$?; else rc=0; fi
tail -3 "$ROOT/hf_download.log" 2>/dev/null
sz=$(stat -c %s "$CK/$HF_FILE" 2>/dev/null || echo 0)
[ "$sz" = "$HF_SIZE" ] || { echo "[install] $CK/$HF_FILE: $sz bytes, expected $HF_SIZE (rc=$rc)"; exit 15; }
uv pip freeze --python "$PY" > "$ROOT/pip_freeze.txt" 2>/dev/null
echo "[install] checkpoint ok ($sz bytes); done in $(el)"
