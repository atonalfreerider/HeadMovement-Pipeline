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
# Concurrent pods on one volume (review 2026-11-26): every writer uses its own temp name (<file>.tmp.<pod>.<pid>) and
# publishes with a no-clobber rename (the first complete copy wins, later ones are dropped), so two pods never interleave
# bytes in one file. The env tar has a <tar>.sha256 sidecar (written by the winner only); a reader checks it before
# unpacking, and a tar that fails the check, the unpack or the import check is removed from the volume and the environment
# is rebuilt (and stored again). Checkpoints: SAM 2.1 against its pinned sha256, SAM 3.1 against the sha256 Hugging Face
# lists for the LFS file, recorded in a .sha256 sidecar next to it (a copy without one is hashed once and recorded).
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

WRITER=${RUNPOD_POD_ID:-$(hostname)}.$$

# publish SRC as DST unless DST already exists (atomic no-clobber rename on one filesystem; `mv -n` exits 0 either way,
# so the outcome is read from SRC still being there). 0 = ours was published, 1 = another writer's copy was already there.
publish() {
  mv -n "$1" "$2" 2>/dev/null
  if [ -e "$1" ]; then rm -f "$1"; return 1; fi
  return 0
}
sha_of() { sha256sum "$1" | cut -c1-64; }

# 1. weights (in the background: they download while the environment unpacks / builds)
fetch_weights() {
  mkdir -p "$WDIR/sam3.1" "$WDIR/sam2" || return 1
  local ok=0 f part
  f=$WDIR/sam2/sam2.1_hiera_large.pt
  if [ -s "$f" ] && [ ! -s "$f.sha256" ]; then   # a copy from before the sidecars: check it once against the pin
    if [ "$(sha_of "$f")" = "$SAM2_SHA256" ]; then echo "$SAM2_SHA256" > "$f.sha256.tmp.$WRITER" && publish "$f.sha256.tmp.$WRITER" "$f.sha256"
    else echo "[sam_env] SAM 2.1 checkpoint on the volume fails its sha256: replaced"; rm -f "$f"; fi
  fi
  if [ ! -s "$f" ]; then
    part=$f.part.$WRITER
    if curl -fsSL --retry 3 -o "$part" "$SAM2_URL" && [ "$(sha_of "$part")" = "$SAM2_SHA256" ]; then
      echo "$SAM2_SHA256" > "$f.sha256.tmp.$WRITER"
      publish "$part" "$f"; publish "$f.sha256.tmp.$WRITER" "$f.sha256"
    else
      rm -f "$part"; echo "[sam_env] SAM 2.1 checkpoint fetch/sha256 failed"; ok=1
    fi
  fi
  f=$WDIR/sam3.1/sam3.1_multiplex.pt
  if [ -s "$f" ] && [ -s "$f.sha256" ] && [ -s "$WDIR/sam3.1/config.json" ]; then
    :   # published with its hash (checked at download)
  elif [ -s "$f" ] && [ -s "$WDIR/sam3.1/config.json" ]; then   # from before the sidecars: record its hash once
    sha_of "$f" > "$f.sha256.tmp.$WRITER" && publish "$f.sha256.tmp.$WRITER" "$f.sha256"
  else
    if [ -z "${HF_TOKEN:-}" ]; then echo "[sam_env] HF_TOKEN not set: SAM 3.1 checkpoint not fetched"; return 1; fi
    python3 -m pip install -q "huggingface_hub==0.36.0" || return 1
    # into a private dir on the pod's own disk (never a shared download dir on the volume), verified, then published
    local tmpd
    tmpd=$(mktemp -d /tmp/hmsam31.XXXXXX) || return 1
    python3 - "$tmpd" <<'PY' || ok=1
import hashlib, sys, time
from huggingface_hub import HfApi, hf_hub_download   # reads HF_TOKEN from the environment; never printed
t = time.time()
d = sys.argv[1]
try:
    info = HfApi().model_info("facebook/sam3.1", files_metadata=True)
    want = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}
    for f in ("config.json", "sam3.1_multiplex.pt"):
        p = hf_hub_download("facebook/sam3.1", f, local_dir=d)
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        if want.get(f) and h.hexdigest() != want[f]:
            raise RuntimeError(f"{f}: sha256 {h.hexdigest()[:12]} != listed {want[f][:12]}")
        open(f"{p}.sha256", "w").write(h.hexdigest() + "\n")
except Exception as e:
    print(f"[sam_env] facebook/sam3.1: {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
    sys.exit(1)
print(f"[sam_env] facebook/sam3.1 sam3.1_multiplex.pt in {time.time() - t:.0f} s (sha256 checked)", flush=True)
PY
    if [ $ok -eq 0 ]; then
      for n in config.json config.json.sha256 sam3.1_multiplex.pt sam3.1_multiplex.pt.sha256; do
        cp "$tmpd/$n" "$WDIR/sam3.1/$n.tmp.$WRITER" && publish "$WDIR/sam3.1/$n.tmp.$WRITER" "$WDIR/sam3.1/$n" || true
      done
      # another pod published first: its file is used; it must carry the same hash
      # (its sidecar may not be published yet: then hash the checkpoint itself)
      [ "$(cat "$f.sha256" 2>/dev/null || sha_of "$f")" = "$(cut -c1-64 "$tmpd/sam3.1_multiplex.pt.sha256")" ] ||
        { echo "[sam_env] SAM 3.1 checkpoint on the volume has another hash than the download"; ok=1; }
    fi
    rm -rf "$tmpd"
  fi
  return $ok
}
( fetch_weights ) > /tmp/hmsam_weights.log 2>&1 &
W_PID=$!

# 2. the environment: unpack the volume's tar (sha256-checked), else build it (and store it there)
VTAR=${VROOT:+$VROOT/env/sam/$TARNAME}
build_env() {
  log "building the environment"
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
}
store_env() {   # per-writer temp tar + sidecar; the first complete tar wins, its writer publishes the sidecar
  [ -n "$VROOT" ] || return 0
  local t=$VTAR.tmp.$WRITER
  mkdir -p "$VROOT/env/sam" && tar cf "$t" -C / "${PREFIX#/}" || { rm -f "$t"; log "could not store $TARNAME"; return 0; }
  sha_of "$t" > "$t.sha256"
  if publish "$t" "$VTAR"; then
    publish "$t.sha256" "$VTAR.sha256" || true
    log "stored $TARNAME on the volume"
  else
    rm -f "$t.sha256"; log "$TARNAME was stored by another pod meanwhile: kept theirs"
  fi
}
drop_vtar() {   # a bad cache entry: remove it so this pod (and the next) rebuild instead of failing on it again
  log "volume tar $TARNAME unusable ($1): removed, rebuilding"
  rm -f "$VTAR" "$VTAR.sha256"
}
check_imports() {
  "$PREFIX/venv/bin/python" - "$GPU" <<'PY'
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
}
SRC=built
if [ -x "$PREFIX/venv/bin/python" ] && [ -f "$PREFIX/.key" ] && [ "$(cat "$PREFIX/.key")" = "$KEY-$CU" ]; then
  log "environment already at $PREFIX"; SRC=local
elif [ -n "$VROOT" ] && [ -s "$VTAR" ]; then
  if [ -s "$VTAR.sha256" ] && [ "$(sha_of "$VTAR")" != "$(cat "$VTAR.sha256")" ]; then
    drop_vtar "sha256 mismatch"; build_env
  else
    rm -rf "$PREFIX"
    if tar xf "$VTAR" -C / && [ -x "$PREFIX/venv/bin/python" ]; then
      log "unpacked $TARNAME from the volume ($(du -sh "$PREFIX" | cut -f1))"; SRC=volume
    else
      drop_vtar "unpack failed"; build_env
    fi
  fi
else
  log "$TARNAME not on the volume"; build_env
fi
PY=$PREFIX/venv/bin/python

# 3. imports (+ CUDA when there is a GPU). A fresh build is stored on the volume only after it passes them; an environment
# from the volume (or a stale local one) that fails them is dropped and rebuilt once.
if ! check_imports; then
  if [ "$SRC" = built ]; then echo "[sam_env] import check failed"; exit 13; fi
  [ "$SRC" = volume ] && drop_vtar "import check failed"
  build_env; SRC=built
  check_imports || { echo "[sam_env] import check failed"; exit 13; }
fi
[ "$SRC" = built ] && store_env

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
