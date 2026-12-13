#!/bin/bash
# Build and install causal-conv1d, mamba (the Vim version) and detectron2
# into the current Python environment (torch must already be installed).
#
# Usage:  bash det/scripts/install_env.sh [CUDA_ARCH]
#   CUDA_ARCH  compute capability to build for, e.g. 7.5 (T4), 8.0 (A100), 8.6 (RTX 30xx).
#              Building for one GPU is much faster than the default list.
#
# Built wheels are kept in $WHEEL_DIR (default: <repo>/wheels) and reused next time.
set -e

REPO=$(cd "$(dirname "$0")/../.." && pwd)
WHEEL_DIR=${WHEEL_DIR:-$REPO/wheels}
mkdir -p "$WHEEL_DIR"

[ -n "$1" ] && export TORCH_CUDA_ARCH_LIST="$1"
export MAX_JOBS=${MAX_JOBS:-2}            # parallel compile jobs (more jobs = more RAM)
export NVCC_THREADS=${NVCC_THREADS:-2}
export CAUSAL_CONV1D_FORCE_BUILD=TRUE     # build from this repo instead of downloading
export MAMBA_FORCE_BUILD=TRUE             # (Vim's mamba is modified, upstream wheels do not work)

pip install -q timm==0.4.12 einops ninja packaging

build_wheel() {  # build_wheel <source dir> <wheel name>
  if ls "$WHEEL_DIR"/$2-*.whl >/dev/null 2>&1; then
    echo "[$2] wheel found in $WHEEL_DIR, skip build"
    return
  fi
  local log="$WHEEL_DIR/build_$2.log"
  echo "[$2] building, this can take 10-30 minutes (log: $log)"
  if ! (cd "$REPO/$1" && python setup.py bdist_wheel -d "$WHEEL_DIR") > "$log" 2>&1; then
    echo "[$2] BUILD FAILED. Errors:"
    grep -n -E "error:|Error|FAILED" "$log" | head -n 20
    exit 1
  fi
  echo "[$2] done"
}

build_wheel causal-conv1d causal_conv1d
build_wheel mamba-1p1p1 mamba_ssm
pip install -q --no-deps "$WHEEL_DIR"/causal_conv1d-*.whl "$WHEEL_DIR"/mamba_ssm-*.whl

echo "[detectron2] installing"
pip install -q --no-build-isolation -e "$REPO/det" > "$WHEEL_DIR/build_detectron2.log" 2>&1 \
  || { tail -n 30 "$WHEEL_DIR/build_detectron2.log"; exit 1; }

python -c "import mamba_ssm, causal_conv1d, detectron2; print('Install OK')"
