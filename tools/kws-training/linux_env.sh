#!/usr/bin/env bash
# Source from WSL. Keep package/model/compiler caches and temporary files on D:.
KWS_TASK_ROOT=/mnt/d/DDRC/tap_machine/tools/kws-training
export UV_CACHE_DIR="$KWS_TASK_ROOT/linux-runtime/uv-cache"
export UV_PYTHON_INSTALL_DIR="$KWS_TASK_ROOT/linux-runtime/python"
export UV_PYTHON_BIN_DIR="$KWS_TASK_ROOT/linux-runtime/bin"
export UV_LINK_MODE=copy
export TMPDIR="$KWS_TASK_ROOT/linux-runtime/temp"
export XDG_CACHE_HOME="$KWS_TASK_ROOT/linux-runtime/cache"
export HF_HOME="$KWS_TASK_ROOT/linux-runtime/huggingface"
export TORCH_HOME="$KWS_TASK_ROOT/linux-runtime/torch"
export CUDA_CACHE_PATH="$KWS_TASK_ROOT/linux-runtime/cuda-cache"
export TRITON_CACHE_DIR="$KWS_TASK_ROOT/linux-runtime/triton-cache"
export NUMBA_CACHE_DIR="$KWS_TASK_ROOT/linux-runtime/numba-cache"
export PYTHONPYCACHEPREFIX="$KWS_TASK_ROOT/linux-runtime/pycache"
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
ulimit -c 0
export PYTHONPATH="$KWS_TASK_ROOT/icefall${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$KWS_TASK_ROOT/.venv-wsl/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for KWS_CUDA_LIB in "$KWS_TASK_ROOT/.venv-wsl/lib/python3.10/site-packages/nvidia/"*/lib; do
  if [[ -d "$KWS_CUDA_LIB" ]]; then
    export LD_LIBRARY_PATH="$KWS_CUDA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
