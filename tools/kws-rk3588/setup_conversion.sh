#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_ROOT="$(dirname "$TASK_ROOT")/kws-training"
source "$TRAIN_ROOT/linux_env.sh"
unset PYTHONPATH LD_LIBRARY_PATH
export UV_CACHE_DIR="$TASK_ROOT/runtime/uv-cache"
export UV_LINK_MODE=hardlink
export TMPDIR="$TASK_ROOT/runtime/tmp"
mkdir -p "$TMPDIR"
VENV="$TASK_ROOT/runtime/.venv-rknn"
UV="$TRAIN_ROOT/linux-runtime/uv"
if [[ ! -x "$VENV/bin/python" ]]; then
  "$UV" venv "$VENV" --python "$TRAIN_ROOT/.venv-wsl/bin/python"
fi
"$UV" pip install --python "$VENV/bin/python" 'torch==2.1.0' --index-url https://download.pytorch.org/whl/cpu
# ORT 1.16's legacy executable-stack flag is rejected by this WSL/glibc.
# Use ORT 1.20.1 and the same Toolkit 2.3.2 version as the current vendor SDK.
"$UV" pip install --python "$VENV/bin/python" 'setuptools==75.8.2' 'numpy==1.26.4' 'onnx==1.16.1' 'onnxruntime==1.20.1' 'onnxoptimizer==0.3.8' 'protobuf==4.25.4' 'opencv-python-headless==4.8.1.78' 'fast-histogram==0.14' 'ruamel.yaml==0.17.21' 'scipy==1.15.3' 'psutil>=5.9' 'tqdm>=4.64' 'onnxsim==0.4.36'
# The ONNX import path does not require the TensorFlow converter. Keep this
# dedicated environment separate from the working GPU training environment.
"$UV" pip install --python "$VENV/bin/python" --no-deps "$TASK_ROOT/runtime/rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
"$VENV/bin/python" -c 'from rknn.api import RKNN; import torch; print("RKNN import passed, torch", torch.__version__)'
