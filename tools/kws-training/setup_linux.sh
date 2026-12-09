#!/usr/bin/env bash
set -euo pipefail
source /mnt/d/DDRC/tap_machine/tools/kws-training/linux_env.sh
UV="$KWS_TASK_ROOT/linux-runtime/uv"
"$UV" python install 3.10.20
if [[ ! -x "$KWS_TASK_ROOT/.venv-wsl/bin/python" ]]; then
  "$UV" venv --relocatable --python 3.10.20 "$KWS_TASK_ROOT/.venv-wsl"
fi
PYTHON="$KWS_TASK_ROOT/.venv-wsl/bin/python"
"$UV" pip install --python "$PYTHON" 'torch==2.6.0+cu124' 'torchaudio==2.6.0+cu124' --index-url https://download.pytorch.org/whl/cu124
"$UV" pip install --python "$PYTHON" 'https://huggingface.co/csukuangfj/k2/resolve/main/ubuntu-cuda/k2-1.24.4.dev20250715+cuda12.4.torch2.6.0-cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.whl'
"$UV" pip install --python "$PYTHON" 'numpy==1.26.4' 'soundfile==0.13.1' 'lhotse==1.32.0' 'sentencepiece==0.2.0' 'tensorboard==2.19.0' 'pypinyin==0.55.0' 'scipy==1.15.3' 'kaldi-native-fbank==1.23.3' 'kaldifst==1.9.2' 'kaldialign==0.12.0' 'onnx==1.17.0' 'onnxruntime==1.20.1' 'dill' 'typeguard' --no-build-isolation
"$UV" pip freeze --python "$PYTHON" > "$KWS_TASK_ROOT/requirements-linux-lock.txt"
