#!/usr/bin/env bash
# 用法（Git Bash）: bash scripts/setup_env.sh
# 建 venv 并安装 sherpa-onnx / kokoro-onnx 等（PyPI 失败自动切清华镜像）
set -e
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then echo "需要 uv（本机已检测到应存在）"; exit 1; fi

[ -d .venv ] || uv venv .venv --python 3.11

PY=.venv/Scripts/python.exe
[ -f "$PY" ] || PY=.venv/bin/python

if ! uv pip install --python "$PY" sherpa-onnx kokoro-onnx onnxruntime soundfile numpy pypinyin 2>/dev/null; then
  echo "默认源失败，切换清华镜像..."
  uv pip install --python "$PY" \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    sherpa-onnx kokoro-onnx onnxruntime soundfile numpy pypinyin
fi

"$PY" -c "import sherpa_onnx, numpy, soundfile; print('sherpa-onnx', sherpa_onnx.__version__)"
echo "OK: .venv 就绪（激活: source .venv/Scripts/activate）"
