#!/usr/bin/env bash
# 用法: bash scripts/download_funasr_models.sh
# 下载 sherpa-onnx 预导出的 FunASR（阿里达摩院）模型 ONNX 文件。
# 源: hf-mirror（本机直连 huggingface.co 超时）；每个文件用 pget 多连接下载，可断点续传；4 个文件并行。
# 注意: 模型权重适用 FunASR Model Open Source License（非 Apache/MIT），商用前需法务确认。
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PY
B=https://hf-mirror.com/csukuangfj
fetch1() { url="$1"; out="$2"; mkdir -p "$(dirname "$out")"; "$PY" -I -X utf8 scripts/pget.py --out "$out" --conn 4 --chunk-mb 32 --urls "$url" 2>&1 | grep -E '^\[(init| ok|FAIL)'; }
export -f fetch1
list() {
  echo "$B/sherpa-onnx-paraformer-zh-2023-03-28/resolve/main/model.int8.onnx models/funasr/paraformer-large-offline/model.int8.onnx"
  echo "$B/sherpa-onnx-paraformer-zh-2023-03-28/resolve/main/model.onnx models/funasr/paraformer-large-offline/model.onnx"
  echo "$B/sherpa-onnx-paraformer-zh-2023-03-28/resolve/main/tokens.txt models/funasr/paraformer-large-offline/tokens.txt"
  echo "$B/streaming-paraformer-zh/resolve/main/model_quant.onnx models/funasr/paraformer-large-streaming/encoder.int8.onnx"
  echo "$B/streaming-paraformer-zh/resolve/main/decoder_quant.onnx models/funasr/paraformer-large-streaming/decoder.int8.onnx"
  echo "$B/streaming-paraformer-zh/resolve/main/model.onnx models/funasr/paraformer-large-streaming/encoder.onnx"
  echo "$B/streaming-paraformer-zh/resolve/main/decoder.onnx models/funasr/paraformer-large-streaming/decoder.onnx"
  echo "$B/streaming-paraformer-zh/resolve/main/tokens.txt models/funasr/paraformer-large-streaming/tokens.txt"
  echo "$B/sherpa-onnx-paraformer-zh-small-2024-03-09/resolve/main/model.int8.onnx models/funasr/paraformer-small/model.int8.onnx"
  echo "$B/sherpa-onnx-paraformer-zh-small-2024-03-09/resolve/main/tokens.txt models/funasr/paraformer-small/tokens.txt"
  echo "$B/sherpa-onnx-paraformer-zh-int8-2025-10-07/resolve/main/model.int8.onnx models/funasr/paraformer-large-chuan/model.int8.onnx"
  echo "$B/sherpa-onnx-paraformer-zh-int8-2025-10-07/resolve/main/tokens.txt models/funasr/paraformer-large-chuan/tokens.txt"
  echo "$B/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx models/funasr/sense-voice-small/model.int8.onnx"
  echo "$B/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt models/funasr/sense-voice-small/tokens.txt"
}
list | xargs -P 4 -L 1 bash -c 'fetch1 "$0" "$1"'
echo "=== 汇总 $(date +%H:%M:%S) ==="; find models/funasr -type f \( -name "*.onnx" -o -name "tokens.txt" \) -printf "%-62p %8s bytes\n" | sort
echo "未完成: $(find models/funasr -name '*.state.json' -o -name '*.chunks' | wc -l) 个"
