#!/usr/bin/env bash
# 用法: bash scripts/download_models.sh
# 模型下载（URL 已实测可达 2026-11-30）；断点续传；单个失败不中止整体
set -u
cd "$(dirname "$0")/.."
mkdir -p models/{kws,stt,tts,vad}
FAILED=""

fetch() { # fetch <输出文件> <候选URL...>
  local out="$1"; shift
  [ -s "$out" ] && { echo "[skip] $out 已存在"; return 0; }
  for url in "$@"; do
    echo "[get ] $url"
    if curl -fL --retry 5 --retry-all-errors -C - --connect-timeout 20 --speed-time 60 --speed-limit 1024 -o "$out.part" "$url"; then
      mv "$out.part" "$out"; return 0
    fi
    echo "[warn] 失败，尝试下一源"
  done
  echo "[FAIL] $out 所有源均失败"; FAILED="$FAILED $out"; return 0
}

GH_ASR=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
GH_KWS=https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models
KOKORO=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1

# ---------- STT：流式 zipformer small 双语 zh-en（~50MB）----------
D=sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16
fetch models/stt/$D.tar.bz2 "$GH_ASR/$D.tar.bz2"
[ -d models/stt/$D ] || tar -xjf models/stt/$D.tar.bz2 -C models/stt/

# ---------- KWS：zipformer KWS zh-en 3M（文本自定义关键词）+ wenetspeech 版备选 ----------
D=sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20
fetch models/kws/$D.tar.bz2 "$GH_KWS/$D.tar.bz2"
[ -d models/kws/$D ] || tar -xjf models/kws/$D.tar.bz2 -C models/kws/

D2=sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01
fetch models/kws/$D2.tar.bz2 "$GH_KWS/$D2.tar.bz2"
[ -d models/kws/$D2 ] || tar -xjf models/kws/$D2.tar.bz2 -C models/kws/

# ---------- TTS：Kokoro-82M ONNX（fp32 ~310MB + 音色库）----------
fetch models/tts/kokoro-v1.0.onnx "$KOKORO/kokoro-v1.0.onnx"
fetch models/tts/voices-v1.0.bin "$KOKORO/voices-v1.0.bin"

# ---------- VAD：silero（~2MB）----------
fetch models/vad/silero_vad.onnx "$GH_ASR/silero_vad.onnx"

echo; echo "=== 汇总 ==="; find models -type f \( -name "*.onnx" -o -name "*.bin" -o -name "*.tar.bz2" -o -name "tokens.txt" \) -printf "%-75p %10s bytes\n" | sort
if [ -n "$FAILED" ]; then echo "以下未完成（重跑脚本可断点续传）:$FAILED"; exit 1; fi
echo "完成。"
