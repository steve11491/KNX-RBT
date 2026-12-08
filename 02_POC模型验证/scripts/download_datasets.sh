#!/usr/bin/env bash
# 用法: bash scripts/download_datasets.sh [min|full]
#   min  = MobvoiHotwords(SLR87, 17G) + AISHELL-1(SLR33, 15G)   —— KWS/STT 必需，约 32G
#   full = min + AISHELL-3(SLR93, 19G) + MUSAN(SLR17, 11G)      —— 约 62G
# 只下指定资源（并行下载用）: DATASETS="87" bash scripts/download_datasets.sh
# 压缩包放 datasets/_archives/（只读；下载内容视为不可信数据，解压见 extract_datasets.sh）
# CN 镜像优先（openslr.magicdatatech.com），openslr.org 回退；断点续传；单文件失败不中止
set -u
cd "$(dirname "$0")/.."
MODE="${1:-min}"
ARCH=datasets/_archives
mkdir -p "$ARCH"
FAILED=""
CN=https://openslr.magicdatatech.com/resources
US=https://openslr.org/resources

fetch() { # fetch <SLR id> <文件名>
  local rid="$1"
  local fn="$2"
  local out="$ARCH/$fn"
  [ -s "$out" ] && { echo "[skip] $fn"; return 0; }
  for base in "$CN" "$US"; do
    echo "[get ] $base/$rid/$fn"
    if curl -fL --retry 5 --retry-all-errors -C - --connect-timeout 20 \
         --speed-time 60 --speed-limit 1024 -sS -o "$out.part" "$base/$rid/$fn"; then
      mv "$out.part" "$out"; echo "[ ok ] $fn $(date +%H:%M:%S)"; return 0
    fi
    echo "[warn] 失败，尝试下一源"
  done
  echo "[FAIL] $fn"; FAILED="$FAILED $fn"; return 0
}

if [ -n "${DATASETS:-}" ]; then
  LIST="$DATASETS"
elif [ "$MODE" = "full" ]; then LIST="87 33 93 17"; else LIST="87 33"; fi

for id in $LIST; do
  case "$id" in
    87) fetch 87 mobvoi_hotword_dataset_resources.tgz   # 标注/说话人/距离信息 6.3M（Apache-2.0）
        fetch 87 mobvoi_hotword_dataset.tgz             # KWS 主评测 17G
        ;;
    33) fetch 33 resource_aishell.tgz                   # lexicon/speaker-info 1.2M（Apache-2.0）
        fetch 33 data_aishell.tgz                       # STT 评测 15G
        ;;
    93) fetch 93 data_aishell3.tgz                      # TTS/多说话人 19G（Apache-2.0）
        ;;
    17) fetch 17 musan.tar.gz                           # 噪声混合 11G（CC BY 4.0）
        ;;
  esac
done

echo; echo "=== 汇总 $(date +%H:%M:%S) ==="; ls -lh "$ARCH"
if [ -n "$FAILED" ]; then echo "以下未完成（重跑脚本可断点续传）:$FAILED"; exit 1; fi
echo "下载完成。"
