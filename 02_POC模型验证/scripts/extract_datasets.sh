#!/usr/bin/env bash
# 用法: bash scripts/extract_datasets.sh aishell|mobvoi|aishell3|musan
# 每个数据集解压到各自独立目录 datasets/<name>/（下载内容视为不可信，只读，不在此目录内执行任何程序）。
# tar 解压过程即 gzip 完整性校验：压缩流损坏会以非零退出码失败。
set -u
cd "$(dirname "$0")/.."
A=datasets/_archives
what="${1:-}"
case "$what" in
  aishell)
    # 官方划分不看说话人编号（编号不连续，还有 S09xx），而看每个说话人压缩包内部的顶层目录: train/ dev/ test/。
    # 做法: 先解出 400 个内层压缩包（约 15GB，临时），只对内部含 test/ 的解出 wav，其余直接删除。
    # tar 解压外层的过程等于校验 15GB 压缩流的完整性。
    D=datasets/aishell1; mkdir -p "$D"
    tar -xzf $A/resource_aishell.tgz -C "$D"
    tar -xzf $A/data_aishell.tgz -C "$D" --wildcards 'data_aishell/transcript/*' 'data_aishell/wav/*.tar.gz'
    n_test=0
    for f in "$D"/data_aishell/wav/S*.tar.gz; do
      top=$(tar -tzf "$f" 2>/dev/null | head -1)
      case "$top" in
        test/*) tar -xzf "$f" -C "$D/data_aishell/wav/" && n_test=$((n_test+1)) ;;
      esac
      rm -f "$f"
    done
    echo "test 说话人数: $n_test | test wav 数: $(find "$D/data_aishell/wav/test" -name '*.wav' 2>/dev/null | wc -l)"
    ;;
  mobvoi)
    D=datasets/mobvoi; mkdir -p "$D"
    tar -xzf $A/mobvoi_hotword_dataset_resources.tgz -C "$D"
    tar -xzf $A/mobvoi_hotword_dataset.tgz -C "$D"
    echo "wav 文件数: $(find "$D/mobvoi_hotword_dataset" -name '*.wav' | wc -l)"
    ;;
  aishhell3|aishell3)
    D=datasets/aishell3; mkdir -p "$D"
    tar -xzf $A/data_aishell3.tgz -C "$D"
    ;;
  musan)
    D=datasets/musan; mkdir -p "$D"
    tar -xzf $A/musan.tar.gz -C "$D"
    ;;
  *)
    echo "用法: $0 aishell|mobvoi|aishell3|musan"; exit 1
    ;;
esac
echo "解压完成: $what"
