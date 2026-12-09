# KNX-RBT · 康诺芯桌面健康机器人 端侧语音验证

康诺芯桌面健康机器人（康伴 K1）语音交互的端侧模型选型验证与 RK3588 板端 NPU 加速验证资料库。

覆盖三个语音项目：

| 项目 | 内容 | 结论详见 |
|---|---|---|
| **KWS**（语音唤醒） | Zipformer KWS 模型选型、唤醒词「小诺小诺」误触/漏评测测 | `02_POC模型验证/PLAN.md` |
| **STT**（语音识别/ASR） | FunASR Paraformer 系列 / SenseVoice / 流式 Zipformer 字错率评测 | 同上 |
| **TTS**（语音合成） | Kokoro / MeloTTS RTF 与音质评测、命令词合成 | 同上 |

以及 **RK3588 NPU 验证**：设备互联 → NPU 可行性 → Paraformer NPU 部署 → Android APK → 板端 CER/RTF 评测，见 `02_POC模型验证/report/RK3588_NPU语音识别加速验证总结.md`。

## 目录结构

```
├── 01产品方案/               产品设计方案文档
├── 02_POC模型验证/           PC 端 + RK3588 板端验证主目录
│   ├── PLAN.md               调研总报告（9 个模型评测数据与结论）
│   ├── configs/              唤醒词表 / 命令词表 / TTS 文本
│   ├── report/               分篇报告（结论、详细数据、复现步骤、踩坑记录）
│   ├── results/              基准测试结果（jsonl/csv 纯文本）
│   ├── review/               int8 量化数值独立核查脚本与结果
│   ├── scripts/              全部评测与复现脚本
│   ├── datasets/README.md    数据集下载源（数据不入库）
│   └── models/README.md      模型下载源（权重不入库）
├── 03RK3588/                 RKNN 运行库与板端工具（说明见其 README）
└── tools/                    RK3588 评测辅助脚本、设备配置与 APK 构建工程
```

## 快速复现

```bash
cd 02_POC模型验证
bash scripts/setup_env.sh               # Python 环境
bash scripts/download_datasets.sh min   # 数据集：MobvoiHotwords + AISHELL-1（约 32G）
bash scripts/download_models.sh         # KWS/STT/TTS/VAD 模型（sherpa-onnx 实测 URL）
bash scripts/download_funasr_models.sh  # FunASR 系列（hf-mirror）
python scripts/bench_stt_models.py      # 各识别模型 CER
python scripts/bench_kws.py             # 唤醒漏检/误触发
python scripts/bench_tts.py             # TTS RTF
```

## 数据集下载源

统一经 OpenSLR，CN 镜像优先（`openslr.magicdatatech.com`），`openslr.org` 回退，已封装在 `scripts/download_datasets.sh`：

| 用途 | 数据集 | OpenSLR 编号 | 体积 | 许可 |
|---|---|---|---|---|
| STT 评测 | AISHELL-1 | [SLR33](https://openslr.org/33/) | 15G | Apache-2.0 |
| KWS 评测 | MobvoiHotwords | [SLR87](https://openslr.org/87/) | 17G | Apache-2.0 |
| TTS 备用 | AISHELL-3 | [SLR93](https://openslr.org/93/) | 19G | Apache-2.0 |
| 噪声混合 | MUSAN | [SLR17](https://openslr.org/17/) | 11G | CC BY 4.0 |

## 模型下载源

预训练模型总览：**<https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html>**

| 类别 | 模型 | 下载源 |
|---|---|---|
| STT | sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16、silero_vad | [sherpa-onnx asr-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) |
| STT | FunASR Paraformer-large / large-Chuan(川话) / small、SenseVoice、流式 Paraformer | [hf-mirror.com/csukuangfj](https://hf-mirror.com/csukuangfj)（脚本 `download_funasr_models.sh`） |
| KWS | kws-zipformer-zh-en-3M-2025-12-20、kws-zipformer-wenetspeech-3.3M-2024-01-01 | [sherpa-onnx kws-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models) |
| TTS | vits-melo-tts-zh_en | [sherpa-onnx tts-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) |
| TTS | kokoro-v1.0.onnx、voices-v1.0.bin | [kokoro-onnx model-files-v1.1](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1) |

RKNN 运行库与板端组件来源见 `03RK3588/README.md`；工具链（adb/scrcpy/NDK/JDK）来源见 `tools/README.md`。

> ⚠️ 许可提示：FunASR 系列模型权重适用 FunASR Model Open Source License（非 Apache/MIT），商用前需法务确认。

## 真人唤醒词语料与合成

本地 CosyVoice 3 的环境安装、录音转换和合成界面入口见 [使用说明](tools/cosyvoice-local/README.md)。在当前工程目录运行 `& .\tools\cosyvoice-local\启动合成界面.ps1`，或双击该目录下的 `启动界面.cmd`。模型权重下载与环境安装分开进行。

按年龄感、性别感和发声方式设计的多特征合成候选，使用独立的 Qwen3-TTS VoiceDesign 环境，批量生成与核听说明见 [Qwen3-TTS 使用说明](tools/qwen3-local/README.md)。

人工确认、负样本、分组划分与干净/24dB/18dB/12dB 分阶段训练见 [KWS 训练说明](tools/kws-training/README.md)。已按用户聊天批量确认完成首轮 400 步开发训练；[模型交接文档](tools/kws-training/HANDOFF.md) 包含推理命令、完整性校验和评测结果，[四阶段 ONNX](tools/kws-training/models/20261209) 已随仓库提供，推荐 `stage_12db`。数据集、训练检查点和缓存不上传。合成开发结果不代表真人产品验收。

## 版本记录

- 2026-12-02：PC 端 9 模型评测完成（`PLAN.md`）
- 2026-12-03：RK3588 板端 NPU 验证完成（`report/RK3588_NPU语音识别加速验证总结.md`）
