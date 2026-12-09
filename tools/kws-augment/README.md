# KWS 距离与背景增强

复用工程中现有 Python 环境，无需新增模型权重。所有素材、临时文件和输出保存在 D 盘工程中。

```powershell
# 下载六段已核对来源页面 CC0 标记的公开 HQ MP3 预览，并转换 16kHz 单声道。
& .\tools\CosyVoice\.venv\Scripts\python.exe .\tools\kws-augment\prepare_backgrounds.py
# 首次先少量验证；同配置可继续运行，已有 WAV 按哈希验证后跳过。
& .\tools\qwen3-local\.venv\Scripts\python.exe .\tools\kws-augment\build_dataset.py --limit 80
& .\tools\qwen3-local\.venv\Scripts\python.exe .\tools\kws-augment\build_dataset.py --package
```

输入仅选定 CosyVoice 新增参考 80 条和 Qwen 多特征 80 条；不递归扫描解压副本，避免重复计数。输出 `raw音频/合成音频/KWS增强/距离背景增强12160条_20261209/`。

组合：160 个父音频，每个包含原始副本 1 条、1/3/5m 模拟各 1 条、四场景 × 三距离 × 12/18/24dB × 两个背景/房间变体，共 76 条，即 12,160 条。所有波形仍是待人工核听的候选。原始音频不修改。

距离采用未校准声学近似，不代表产品实机测量。按有效语音段混音，并用保存后的 PCM 残差核对 SNR（误差小于 0.2dB）。同一父样本各变体不能跨训练与验证；`split_group` 进一步按参考音色/音色描述分组，但不能据此证明真人身份独立。

背景语种、地域、许可、公开预览的有损性质和原音频核听要求均写入输出 README 和来源说明。所有源页面快照与下载哈希保存在 `backgrounds`。
