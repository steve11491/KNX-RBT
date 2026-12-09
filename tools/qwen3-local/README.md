# 多特征唤醒词合成（Qwen3-TTS VoiceDesign）

使用官方 `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`，通过声音描述直接生成新音色。与 CosyVoice 使用独立的 uv 环境；Python、CUDA 依赖、模型、缓存及临时目录均位于 D 盘工程中。

## 生成计划

20 组声音描述 × 2 个唤醒词 × 2 种发声方式，共 80 条普通话合成候选：

| 请求属性 | 条数 |
|---|---:|
| 小诺小诺 / 康伴康伴 | 各 40 |
| 男声感 / 女声感 | 各 40 |
| 老年感 / 中年感 / 年轻成人感 | 40 / 24 / 16 |
| 自然呼叫 / 轻声慢读 | 各 40 |

声音描述覆盖低沉、清亮、轻微沙哑、鼻音、气息感等特征。年龄和性别字段记录生成指令的目标听感，不是已验证的真人属性；同一描述分组的多次生成也不保证是同一说话人身份。所有候选均保留“待人工核听”状态，不作为独立真人验收集。

## 使用

在工程根目录执行：

```powershell
& .\tools\qwen3-local\安装环境.ps1
# 下载官方模型；复用已有的校验下载工具
& .\tools\CosyVoice\.venv\Scripts\python.exe .\tools\qwen3-local\download_model.py
# 先验证两条，再续跑到全部 80 条
& .\tools\qwen3-local\.venv\Scripts\python.exe .\tools\qwen3-local\generate_dataset.py --limit 2
& .\tools\qwen3-local\.venv\Scripts\python.exe .\tools\qwen3-local\generate_dataset.py
```

生成程序按 `manifest.jsonl` 断点续跑，并检查已有文件哈希。模型按 BF16 和单条生成配置加载，不需要安装 FlashAttention。

输出目录：`raw音频/合成音频/Qwen3TTS/多特征80条_20261209/`。

- `wav16k/`：80 条用于 KWS 的 16kHz、单声道 PCM16 WAV。
- `original24k/`：对应的原始采样率版本。
- `试听索引.html`：可按年龄、性别目标风格筛选试听。
- `generation-plan.json`：固定生成计划。
- `manifest.jsonl`：目标词、声音描述、种子、模型版本、时长、增益和文件哈希。
- `summary.json`：数量和分布。

## 自动核对

复用已安装的本地 Whisper base 做辅助转写；录音和生成语音不上传外部服务：

```powershell
& .\tools\CosyVoice\.venv\Scripts\python.exe .\tools\cosyvoice-local\inspect_audio.py --input-dir '.\raw音频\合成音频\Qwen3TTS\多特征80条_20261209\wav16k' --pattern '*.wav' --output '.\raw音频\合成音频\Qwen3TTS\多特征80条_20261209\asr-review.json' --no-prompt
& .\tools\qwen3-local\.venv\Scripts\python.exe .\tools\qwen3-local\review_dataset.py
```

自动核对检查格式、时长、非静音、重复波形，并标记转写文字一致、无调拼音近音一致或需要优先核听。品牌词可能被转写成同音字或英文，自动转写不能代替人工判断发音。

官方资源：[代码和调用说明](https://github.com/QwenLM/Qwen3-TTS)、[模型及 Apache 2.0 许可](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign)。下载器记录具体模型版本与 SHA256。
