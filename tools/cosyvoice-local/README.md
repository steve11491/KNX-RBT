# CosyVoice 3 本地合成

本目录是产品唤醒词的 Windows 合成入口。当前工程位于 `D:\DDRC\tap_machine`。官方代码位于相邻的 `../CosyVoice`，不纳入主仓库；Python 本体、虚拟环境、依赖缓存和运行临时文件均放在项目目录。权重下载与环境安装分开执行。

## 安装环境

在 PowerShell 中执行 `& .\tools\cosyvoice-local\安装环境.ps1`。

工程搬迁后执行 `& .\tools\cosyvoice-local\安装环境.ps1 -Repair`，利用缓存按锁定版本重装依赖、修复命令入口。脚本优先使用锁定版本，Python 3.10.20 安装在 `runtime/python`，虚拟环境启用 uv 的 relocatable 模式。后续操作无需依赖旧 E 盘目录。

使用 Python 3.10、PyTorch 2.3.1 CUDA 12.1，以及官方依赖的 Windows 推理子集。训练用 DeepSpeed、TensorRT 和 vLLM 不安装。`pyworld` 使用有 Windows 轮子的 0.3.5；构建时固定 setuptools 以兼容官方旧版 Whisper。`wetext/ttsfrd` 不安装，唤醒词按原文送入模型。

## 启动

双击 `启动界面.cmd`，或执行 `& .\tools\cosyvoice-local\启动合成界面.ps1`。浏览器打开 <http://127.0.0.1:7863>。服务仅监听本机，不启用公开分享。

输入录音、方言、语速和每行一条的目标文本。已有录音来自 `raw音频/人声音频`，也可上传参考文件。M4A 由项目环境内的 FFmpeg 转成 16kHz 单声道 WAV，原文件保留。参考录音最多 30 秒。

普通话且填写了准确参考原文时使用 zero-shot；其余使用官方 `inference_instruct2`。年龄和性别取决于参考声音，不把更换随机种子当成独立真人说话人。青海话未列入官方支持指令。

输出在 `raw音频/合成音频/CosyVoice3/日期_批次/`：原始 24kHz WAV、用于 KWS 的 16kHz WAV、`manifest.jsonl`。记录目标文字、请求方言、参考音频哈希、种子、模型版本和耗时。合成候选均标记“待人工核听”。

## 模型和首批音频

2026-12-09：模型已完整下载到 `tools/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B`，大权重经 SHA256 校验，与记录的官方版本一致。使用 ModelScope 官方下载源解决 Hugging Face 大文件连接问题；下载版本和文件哈希见模型目录的 `download-info.json`。

首批普通话试听位于 `raw音频/合成音频/CosyVoice3/首批普通话_20261209`，包含“小诺小诺”“康伴康伴”的 16kHz 单声道 PCM16 WAV、24kHz 原始 WAV 和生成记录。音色参考用户普通话录音；样本仍需人工核听，不计作独立真人验收集。

新增四段普通话参考的批处理脚本为 `generate_reference_batch.py`：每段生成两个目标词、五档语速、每档两次，共 80 条，输出至 `raw音频/合成音频/CosyVoice3/新增参考音轨80条_20261209`。可中断续跑，参考内容改变时会要求使用新输出目录。运行方式：

```powershell
& .\tools\CosyVoice\.venv\Scripts\python.exe .\tools\cosyvoice-local\generate_reference_batch.py
& .\tools\CosyVoice\.venv\Scripts\python.exe .\tools\cosyvoice-local\inspect_audio.py --input-dir 'raw音频\合成音频\CosyVoice3\新增参考音轨80条_20261209\wav16k' --pattern '*.wav' --output 'raw音频\合成音频\CosyVoice3\新增参考音轨80条_20261209\asr-review.json' --no-prompt --resume --threads 2
# 核对脚本使用已安装 pypinyin 的 Qwen 独立环境，不会加载 Qwen 模型。
& .\tools\qwen3-local\.venv\Scripts\python.exe .\tools\cosyvoice-local\review_reference_batch.py
```

输出包含可筛选的 `试听索引.html` 和 16kHz 音频压缩包；格式检查与自动转写不能替代人工核听。同一参考音色的衍生样本应放在同一个训练/验证/测试划分。

权重未下载完成时，界面可以启动；点击合成会明确提示缺少的文件，不会自动下载。

如果需要另存到其他硬盘，可显式指定目标目录下载：

```powershell
# 将 X: 替换成实际外置硬盘盘符
& .\tools\CosyVoice\.venv\Scripts\python.exe .\tools\cosyvoice-local\download_model.py --source modelscope --model-dir 'X:\voice-models\Fun-CosyVoice3-0.5B'
```

启动前指定同一路径：

```powershell
$env:COSYVOICE_MODEL_DIR = 'X:\voice-models\Fun-CosyVoice3-0.5B'
& .\tools\cosyvoice-local\启动合成界面.ps1
```

官方代码版本：`074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`；Matcha-TTS 子模块：`dd9105b34bf2be2230f4aa1e4769fb586a3c824e`。模型下载器会记录下载时的模型版本；仅下载普通推理所需文件，跳过 RL 及 TensorRT 备选权重。
