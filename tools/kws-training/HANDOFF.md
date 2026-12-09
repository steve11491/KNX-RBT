# KWS ONNX 模型与工程交接

交接日期：2026-12-09。目标唤醒词为 **“小诺小诺”**、**“康伴康伴”**，完整重复两次；当前规则将单次“小诺”或“康伴”作为非唤醒。推荐开发模型为 [`models/20261209/stage_12db`](models/20261209/stage_12db)。

## 交付目录

| 路径 | 内容 |
|---|---|
| `models/20261209/baseline_clean/` | 干净正样本微调后的 3 个 ONNX |
| `models/20261209/stage_24db/` | 在前一阶段基础上加入距离模拟与 24dB 数据 |
| `models/20261209/stage_18db/` | 再加入 18dB 数据 |
| `models/20261209/stage_12db/` | 再加入 12dB 数据，当前推荐 |
| `models/20261209/evaluation-summary.json` | 原模型及四阶段的全量开发评测汇总 |
| `models/20261209/SHA256SUMS` | 模型、配置及汇总文件的 SHA256 |
| `models/20261209/UPSTREAM_MODEL_CARD.md` | 基础模型发布者的原始模型说明 |
| `run_wav.py` | 可独立运行的 WAV 流式推理脚本 |
| `requirements-eval.txt` | 固定版本的推理环境依赖 |
| `README.md` | 本地数据准备、训练、导出及评测流程 |

每个阶段目录均包含以下完整配套文件，不要跨阶段混用 encoder、decoder、joiner：

```text
encoder-trained-chunk-8-left-64.onnx
decoder-trained-chunk-8-left-64.onnx
joiner-trained-chunk-8-left-64.onnx
tokens.txt
keywords_two.txt
export-info.json
```

12 个 ONNX 总计约 51.3 MiB，均为完整二进制文件，使用普通 Git 获取，不依赖 Git LFS。未提交真人录音、合成音频、增强数据、逐条数据清单、PyTorch 检查点、虚拟环境和下载缓存。上述数据及训练记录仍保留在原机器本地。

## 克隆后直接试跑

从仓库根目录执行。以下命令要求系统已有 Python 3.10，建议将仓库和 Python 放在英文路径。已有本工程 `.venv` 时可跳过创建和安装。

```powershell
python -m venv tools/kws-training/.venv
& ./tools/kws-training/.venv/Scripts/python.exe -m pip install -r ./tools/kws-training/requirements-eval.txt
& ./tools/kws-training/.venv/Scripts/python.exe ./tools/kws-training/run_wav.py --model-dir ./tools/kws-training/models/20261209/stage_12db 'D:/recordings/my_voice.wav'
```

输入必须为 **16,000Hz、单声道 WAV**；脚本拒绝其他采样率和声道数，不静默转换。可在最后连续传入多个 WAV 路径。脚本先校验三个 ONNX 的哈希，然后输出 JSON，每个输入文件一行，例如：

```json
{"path":"D:/recordings/my_voice.wav","threshold":0.25,"duration_seconds":3.2,"events":["小诺小诺"]}
```

`events: []` 表示未触发。每条音频末尾补 0.66 秒静音，触发后 reset stream，与本次开发评测一致。文件片段试跑不等同于产品连续录音测试；集成麦克风时需持续维护流状态。

推理只需要 sherpa-onnx 1.12.40、NumPy、SoundFile 等固定依赖，不需要安装 PyTorch、CUDA、k2、CosyVoice 或 Qwen。脚本会将小型词表复制到 Python 所在目录的临时子目录，以绕过 Windows 原生词表读取器的中文路径问题；该目录需可写。

## 接入参数与校验

| 项目 | 值 |
|---|---|
| 后端 | sherpa-onnx `KeywordSpotter`，CPU，2 线程 |
| 特征 | 16kHz 单声道，80 维 Fbank |
| 模型 | Zipformer 流式转导模型，约 3.2M 参数 |
| 流式结构 | chunk 8，left context 64，decoder context 2 |
| `keywords_threshold` | 0.25，调整会改变唤醒与误唤醒结果 |
| `keywords_score` | 1.0 |
| 输入切块 | 每次 1,280 个样本，即 80ms；不是端到端延迟承诺 |
| 模型精度 | 浮点 ONNX，未量化 |

各阶段通过 ONNX 格式检查和 PyTorch/ONNX CPU 数值对比；未训练的同源检查点还与官方发布的 ONNX 做过数值对照。详细误差和文件哈希见各目录 `export-info.json`。`checkpoint` 中的 `not-distributed:` 表示对应训练权重仅在原机器保存。

可在仓库根目录校验全部发布文件：

```powershell
$taskModelRoot = './tools/kws-training/models/20261209'
Get-Content "$taskModelRoot/SHA256SUMS" -Encoding utf8 | ForEach-Object {
    $taskFields = $_ -split '  ', 2
    $taskActual = (Get-FileHash -LiteralPath (Join-Path $taskModelRoot $taskFields[1]) -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($taskActual -ne $taskFields[0]) { throw "文件校验失败：$($taskFields[1])" }
}
```

本次在 Windows CPU 流式推理及 RTX 4060 Laptop GPU 训练环境验证。未验证 RK3588、Android、NPU 或量化模型的运行效果和延迟。现有工程旧模型未被覆盖；应用需要显式配置本次模型和两个关键词文件。

## 开发评测结果

所有阶段使用同一来源分组隔离的合成开发集、相同阈值 0.25，正样本 2,736 条、负样本 40 条：

| 模型 | 正样本命中 | 命中率 | 负样本误触发事件 |
|---|---:|---:|---:|
| 原始预训练模型 | 2203/2736 | 80.52% | 0 |
| 干净数据微调 | 2616/2736 | 95.61% | 0 |
| 加入 24dB | 2692/2736 | 98.39% | 0 |
| 加入 18dB | 2701/2736 | 98.72% | 0 |
| 加入 12dB，推荐 | 2720/2736 | **99.42%** | 0 |

推荐版本按词语和条件细分如下，各切片有重叠，不能相加：

| 条件 | 命中 / 正样本 | 命中率 |
|---|---:|---:|
| 小诺小诺 | 1352/1368 | 98.83% |
| 康伴康伴 | 1368/1368 | 100.00% |
| 原始干净音频 | 36/36 | 100.00% |
| 模拟 1m | 898/900 | 99.78% |
| 模拟 3m | 896/900 | 99.56% |
| 模拟 5m | 890/900 | 98.89% |
| SNR 12dB | 851/864 | 98.50% |
| SNR 18dB | 863/864 | 99.88% |
| SNR 24dB | 862/864 | 99.77% |

干净版在 36 条原始干净音频上已全部命中；95.61% 是在包含噪声与距离模拟的完整开发集上的成绩。干净版的 120 条漏唤醒中，116 条为含噪增强，4 条为安静距离模拟。最终版本剩余 16 条漏唤醒均为“小诺小诺”，集中于两条基础音频的增强版本，本地保留逐条记录供复查。

## 训练来源与结论范围

基础权重来自 [pkufool/icefall-kws-zipformer-zh-en-3M-2025-12-20](https://modelscope.cn/models/pkufool/icefall-kws-zipformer-zh-en-3M-2025-12-20)，对应检查点 `pretrained-epoch-13-avg-2.pt`，SHA256 为 `62188d073aaf7ec33f85a2c1e1f2a75751658743daeb203f17241ec3bf4ff6eb`。发布者模型卡原文已随目录保留，其中声明 Apache License 2.0。Icefall 配方提交为 `6e15e85cd0792f89d64907dc31226f3d54ccecea`。

训练按干净、24dB、18dB、12dB 顺序续训，每阶段 100 步，最终累计 400 步；未遍历每条增强音频。学习率 3e-5，AdamW，梯度累积 4，类别/父样本均衡抽样。训练入口、依赖版本与导出脚本随工具目录交接；重新训练还需本地数据和未上传的上游依赖，单独克隆本仓库可直接推理，不能直接复现数据训练。

用户通过聊天批量确认了 160 条基础正样本与 180 条负样本，记录为 `user_chat_bulk`，未记录为逐条试听。训练/开发按参考音色或生成描述组隔离，组不等于认证的真人身份。

**99.42% 只代表合成开发表现，尚不构成真人 97% 的产品验收。** 2,736 条正样本来自仅 36 条基础音频及其增强；部分开发数据用于检查点与阶段选择，训练和开发可能共享背景素材。1m/3m/5m 是未校准模拟。40 条负样本合计仅 157.76 秒，零误触发不能证明长期误唤醒为零。各阶段同时增加了训练步数和增强条件，当前实验不能单独量化数据增强的收益。

后续工作是采集独立真人、实际产品麦克风的 1m/3m/5m 呼叫，以及较长的日常对话、电视和环境负录音；固定独立最终测试人群，并与甲方明确误唤醒上限，再联合确定工作阈值。
