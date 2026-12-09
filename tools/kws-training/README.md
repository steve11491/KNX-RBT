# KWS 筛选、负样本与训练前准备

**接手推理请先读 [模型交接文档](HANDOFF.md)**。四阶段完整 ONNX 位于 [`models/20261209`](models/20261209)，推荐 `stage_12db`；可直接克隆后使用 `run_wav.py`，无需训练数据。本文其余内容描述原机器的数据准备和训练流程，相关数据、运行缓存、PyTorch 检查点及 `results` 大包保留本地。

2026-12-09，用户在聊天中明确要求“都通过了，别让我一个个点”。已据此批量确认 160 条基础正样本与 180 条负样本，记录方式为 `user_chat_bulk`；不把该操作记为逐条试听。状态以 `runtime/human-review.json` 及分阶段导出清单为准，原始生成清单中的候选质量标记保留作历史记录。

批量确认后可直接进行合成开发实验，仍保留文件哈希、标签、分组和信噪比阶段检查。真人实机验证数据未补齐时，开发实验不代表产品验收。

当前产品使用 sherpa-onnx Zipformer 开放词表 KWS。已下载匹配的 PyTorch 平均权重与词典至 `trainable-model`，并核对 ModelScope 上游 SHA256。以 `weights_only=True` 安全读取后有 341 个张量，合计 3,219,385 个张量元素；不是完整优化器续训状态。Icefall GPU 训练链路已验证，首轮四阶段训练已完成，真实验证数据仍待采集。官方说明：[KWS](https://k2-fsa.github.io/sherpa/onnx/kws/index.html)、[训练与微调入口](https://k2-fsa.github.io/sherpa/intro.html)。

## 1. 人工核听

双击 `启动人工核听.cmd`，打开 <http://127.0.0.1:7864>。服务只监听本机；已经运行时不要重复启动。

先核听原始 160 条正样本，再处理新生成的负样本。正样本必须清楚完整地念出“小诺小诺”或“康伴康伴”，不能漏字、多字或只念一次。当前判定规则将单次“小诺”“康伴”作为不完整呼叫的负样本候选；若产品希望单次呼叫也唤醒，必须先调整规则及负样本标签。

如需逐条修改，实际试听后勾选确认并按“通过”或“剔除”；剔除需备注原因。也支持用户在聊天中明确授权批量确认，单独记录批量来源，而不要求重复逐条点击。有歧义的 ASR 转写只用于排序，绝不自动通过。决定保存于 `runtime/human-review.json`，并保留审计日志。原 WAV 不修改。文件哈希改变后原决定失效。

页面中“刷新清单”会加入后台新生成的负样本。负样本同样需要核听，尤其要排除 TTS 意外重复出完整唤醒词的情况。

## 2. 初批负样本

`generate_negatives.py` 复用已有 Qwen3-TTS VoiceDesign 权重，20 个音色描述 × 8 个文本，共 160 条；包含不完整呼叫、近音词、普通句子。精确同音的完整目标词不作为负样本。另有 12 段来自现有六个 CC0 背景素材的 10 秒片段，以及 8 段白噪声，共 180 条候选。语音文本是拟定内容，仍须核听实际生成音频。

```powershell
& .\tools\qwen3-local\.venv\Scripts\python.exe .\tools\kws-training\generate_negatives.py
```

输出 `raw音频/合成音频/KWS训练准备/负样本候选180条_20261209`。背景来源与前一批增强相同，不能作为完全独立的真实噪声测试集；还需要现场普通对话、电视播放和误触发片段等真实负样本。

## 3. 导出人工通过的分阶段清单

页面按“导出已通过样本的分阶段清单”，或执行：

```powershell
& .\tools\kws-training\.venv\Scripts\python.exe .\tools\kws-training\workflow.py
```

只有用户通过的父样本可以纳入，支持逐条或聊天批量确认；拒绝或待确认的父样本及其全部子样本均排除。清单保留具体确认方式，增强子样本也不被虚构为逐条试听通过。

输出 `raw音频/合成音频/KWS训练准备/人工筛选与分阶段清单_20261209`：

- `baseline_clean.jsonl`：通过的干净正样本与负样本。
- `stage_24db.jsonl`：加入仅距离/混响和 24dB 正样本。
- `stage_18db.jsonl`：在上一阶段基础上加入 18dB。
- `stage_12db.jsonl`：再加入 12dB。
- `synthetic_dev.jsonl`：各阶段保持固定的合成开发验证清单；不是产品验收集。
- `workflow-status.json`：实际核听数量、未满足条件、真实验证集状态；未通过样本时输出为空，不伪造可训练数据。

同一参考哈希 / Qwen 描述组的所有正、负样本及增强版本固定在同一划分。描述组不等于认证的真人身份。合成开发集与训练集可能共享背景来源，不能据其成绩宣称达到真人泛化或 97% 产品验收。

`label` 是模型中性的唤醒类别，`transcript` 是语音内容；Zipformer 是转导模型，需要专门适配，不应直接将 `non_wake` 当作语音转写训练。纯背景的转写为空，训练配方需支持。每阶段的 `sampling_weight` 先按非唤醒/小诺/康伴分配 50%/25%/25% 的抽样质量，再均衡到每个父样本及其兄弟增强。只有部分标签存在时会重新归一化。训练数据加载器必须实际使用这些权重，不能仅按清单长度均匀采样。

## 4. 现有预训练模型基线

官方中英 3M ONNX 已恢复到 `02_POC模型验证/models/kws`。模型来源、归档 SHA256 与文件哈希保存在 `runtime/baseline-model.json`；未验证独立发布的归档摘要。两条目标词配置为 `keywords_two.txt`，原工程产品词表不改动。Windows C++ token 读取器对中文路径不可靠，使用内容一致的 ASCII 路径副本 `runtime/baseline-tokens.txt`。

```powershell
& .\tools\kws-training\.venv\Scripts\python.exe .\tools\kws-training\evaluate_baseline.py --smoke
# 只有人工通过的正、负样本都存在时才评测。
& .\tools\kws-training\.venv\Scripts\python.exe .\tools\kws-training\evaluate_baseline.py
```

测五档阈值，记录逐次触发事件（触发后 reset stream）、正样本命中率和负样本每小时误触发次数。片段总时长不包含人工补的尾静音。输出属于已核听候选的诊断，不是训练成果或真人验收。

截至准备本流程时，误唤醒上限尚无甲方明确指标，记录为 null；不擅自设定通过阈值。97% 唤醒率需要在指定阈值、设备、距离、噪声和独立真人数据上统计。

## 5. 真人实机验证与实际训练

采集说明见 `raw音频/人声音频/真人实机验证_待采集/README.md`。训练前需要固定验证与最终测试的人和场景；最终测试不参与调参。1/3/5m 物理录音不能由模拟样本替代。

已按用户聊天批量确认执行首轮合成开发训练，四阶段各 100 步。确认方式和真实验证状态保存在分阶段目录的 `workflow-status.json`，实际训练以 `runtime/experiments/*/run.json` 为准。真实验证录音尚未采集，不作为本次开发实验的虚构验收材料。

## 6. D 盘 WSL GPU 训练环境

使用已有 Ubuntu WSL 的系统入口，Linux Python 3.10.20、独立环境 `.venv-wsl`、依赖缓存及所有临时文件均位于 D 盘工程中。没有向 C 盘的 WSL 系统安装 CUDA Toolkit 或大型 Python 训练依赖。

当前固定主依赖：PyTorch / torchaudio 2.6.0+cu124，k2 1.24.4.dev20250715+cuda12.4.torch2.6.0，Lhotse 1.32.0，kaldi-native-fbank 1.23.3。实际完整版本见 `requirements-linux-lock.txt`。官方 Icefall 源码位于 `icefall`，提交 `6e15e85cd0792f89d64907dc31226f3d54ccecea`。Linux uv 0.12.1 来自 PyPI 官方 wheel，归档 SHA256 `27211df9b277f440dea438a4e525ba40250fb721ad39b8927eefc2d91f9aea15`。

```powershell
# 已配置的机器上可跳过安装。该脚本支持继续安装并复用缓存。
wsl -d Ubuntu --exec bash /mnt/d/DDRC/tap_machine/tools/kws-training/setup_linux.sh
# 加载本项目的缓存路径和 CUDA 动态库路径，再检查 GPU 前向/反向链路。
wsl -d Ubuntu --exec bash -lc 'source /mnt/d/DDRC/tap_machine/tools/kws-training/linux_env.sh; /mnt/d/DDRC/tap_machine/tools/kws-training/.venv-wsl/bin/python /mnt/d/DDRC/tap_machine/tools/kws-training/check_linux_runtime.py'
```

验证报告为 `runtime/linux-runtime-check.json`，记录严格权重匹配、混合语音/背景及全背景批次的 RNN-T 梯度、空白路径解析值与 padding 校验、80 维特征、实际 GPU 和存储路径。测试使用随机输入，执行反向传播但不执行优化器更新，未更新产品权重。检查点携带的 CTC 辅助头完整保留，当前 KWS 微调目标使用 RNN-T 路径。

上游标准裁剪 RNN-T 对全空转写批次不适用；`rnnt_objective.py` 对空转写使用唯一有效的全 blank 路径负对数概率，并保留 smoothed 辅助目标，不为纯背景伪造音素标签。

## 7. 经过核听后的小规模开发实验入口

`training_data.py` 会再次核验人工确认、父子来源、波形哈希、目标文本、SNR 阶段、抽样权重和分组；Windows 清单中的 D 盘路径会转换到 WSL 的 `/mnt/d`。

```powershell
wsl -d Ubuntu --exec bash -lc 'source /mnt/d/DDRC/tap_machine/tools/kws-training/linux_env.sh; /mnt/d/DDRC/tap_machine/tools/kws-training/.venv-wsl/bin/python /mnt/d/DDRC/tap_machine/tools/kws-training/finetune_stage.py --stage baseline_clean --check-only'
```

只有数据检查通过，且明确选择做合成开发实验时，才使用下面的实际微调命令：

```powershell
wsl -d Ubuntu --exec bash -lc 'source /mnt/d/DDRC/tap_machine/tools/kws-training/linux_env.sh; /mnt/d/DDRC/tap_machine/tools/kws-training/.venv-wsl/bin/python /mnt/d/DDRC/tap_machine/tools/kws-training/finetune_stage.py --stage baseline_clean --synthetic-development --steps 100'
```

此命令会实际更新新模型，使用逐父样本/类别加权抽样、按帧归一化损失、梯度裁剪和固定合成开发子集，输出到新的 `runtime/experiments/阶段_UTC时间`，保留原始检查点。默认 AdamW 学习率 3e-5、梯度累积 4，是开发起点，未声称是最优产品配方。开发子集固定为负样本 30 条、每个唤醒词 15 条，并优先覆盖不同父样本；开发损失按 50%/25%/25% 类别权重汇总，避免被大量正样本增强淹没。实际执行情况以 `runtime/experiments/*/run.json` 和历史日志为准。

后续阶段依次为 `stage_24db`、`stage_18db`、`stage_12db`。必须提供上一个阶段的 `best.pt` 至 `--initial-checkpoint`。实际抽听后可使用 `--confirm-augmentation-spot-check`；用户已授权批量通过其来源及增强数据时，可使用 `--use-bulk-source-approval`，该方式会逐父样本核对聊天确认记录，并如实保留“未逐条试听”状态。缺少任一目标类别、负样本、固定开发数据或明确用户确认时，入口会拒绝启动。

训练输出的开发损失不是唤醒率或误唤醒率。得到训练权重后仍需导出 ONNX、在固定数据上进行流式 KWS 评测，并用独立真人实机录音验证。合成开发实验不能代替产品验收，也不会自动写出“达到 97%”的结论。

## 8. ONNX 导出与固定开发集对比

`export_checkpoint.py --checkpoint <best.pt> --output <目录>` 使用官方流式导出封装，生成 encoder / decoder / joiner，并做 ONNX 格式与 PyTorch/ONNX CPU 数值对照。未训练控制模型还用 `--reference-dir` 对照了官方发布模型。封装须显式设为 eval，避免导出后恢复 train 模式、导致 dropout 干扰对照。

`evaluate_baseline.py` 支持 `--model-dir`、`--manifest`、`--thresholds` 和 `--output-prefix`。对比清单只接受 `synthetic_dev` 的来源组，且与训练组无交集；固定阈值 0.25、相同关键词和流式解码参数。原始 340 条整体诊断与独立来源组的开发对比分开保存，不能用包含训练样本的整体命中率当作微调后的泛化成绩。

首轮汇总入口 `summarize_experiment.py`，结果位于 `results/20261209_first_round`。全量固定开发集为 2,736 条正样本和 40 条负样本，正样本来自 36 条基础音频及增强。干净开发套件为 36 条正样本和 40 条负样本；含噪开发子集为 30 条正样本和 30 条负样本。三个套件存在重叠，不能相加成独立样本数。开发候选依次按负样本误触发最少、距离/SNR 切片中最低命中率最高、全量命中率最高及较早阶段选取，最终仍需真人实机验证。

`run_wav.py --model-dir <导出目录> <16kHz单声道WAV>` 可直接试跑新录音，默认阈值 0.25，输出识别事件；输入不符合格式时会拒绝，不静默改变音频。
