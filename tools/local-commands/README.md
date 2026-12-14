# 六功能本地语音分类

当前使用“合成年龄音色为主、仅保留6/12/18/24/30dB”的修订集，路径由 `active-dataset.json` 指定。
最新加噪/距离变体删除-6dB后已合入当前训练，纯背景与干净语音继续保留。

使用已有合成年龄人声继续生成新的加噪、距离变体：

```powershell
& .\tools\qwen3-local\.venv\Scripts\python.exe tools/local-commands/augment_synthetic_voices.py
```

该批只读取187条已通过内容核对的直接合成年龄人声作前景，覆盖10种噪声、
6/12/18/24/30dB及1/3/5米模拟，保留28,050条WAV；不使用真人原录音或真人参考克隆作前景。
目录为 `音频/本地功能/合成声音/合成年龄人声_多噪声多距离_33660条_20261211`，
试听页可并排比较干净合成基线与新混音。该批正值SNR样本已合入当前训练清单。

已移除0dB波形，真人参考克隆派生项隔离到历史目录；保留187条直接设计年龄音色和三组真人原录音作为父语音。
功能指令按合成80%、真人20%采样，合成内部均衡青年/壮年/老年、男女声、声音描述和父语音。
真人1、2训练，真人3仅测试；默认训练与推理都读取当前修订集。

```powershell
& .\tools\qwen3-local\.venv\Scripts\python.exe tools/local-commands/prepare_positive_training.py
& .\tools\qwen3-local\.venv\Scripts\python.exe tools/local-commands/train.py
& .\tools\qwen3-local\.venv\Scripts\python.exe tools/local-commands/predict.py '音频/本地功能/人声/本地语音3'
```

以下保留首轮生成与实验流程作为历史说明；当前数量与规则以当前数据集中的 `README.md`、`policy.json` 为准。

处理 `音频/本地功能/人声/本地语音1、2、3` 的36条真人录音，输出到
`音频/本地功能/合成声音/六功能_20261211`。原始录音不覆盖。

| ID | 功能 | 两个主要说法 | 兼容录音中的说法 |
|---|---|---|---|
| 0 | 测量血压 | 测量血压 / 帮我测量血压 | |
| 1 | 测量血糖 | 测量血糖 / 帮我测量血糖 | |
| 2 | 测量体脂 | 测量体脂 / 帮我测量体脂率 | 帮我测量体脂、测量体脂率 |
| 3 | 测量腰围 | 测量腰围 / 帮我测量腰围 | |
| 4 | 测量血氧 | 测量血氧 / 帮我测量血氧 | |
| 5 | 测量心电图 | 测量心电图 / 检测心率 | 测量心率 |
| 6 | 非指令 | 闲聊、取消、查询及纯噪声 | 不启动功能 |

训练与合成在本机执行。Qwen3-TTS负责按声音描述生成青年、中年、老年男女声，
每种年龄与性别各两种目标音色。共144条功能指令、48条非指令，分配正常、慢速轻声、快速连读。
年龄与性别表示请求的听感，没有人工验证人口属性。
CosyVoice使用训练组中自动内容核对通过的真人参考生成两档语速的克隆候选。
每个通过自动内容核对的合成父音频，以及36条原始录音，生成0.8、1.0、1.2三档保音高变速。
每档包含干净语音及6场景×5档SNR，另外增加720条纯噪声。

场景是喧哗、市场、电视、白噪声、粉红噪声、风扇。
前三类复用工程已有带来源记录的场景录音；后三类为程序模拟。
SNR为0、6、12、18、24dB，以有效语音段RMS计算，保存PCM后核对误差小于0.2dB。
这里的前景基准包含原录音自带的噪声；该数值表示前景波形与新增背景的受控比例。
风扇模拟和外国市场/电视背景不能替代实际设备场景采集。

分组：真人1、2及八种声音描述用于训练；其余四种声音描述用于验证；真人3的12条MP3独立留作测试。
真人3及其衍生音频从不用于音色克隆、归一化拟合、分类器训练、模型选择或阈值选择。
同一声音描述的生成项以及同一参考真人的全部衍生项保持同一划分。
同一背景录音按时间区域分开训练、验证和测试，避免重用相同噪声片段。
原始录音使用用户文件名标签；自动转写有歧义的真人条目保留标记。
合成只使用自动转写文字/同音或同类别核对通过的条目，仍未完成人工核听。

模型采用已有本地Whisper base多语言编码器的冻结特征，训练一个七输出分类头。
分类头使用不同时间区间的均值与标准差特征，先训练干净语音，再加入高SNR，最后加入全部噪声。
每段指令经边缘静音处理后最长8秒。模型选择与拒识阈值只看验证集。
这是离线短指令分类器；尚未集成流式VAD、设备控制、RKNN或安卓App。
测试组只有一个真人和12条原录音，增强条目相互相关，不能视为独立用户规模的产品验收。

在 `D:\DDRC\tap_machine` 下运行：

```powershell
$cosy = '.\tools\CosyVoice\.venv\Scripts\python.exe'
$qwen = '.\tools\qwen3-local\.venv\Scripts\python.exe'
& $cosy tools/local-commands/prepare.py
& .\tools\kws-training\.venv\Scripts\python.exe tools/local-commands/verify.py originals
& $qwen tools/local-commands/synthesize.py design
& $cosy tools/local-commands/synthesize.py clone
& .\tools\kws-training\.venv\Scripts\python.exe tools/local-commands/verify.py design
& .\tools\kws-training\.venv\Scripts\python.exe tools/local-commands/verify.py clone
& $qwen tools/local-commands/test_pipeline.py
& $qwen tools/local-commands/augment.py
& $qwen tools/local-commands/train.py
& $qwen tools/local-commands/predict.py '音频/本地功能/人声/本地语音3' --output '音频/本地功能/合成声音/六功能_20261211/model/原始MP3分类.json'
```

也可执行 `& .\tools\local-commands\run.ps1` 串联全部阶段；已有合成批次可用 `-FinishExistingBatch` 从内容复核开始。

现有环境分别为CosyVoice PyTorch 2.3.1+CUDA12.1、Qwen PyTorch 2.6.0+CUDA12.4。
分类器复用Qwen环境和CosyVoice环境已安装的Whisper包、`base.pt`。
内容复核另使用 [sherpa 官方提供的 SenseVoice int8](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)，
首次下载约163MB，运行于现有KWS评测环境，下载来源和文件哈希保存在 `runtime/sensevoice`。
GPU用于合成与训练；`predict.py`默认CPU，也可指定 `--device cuda`。

输出包含 `labels.json`、各阶段的计划与带哈希清单、`dataset-summary.json`、
按划分及功能分类的 `dataset/`、可筛选的 `试听索引.html`、
`model/classifier.pt`、训练曲线数据、验证/测试指标与逐条预测。
推理需要分类头、相同哈希的 `base.pt` 和本目录代码；分类头文件不能独立运行。
不自动执行任何真实测量操作。

## 2026-12-11 场景与距离补充

`extend_scenes.py` 为六个测量功能补充场景噪声，复用唤醒数据的声学模型和目录层级。
新数据写入 `音频/本地功能/合成声音/场景距离补充43728条_20261211`，与唤醒词数据分开。

256个父音频 × 雨声/道路交通/办公室/实录风扇 × 1/3/5米模拟 ×
-6/0/6/12/18/24/30 dB × 两个变体，加720条纯背景，共43,728条。
保留原来的训练、验证、测试说话组；新背景按文件时间前40%、中30%、后30%分配，裁剪不跨区。
距离模拟和背景文件时间划分不能代替新场地实机评测。

```powershell
& .\tools\CosyVoice\.venv\Scripts\python.exe tools/kws-augment/prepare_extra_backgrounds.py
& .\tools\qwen3-local\.venv\Scripts\python.exe tools/local-commands/extend_scenes.py --limit 168
& .\tools\qwen3-local\.venv\Scripts\python.exe tools/local-commands/extend_scenes.py
```

输出 `wav16k/场景/距离/snr档/`、功能标签清单、来源、配置、SNR校验和筛选试听索引。
`manifest.jsonl` 与 `dataset.jsonl` 描述同一组音频，合并时只读其中一份。
与上一批合并后为68,256条波形；训练时应继续按父音频均衡抽样，保留干净样本。
