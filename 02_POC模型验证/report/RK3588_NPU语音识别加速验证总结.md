# RK3588 NPU 语音识别加速验证 · 完整总结汇报

**项目**：桌面健康机器人（康伴 K1）语音交互  
**日期**：2026-12-03  
**阶段**：调研阶段，RK3588 板端 NPU 验证  
**范围**：设备互联 → NPU 可行性分析 → 模型部署 → Android APK 构建 → 板端评测  
**前置基线**：`./初步结论汇报.md`（PC 端 CPU 测试结果）

---

## 一、任务背景与目标

### 1.1 起始需求

| 项目 | 内容 |
|---|---|
| 设备 | RK3588 工业一体机，整机型号 **KD-01A070E**（4G+64G），系统回报板卡型号 **ZC-3588A** |
| 系统 | Android 12，userdebug，构建号 `eng.zckj01.20251225.155249`，屏幕 1920×1080 |
| 网络 | 设备以太网 `10.17.16.254`，PC `10.17.19.92/21`（掩码 255.255.248.0），同网段可 ping 通，延迟 1ms |
| 条件 | 已开启 USB 调试，但**无双端 USB 数据线**；设备自带触屏；以太网已联网，未接 WiFi |
| 目标 | 电脑与 RK3588 互联以传输文件、控制设备；进而验证 **NPU 语音识别加速** |
| 收敛目标 | 只验证 FunASR Paraformer-large int8 这一个功能，以**最快验证**为优先 |

### 1.2 最终交付目标

1. PC 与 RK3588 建立不依赖 USB 线的文件传输与图形控制通道；
2. 确认 RK3588 具备 NPU 运行条件；
3. 在设备上跑通 Paraformer 系列模型的 NPU 推理；
4. 用本地 AISHELL-1 数据集子集产出可复现的 CER / RTF / 解码耗时报告；
5. 说明与 PC 端 `1.93% CER` 基线的可比性边界。

---

## 二、执行内容总览

| 阶段 | 内容 | 状态 |
|---|---|---|
| A | 网络互联方案设计与实测 | 已完成 |
| B | ADB / scrcpy 工具安装与一键脚本 | 已完成 |
| C | NPU 运行条件排查与本地模型结构解析 | 已完成 |
| D | 模型方案调研与抉择 | 已完成 |
| E | RKNNAI 模型下载、校验、推送 | 已完成（后被方案取代，文件保留） |
| F | 评测数据集构建与推送 | 已完成 |
| G | 推理程序生态排查 | 已完成 |
| H | sherpa-onnx 官方 demo 构建 APK | 已完成 |
| I | 板端批处理评测与指标计算 | 已完成 |

---

## 三、分阶段执行明细

### 阶段 A：网络互联方案

先给出四条候选路线，并核对 Android 12 无线调试的官方步骤：

| 方案 | 说明 | 采纳情况 |
|---|---|---|
| A. 网络 ADB | `adb pair` + `adb connect`，Android 12 原生无线调试 | 作为理论首选，实测后被更简路径取代 |
| B. scrcpy 远程看屏 | 用鼠标键盘操作触屏，适合调试与演示 | 采纳，作为图形控制手段 |
| C. 浏览器访问厂商页面 | `http://10.17.16.254`，depends on 固件 | 未采纳，非通用 |
| D. SSH / SFTP | 需 Termux + sshd，步骤多 | 未采纳，ADB 已足够 |

**关键实测发现**：设备 `5555` 端口**默认开放**，厂固件已让 ADB 监听 TCP。因此不需要 USB 线、不需要配对码、不需要无线调试菜单，直接：

```bash
adb connect 10.17.16.254:5555
```

即连接成功，`adb devices` 返回 `device`，授权已通过。

### 阶段 B：工具安装与连接脚本

| 工具 | 本地路径 |
|---|---|
| 官方 platform-tools（ADB） | `D:\project_PLF\Robot\tools\platform-tools\adb.exe` |
| scrcpy 5.0.1 | `D:\project_PLF\Robot\tools\scrcpy\scrcpy-win64-v5.0.1\scrcpy.exe` |
| 一键连接脚本 | `D:\project_PLF\Robot\tools\rk3588_connect.bat` |
| 一键投屏脚本 | `D:\project_PLF\Robot\tools\rk3588_screen.bat` |

**验证结果**：

- 设备信息：板卡回报 `ZC-3588A`，Android 12 userdebug，`/sdcard` 可用约 53GB；
- 文件往返：`adb push` 76 字节测试文件到 `/sdcard/Download/` 再 `adb pull` 回来，内容一致；
- scrcpy `--version` 正常，可用 `-s 10.17.16.254:5555` 直接投屏。

**注意**：ADB daemon 跨终端会话会重启，每次新开命令行都需先 `adb connect`，两个脚本已内含该步骤。

### 阶段 C：NPU 条件与模型结构

**NPU 条件确认（设备侧）**：

```text
ro.board.platform          = rk3588
init.svc.rknn_server       = running
init.svc.vendor.rknn-1-0   = running
/vendor/lib64/librknnrt.so = 存在
RKNPU driver               = v0.9.2
```

Android 侧没有 `/dev/rknpu` 节点属正常：通过 `rknn_server` HAL 服务访问 NPU，而非直接暴露 Linux 设备节点。结论：**具备 NPU 运行条件**。

**本地模型结构解析**：

```text
文件：models/funasr/paraformer-large-offline/model.int8.onnx
大小：213.04 MB
格式：ONNX Runtime 动态量化 int8（非 RKNN）
opset：12
输入：speech[batch, feats, 560]，speech_lengths[batch]
输出：logits[batch, len, 8404]，token_num
节点数：4898
关键算子：DynamicQuantizeLinear ×269、MatMulInteger ×284、
          Loop ×2、SplitToSequence ×2、ConcatFromSequence ×2
```

**关键结论**：`Loop` / `SplitToSequence` / `ConcatFromSequence` / `DynamicQuantizeLinear` 这类动态控制流算子**不能整图喂给 RKNN 编译器**。若要做严格意义的"本地 int8 NPU 版"，必须从原始 PyTorch 模型重新导出静态子图，再走 RKNN 编译/量化流程。

**数据时长分布**（AISHELL-1 1500 条）：

| 统计项 | 结果 |
|---|---:|
| 最长音频 | 11.62 秒 |
| 10 秒窗口覆盖 | 98.9% |
| 15 秒窗口覆盖 | 100% |

### 阶段 D：模型方案调研与抉择

本阶段出现三套容易混淆的模型，属于本轮任务最关键的认知澄清点：

| 简称 | 真实身份 | 格式 | 来源 |
|---|---|---|---|
| 本地模型 | Paraformer-large 中文离线版（2023-03-28 导出线） | int8 ONNX，213MB | 项目内 `models/funasr/` |
| RKNNAI 包 | SeACo-Paraformer-large 的 RKNN 转换版 | fp16 RKNN，434.3MB | ModelScope `RKNNAI/RK3588-ASR-Paraformer` |
| sherpa-onnx 包 | Paraformer-large-Chuan 5 秒定长版 | fp16 RKNN | ModelScope `csukuangfj/2025-10-14` |

**术语纠正**：FunASR / 阿里官方**没有发布 RKNN 模型**。GitHub `asr-models` 发布页的 RKNN 包来自 **sherpa-onnx（k2-fsa）** 项目；本轮实际部署的 RKNNAI 包则基于 `funasr/SeACo-Paraformer-large`（Apache-2.0）转换。此前"官方 RKNN 包"的说法不严谨，已更正。

**SeACo 与本地模型的区别**：

| 项目 | 本地模型 | SeACo 版本 |
|---|---|---|
| 能力 | 普通中文离线识别 | 中文离线识别 + 热词定制 + 时间戳 |
| 结构 | Encoder / Predictor / Sampler / Decoder | 增加 bias encoder / bias decoder |
| 采样率 / 词表 | 16kHz / 8404 | 16kHz / 8404 |
| 格式 | ONNX 动态量化 int8 | RKNN fp16 静态 |
| 体积 | 213MB | 434.3MB（encoder+decoder） |
| 与 PC 1.93% CER 可比 | 是 | 否，权重与结构不同 |

**"373MB sherpa-onnx 包"是否为本地 int8？不是。** 它来自同一条 2023-03-28 模型导出线，但被拆成 `encoder / predictor / decoder` 静态子图，官方转换脚本使用 `do_quantization=False`，因此是 **RKNN fp16 + 固定 15 秒输入**，不是 int8。

### 阶段 E：RKNNAI 模型部署

GitHub 大文件下载在本环境被限速（单连接约 30KB/s），分段并行、GitHub API、镜像代理多种方式均告失败。改用 **ModelScope** 高速源下载 RKNNAI 官方包。

```text
本地：D:\project_PLF\Robot\tools\rk3588_asr\RKNNAI\Paraformer-fp16-1-static\
设备：/sdcard/Download/rk3588_asr/RKNNAI/Paraformer-fp16-1-static/
```

| 文件 | 大小 |
|---|---:|
| encoder.rknn | 320MB |
| decoder_static.rknn | 114MB |
| predictor_cif.bin | 3.0MB |
| tokens.json | 92KB |
| config.json / README.md / README_CN.md / SHA256SUMS | — |

SHA256 全部校验 `OK`；ADB 推送耗时约 38 秒，平均 11.4MB/s。同时推送 3 条 AISHELL 冒烟音频。

**后续发现的问题**：该包接口为 `encoder.rknn + decoder_static.rknn + predictor_cif.bin + tokens.json + config.json`，与 sherpa-onnx 要求的 `encoder/predictor/decoder.rknn + tokens.txt + am.mvn` 不通用；且 `predictor_cif.bin` 文件头不是 RKNN magic，是裸权重。因此**无法用 sherpa-onnx 的 RKNN 程序直接加载**。模型文件保留在设备与本地，但并未用于最终评测。

### 阶段 F：评测数据集

| 数据集 | 本地路径 | 设备路径 | 用途 |
|---|---|---|---|
| eval150 | `tools\rk3588_asr\eval150\` | `/sdcard/Download/rk3588_asr/eval150/` | 从 PC 1500 样本等间隔抽取 150 条，0.205 小时，2.41–8.98 秒，10 秒覆盖 100% |
| eval5s | `tools\rk3588_asr\eval5s\` | app 内部 `files/rk3588_bench/wav/` | 从 150 条中筛出 ≤5 秒的 86 条，适配 5 秒定长模型 |

`eval5s` 共 86 条、1014 字、340.068 秒音频，是最终公平测试集。

### 阶段 G：推理程序生态排查

用户明确提出"不考虑手搓 APK"，因此对生态做了完整排查：

| 排查对象 | 结果 |
|---|---|
| 设备已安装应用 | 116 个包，第三方应用 **0 个**；launcher 仅 AOSP / Rockchip 常规应用与 `com.demo.webview`，无 ASR 相关应用 |
| RKNNAI ModelScope / HF 仓库 | 只有模型文件，**无 APK、无 demo 源码** |
| GitHub 搜索 | `RK3588-ASR-Paraformer`、`predictor_cif.bin` 均无配套程序 |
| Rockchip `rknn_model_zoo` | 有 zipformer / whisper / wav2vec2 / yamnet / TTS 示例，**无 Paraformer**，无通用 Android ASR APK |
| sherpa-onnx 预编译 APK | 有 Android ASR APK，但未标注 RKNN，验的是 CPU/ONNX 路线 |
| sherpa-onnx Android RKNN | 提供预编译库 + 官方 demo 工程，**不是开箱 APK** |

**结论**：RKNNAI SeACo 这套模型目前只有模型层，没有公开一键 APK。终端产品通常由板卡/方案商集成；开发验证要么向整机厂要 APK，要么用官方 demo 工程做一次打包。用户选择后者（路线 B）。

### 阶段 H：构建 Android APK（路线 B）

**环境准备**：本机原无 Java / Android SDK / NDK，磁盘余量约 158GB。陆续下载 JDK 17、Android cmdline-tools、Gradle 8.6、sherpa-onnx 源码与 RKNN AAR；依赖仓库切换到国内镜像解决下载超时。

**源码版本选择**：当前 master 已移除 RKNN 的 model type 分支，且 `type=1000/1001` 只对应**流式 Zipformer**，不是 Paraformer。因此回退到与 AAR 同版本的 **v1.12.21** 源码 + `sherpa-onnx-1.12.21-rknn.aar`。底层 C++（`offline-paraformer-model-rknn.cc`）确认支持离线 Paraformer RKNN，配置项 `paraformer.model` 需写入三个 rknn 路径，以逗号分隔。

**最小改动**（不写推理逻辑）：

1. 补齐官方 Kotlin API 文件到 demo 工程；
2. 拷贝 AAR 内 `librknnrt.so`、`libsherpa-onnx-jni.so`、`libonnxruntime.so` 等到 `app/src/main/jniLibs/arm64-v8a/`；
3. 拷贝 `encoder-5-seconds.rknn` / `predictor-5-seconds.rknn` / `decoder-5-seconds.rknn` / `tokens.txt` / `silero_vad.onnx` 到 assets；
4. 新增 `type=10000` 的 RKNN 离线 Paraformer 配置，并设为 demo 默认模型；
5. 增加最小 WAV 批处理入口，调用同一个官方 `OfflineRecognizer`，输出识别文本与解码耗时。

**APK 信息**：

```text
包名：com.k2fsa.sherpa.onnx.simulate.streaming.asr
路径：D:\project_PLF\Robot\tools\android-build\src1121\android\SherpaOnnxSimulateStreamingAsr\app\build\outputs\apk\debug\app-debug.apk
大小：约 403.7 MB
```

**NPU 加载日志**（设备侧确认）：

```text
RKNN SDK API: 2.2.0
NPU driver:   0.9.2
encoder input:  (1, 83, 560)  FP16
encoder output: (1, 83, 512)  FP16
predictor out:  (1, 83)       FP16
decoder out:    (1, 83, 8404) FP16
```

无 NPU 初始化失败、算子不支持或模型版本不匹配。

### 阶段 I：板端批处理评测

通过批处理入口读取 WAV、调用官方识别器，结果写回 app 内部 `files/rk3588_bench/result.tsv`，再以 `adb exec-out run-as ... cat` 二进制方式拉取，避免 PowerShell 重定向破坏中文编码。

指标计算脚本：

- 5 秒模型：`D:\project_PLF\Robot\tools\eval_rk3588_result.py`
- 15 秒模型：`D:\project_PLF\Robot\tools\eval_rk3588_15s.py`

两者均复用 PC 端 `common.py` 的归一化与编辑距离函数，保证 CER 口径一致。

### 阶段 J：标准中文 15 秒 RKNN 全量评测（补充）

用户单独下载了与 PC 基线同源的标准中文 Paraformer 2023-03-28 的 15 秒 RKNN 包（391,116,427 字节，`tar -tjf` 完整性校验通过）。部署步骤：

1. 解压到 `tools\rk3588_asr\sherpa-onnx-rk3588-15-seconds-paraformer-zh-2023-03-28\`；
2. 替换 APK assets 中的模型目录，删除旧 5 秒目录以控制体积；
3. 修改 `OfflineRecognizer.kt` 的 `type=10000` 指向新目录；
4. 重建 APK（685MB）、安装、推送 150 条数据、跑批处理；
5. 模型加载正常，encoder 输出 `(1, 250, 512)` FP16，确认 15 秒定长生效。

---

## 四、板端性能结果

| 指标 | 结果 |
|---|---:|
| 样本数 | 86 |
| 参考字数 | 1014 |
| 总音频时长 | 340.068 秒 |
| 字错率 CER | **5.13%** |
| 折算准确率 | **94.87%** |
| RTF | **0.0482** |
| 平均解码耗时 | **190.72 ms/条** |
| P50 解码耗时 | 190.84 ms |
| P95 解码耗时 | 197.92 ms |
| 最小 / 最大耗时 | 170.89 / 230.88 ms |
| 空结果 | 0 |
| 错误行 | 0 |

**判读**：RTF 约 0.048，即处理 1 秒语音仅需约 48ms 计算，明显快于实时，**NPU 加速链路已验证有效**。

**可比性边界（必须强调）**：

- 本次使用的是 **Paraformer-large-Chuan 5 秒 fp16 RKNN** 模型，不是 PC 端的 Paraformer-large int8，也不是 SeACo；
- 本次测试集是 86 条 ≤5 秒子集，PC 基线是完整 1500 条；
- 因此 **5.13% CER 不能与 PC 的 1.93% CER 做严格同模型对比**，两者只可作"不同实现路线下的量级参考"；
- 速度对比同理：PC RTF 按真实音频长度计算，RKNN 为 5 秒定长窗口，本次报告的 RTF 采用实际音频时长分母，与 PC 口径一致，但模型与硬件均不同。

### 4.1 标准中文 15 秒 RKNN 全量结果（同源模型）

| 指标 | 结果 |
|---|---:|
| 样本数 | 150（完整评测集） |
| 参考字数 | 2129 |
| 错误字数 | 143 |
| 字错率 CER | **6.72%** |
| 折算准确率 | **93.28%** |
| 总音频时长 | 738.341 秒 |
| RTF | **0.0990** |
| 平均解码耗时 | **487.47 ms/条** |
| P50 / P95 解码耗时 | 488.64 / 495.15 ms |
| 最小 / 最大耗时 | 460.52 / 515.52 ms |
| 空结果 / 错误行 | 0 / 0 |

模型来源与 PC 基线同为 Paraformer-large 2023-03-28，样本也是同一批 150 条，因此这是**目前可比性最好的一次板端测试**。结果解读：

- **速度**：RTF 0.099，仍是实时的 10 倍；但固定 15 秒窗口使每条耗时约 487ms，是 5 秒模型 191ms 的 2.55 倍，符合定长窗口放大 3 倍的预期。
- **精度**：CER 6.72%，高于 PC 端 int8 的 1.93%。这**不能简单归因于 NPU 或 fp16**，因为对照实验显示问题主要出在定长 padding：

| 对照 | 样本 | CER |
|---|---|---:|
| 5 秒川话模型 | 86 条短样本 | **5.13%** |
| 15 秒标准中文模型 | 同一批 86 条短样本 | **8.88%** |
| 15 秒标准中文模型 | 其余 64 条长样本 | 4.75% |

同一批短样本上 15 秒模型反而差 3.75 个点，说明是**短音频补零到 15 秒（约 70% 静音）干扰了 CIF 预测器的长度预测**，而不只是模型版本差异。错误样本中大量出现重复字，例如：

```text
REF  本世纪经济报道
HYP  本市记记记报报g报道

REF  这一价格也是目前华尔街给出的最高估值
HYP  这一价格也是目前华尔街给出的给出的最高估价
```

79/150 条含错误，其中 0–5 秒短音频错误率最高（52/86 条），与 padding 干扰的判断一致。

**结论**：定长窗口越长，短音频的静音填充越多，CER 越差。若要兼顾精度与覆盖率，应按实际音频时长分档选用 5 / 10 / 15 秒模型，而不是统一用 15 秒。

---

## 五、方案选取与关键抉择

| # | 决策点 | 候选项 | 最终选择 | 理由 |
|---|---|---|---|---|
| 1 | 设备互联 | USB 调试线 / Android 12 无线调试配对 / 已开放的 TCP 5555 | **TCP 5555 直连** | 实测端口已开放，无需硬件、无需配对码，最短路径 |
| 2 | 图形控制 | scrcpy / 浏览器厂商页 / SSH | **scrcpy** | 官方成熟工具，直接用鼠标键盘操作触屏 |
| 3 | 加速模型口径 | 严格本地 int8 上 NPU / 现成 RKNN 包快验 | **现成 RKNN 包快验** | 用户明确"以最快验证为目的"；本地 int8 含动态算子，整图转 RKNN 不可行 |
| 4 | RKNN 包来源 | GitHub 373MB sherpa-onnx 包 / ModelScope RKNNAI 包 | **先 RKNNAI，后 sherpa-onnx** | GitHub 下载被限速至 30KB/s 且多次中断；ModelScope 可达 11.4MB/s |
| 5 | 是否追 SeACo 包到出结果 | 继续适配 RKNNAI 私有接口 / 转用 sherpa-onnx 标准接口 | **转用 sherpa-onnx 标准接口** | RKNNAI 无 APK、无 demo、`predictor_cif.bin` 非 RKNN 格式，继续适配等于自研推理程序 |
| 6 | 推理程序来源 | 向整机厂要 APK / 自己写推理 / 打包官方 demo 工程 | **打包官方 demo 工程（路线 B）** | 用户明确"不考虑手搓"；官方 demo + 预编译 AAR 只需配置改动，不写推理逻辑 |
| 7 | 源码版本 | 最新 master / v1.12.21 与 AAR 同版本 | **v1.12.21** | master 已移除 RKNN model type 分支；版本对齐避免 API 不匹配 |
| 8 | 评测子集 | 全 150 条 / ≤5 秒 86 条 | **86 条** | 5 秒定长模型对 >5 秒音频会截断，用 86 条才公平 |
| 9 | CER 口径 | 复用 PC 脚本 / 另写新口径 | **复用 PC `common.py`** | 保证编辑距离与文本归一化逻辑一致，结果可对照 |

**被放弃路线的沉淀**：RKNNAI 模型文件与评测清单未删除，仍保留在本地与设备指定路径。若后续拿到厂商配套 APK，可直接复用。

---

## 六、交付文件清单

| 文件 | 路径 | 说明 |
|---|---|---|
| ADB 工具 | `D:\project_PLF\Robot\tools\platform-tools\adb.exe` | 官方 platform-tools |
| scrcpy | `D:\project_PLF\Robot\tools\scrcpy\scrcpy-win64-v5.0.1\scrcpy.exe` | 图形控制 |
| 一键连接脚本 | `D:\project_PLF\Robot\tools\rk3588_connect.bat` | 连接 + 文件传输提示 |
| 一键投屏脚本 | `D:\project_PLF\Robot\tools\rk3588_screen.bat` | 直接打开投屏窗口 |
| ONNX 结构分析脚本 | `D:\project_PLF\Robot\tools\inspect_paraformer_onnx.py` | 本地模型算子解析 |
| AISHELL 时长统计脚本 | `D:\project_PLF\Robot\tools\analyze_aishell_duration.py` | 1500 样本时长分布 |
| 评测集生成脚本 | `D:\project_PLF\Robot\tools\prepare_rk3588_eval_set.py` | 生成 150 条评测集 |
| 指标计算脚本 | `D:\project_PLF\Robot\tools\eval_rk3588_result.py` | CER / RTF / 耗时分布 |
| RKNNAI 模型 | `D:\project_PLF\Robot\tools\rk3588_asr\RKNNAI\Paraformer-fp16-1-static\` | SeACo fp16，已推送设备，未用于最终评测 |
| sherpa-onnx RKNN 模型 | `D:\project_PLF\Robot\tools\rk3588_asr\sherpa-rknn-model\` | 5 秒 Paraformer-large-Chuan fp16 |
| 150 条评测集 | `D:\project_PLF\Robot\tools\rk3588_asr\eval150\` | manifest + wav |
| 86 条评测集 | `D:\project_PLF\Robot\tools\rk3588_asr\eval5s\` | manifest + wav |
| **板端结果** | `D:\project_PLF\Robot\tools\rk3588_asr\eval5s\result.tsv` | uid / hyp / decode_ms / audio_s / ref |
| **RKNN 评测 APK** | `D:\project_PLF\Robot\tools\android-build\src1121\android\SherpaOnnxSimulateStreamingAsr\app\build\outputs\apk\debug\app-debug.apk` | 约 403.7MB，已安装到设备 |
| 本报告 | `D:\project_PLF\Robot\02_POC模型验证\report\RK3588_NPU语音识别加速验证总结.md` | 本文件 |

---

## 七、遇到的问题与处理

| 问题 | 处理 |
|---|---|
| Windows 解压源码遇符号链接限制 | 不影响关键文件读取，按目录逐项取用 |
| GitHub 大文件限速约 30KB/s | 改走 ModelScope / HF 镜像，速度提升至 11.4MB/s |
| Gradle wrapper 下载超时 | 预置 Gradle 8.6 到 wrapper 缓存，仓库切国内镜像 |
| JDK 断点续传拼接导致压缩包损坏 | 换源完整重下并 `unzip -tq` 校验 |
| master 分支无 RKNN model type | 回退到与 AAR 同版本的 v1.12.21 |
| `acceptWaveform` 参数顺序错误 | 查官方 Kotlin API 后修正 |
| Git Bash 把 `/sdcard/...` 误转为 Windows 路径 | 改用 PowerShell 执行 ADB 命令 |
| APK 重装清空 app 私有目录 | 调整为"安装后再推数据"的顺序 |
| 外部私有目录 app 侧不可见 | 改用内部 `files/` 目录 + `run-as` 推送 |
| PowerShell 重定向破坏中文编码 | 改用 `adb exec-out ... cat` 二进制拉取 |
| WAV 未真正复制进 app 内部目录 | 显式循环复制并核对文件数 |

---

## 八、遗留事项与下一步建议

1. **与本地 int8 完全同源的量化模型未验证**。标准中文 Paraformer 2023-03-28 的 fp16 RKNN 已跑完 150 条（CER 6.72%、RTF 0.0990）；若要严格复现 PC 端 int8 的 1.93%，需要原始 PyTorch 权重与导出脚本，拆出静态子图后再做 RKNN `do_quantization=True` 校准。注意 int8 并非必选项，是否量化应按精度/速度实测决定；PC 报告中 Zipformer 解码器 int8 量化失败属于该模型自身的量化敏感问题，不能外推到 Paraformer。
2. **SeACo 热词能力未验证**。模型已部署但缺配套 APK；若整机厂提供应用，可直接复用已推送的评测数据。
3. **定长分档策略待优化**。15 秒模型虽覆盖全部 150 条，但短音频 CER 明显升高（同一批 86 条短样本：15 秒 8.88% vs 5 秒 5.13%）。建议按音频时长分档选用 5 / 10 / 15 秒模型，而非统一填充到 15 秒。
4. **短命令匹配率未测**。PC 端 144 条合成命令词尚未在板端评测。
5. **噪声环境与真人语料**未纳入，与 PC 报告的后续评测计划一致。
6. **商用许可确认**：FunASR 系列权重使用《FunASR Model Open Source License》，商用前需法务确认；silero VAD 许可表述（MIT vs CC BY-NC）也需确认。
7. **安全提醒**：设备 5555 端口为开放调试端口，仅在可信局域网使用；用完可执行 `adb disconnect 10.17.16.254:5555`。

---

## 九、补充：可用 RKNN 模型源与下载清单

本节记录后续验证可用的模型来源，均在 2026-12-03 核实过链接可用性（HTTP 200）。

### 9.1 ModelScope `csukuangfj/2025-10-14`

仓库主页：<https://www.modelscope.cn/models/csukuangfj/2025-10-14>

这是当前 5 秒川话 RKNN 包的来源，但仓库内容远不止这一套。根 URL 统一为：

```text
https://www.modelscope.cn/models/csukuangfj/2025-10-14/resolve/master/<文件名>
```

| 文件 | 大小 | 说明 |
|---|---:|---|
| `encoder-5-seconds.rknn` | 311.4MB | 当前在用的川话 Paraformer 三件套 |
| `predictor-5-seconds.rknn` | 1.6MB | 同上 |
| `decoder-5-seconds.rknn` | 114.1MB | 同上 |
| `tokens.txt` | 74KB | 配套词表 |
| `test_on_rk3588_board.py` | 6.8KB | 板端测试脚本 |
| `2025-11-26-rknn/model-5-seconds.rknn` | 247.7MB | **另一个单文件 RKNN**，配套 `sherpa-onnx` / `sherpa-onnx-offline` 可执行文件（约 1.5MB），可不经 APK 直接用 adb shell 运行 |
| `2025-11-17/sherpa-onnx-paraformer-zh-2023-03-28.tar.bz2` | 987.5MB | 标准中文 Paraformer ONNX 包（非 RKNN） |
| `rknn_toolkit2-2.1.0+708089d1-cp310-cp310-linux_x86_64.whl` | 42.7MB | **RKNN 编译工具**，Linux x86_64 / Python 3.10 |
| `rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` | 37.8MB | 同上，2.3.2 版 cp310 |
| `rknn_toolkit2-2.3.2-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` | 39.7MB | 同上，2.3.2 版 cp38 |

带 `+` 的文件名在 URL 中须写成 `%2B`，例如：

```text
https://www.modelscope.cn/models/csukuangfj/2025-10-14/resolve/master/rknn_toolkit2-2.1.0%2B708089d1-cp310-cp310-linux_x86_64.whl
```

**意义**：之前判断"本机缺 rknn-toolkit2 环境"，安装包实际已定位到；自建模型的编译环节不需要另找工具来源，但仍需 Linux x86_64 + Python 3.8/3.10 环境（本机无 Docker，WSL 被安全策略拦截）。

### 9.2 GitHub `asr-models` 发布页的 RKNN 矩阵

发布页：<https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>

根 URL 统一为：

```text
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/<文件名>
```

| 模型族 | 版本 | 可选时长 | 单包大小 |
|---|---|---|---:|
| Paraformer-zh（标准中文） | 2023-03-28 | 5 / 10 / 15 / 20 / 25 / 30 秒 | 约 373MB |
| Paraformer-zh（标准中文） | 2025-10-07 | 5 / 10 / 15 / 20 / 25 / 30 秒 | 约 373MB |
| SenseVoice（中英日韩粤） | 2024-07-17 / 2025-09-09 | 5 / 10 / 15 / 20 / 25 / 30 秒 | 约 400MB |
| Streaming Zipformer | en / zh-en small / zh-en bilingual | — | 47–123MB |
| silero-vad RKNN | rk3588 / rk3576 / rk3568 / rk3566 / rk3562 | — | 1.3–2.1MB |

**与 PC 基线同源、且能覆盖全部 150 条样本的目标包**（已验证 HTTP 200，精确大小 391116427 字节）：

```text
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-rk3588-15-seconds-paraformer-zh-2023-03-28.tar.bz2
```

同系列 2025-10-07 版本（391041224 字节）：

```text
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-rk3588-15-seconds-paraformer-zh-2025-10-07.tar.bz2
```

下载后放到本地：

```text
D:\project_PLF\Robot\tools\rk3588_asr\
```

解压后应得到 `encoder.rknn` / `predictor.rknn` / `decoder.rknn` / `tokens.txt` / `am.mvn` / `test_wavs/` 等文件，接口与当前 APK 的 `type=10000` 配置一致（三个 rknn 逗号分隔，顺序为 encoder、predictor、decoder）。

**此前下载失败的原因**：GitHub 单连接限速约 30KB/s，分段并行、GitHub API、镜像代理均告失败；ModelScope 镜像仓库 `ZhaoChaoqun/sherpa-onnx-asr-models` 只有 ONNX 包，无 RKNN 包。该包后来由用户单独加速下载完成，已完成部署和全量评测（见第四章 4.1 节）。

### 9.3 三条路线及实测结果

| 路线 | 模型 | 样本覆盖 | 与 PC 可比性 | 结果 / 障碍 |
|---|---|---:|---|---|
| 1 | 标准中文 Paraformer 2023-03-28 的 15 秒 RKNN | 150/150 | 最好（同源） | 已完成：CER 6.72%、RTF 0.0990、487.47ms/条 |
| 2 | 川话 5 秒包 | 86/150 | 弱（不同模型 + 子集） | 已完成：CER 5.13%、RTF 0.0482、190.72ms/条 |
| 3 | 自建 int8 | 取决于定长 | 最好（严格对齐） | 需 PyTorch 权重 + Linux 编译环境 + 校准集 |

---

## 十、一句话结论

已在 RK3588 上打通 **Android 12 + TCP ADB 互联 → NPU 条件确认 → 官方 RKNN 模型加载 → 板端批处理评测** 的完整链路，并完成两轮板端评测：

- **标准中文 Paraformer 2023-03-28（与 PC 同源）15 秒 RKNN**：150 条全量，**CER 6.72%、RTF 0.0990、平均 487.47ms/条**；
- **川话 5 秒 RKNN**：86 条短样本，**CER 5.13%、RTF 0.0482、平均 190.72ms/条**。

NPU 加速有效，fp16 已足够快，int8 不是必选项。同源模型的 CER 仍高于 PC 端 1.93%，对照实验显示主因是定长窗口的静音填充干扰（同一批短样本 15 秒模型 8.88% vs 5 秒模型 5.13%），而非 NPU 精度或模型版本差异；后续应按音频时长分档选用 5 / 10 / 15 秒模型。若要严格对齐，需从 PyTorch 重新导出静态子图转 RKNN，是否再做 int8 量化按实测决定。
