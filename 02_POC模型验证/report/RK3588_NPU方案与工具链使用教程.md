# RK3588 NPU 语音识别加速 · 方案与工具链使用教程

**项目**：桌面健康机器人（康伴 K1）语音交互  
**整理日期**：2026-12-10  
**配套文档**：`./RK3588_NPU语音识别加速验证总结.md`（验证过程与实测数据）

**标记说明**：

- ✅ **已实测**：在本项目设备上跑通过，命令可直接复用
- 📖 **官方流程**：来自官方文档或官方脚本，本环境未完整执行，需按实际环境调整

**路径约定**：本教程所有路径均相对**仓库根目录**，下文以 `<repo>` 表示本地克隆位置（如 `D:\project_PLF\Robot`）。adb、scrcpy、JDK/SDK、模型与评测数据等大体积内容**不入库**，首次使用按 `tools/README.md` 与 `tools/android-build/README.md` 给出的下载源获取，放到对应目录即可。

---

## 0. 环境速查

| 项目 | 值 |
|---|---|
| 整机 / 板卡 | KD-01A070E / ZC-3588A |
| 系统 | Android 12 userdebug，屏幕 1920×1080 |
| 设备 IP | `10.17.16.254`，TCP ADB 端口 `5555` 默认开放 |
| PC IP | `10.17.19.92/21`（掩码 255.255.248.0） |
| NPU | RKNPU driver `v0.9.2`，RKNN SDK API `2.2.0` |
| ADB 工具 | `<repo>\tools\platform-tools\adb.exe`（本地安装，不入库，[下载源](../../tools/README.md#本地工具链不入库下载源)） |
| scrcpy | `<repo>\tools\scrcpy\scrcpy-win64-v5.0.1\scrcpy.exe`（本地安装，不入库，[下载源](../../tools/README.md#本地工具链不入库下载源)） |
| Android 构建环境 | `<repo>\tools\android-build\`（JDK 17.0.2 / SDK / Gradle 8.6，本地安装不入库，见 [android-build/README](../../tools/android-build/README.md)） |
| 官方导出脚本 | `<repo>\tools\android-build\src1121\scripts\paraformer\rknn\`（随 sherpa-onnx v1.12.21 源码包，不入库） |
| 模型与评测数据 | `<repo>\tools\rk3588_asr\`（本地保留不入库，模型源见 [models/README](../../02_POC模型验证/models/README.md)） |

---

## 1. 整体架构：四层工具链

先分清三个最容易被混淆的组件：

| 组件 | 全称 | 运行位置 | 职责 |
|---|---|---|---|
| **rknn-toolkit2** | RKNN Toolkit 2 | Linux x86_64 PC（离线） | **模型编译器**：把 ONNX/TFLite 编译成 `.rknn`，可做量化、精度评估 |
| **librknnrt.so** | RKNN Runtime | RK3588 板端（arm64） | **推理运行时**：加载 `.rknn`，调用 NPU 执行推理 |
| **rknn_server** | RKNN HAL service | Android 板端 | **硬件抽象层服务**：runtime 通过它访问 NPU 驱动；Linux 板端不需要，直接访问 `/dev/rknpu` |

**关键点**：rknn-toolkit2 **不是在 RK3588 上调用 NPU 的工具**。它在 PC 上把模型"编译"成 NPU 可执行的二进制；真正调用 NPU 的是板端的 runtime。如果板子是 Linux 系统而非 Android，就把 `librknnrt.so` 直接链接到 C/C++ 或 Python 程序里，没有 `rknn_server` 这一层。

完整的四层链路：

```text
[PC / Linux x86_64]
  PyTorch 权重 → 静态子图 ONNX → rknn-toolkit2 编译 → .rknn
                                        ↓ 打包
                              APK (assets + so)
                                        ↓ adb install
[RK3588 / Android arm64]
  rknn_server → librknnrt.so → rknn_query / rknn_run → NPU 驱动
                                        ↓
                              识别结果 + 耗时统计
```

本项目已有现成 RKNN 模型，所以**没有实际执行第 1 步的编译**（脚本已备好），但完成了第 2–4 步。

---

## 2. PC 与 RK3588 通过 IP 互联 ✅

### 2.1 前提

- 两端同网段：PC `10.17.19.92/21`，设备 `10.17.16.254`
- 设备 5555 端口已开放（厂固件默认开启 TCP ADB），**无需 USB 线、无需配对码**

```bash
ping 10.17.16.254
```

### 2.2 ADB 连接

```bat
<repo>\tools\platform-tools\adb.exe connect 10.17.16.254:5555
<repo>\tools\platform-tools\adb.exe devices
```

看到 `10.17.16.254:5555  device` 即成功。

**重要**：ADB daemon 在不同终端会话之间会重启，每次新开命令行窗口都要重新 `connect` 一次。

### 2.3 文件传输

```bat
set ADB=<repo>\tools\platform-tools\adb.exe

rem 推文件到设备
"%ADB%" push "C:\path\file.txt" /sdcard/Download/

rem 从设备拉文件
"%ADB%" pull /sdcard/Download/file.txt "C:\path\"

rem 进入设备 shell
"%ADB%" shell
```

### 2.4 scrcpy 图形控制

```bat
cd /d <repo>\tools\scrcpy\scrcpy-win64-v5.0.1
scrcpy.exe -s 10.17.16.254:5555
```

用电脑鼠标键盘直接操作一体机触屏，适合演示和调试 App。

### 2.5 一键脚本

| 脚本 | 作用 |
|---|---|
| `tools\rk3588_connect.bat` | 连接 ADB，显示传文件命令示例 |
| `tools\rk3588_screen.bat` | 连接 ADB 并直接打开 scrcpy 窗口 |

双击即可，脚本内已包含 `connect` 步骤。

### 2.6 排障

| 现象 | 处理 |
|---|---|
| `connection refused` | 设备端 ADB TCP 未开启，检查开发者选项或 manufacturer 设置 |
| `device unauthorized` | 在设备触屏上点"允许"，建议勾选"始终允许" |
| 每次都要重连 | 正常现象，ADB daemon 跨会话重启 |
| 能 ping 通但连不上 ADB | 检查设备 5555 端口是否监听；检查路由器是否开了 AP 隔离 |
| Git Bash 里 `/sdcard/...` 被转义 | 改用 PowerShell 执行 ADB 命令，或加 `MSYS_NO_PATHCONV=1` |

---

## 3. NPU 运行时与 rknn_server ✅

### 3.1 检查设备 NPU 状态

```powershell
$adb = "<repo>\tools\platform-tools\adb.exe"
& $adb connect 10.17.16.254:5555
& $adb shell getprop ro.board.platform
& $adb shell getprop init.svc.rknn_server
& $adb shell getprop init.svc.vendor.rknn-1-0
& $adb shell ls /vendor/lib64/librknnrt.so
```

本设备实测输出：

```text
ro.board.platform        = rk3588
init.svc.rknn_server     = running
init.svc.vendor.rknn-1-0 = running
/vendor/lib64/librknnrt.so 存在
```

Android 侧没有 `/dev/rknpu` 节点是正常的：通过 `rknn_server` HAL 服务访问 NPU，而非直接暴露 Linux 设备节点。

### 3.2 从日志确认 runtime 版本

App 启动时 sherpa-onnx 会打印：

```text
sdk api version: 2.2.0 (c195366594@2024-09-14T12:16:37), driver version: 0.9.2
```

抓取方法：

```powershell
& $adb logcat -c
& $adb shell am start -n com.k2fsa.sherpa.onnx.simulate.streaming.asr/.MainActivity
& $adb logcat -d | Select-String -Pattern "sdk api version|driver version"
```

### 3.3 Android 与 Linux 板端的差异

| 项目 | Android 板端（本项目） | Linux 板端 📖 |
|---|---|---|
| 运行时 | `librknnrt.so` | `librknnrt.so`（同名，arm64 Linux 版） |
| 硬件访问 | 经 `rknn_server` HAL 服务 | 直接访问 `/dev/rknpu` |
| 编译工具 | PC 上 rknn-toolkit2 | PC 上 rknn-toolkit2（相同） |
| 应用形态 | APK 或 native 可执行文件 | C/C++/Python 程序 |
| 版本检查 | `getprop` + logcat | `rknn-smi -v` 或读取驱动节点 |

Linux 板端 C API 的标准调用顺序（来自 RKNN runtime 通用接口）：

```text
rknn_init() → rknn_query(RKNN_QUERY_SDK_VERSION)
            → rknn_query(RKNN_QUERY_IN_OUT_NUM)
            → rknn_query(RKNN_QUERY_INPUT_ATTR / OUTPUT_ATTR)
            → rknn_query(RKNN_QUERY_CUSTOM_STRING)
            → rknn_run() → rknn_outputs_get()
            → rknn_destroy()
```

本项目 `sherpa-onnx/csrc/rknn/utils.cc` 就是这套调用的现成参考实现。

### 3.4 版本兼容

- 模型编译时写入 `target_platform=rk3588`
- 编译所用 toolkit 版本不应高于板端 runtime 版本
- 本设备 runtime 2.2.0 能正常加载官方 5 秒和 15 秒 Paraformer RKNN 包
- RKNNAI 包声明要求 runtime v2.4.0，在本设备上是潜在风险点（未实测触发）

---

## 4. Linux 上用 rknn-toolkit2 把 ONNX 转成 RKNN 📖

### 4.1 环境要求

| 项目 | 要求 |
|---|---|
| 系统 | Linux x86_64（Ubuntu 18.04/20.04/22.04） |
| Python | 3.8 或 3.10 |
| 依赖 | `onnx`, `onnxruntime`, `torch`, `PyYAML`, `numpy` |

**注意**：Windows 本机无法直接安装 rknn-toolkit2；需要 Linux 物理机、虚拟机或 Docker。本项目本机无 Docker 且 WSL 被安全策略拦截，因此这一步未实操。

### 4.2 安装包来源

三个 whl 已定位到 ModelScope `csukuangfj/2025-10-14`：

```text
https://www.modelscope.cn/models/csukuangfj/2025-10-14/resolve/master/rknn_toolkit2-2.1.0%2B708089d1-cp310-cp310-linux_x86_64.whl
https://www.modelscope.cn/models/csukuangfj/2025-10-14/resolve/master/rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
https://www.modelscope.cn/models/csukuangfj/2025-10-14/resolve/master/rknn_toolkit2-2.3.2-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
```

文件名里的 `+` 在 URL 中必须写成 `%2B`。

安装：

```bash
pip install onnx onnxruntime torch PyYAML numpy
pip install rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
python -c "from rknn.api import RKNN; print('OK')"
```

### 4.3 前置条件：不能直接用现成的 int8 ONNX

本项目本地的 `model.int8.onnx` **不能直接转 RKNN**：

| 模型 | 节点数 | Loop | Split/ConcatFromSequence | DynamicQuantizeLinear | MatMulInteger |
|---|---:|---:|---:|---:|---:|
| `paraformer-large-offline/model.int8.onnx` | 4898 | 2 | 2 / 2 | 269 | 284 |
| `paraformer-large-chuan/model.int8.onnx` | 10179 | 0 | 0 / 0 | 267 | 282 |

川话版虽然去掉了 Loop，但动态量化算子和动态长度依然过不了编译器。正确做法是**回到 PyTorch 权重，重新导出静态子图**。

### 4.4 官方导出脚本

脚本目录（本地已备；属 sherpa-onnx v1.12.21 源码包的一部分，**不入库**，解压源码包后位于同路径）：

```text
<repo>\tools\android-build\src1121\scripts\paraformer\rknn\
├── torch_model.py              从 FunASR 复制并改写，定义 encoder/predictor/decoder 三个静态子模块
├── export_encoder_onnx.py      → encoder-<N>-seconds.onnx
├── export_predictor_onnx.py    → predictor-<N>-seconds.onnx
├── export_decoder_onnx.py      → decoder-<N>-seconds.onnx
├── export_rknn.py              ONNX → RKNN
├── test_onnx.py                PC 端验证导出正确性
└── download-example-model.sh   完整流水线
```

**关键设计**：

1. 定长参数 `--input-len-in-seconds` 必填，脚本注释明确写着 "RKNN does not support dynamic shape, so we need to hard-code how long the model can process."
2. LFR 参数固定 `window_size=7`、`window_shift=6`，5 秒 → 500 帧 → 拼成 560 维
3. CMVN 被写进 encoder 的 ONNX 图里（`load_cmvn()` 读取 `am.mvn`）
4. 每个 ONNX 都写入 custom metadata，供板端 runtime 读取：

```python
meta_data = {
    "lfr_window_size": 7, "lfr_window_shift": 6,
    "num_input_frames": num_input_frames,
    "normalize_samples": 0, "model_type": "paraformer",
    "version": "1", "model_author": "iic",
    "maintainer": "k2-fsa", "vocab_size": 8404,
    "comment": comment, "url": url, "rknn": 1,
}
add_meta_data(filename=filename, meta_data=meta_data)
```

### 4.5 `export_rknn.py` 核心参数

```python
rknn = RKNN(verbose=False)
rknn.config(
    optimization_level=0,
    target_platform="rk3588",     # 编译目标芯片
    custom_string=meta,           # 从 ONNX 读回的元数据
)
rknn.load_onnx(model=filename)
rknn.build(do_quantization=False) # 默认 fp16，不是 int8
rknn.export_rknn(out_model)
```

命令行：

```bash
python3 export_rknn.py \
  --target-platform rk3588 \
  --in-model ./encoder-5-seconds.onnx \
  --out-model ./encoder-5-seconds.rknn
```

### 4.6 fp16 与 int8 的选择

- `do_quantization=False` → fp16，RK3588 NPU 原生支持，本项目实测 RTF 0.0482 / 0.0990，已足够快
- `do_quantization=True` → int8，需额外提供校准数据集，并逐模块验证精度
- int8 **不是必选项**；PC 报告中 Zipformer 官方 int8 解码器量化失败（非零激活 68.8% 被置零）属于该模型自身问题，不能外推到 Paraformer
- 若要做 int8，建议先 fp16 复现基线，再逐模块量化并对比 CER

### 4.7 完整流水线

```bash
# 1. 下载原始 PyTorch 权重与配置
wget https://hf-mirror.com/csukuangfj/WSChuan-ASR/resolve/main/Paraformer-large-Chuan/am.mvn
wget https://hf-mirror.com/csukuangfj/WSChuan-ASR/resolve/main/Paraformer-large-Chuan/config.yaml
wget https://hf-mirror.com/csukuangfj/WSChuan-ASR/resolve/main/Paraformer-large-Chuan/tokens.json
wget https://hf-mirror.com/csukuangfj/WSChuan-ASR/resolve/main/Paraformer-large-Chuan/seg_dict
wget https://hf-mirror.com/csukuangfj/WSChuan-ASR/resolve/main/Paraformer-large-Chuan/model_state_dict.pt

# 2. 导出三个静态 ONNX
python3 ./export_encoder_onnx.py   --input-len-in-seconds 5
python3 ./export_predictor_onnx.py --input-len-in-seconds 5
python3 ./export_decoder_onnx.py   --input-len-in-seconds 5

# 3. 编译成三个 RKNN
for m in encoder predictor decoder; do
  python3 ./export_rknn.py --target-platform rk3588 \
    --in-model ./${m}-5-seconds.onnx \
    --out-model ./${m}-5-seconds.rknn
done
```

参数名以脚本 argparse 定义为准：`--input-len-in-seconds`（全小写连字符），与 `download-example-model.sh` 一致。

### 4.8 验证生成的 RKNN

- 文件头应为 RKNN magic（裸权重 `.bin` 不是）
- 板端加载成功的日志特征：

```text
model: 1 inputs, 1 outputs
{0, name: encoder_out, shape: (1, 250, 512), n_elems: 128000, type: FP16}
encoder_out_dim:: 512
vocab_size: 8404
```

`250` 帧对应 15 秒窗口，`83` 帧对应 5 秒窗口。

---

## 5. 把 RKNN 打包成 APK ✅

### 5.1 工具清单

| 工具 | 本项目版本 | 用途 |
|---|---|---|
| JDK | 17.0.2 | Kotlin/Java 编译 |
| Android SDK | platform android-34, build-tools 34.0.0 | 资源与打包 |
| Gradle | 8.6 | 构建 |
| 官方 demo 工程 | sherpa-onnx v1.12.21 `SherpaOnnxSimulateStreamingAsr` | App 骨架 |
| RKNN AAR | `sherpa-onnx-1.12.21-rknn.aar` | 提供 arm64 so 库 |

**版本必须对齐**：demo 源码版本与 AAR 版本一致，否则 Kotlin API 与 so 不匹配。本项目最初用 master 分支失败，因为新版已移除 RKNN 的 model type 分支。

### 5.2 AAR 解压后的 so 库

```text
aar_extract/jni/arm64-v8a/
├── librknnrt.so            RKNN runtime
├── libsherpa-onnx-jni.so   推理 JNI 封装
├── libonnxruntime.so       ONNX Runtime（VAD 用）
└── ...
```

拷入工程：

```text
app/src/main/jniLibs/arm64-v8a/
```

### 5.3 工程最小改动

1. **补齐 Kotlin API**：把 `sherpa-onnx/kotlin-api/*.kt` 拷到
   `app/src/main/java/com/k2fsa/sherpa/onnx/`
2. **放置模型**：`app/src/main/assets/<模型目录>/` 放
   `encoder.rknn` / `predictor.rknn` / `decoder.rknn` / `tokens.txt`
3. **放置 VAD**：`app/src/main/assets/silero_vad.onnx`
4. **新增 model type**（`OfflineRecognizer.kt`）：

```kotlin
10000 -> {
    // RK3588 RKNN Paraformer offline, 15 seconds fixed input
    val modelDir = "sherpa-onnx-rk3588-15-seconds-paraformer-zh-2023-03-28"
    return OfflineModelConfig(
        provider = "rknn",
        paraformer = OfflineParaformerModelConfig(
            model = "$modelDir/encoder.rknn,$modelDir/predictor.rknn,$modelDir/decoder.rknn",
        ),
        tokens = "$modelDir/tokens.txt",
        modelType = "paraformer",
        debug = true,
    )
}
```

5. **设置默认模型**（`screens/Home.kt`）：`val asrModelType = 10000`
6. **国内镜像**：`settings.gradle.kts` 的 `pluginManagement` 和 `dependencyResolutionManagement` 仓库换成清华/阿里镜像，解决依赖下载超时
7. **预置 Gradle 8.6**：下载 `gradle-8.6-bin.zip` 放到
   `~/.gradle/wrapper/dists/gradle-8.6-bin/<hash>/`，避免 wrapper 在线下载超时

### 5.4 构建命令 ✅

```bash
cd <repo>/tools/android-build/src1121/android/SherpaOnnxSimulateStreamingAsr
export JAVA_HOME=<repo>/tools/android-build/jdk17_ok/jdk-17.0.2
export ANDROID_HOME=<repo>/tools/android-build/sdk
export ANDROID_SDK_ROOT="$ANDROID_HOME"
export PATH="$JAVA_HOME/bin:$PATH"
./gradlew.bat assembleDebug --no-daemon
```

产物：

```text
app/build/outputs/apk/debug/app-debug.apk
```

15 秒模型版约 685MB，5 秒模型版约 403.7MB。

### 5.5 安装与启动

```powershell
$adb = "<repo>\tools\platform-tools\adb.exe"
$pkg = "com.k2fsa.sherpa.onnx.simulate.streaming.asr"
& $adb connect 10.17.16.254:5555
& $adb install -r "D:\path\to\app-debug.apk"
& $adb shell am force-stop $pkg
& $adb shell am start -n "$pkg/.MainActivity"
```

**注意**：重装 APK 会清空 app 私有目录，数据必须在安装之后再推送。

### 5.6 接口契约（换模型前必读）

sherpa-onnx 的 RKNN 加载器有硬性检查：

| 要求 | 说明 |
|---|---|
| 文件数量 | `paraformer.model` 逗号分隔后**必须恰好 3 个**，源码 `filenames.size() != 3` 直接退出 |
| 顺序 | encoder, predictor, decoder |
| 文件格式 | 三个都必须是真 RKNN 文件；裸权重 `.bin` 会在 `rknn_init()` 失败 |
| 词表 | `tokens.txt`（每行一个 token），不是 `tokens.json` |
| 张量形状 | encoder 输入 `(1, N, 560)`、输出 `(1, N, 512)`；decoder 输出 `(1, N, 8404)` |
| 元数据 | 导出时 `custom_string=meta`，板端用 `RKNN_QUERY_CUSTOM_STRING` 读取 |
| 前端参数 | 80 维 fbank + LFR 拼 560 维，CMVN 已写进 encoder 图 |
| ABI | `arm64-v8a`，so 版本与 Kotlin API 一致 |

RKNNAI 的 SeACo 包（`encoder.rknn` + `decoder_static.rknn` + `predictor_cif.bin` + `tokens.json`）不满足这套契约，所以装不进本 APK——这是**接口不匹配**，不是芯片或 runtime 能力问题。

---

## 6. 板端评测流程 ✅

### 6.1 批处理入口

本项目在官方 demo 基础上增加了一个最小入口，只调用官方 `OfflineRecognizer`，不自己写推理逻辑：

```text
SimulateStreamingAsr.kt → runWavBenchmark(context)
读取：context.filesDir/rk3588_bench/manifest.tsv
输出：context.filesDir/rk3588_bench/result.tsv
```

manifest 每行格式（Tab 分隔）：

```text
uid<TAB>/data/data/<pkg>/files/rk3588_bench/wav/<uid>.wav<TAB>ref文本
```

result 表头：

```text
uid	hyp	decode_ms	audio_s	ref
```

### 6.2 数据准备与推送

```powershell
$adb = "<repo>\tools\platform-tools\adb.exe"
$pkg = "com.k2fsa.sherpa.onnx.simulate.streaming.asr"

& $adb shell mkdir -p /data/local/tmp/rk3588_wav150
& $adb push "<repo>\tools\rk3588_asr\eval150\wav\." "/data/local/tmp/rk3588_wav150/"
& $adb push "<repo>\tools\rk3588_asr\eval150\manifest_internal.tsv" "/data/local/tmp/manifest150.tsv"

& $adb shell "run-as $pkg mkdir -p files/rk3588_bench/wav"
& $adb shell "run-as $pkg sh -c 'for f in /data/local/tmp/rk3588_wav150/*.wav; do cp `$f /data/data/$pkg/files/rk3588_bench/wav/; done'"
& $adb shell "run-as $pkg cp /data/local/tmp/manifest150.tsv files/rk3588_bench/manifest.tsv"
```

外部私有目录 `/sdcard/Android/data/<pkg>/files/` 在 app 侧不可见，必须用内部 `files/` 目录 + `run-as`。

### 6.3 运行与日志

```powershell
& $adb logcat -c
& $adb shell am start -n "$pkg/.MainActivity"
Start-Sleep -Seconds 120
& $adb logcat -d | Select-String -Pattern "Benchmark entry|Benchmark done|sdk api version"
```

成功日志：

```text
Benchmark entry: manifest=/data/user/0/.../files/rk3588_bench/manifest.tsv exists=true
Benchmark done: n=150 avg_decode_ms=487.47 rtf=0.0990 first_decode_ms=491.13
```

### 6.4 结果拉取（避免编码破坏）

不要用 PowerShell 重定向（会破坏中文编码），用二进制方式：

```bash
MSYS_NO_PATHCONV=1 <repo>/tools/platform-tools/adb.exe \
  exec-out run-as com.k2fsa.sherpa.onnx.simulate.streaming.asr \
  cat /data/data/com.k2fsa.sherpa.onnx.simulate.streaming.asr/files/rk3588_bench/result.tsv \
  > result_15s.tsv
```

### 6.5 指标计算

脚本复用 PC 端 `common.py` 的文本归一化和编辑距离，保证口径一致：

```text
<repo>\tools\eval_rk3588_result.py   5 秒模型
<repo>\tools\eval_rk3588_15s.py      15 秒模型
<repo>\tools\analyze_15s_errors.py   错误模式分析
<repo>\tools\compare_5s_15s.py       两模型同子集对比
```

---

## 7. 现成模型源清单

### 7.1 ModelScope `csukuangfj/2025-10-14`

主页：<https://www.modelscope.cn/models/csukuangfj/2025-10-14>

下载根 URL：

```text
https://www.modelscope.cn/models/csukuangfj/2025-10-14/resolve/master/<文件名>
```

| 文件 | 大小 | 说明 |
|---|---:|---|
| `encoder-5-seconds.rknn` | 311.4MB | 川话 Paraformer 三件套 |
| `predictor-5-seconds.rknn` | 1.6MB | 同上 |
| `decoder-5-seconds.rknn` | 114.1MB | 同上 |
| `tokens.txt` | 74KB | 配套词表 |
| `2025-11-26-rknn/model-5-seconds.rknn` | 247.7MB | 单文件 RKNN，配 `sherpa-onnx-offline` 可执行文件 |
| `rknn_toolkit2-*.whl` | 37–43MB | 三个版本的编译工具安装包 |

### 7.2 GitHub `asr-models`

发布页：<https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>

下载根 URL：

```text
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/<文件名>
```

| 模型族 | 版本 | 时长选项 | 单包 |
|---|---|---|---:|
| Paraformer-zh | 2023-03-28 / 2025-10-07 | 5/10/15/20/25/30 秒 | 约 373MB |
| SenseVoice | 2024-07-17 / 2025-09-09 | 5–30 秒 | 约 400MB |
| Streaming Zipformer | en / zh-en | — | 47–123MB |
| silero-vad RKNN | rk3588 等五种芯片 | — | 1.3–2.1MB |

与 PC 基线同源的 15 秒包（本项目已下载并验证）：

```text
https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-rk3588-15-seconds-paraformer-zh-2023-03-28.tar.bz2
```

### 7.3 RKNNAI

源模型 `funasr/SeACo-Paraformer-large`，Apache-2.0，release v2.4.0，发布账号未披露组织归属。包结构为：

```text
encoder.rknn + decoder_static.rknn + predictor_cif.bin + tokens.json + config.json
```

接口与 sherpa-onnx 不通用，需要配套推理程序。

### 7.4 下载注意事项

- GitHub 大文件在本网络下单连接约 30KB/s，分段并行、API、镜像代理均失败；建议用浏览器或下载工具单独加速
- ModelScope 镜像 `ZhaoChaoqun/sherpa-onnx-asr-models` 只有 ONNX 包，无 RKNN 包
- 下载后用 `tar -tjf <file>` 校验完整性，并核对字节数

---

## 8. 已验证结果汇总

| 模型 | 样本 | CER | RTF | 平均耗时 |
|---|---:|---:|---:|---:|
| 川话 Paraformer 5 秒 fp16 RKNN | 86 | 5.13% | 0.0482 | 190.72ms |
| 标准中文 Paraformer 2023-03-28 15 秒 fp16 RKNN | 150 | 6.72% | 0.0990 | 487.47ms |
| PC 参考：Paraformer-large int8 ONNX | 1500 | 1.93% | 0.066 | — |

**定长窗口的副作用**：同一批 86 条短样本，5 秒模型 CER 5.13%，15 秒模型 8.88%。短音频补零到 15 秒后约 70% 是静音，干扰 CIF 预测器的长度判断，错误以重复字为主。建议按音频时长分档选用 5 / 10 / 15 秒模型。

---

## 9. 常见问题清单

| 问题 | 解决 |
|---|---|
| GitHub 模型下载卡住 | 换浏览器/下载工具单线程加速，或用 ModelScope 源 |
| WSL 被安全策略拦截 | 找管理员放行，或改用 Linux 物理机 / Docker |
| Gradle wrapper 下载超时 | 预置 `gradle-8.6-bin.zip` 到 wrapper 缓存目录 |
| master 分支编译无 RKNN 选项 | 换用与 AAR 同版本的历史 tag（本项目 v1.12.21） |
| `acceptWaveform` 参数顺序错误 | 查官方 Kotlin API，正确顺序是 `(samples, sampleRate)` |
| APK 重装后数据丢失 | 安装后再推数据 |
| app 侧看不到 `/sdcard/Android/data/...` | 改用 `context.filesDir` + `run-as` |
| `result.tsv` 中文乱码 | 用 `adb exec-out ... cat` 二进制拉取 |
| WAV 没复制进 app 内部目录 | 显式循环 `cp` 并核对文件数 |
| 换 RKNN 模型后 App 崩溃 | 检查三文件契约、tokens.txt 格式、张量 shape |
| 定长模型识别重复字 | 缩短定长窗口或按音频长度分档选模型 |

---

## 10. 关键路径索引

```text
# ===== 已入库（仓库内直接可用）=====
tools/rk3588_connect.bat                    # 一键 ADB 连接
tools/rk3588_screen.bat                     # 一键投屏
tools/eval_rk3588_result.py                 # 5 秒模型指标计算
tools/eval_rk3588_15s.py                    # 15 秒模型指标计算
tools/analyze_15s_errors.py                 # 错误模式分析
tools/compare_5s_15s.py                     # 两模型同子集对比
tools/prepare_rk3588_eval_set.py            # 构建板端评测集
tools/inspect_chuan_onnx.py                 # 川话 ONNX 结构检查
tools/inspect_paraformer_onnx.py            # Paraformer ONNX 结构检查
tools/android-build/README.md               # APK 构建配方（必读）
tools/android-build/src1121/android/SherpaOnnxSimulateStreamingAsr/   # APK 工程源码
02_POC模型验证/report/RK3588_NPU语音识别加速验证总结.md                # 验证数据
02_POC模型验证/report/RK3588_NPU方案与工具链使用教程.md                # 本文档

# ===== 本地安装，不入库（下载源见 tools/README.md）=====
<repo>\tools\platform-tools\adb.exe
<repo>\tools\scrcpy\scrcpy-win64-v5.0.1\scrcpy.exe
<repo>\tools\android-build\jdk17_ok\jdk-17.0.2
<repo>\tools\android-build\sdk

# ===== 随 sherpa-onnx v1.12.21 源码包，不入库（见 android-build/README.md）=====
<repo>\tools\android-build\src1121\                                  # 源码树其余部分
<repo>\tools\android-build\src1121\scripts\paraformer\rknn\          # 官方导出脚本

# ===== APK 构建产物，不入库（按 android-build/README.md 本地构建生成）=====
<repo>\tools\android-build\src1121\android\SherpaOnnxSimulateStreamingAsr\app\build\outputs\apk\debug\app-debug.apk

# ===== 模型与评测数据，本地保留不入库（模型源见 models/README.md）=====
<repo>\tools\rk3588_asr\sherpa-rknn-model\
<repo>\tools\rk3588_asr\sherpa-onnx-rk3588-15-seconds-paraformer-zh-2023-03-28\
<repo>\tools\rk3588_asr\RKNNAI\Paraformer-fp16-1-static\
<repo>\tools\rk3588_asr\eval150\                                       # 150 条评测集
<repo>\tools\rk3588_asr\eval150\result_15s.tsv                         # 15 秒模型结果
<repo>\tools\rk3588_asr\eval5s\result.tsv                              # 5 秒模型结果
```
