# RK3588 Android 唤醒模型移植

**USB 麦克风已接通实时唤醒**：UGREEN CM564，48kHz 单声道采集后连续重采样至 16kHz。用户实际发声测试中两个词各观测到 3 次触发。启动、状态和停止命令见 [麦克风接入说明](MICROPHONE.md)。

目标设备：`10.17.16.254:5555`，ZC-3588A，Android 12，arm64-v8a。移植对象是 2026-12-09 的 `stage_12db` 唤醒模型，识别“小诺小诺”和“康伴康伴”，不负责整句语音转文字。

## 独立部署位置

板端目录：`/data/local/tmp/knx-kws-20261210`。新程序、运行库和模型均放在此目录，不覆盖原 ASR APK，也不修改 vendor 系统库、NPU 服务或驱动。

```text
bin/knx-kws                    Android arm64 原生流式 KWS 程序
lib/                           sherpa-onnx 1.12.40 配套运行库
lib-vendor/librknnrt.so         从当前设备复制的 RKNN runtime，仅供本进程选用
models/onnx/                   昨天的三个原始 ONNX、词表、关键词和校验信息
models/rknn-experimental/      Toolkit 2.1 转换失败的实验产物，不作为部署入口
models/rknn232-opt3-experimental/ Toolkit 2.3.2 转换实验，同样未通过识别验证
manifest.tsv                   迁移回归清单：id<TAB>WAV绝对路径<TAB>标签
wav/                           本次板端测试用的合成音频
```

在仓库根目录执行已配置环境中的验证：

```powershell
& ./tools/kws-training/.venv/Scripts/python.exe ./tools/kws-rk3588/run_board.py --provider cpu --runtime bundled --threads 2
```

或直接在板端运行：

```powershell
& ./tools/platform-tools/adb.exe -s 10.17.16.254:5555 shell 'cd /data/local/tmp/knx-kws-20261210 && LD_LIBRARY_PATH=/data/local/tmp/knx-kws-20261210/lib ./bin/knx-kws cpu models/onnx manifest.tsv 2'
```

输出逐条 JSON，包含 `events`、音频秒数、解码毫秒数和 RTF。输入为 16kHz 单声道 PCM16 WAV；每次送入 80ms 音频，末尾补 0.66 秒静音，触发后重置流。阈值 0.25、关键词分数 1.0、max_active_paths 4，与电脑评测保持一致。

## 已完成的 ONNX CPU 迁移回归

固定使用之前开发集的两个子集并去重，共 105 条：65 条正样本、40 条负样本，合计 307.70275 秒。65 条正样本包括两个词、原音和不同背景/模拟距离/SNR 的变体。

| 指标 | 板端 CPU，2 线程 |
|---|---:|
| 正样本命中 | 65/65 |
| 负样本误触发事件 | 0 |
| 与电脑端关键词事件不一致的文件数 | 0 |
| 总解码时间 | 21.289 秒 |
| 总解码时间 / 原音频时长，即 RTF | 0.0692 |
| 本次模型加载时间 | 1.198 秒 |

这是文件流式推理回归；计时包含特征提取、解码与尾静音处理，不含模型加载和 WAV 文件读取，不是麦克风到唤醒通知的端到端延迟。该子集不是新的独立真人测试，不能据此宣称产品达到 100% 或真人达到 97%。完整日志留在本机 `runtime/cpu-bundled-2threads.*`。

## RKNN 转换路线

参考教程中的 Paraformer 使用 encoder/predictor/decoder；本模型使用 encoder/decoder/joiner。采用 Zipformer2 的状态缓存与元数据契约，不能直接套用 Paraformer 的 560 维 LFR 输入和三件套脚本。

原 ONNX 中批次维为动态 `N`。`prepare_static.py` 将其固定为 1，并用六个连续块同时比较编码输出和全部缓存状态，确保静态化没有改变计算；随后 `convert_rknn.py` 面向 `rk3588` 编译 FP16，`do_quantization=False`，本轮不做 INT8 校准。

编译环境单独位于 D 盘 `runtime/.venv-rknn`，曾测试 Toolkit2 2.1.0，并补做与当前 vendor runtime 匹配的 Toolkit2 2.3.2。当前环境固定 CPU PyTorch 2.1.0、ONNX 1.16.1、ONNX Runtime 1.20.1、protobuf 4.25.4；完整记录见 `requirements-conversion-lock.txt`。ONNX Runtime 1.16.0 在当前 WSL 上有可执行栈加载兼容问题，故使用 1.20.1。OpenCV 使用 headless 变体，环境针对 ONNX 路线，不安装 TensorFlow 转换器。原有 GPU 训练环境不变。

本轮读取当前库后确认：板端 vendor runtime 为 **2.3.2**，与教程中记录的 2.2.0 不同；sherpa-onnx 发行包附带的私有 runtime 为 2.2.0。所有对照仅改变本进程的库搜索路径，不替换系统库。

**RKNN 转换版本未通过识别验证，不可作为可用模型交付。** 2.1 编译产物使用 vendor 2.3.2 时在 `rknn_run` 内崩溃；使用配套 2.2.0 runtime 时能执行，但 65 条正样本全部漏唤醒，RTF 0.344。2.3.2 编译器在优化等级 0 和 3 均出现 `Unkown op target: 0` 诊断；等级 3 的三个正样本冒烟测试同样全部漏唤醒。直接转换的算子或数值链路仍需进一步定位，本轮不将其归因于单纯 FP16 精度变化。

部署采用通过验证且更快的 ONNX CPU 路线。`package_deploy.py --provider rknn` 会拒绝打包失败产物；继续调查需显式选择 `--experimental`。RKNN 模式下 `num_threads` 实际作为 NPU 核心选择参数，使用 1 表示 auto，并非 CPU 双线程含义。

已准备工具后的命令：

```powershell
wsl -d Ubuntu --exec bash /mnt/d/DDRC/tap_machine/tools/kws-rk3588/setup_conversion.sh
wsl -d Ubuntu --exec /mnt/d/DDRC/tap_machine/tools/kws-rk3588/runtime/.venv-rknn/bin/python /mnt/d/DDRC/tap_machine/tools/kws-rk3588/prepare_static.py
wsl -d Ubuntu --exec /mnt/d/DDRC/tap_machine/tools/kws-rk3588/runtime/.venv-rknn/bin/python /mnt/d/DDRC/tap_machine/tools/kws-rk3588/convert_rknn.py
# 仅供失败产物的后续调查；该命令不会变成部署通过结论。
& ./tools/kws-training/.venv/Scripts/python.exe ./tools/kws-rk3588/run_board.py --provider rknn --experimental --model-subdir rknn232-opt3 --runtime vendor --threads 1 --limit 3
```

## 原生程序构建与来源

`knx_kws.c` 通过官方 C API 实现推理和测时，无 Python、Java 或 Kotlin 的板端依赖。`build_android.sh` 使用 NDK r27c 的 Linux x86_64 工具链交叉编译为 Android API 24 的 arm64 PIE。`extract_toolchain.py` 仅提取 C 编译所需部分，保留 Linux 符号链接；这些工具和所有缓存均位于 D 盘工程的 `runtime` 中。

本机下载与构建所需资产如下，均不入库：

- [sherpa-onnx v1.12.40 Android RKNN 运行库](https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.12.40/sherpa-onnx-v1.12.40-android-rknn.tar.bz2)
- [同版本 C API 头文件](https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v1.12.40/sherpa-onnx/c-api/c-api.h)
- [Android NDK r27c Linux](https://dl.google.com/android/repository/android-ndk-r27c-linux.zip)
- [RKNN Toolkit2 2.3.2 cp310 wheel，教程所列 ModelScope 镜像](https://www.modelscope.cn/models/csukuangfj/2025-10-14/resolve/master/rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl)

下载完成后放入 `runtime`，原生运行库解压 `jniLibs/arm64-v8a`，头文件命名为 `sherpa-c-api.h`。构建命令：

```powershell
wsl -d Ubuntu --exec /mnt/d/DDRC/tap_machine/tools/kws-training/.venv-wsl/bin/python /mnt/d/DDRC/tap_machine/tools/kws-rk3588/extract_toolchain.py
wsl -d Ubuntu --exec bash /mnt/d/DDRC/tap_machine/tools/kws-rk3588/build_android.sh
```

生成程序为 `runtime/bundle/bin/knx-kws`。原始模型来源及合成开发集的结论范围见 [KWS 交接文档](../kws-training/HANDOFF.md)。Android 原生接口参考 [官方 C API](https://github.com/k2-fsa/sherpa-onnx/tree/v1.12.40/c-api-examples)，RKNN 唤醒实现参考 [官方对应版本源码](https://github.com/k2-fsa/sherpa-onnx/blob/v1.12.40/sherpa-onnx/csrc/rknn/keyword-spotter-transducer-rknn-impl.h)。

## 交付包与范围

本机部署包为 `runtime/knx-kws-rk3588-cpu-20261210.tar.gz`，附外部 SHA256 和包内文件校验清单。包含推荐 ONNX、文件与麦克风原生程序、配套运行库、`run.sh` 和 `mic_control.sh`，不含音频数据、失败的 RKNN 或训练检查点。打包工具会逐文件解包比对哈希。

板端已经放置 `run-cpu.sh` 和 `DEPLOYMENT_STATUS.json`，可在 ADB 中调用 `sh /data/local/tmp/knx-kws-20261210/run-cpu.sh /data/local/tmp/knx-kws-20261210/manifest.tsv` 复跑。另已接通原生 USB 麦克风实时唤醒测试，支持有时限或手动停止的连续监听；尚未集成 Android APK/量产常驻服务，未验证真人实测 1m/3m/5m。

聚合对比及部署状态见 [deployment-summary.json](deployment-summary.json)。数据、诊断日志、实验模型和部署大包均留在本机 `runtime`，不随源码上传。
