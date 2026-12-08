# android-build · RK3588 RKNN ASR APK 构建工程

本目录仅入库 **改造后的 demo 工程**：
`src1121/android/SherpaOnnxSimulateStreamingAsr/`（源码 + gradle 配置 + assets 内模型说明/tokens/测试音频）。

其余内容（sherpa-onnx 完整源码树、jdk17、Android SDK、AAR 及各压缩包、`aar_extract/`、`app/build/` 产物）**均不入库**，按下方来源重新获取即可。

## 来源（版本必须对齐）

| 组件 | 版本 | 下载源 |
|---|---|---|
| sherpa-onnx 源码 | v1.12.21 | <https://github.com/k2-fsa/sherpa-onnx/releases>（`sherpa-onnx-v1.12.21.tar.gz`） |
| RKNN AAR | 1.12.21-rknn | 同上 release 资产 `sherpa-onnx-1.12.21-rknn.aar` |
| Android 板端模型 | rk3588-15-seconds-paraformer-zh-2023-03-28 | [sherpa-onnx asr-models release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) |
| silero VAD | — | 同 asr-models release（`silero_vad.onnx`） |
| JDK | 17 | <https://adoptium.net/temurin/releases/?version=17> |
| Android SDK | cmdline-tools | <https://developer.android.com/studio#command-line-tools-only> |
| Gradle | 8.6（wrapper） | 发行源；依赖仓库切换国内镜像解决下载超时 |

> 版本选择原因：master 已移除 RKNN model type 分支，回退与 AAR 同版本的 v1.12.21 避免 API 不匹配；底层 C++（`offline-paraformer-model-rknn.cc`）支持离线 Paraformer RKNN。

## 构建步骤（对应报告「阶段 H」）

1. 解压 sherpa-onnx v1.12.21 源码，进入 `android/SherpaOnnxSimulateStreamingAsr/`；
2. 从 AAR（zip 格式）提取 `jni/arm64-v8a/` 下 `libsherpa-onnx-jni.so`、`libsherpa-onnx-c-api.so`、`libsherpa-onnx-cxx-api.so`、`libonnxruntime.so` 及 `librknnrt.so`，放入 `app/src/main/jniLibs/arm64-v8a/`（仓库未入库 .so，需此步手工提取）；
3. 将 Paraformer-RKNN 模型（`encoder.rknn` 315M / `decoder.rknn` 116M / `predictor.rknn` 1.8M）与 `tokens.txt` 放入 `app/src/main/assets/sherpa-onnx-rk3588-15-seconds-paraformer-zh-2023-03-28/`（模型过大不入库）；
4. 检查 `SimulateStreamingAsr.kt` 中 `paraformer.model` 配置：三个 rknn 路径以逗号分隔写入；
5. `./gradlew assembleDebug` → `app/build/outputs/apk/debug/app-debug.apk`（本次构建约 403MB，加旧 5s 模型目录的重建版约 685MB）。

## 本工程相对上游 demo 的改动

- `OfflineRecognizer.kt` / `OnlineRecognizer.kt` / `SimulateStreamingAsr.kt`：接入 Paraformer-RKNN 路线（`paraformer.model` 三路径配置）；
- assets 替换为 rk3588 Paraformer 模型目录；
- 依赖仓库切换国内镜像。

构建过程、踩坑与决策记录见 `../../02_POC模型验证/report/RK3588_NPU语音识别加速验证总结.md`。
