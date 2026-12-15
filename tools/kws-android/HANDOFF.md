# RK3588 唤醒后录音交接

交付版本为 **0.3.1**，包名 `com.knx.wakeupdemo`，面向 Android 12、arm64 的 ZC-3588A。安装包及校验值见 [APK](releases/knx-wakeup-0.3.1.apk) 和 [SHA-256](releases/knx-wakeup-0.3.1.apk.sha256)。

## 使用和验收

1. 连接 USB 麦克风，用 `adb install -r tools/kws-android/releases/knx-wakeup-0.3.1.apk` 安装，再打开“康伴语音唤醒”。现有装机版本签名一致时可覆盖安装并保留应用数据。
2. 授权麦克风，点“开始监听”。连续说“小诺小诺，我要测血压”，再用“康伴康伴”重复一次。
3. 约五秒后点右侧新出现的 WAV 回听，确认唤醒词被裁掉，同时“我要测血压”的开头完整。再分别测试无间隔、短停顿和不同语速。板机已验证安装、USB 麦克风路由和监听启动。紧接唤醒词的裁剪边界仍需现场听测。
4. “直接录音”可单独排查录音和播放。WAV 为 48 kHz、16 位、单声道，存于应用私有 `files/recordings/`。调试版可用 `adb shell run-as com.knx.wakeupdemo ls files/recordings` 查看文件名，并用 `adb exec-out run-as com.knx.wakeupdemo cat files/recordings/<文件名>` 导出二进制数据。

## 代码和数据流

- [WakeService.java](app/java/com/knx/wakeupdemo/WakeService.java) 管理 USB 录音和状态切换。
- [native_bridge.c](native_bridge.c) 使用 stage_12db 唤醒模型，根据末 token 时间戳和 120 ms 补偿估算唤醒词末尾。
- [WakeClip.java](app/java/com/knx/wakeupdemo/WakeClip.java) 用最多 0.8 秒的内存缓冲恢复检测延迟期间已经收到的指令开头，再采集约五秒并写入 WAV。
- [MainActivity.java](app/java/com/knx/wakeupdemo/MainActivity.java) 显示唤醒与录音记录，支持点击回听。

当前 APK 的输出是供回听的 WAV。仓库中其他指令分类及 RKNN 实验代码属于历史方案。分类模型未打入该 APK，也没有接入 ASR、TTS 或测量硬件。

## 构建

已补充 Android Studio / Gradle 工程，推荐新环境按 [GRADLE.md](GRADLE.md) 构建：打开 `tools/kws-android`，运行 `python prepare_gradle.py`，安装指定 SDK/NDK/CMake 后执行 `gradlew.bat :app:assembleDebug`（Windows）或 `./gradlew :app:assembleDebug`（Linux）。以下保留原 `build.py` 路线说明。

在 Linux 或 WSL 中，从仓库根目录运行 `python3 tools/kws-android/prepare_tools.py`，准备 Android SDK 和 Corretto JDK 17。按 [RK3588 构建说明](../kws-rk3588/README.md) 准备 NDK r27c、Sherpa 1.12.40 C API 头文件及 arm64 动态库。构建脚本读取 `tools/kws-rk3588/runtime/sherpa-c-api.h`、`runtime/bundle/lib/` 和 `runtime/android-ndk-r27c/`。模型位于仓库已有的 `tools/kws-training/models/20261209/stage_12db/`，若仓库使用 Git LFS，先运行 `git lfs pull` 获取模型实体。

运行 `python3 tools/kws-android/build.py` 将在本地 `tools/kws-android/runtime/` 生成签名 APK 与校验文件。测试签名、板端录音、训练样本和运行缓存留在本地。新环境自动生成的调试签名只适用于新装，覆盖已有装机需通过安全渠道取得原签名。
