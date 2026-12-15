# Android Studio / Gradle 构建

在 Android Studio 中打开 **`tools/kws-android`**，而不是仓库根目录。此目录是独立 Gradle 工程，`:app` 复用现有 `app/java`、`app/res` 和 `native_bridge.c`，无需复制源码。当前功能与 0.3.1 一致：USB 麦克风唤醒、唤醒后录音和回听。

## 首次准备

1. 克隆整个仓库，以保留相对路径 `tools/kws-training/models/20261209/stage_12db` 下的模型。
2. 在本目录运行 `python prepare_gradle.py`。需要 Python 3.8+，无需安装 pip 包；下载优先使用系统已有的 curl，没有 curl 时使用 Python 内置网络接口。脚本下载固定版本的 Sherpa 头文件及 Android arm64 动态库，检查 SHA-256，并核验仓库模型。约 27 MB 的下载和解压文件均位于忽略入库的 `runtime/gradle-native/`；在原开发电脑会优先复用已校验缓存。
3. 使用 JDK 17 作为 Gradle JDK。在 Android Studio SDK Manager 安装 Android SDK Platform 34（基础 SDK）、SDK Platform-Tools、Build-Tools 34.0.0、NDK **27.2.12479018（r27c）** 和 CMake **3.22.1**。Windows 安装 Windows 对应工具；WSL 安装 Linux 工具，两套工具不能混用。SDK Location 可设置在空间充足的盘上。
4. 打开本目录并完成 Gradle Sync。Android Studio 会设置本机 `local.properties` 中的 `sdk.dir`，该文件不入库。命令行也可以设置 `ANDROID_HOME` 指向本机 SDK。
5. 选择 `app` 和连接的 RK3588，点击 Run，或按下面命令生成 APK。

固定使用 AGP 8.6.1、Gradle 8.7、JDK 17，兼容关系见 [Android 官方说明](https://developer.android.com/build/releases/agp-8-6-0-release-notes)。编译 API 34，最低 API 24、目标 API 32，与当前 RK3588 Android 12 环境一致。仅构建 `arm64-v8a`；普通 x86 模拟器无法运行这套动态库。

## 命令行

Windows PowerShell，在本目录运行：

```powershell
python prepare_gradle.py
# 将较大的 Gradle 下载缓存保存在工程所在盘。
$env:GRADLE_USER_HOME = Join-Path $PWD 'runtime/gradle-user-home'
# JAVA_HOME / ANDROID_HOME 指向本机 JDK 17 和 Android SDK。
.\gradlew.bat :app:assembleDebug
```

Linux / WSL：

```sh
python3 prepare_gradle.py
export GRADLE_USER_HOME="$PWD/runtime/gradle-user-home"
# JAVA_HOME / ANDROID_HOME 指向 Linux 版 JDK 17 和 Android SDK。
./gradlew :app:assembleDebug
```

首次运行需要联网下载 Gradle 和 Maven 构建依赖，可能需要配置本地网络代理；构建完成后的 App 仍可离线使用。Wrapper 脚本和 JAR 随源码提供，Gradle 分发包固定 SHA-256 校验。

输出为 **`app/build/outputs/apk/debug/app-debug.apk`**。编译时会将已有三个 ONNX、词表、关键词及校验信息自动复制到生成的 `assets/model/`，不会包含训练集或历史指令分类模型。历史 0.2.0 的 `CommandCapture`、`DebugReplay`、`NativeCommands` Java 类和指令分类 JNI 也不参与 Gradle 编译。JNI 使用同版本 Sherpa、ONNX Runtime 和其链接必需的 RKNN runtime；推理仍选择 CPU。

## 签名与发布

若本地已有原 `runtime/debug.keystore`，Gradle debug 构建复用它，便于保持原安装身份。新电脑无此文件时，使用标准 Android debug 签名。不同签名不能覆盖安装已有 App；卸载会删除应用私有录音和记录，需先自行备份。原签名应通过安全渠道传递，不上传 GitHub。

`:app:assembleRelease` 生成未签名的 release APK，发布签名由开发者本地配置；release 不启用调试权限。旧的 [build.py](build.py) 仍可按 [HANDOFF.md](HANDOFF.md#构建) 构建，本次为其共享 Manifest 补上了独立 aapt2 所需属性。

## 主要构建文件

- [settings.gradle.kts](settings.gradle.kts)：项目、插件与依赖仓库。
- [build.gradle.kts](build.gradle.kts)：固定 Android Gradle Plugin 版本。
- [app/build.gradle.kts](app/build.gradle.kts)：SDK、ABI、模型 assets、签名及源码目录。
- [CMakeLists.txt](CMakeLists.txt)：编译 JNI 并链接已校验的原生运行库。
- [prepare_gradle.py](prepare_gradle.py)：原生依赖下载与模型校验。
- [gradle/wrapper/gradle-wrapper.properties](gradle/wrapper/gradle-wrapper.properties)：Gradle 版本和校验值。

第三方来源和许可见 [RK3588 THIRD_PARTY_NOTICES](../kws-rk3588/THIRD_PARTY_NOTICES.txt) 及 [模型上游说明](../kws-training/models/20261209/UPSTREAM_MODEL_CARD.md)。下载的库与本机 SDK/JDK 不随源码重复入库。

## 本次验证（2026-12-15）

在 WSL/Linux 上通过 Wrapper 执行 `:app:assembleDebug`，已完成 Java、资源、CMake/JNI 编译、打包和签名。已核对 APK 的包名、0.3.1 版本、API 24/32 配置、三个模型和文本 assets，以及与原版一致的预编译运行库和签名；未包含旧版指令分类类和模型。

录音模块的主机检查覆盖正/负裁剪偏移、五秒采集长度及 48 kHz 单声道 PCM16 WAV 文件头；原 `build.py` 路线也构建通过。另用空下载缓存验证了 `prepare_gradle.py` 的下载与校验。本轮未将 Gradle APK 重装到板端，也没有重新统计真人唤醒率。
