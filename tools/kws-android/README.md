# 康伴语音唤醒与测量指令测试 App

当前板端 **0.3.1** 的源码、安装包与验收步骤见 [唤醒后录音交接](HANDOFF.md)。以下为历史 0.2.0 分类试验记录。

## 当前 APK 源码入口（0.3.1）

本目录包含 Android App 的 Java、JNI C、Manifest、界面资源及构建脚本。源码位于 `app/` 和本目录的 `.c` 文件中；`runtime/` 是本机构建缓存和运行产物。

| 内容 | 源码入口 |
|---|---|
| 触屏界面、按钮与录音回听 | [MainActivity.java](app/java/com/knx/wakeupdemo/MainActivity.java) |
| USB 麦克风采集、后台监听与唤醒流程 | [WakeService.java](app/java/com/knx/wakeupdemo/WakeService.java) |
| 唤醒后录音缓冲与 WAV 保存 | [WakeClip.java](app/java/com/knx/wakeupdemo/WakeClip.java) |
| 唤醒模型加载与 JNI 接口 | [ModelFiles.java](app/java/com/knx/wakeupdemo/ModelFiles.java)、[NativeKws.java](app/java/com/knx/wakeupdemo/NativeKws.java)、[native_bridge.c](native_bridge.c) |
| 权限、服务与界面资源 | [AndroidManifest.xml](app/AndroidManifest.xml)、[资源目录](app/res/) |
| 工具准备与 APK 构建 | [prepare_tools.py](prepare_tools.py)、[build.py](build.py) |
| APK 内置的唤醒模型 | [stage_12db](../kws-training/models/20261209/stage_12db/) |

本工程现已提供标准 Gradle Kotlin DSL 配置、Wrapper 和 CMake 构建。**Android Studio 请打开 `tools/kws-android`**，先运行 `python prepare_gradle.py` 准备原生依赖，再按 [Gradle 构建说明](GRADLE.md) 同步并构建。根配置见 [build.gradle.kts](build.gradle.kts)，App 配置见 [app/build.gradle.kts](app/build.gradle.kts)。原 `build.py` 构建入口继续保留；训练数据和原调试签名不随源码提供。

## 历史 0.2.0 分类试验

0.2.0 在既有 RK3588 Android USB 麦克风唤醒 App 上增加六类测量指令识别。包名仍为 `com.knx.wakeupdemo`，应用名称仍为“康伴语音唤醒”，复用原签名覆盖升级。

**0.2.0 已覆盖安装到 10.17.20.114 的 ZC-3588A / Android 12，并保持监听。** 板端 34 条文件回放全部匹配电脑参考结果，平均推理约 237 ms；已确认 UGREEN CM564 USB 输入路由，验证开始、停止、重启及指令等待超时返回。原有“小诺小诺”52 次、“康伴康伴”26 次及历史时间保留。尚未统计现场真人指令识别率。历史 `validation.json` 与 `docs/screenshot.png` 对应 0.1.0；新版报告为 `validation-commands.json`，截图为 `docs/commands-screenshot.png`。

## 使用

1. 连接 USB 麦克风，打开 App，点击“开始监听”，允许麦克风权限。
2. 说“小诺小诺”或“康伴康伴”，稍作停顿，再说一条测量指令。界面会切换到“请说测量指令”。
3. 8 秒内开始说话；说完停顿约 0.6 秒，App 自动识别。每次最长收取约 6.4 秒。等待结果出现后，再唤醒下一轮。
4. 也可点“直接测指令（跳过唤醒）”，单独测试分类效果。
5. 点右侧类别设置本轮**预期结果**，再开始测试；再次点击取消。预期在开始收取时固定。预期与识别相符计为命中，超时也计一次试验。清空会重置计数与记录。

| 分类 | 训练对应指令 |
|---|---|
| 血压 | 测量血压 / 帮我测量血压 |
| 血糖 | 测量血糖 / 帮我测量血糖 |
| 体脂 | 测量体脂 / 帮我测量体脂率；沿用体脂、体脂率别称 |
| 腰围 | 测量腰围 / 帮我测量腰围 |
| 血氧 | 测量血氧 / 帮我测量血氧 |
| 心电图 | 测量心电图 / 检测心率 |

“血脂”按用户确认沿用体脂分类。这里测试语音分类，不触发实际测量硬件。未知类或最高分低于 0.3 显示“非指令 / 拒识”。模型分数不等于实测识别率。

建议按同一类别分别试近距离、3 米、5 米、风扇声、电视声、多人说话等场景，每组说固定次数，记录右侧命中数/总数。点“非指令”可设置拒识试验的预期。当前界面不测量现场 SNR 或距离，需自行记录现场条件。

## 模型和音频链路

- 唤醒：原 `stage_12db`，小诺小诺 / 康伴康伴，CPU 2 线程，阈值 0.25。
- 指令：`tools/local-commands/active-dataset.json` 指向的 `positive-snr-designed-primary-v3` 模型，原训练权重直接导出为 ONNX，Whisper base 冻结编码器 + 七类 MLP。训练数据已排除 -6 dB、0 dB，保留 6/12/18/24/30 dB 与干净声音。
- `AudioRecord` 48kHz 单声道 PCM16，通过系统接口选择并确认实际 USB 路由，Sherpa 连续重采样到 16kHz。
- 唤醒后用自适应能量端点检测收取指令，JNI 实现与训练一致的裁剪、400 点 STFT、80 维 Whisper log-mel。ONNX 内包含编码器、1/2/4 分段均值和标准差、归一化及分类头。
- 指令推理在独立线程运行，麦克风继续读取并更新音量；推理期间不接受下一条指令，完成后回到等待唤醒。
- 全离线，无网络或共享存储权限，不保存原始录音。仅在私有目录保存模型、计数、最近 80 条事件及分类分数、推理耗时、预期类别。覆盖升级保留已有唤醒记录；卸载会清除数据。
- 收音对突发噪声、极弱远场声音及不留停顿的连续“唤醒+指令”仍需实机试验。超时与拒识单独记录，便于区分未收取语音和分类问题。

## 文件

- 安装包：`runtime/knx-wakeup-demo-debug.apk`，约 76 MiB，旁有 SHA256 文件。
- 旧版备份：`runtime/history/knx-wakeup-0.1.0.apk`。
- 新模型及来源哈希：`runtime/commands/{commands.onnx,mel_filters.bin,config.json}`。
- 桌面一致性报告：`runtime/command-validation/report.json`。
- 板端文件回放报告（运行后生成）：`runtime/device-command-replay.json`。
- 已检查的新版板端截图：`docs/commands-screenshot.png`。
- App 实时状态：应用私有文件 `files/kws-status.json`，含全部 7 类分数、耗时与预期类别。

## 构建与检查

已缓存 SDK/JDK/NDK、Sherpa 和 ONNX Runtime 1.24.3，均在本机 `runtime`，未入库。JNI 复用已有 `libonnxruntime.so`，没有加入另一套运行库。

```powershell
# 导出当前训练模型（现有 Qwen Python 环境；需 onnx 1.17.0，缓存到 runtime/export-deps）
uv pip install --python tools/qwen3-local/.venv/Scripts/python.exe --target tools/kws-android/runtime/export-deps --no-deps onnx==1.17.0
tools/qwen3-local/.venv/Scripts/python.exe tools/kws-android/export_commands.py
tools/qwen3-local/.venv/Scripts/python.exe tools/kws-android/prepare_command_headers.py
# 构建并签名
wsl -d Ubuntu --exec /mnt/d/DDRC/tap_machine/tools/kws-training/.venv-wsl/bin/python /mnt/d/DDRC/tap_machine/tools/kws-android/build.py
# 覆盖安装（USB 连接则省略 -s 参数）
tools/platform-tools/adb.exe -s 10.17.20.114:5555 install -r tools/kws-android/runtime/knx-wakeup-demo-debug.apk
tools/platform-tools/adb.exe -s 10.17.20.114:5555 shell am start -n com.knx.wakeupdemo/.MainActivity
# 板端文件回放，不使用麦克风，会停止当前 App 采集
tools/qwen3-local/.venv/Scripts/python.exe tools/kws-android/device_commands.py --serial 10.17.20.114:5555
# 在 App 点开始后检查实际路由、状态和模型哈希
tools/qwen3-local/.venv/Scripts/python.exe tools/kws-android/check_app.py --serial 10.17.20.114:5555 --capture commands-live
```

桌面一致性验证先用 WSL `gcc -shared -fPIC -O2 command_frontend.c -lm -o runtime/frontend.so`，再运行 `validate_commands.py`。当前 33 个语音/噪声样本的 C 前处理 + ONNX 分类全部与原 Python 模型一致，另验证静音拒识。此处是固定样本的移植回归检查，不能作为现场鲁棒性验收。

`CommandCapture` 的主机 JVM 检查入口为 `test_command_capture.java`，覆盖弱语音、稳定背景超时、噪声上说话、长度上限及单次脉冲。Debug APK 保留 `command_replay` Intent 回放入口，仅读取应用私有 `files/replay/` 下的浮点样本，不支持外部路径。

板端回放结束后删除临时音频样本，保留 JSON 结果。`record_device_validation.py --serial <地址> --ui-inspected` 在核对已安装 APK 哈希、升级保留、路由、回放和按钮状态后写入新版验证报告；`--ui-inspected` 仅在实际查看截图后使用。

基础模型许可见 [Whisper](https://github.com/openai/whisper/blob/main/LICENSE)、[唤醒模型卡](../kws-training/models/20261209/UPSTREAM_MODEL_CARD.md)；运行库来自 [sherpa-onnx Android v1.12.40](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v1.12.40)。C API 头文件使用 [ONNX Runtime v1.24.3](https://github.com/microsoft/onnxruntime/tree/v1.24.3/include/onnxruntime/core/session)，MIT 许可，下载脚本固定 SHA256。
