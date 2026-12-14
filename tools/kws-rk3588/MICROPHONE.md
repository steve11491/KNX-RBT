# USB 麦克风实时唤醒

2026-12-10，已在 ZC-3588A / Android 12 上接通 **UGREEN CM564 USB Audio** 的录音端，当前 ALSA 卡号 4、设备号 0。该设备的采集格式为 48kHz、单声道、PCM16；程序使用带低通滤波的连续重采样转换到 16kHz，再送入 `stage_12db` ONNX CPU 模型。

## 本次实测

用户在聊天中确认已对 USB 麦克风发声后，首次核对的实时日志快照观测到如下触发。后续日志继续追加，本表不代表整段监听的累计总数：

| 唤醒词 | 观测到的触发次数 | 采集流中的触发时刻 |
|---|---:|---|
| 小诺小诺 | 3 | 18.56s、22.56s、27.36s |
| 康伴康伴 | 3 | 20.16s、24.00s、28.64s |

这些是一次真实麦克风功能测试的触发记录，没有记录实际呼叫总次数，不能计算真人唤醒率。核对时 PCM 状态为 RUNNING，未见采集错误；电平记录中的削波占比为 0，实时处理 RTF 约 0.16。该指标不是从说话结束到唤醒通知的精确延迟。

3.04 秒启动测试中，采到 145,920 个 48kHz 帧，重采样并冲刷后得到 48,640 个 16kHz 帧，采样数量符合 3:1 比例。

## 在电脑上启停

从仓库根目录执行：

```powershell
# 自动发现唯一 USB 音频卡，启动 15 分钟测试；已运行时直接返回状态，不重复启动。
& ./tools/kws-training/.venv/Scripts/python.exe ./tools/kws-rk3588/microphone.py start --seconds 900
# 查看运行状态、最近触发及电平。
& ./tools/kws-training/.venv/Scripts/python.exe ./tools/kws-rk3588/microphone.py status
# 停止自己的麦克风测试进程。
& ./tools/kws-training/.venv/Scripts/python.exe ./tools/kws-rk3588/microphone.py stop
```

卡号可能在重新插拔或重启后变化，因此每次启动会重新发现 USB 卡；连接多个 USB 音频设备时，用 `--card <卡号>` 明确选择。`--seconds 0` 可持续运行直到手动停止；本次默认使用有时限的 900 秒测试。

板端也可直接控制：

```powershell
& ./tools/platform-tools/adb.exe -s 10.17.16.254:5555 shell 'su 0 sh /data/local/tmp/knx-kws-20261210/mic_control.sh status'
& ./tools/platform-tools/adb.exe -s 10.17.16.254:5555 shell 'su 0 sh /data/local/tmp/knx-kws-20261210/mic_control.sh stop'
# 示例卡号 4；再次启动前先以 /proc/asound/cards 确认。
& ./tools/platform-tools/adb.exe -s 10.17.16.254:5555 shell 'su 0 sh /data/local/tmp/knx-kws-20261210/mic_control.sh start 4 0 900'
```

板端 `mic-events.jsonl` 保存启动、关键词触发、电平和停止记录，`mic.stderr` 保存采集错误；再次启动时旧日志归档到 `logs`。实时程序不将连续原始声音写入文件。最初用于检查设备格式的短探测录音留在本机/板端测试目录，不进入训练集，也不上传 GitHub。

## 工程与应用范围

实时程序为 `knx_kws_mic.c`，构建入口为 `build_mic_android.sh`。构建需要同版本 sherpa C API 头文件、Android 12 TinyALSA 头文件和本设备 `/system/lib64/libtinyalsa.so` 的链接副本；运行时使用设备自己的系统 TinyALSA，不打包替换系统库。头文件来源为 [AOSP Android 12 TinyALSA](https://android.googlesource.com/platform/external/tinyalsa/+/android-12.0.0_r1/include/tinyalsa/asoundlib.h)，声明许可见 `THIRD_PARTY_NOTICES.txt`。

这是 userdebug 板的原生功能测试，直接通过 `su 0` 读取 ALSA USB 录音端。未修改节点权限、SELinux 配置、系统音频路由或原 ASR APK。量产 Android App 的接入仍应通过 AudioRecord/AAudio 的麦克风授权和前台服务实现，不能将这份调试程序当作完成了 APK 集成。

唤醒参数与文件验证保持一致：CPU 2 线程、阈值 0.25、关键词分数 1.0、max_active_paths 4、尾随 blank 1。常态监听不插入人工尾静音，只有停止时冲刷缓存；不按噪声场景切换模型，也不自动调低阈值。
