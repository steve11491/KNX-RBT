# tools · RK3588 评测辅助脚本与设备配置

## 自定义脚本（已入库）

| 脚本 | 用途 |
|---|---|
| `prepare_rk3588_eval_set.py` | 从 AISHELL-1 构建板端评测集（eval5s / eval150） |
| `eval_rk3588_15s.py` | 板端 15s Paraformer-RKNN 批量评测 |
| `eval_rk3588_result.py` | 评测结果汇总计算 CER/RTF |
| `analyze_15s_errors.py` | 15s 模型解码错误分析 |
| `analyze_aishell_duration.py` | AISHELL-1 时长分布统计 |
| `compare_5s_15s.py` | 5s/15s Paraformer 结果对比 |
| `inspect_chuan_onnx.py` / `inspect_paraformer_onnx.py` | ONNX 模型结构检查 |
| `rk3588_asr/smoke_manifest.jsonl` | 板端冒烟测试清单 |

## 设备配置（已入库）

- `init.rknn_server.combined*.rc`、`rknn_bind.rc`、`rknn_bind_mount.sh`：板端 rknn_server 自启动与驱动节点挂载配置（Android 12 userdebug）
- `rk3588_connect.bat`：以太网 ADB 连接；`rk3588_screen.bat`：投屏

## 本地工具链（不入库，下载源）

| 工具 | 版本 | 下载源 |
|---|---|---|
| platform-tools（adb） | latest | <https://developer.android.com/tools/releases/platform-tools> |
| scrcpy | 5.0.1 | <https://github.com/Genymobile/scrcpy/releases> |
| Android NDK | r27c | <https://developer.android.com/ndk/downloads>（`third_party/android-ndk-r27c`） |
| JDK | 17 | <https://adoptium.net/temurin/releases/?version=17> |
| Android SDK cmdline-tools | — | <https://developer.android.com/studio#command-line-tools-only> |
| sherpa-onnx AAR（RKNN 版） | 1.12.21-rknn | <https://github.com/k2-fsa/sherpa-onnx/releases> |

`rk3588_asr/` 下其余内容（Paraformer-RKNN 模型、eval5s/eval150 评测数据、librknnrt 副本）为数据/模型/重复二进制，不入库，模型源见 `../02_POC模型验证/models/README.md`。
