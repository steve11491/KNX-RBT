# 03RK3588 · 板端 RKNN 运行库

本目录入库内容仅保留 **RKNN 运行库二进制**（供复现板端部署，避免重新刷写提取）：

| 文件 | 说明 |
|---|---|
| `runtime/librknnrt.so` / `librknnrt.so.2.3.2` | RKNN 运行库 2.3.2，来自 [airockchip/rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2)（rknpu2 runtime，Linux aarch64） |
| `runtime/librknnrt_1.4.0_from_board.so` | 从 RK3588 板机（KD-01A070E，Android 12）`/vendor/lib64/` 直接提取的 1.4.0 旧版运行库 |
| `runtime/rknn_server_2.3.2_arm64` | rknn_server 2.3.2 arm64（配合 `adb forward` 供 PC 端 rknn-toolkit2 连板调试） |
| `third_party/mz_utils/` | rknn_model_zoo 附带的 C 工具（audio_utils 等），来源 [airockchip/rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo) |

## 本地保留、未入库的内容

`demo/`（seaships_yolov5 / seaships_yolo26 / yolov5_batch）、`models/`（rknn 模型与校准图）、`scripts/`（RKNN-YOLO 量化/转换/精度对齐脚本）、`official_ref/`、`third_party/android-ndk-r27c*`、`third_party/mz_3rdparty/` 属早期 seaships/YOLO 工具链实验，与语音项目无关，仅保留在本地，不入库。

板端验证过程与结论见 `../02_POC模型验证/report/RK3588_NPU语音识别加速验证总结.md`；评测脚本见 `../tools/`。
