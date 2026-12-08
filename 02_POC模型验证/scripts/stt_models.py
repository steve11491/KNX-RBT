# -*- coding: utf-8 -*-
"""STT 候选模型注册表：统一"构造识别器 + 计时解码"接口，供 bench_stt_models.py 使用。

所有模型都跑在同一个 sherpa-onnx 运行时（PC 上是 Python，板端可平移为 C++/Android）。
  zipformer        k2-fsa 流式 Zipformer small 中英（基线，Apache-2.0）
  pf_large_off     FunASR / 阿里达摩院 Paraformer-large 离线（2023-03-28 导出）
  pf_large_stream  FunASR Paraformer-large 流式（vocab8404-online）
  pf_small         FunASR Paraformer-small（vocab8358）
  pf_chuan         FunASR Paraformer-large-Chuan（2025-10 导出，四川话适配版）
  sensevoice       FunASR SenseVoice-small（非自回归，多语种）
FunASR 系列权重适用 FunASR Model Open Source License（非 Apache/MIT），商用前需法务确认。
"""
import os
import time

import numpy as np

import common as C

DIRS = {
    "pf_large_off": "paraformer-large-offline",
    "pf_large_stream": os.path.join("_archives", "sherpa-onnx-streaming-paraformer-bilingual-zh-en"),
    "pf_small": "paraformer-small",
    "pf_chuan": "paraformer-large-chuan",
    "sensevoice": "sense-voice-small",
}
LABELS = {
    "zipformer": "Zipformer small zh-en 流式（基线）",
    "pf_large_off": "FunASR Paraformer-large 离线",
    "pf_large_stream": "FunASR Paraformer-large 流式",
    "pf_small": "FunASR Paraformer-small 离线",
    "pf_chuan": "FunASR Paraformer-large-Chuan 离线（四川话适配）",
    "sensevoice": "FunASR SenseVoice-small 离线",
}
STREAM_CHUNK = {"zipformer": 0.32, "pf_large_stream": 0.60}   # = 模型一帧块时长
TAIL = {"zipformer": C.STT_TAIL_SEC, "pf_large_stream": 0.60}


def kind(name):
    return "stream" if name in STREAM_CHUNK else "offline"


def files(name, quant):
    if name == "zipformer":
        ext = ".int8.onnx" if quant == "int8" else ".onnx"
        return [os.path.join(C.STT_DIR, f"{r}-epoch-99-avg-1{ext}") for r in ("encoder", "decoder", "joiner")]
    d = os.path.join(C.FUNASR, DIRS[name])
    ext = ".int8.onnx" if quant == "int8" else ".onnx"
    if name == "pf_large_stream":
        # 官方 release 整包内的文件名带 epoch/avg 后缀，用通配匹配。
        # 注意 "encoder*.onnx" 也会匹配到 "encoder*.int8.onnx"，必须按量化再过滤一次。
        import glob

        def pick(role):
            hits = [p for p in glob.glob(os.path.join(d, role + "*" + ext))
                    if p.endswith(".int8.onnx") == (quant == "int8")]
            return sorted(hits)[0]

        return [pick("encoder"), pick("decoder")]
    return [os.path.join(d, f"model{ext}")]


def model_mb(name, quant):
    return round(sum(os.path.getsize(p) for p in files(name, quant)) / 1048576, 1)


def build(name, quant="fp32", threads=1, use_itn=False):
    import sherpa_onnx as so
    if name == "zipformer":
        return C.make_stt(quant=quant, threads=threads)
    d = os.path.join(C.FUNASR, DIRS[name])
    for p in files(name, quant):
        if not os.path.exists(p):
            raise FileNotFoundError(f"模型文件缺失 {p}（先运行 bash scripts/download_funasr_models.sh）")
    if name == "pf_large_stream":
        return so.OnlineRecognizer.from_paraformer(
            tokens=os.path.join(d, "tokens.txt"), encoder=files(name, quant)[0], decoder=files(name, quant)[1],
            num_threads=threads)
    if name == "sensevoice":
        return so.OfflineRecognizer.from_sense_voice(
            model=files(name, quant)[0], tokens=os.path.join(d, "tokens.txt"), num_threads=threads,
            language="zh", use_itn=use_itn)
    return so.OfflineRecognizer.from_paraformer(
        paraformer=files(name, quant)[0], tokens=os.path.join(d, "tokens.txt"), num_threads=threads)


def decode(name, rec, samples, sr):
    """→ (文本, 墙钟解码耗时, 进程CPU解码耗时, 首字计算延迟或None, 每次decode的耗时列表或None)"""
    if kind(name) == "offline":
        s = rec.create_stream()
        s.accept_waveform(sr, samples)
        t0, c0 = time.perf_counter(), time.process_time()
        rec.decode_stream(s)
        return s.result.text, time.perf_counter() - t0, time.process_time() - c0, None, None
    s = rec.create_stream()
    n = int(STREAM_CHUNK[name] * sr)
    total, first, times = 0.0, None, []
    c0 = time.process_time()

    def run():
        nonlocal total, first
        while rec.is_ready(s):
            t0 = time.perf_counter()
            rec.decode_stream(s)
            total += time.perf_counter() - t0
            times.append(total)
            if first is None and rec.get_result(s):
                first = total

    for i in range(0, len(samples), n):
        s.accept_waveform(sr, samples[i:i + n])
        run()
    s.accept_waveform(sr, np.zeros(int(TAIL[name] * sr), dtype=np.float32))
    s.input_finished()
    run()
    chunk_ms = [b - a for a, b in zip([0.0] + times[:-1], times)]
    return rec.get_result(s), total, time.process_time() - c0, first, chunk_ms


def hyp_text(name, hyp, lang_tag=None):
    """SenseVoice 输出可能带 <|zh|><|NEUTRAL|>… 标签 → 去掉"""
    import re
    return re.sub(r"<\|[^|]*\|>", "", hyp).strip()
