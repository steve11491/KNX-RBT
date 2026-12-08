# -*- coding: utf-8 -*-
"""三模型冒烟 + 链路自检。
用法: .venv/Scripts/python.exe -I -X utf8 scripts/test_smoke.py

判据（任一不满足则退出码 1）:
  KWS: 模型自带 wav + 自带关键词至少命中 1 个；产品关键词文件（文本定义「小诺小诺」）可加载
  STT: fp32 对 0.wav 的输出与官方文档参考逐字一致 —— 用于校验评测代码本身没有测坏结果
  TTS: 合成音频非静音且时长 > 1s
"""
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

STT_REF_0 = "昨天是 MONDAY TODAY IS THEY AFTER TOMORROW是星期三"  # sherpa 官方文档（fp32）


def smoke_kws():
    d = C.KWS_DIRS["zh-en"]
    ks = C.make_kws(quant="fp32", chunk=8, threads=2, threshold=0.15,
                    keywords_file=os.path.join(d, "test_wavs", "keywords.txt"))
    print("[KWS] ① 链路命中验证（模型自带 wav + 自带关键词，chunk-8 fp32）")
    detected, secs, cpu = 0, 0.0, 0.0
    for w in sorted(glob.glob(os.path.join(d, "test_wavs", "*.wav"))):
        x, sr = C.read_wave(w)
        t = []
        hits = C.kws_decode(ks, x, sr, timing=t)
        detected += len(hits)
        secs += len(x) / sr
        cpu += sum(t)
        print(f"      {os.path.basename(w):10s} hits={hits}")
    print(f"      命中 {detected} 个，RTF={cpu / secs:.3f}（2 线程）")

    kw = os.path.join(C.CONFIGS, "kws_keywords_product.txt")
    words = ["小诺小诺", "上传数据", "已服药", "停止播报", "测个血压", "声音大一点",
             "声音小一点", "说慢一点", "今天血压多少", "打开短剧"]
    bad = C.write_keywords(kw, words, os.path.join(d, "tokens.txt"))
    print("[KWS] ② 产品关键词文件（文本定义，无需训练）:", os.path.relpath(kw, C.ROOT))
    for ln in open(kw, encoding="utf-8").read().strip().splitlines():
        print("      " + ln)
    if bad:
        print(f"      ⚠ 未能对齐 tokens 的词（已跳过）: {bad}")
    C.make_kws(quant="fp32", chunk=8, threads=2, threshold=0.15, keywords_file=kw)
    assert detected > 0, "链路自检失败：模型自带 wav 未检出任何关键词"
    print("[KWS] OK")


def smoke_stt():
    w = os.path.join(C.STT_DIR, "test_wavs", "0.wav")
    x, sr = C.read_wave(w)
    for quant in ("fp32", "int8"):
        rec = C.make_stt(quant=quant, threads=2)
        t = []
        t0 = time.perf_counter()
        txt = C.stt_decode(rec, x, sr, timing=t)
        dt = time.perf_counter() - t0
        cer = C.edit_distance(C.norm_text(STT_REF_0), C.norm_text(txt)) / len(C.norm_text(STT_REF_0))
        print(f"[STT] {quant}: 相对官方参考 CER={cer:.3f} RTF={dt / (len(x) / sr):.3f}（2 线程）")
        print(f"      输出: {txt}")
        if quant == "fp32":
            assert cer == 0, "评测代码与官方参考不一致，需排查"
    print(f"[STT] 官方参考: {STT_REF_0}")
    print("[STT] OK（int8 的退化作为已知问题单独记录，不作判定）")


def smoke_tts():
    import soundfile as sf
    kokoro = C.make_kokoro(threads=2)
    out_dir = os.path.join(C.RESULTS, "tts_samples")
    os.makedirs(out_dir, exist_ok=True)
    for voice in ("zf_xiaoxiao", "zm_yunyang"):
        t0 = time.perf_counter()
        audio, sr = kokoro.create("好的，已经记录，晚上八点还有一次提醒。", voice=voice, speed=0.9, lang="cmn")
        dt = time.perf_counter() - t0
        fn = os.path.join(out_dir, f"smoke_{voice}.wav")
        sf.write(fn, audio, sr)
        assert len(audio) / sr > 1.0 and np.max(np.abs(audio)) > 0.01, "TTS 输出为空或静音"
        print(f"[TTS] {voice}: 合成 {dt * 1000:.0f}ms → {len(audio) / sr:.1f}s 音频，"
              f"RTF={dt / (len(audio) / sr):.3f}，峰值={np.max(np.abs(audio)):.2f} → {os.path.basename(fn)}")
    print("[TTS] OK")


if __name__ == "__main__":
    C.utf8_stdout()
    failed = []
    for name, fn in (("KWS", smoke_kws), ("STT", smoke_stt), ("TTS", smoke_tts)):
        print(f"\n===== {name} =====")
        try:
            fn()
        except Exception as e:
            failed.append(name)
            print(f"[{name}] 失败: {type(e).__name__}: {e}")
    print("\n冒烟结果:", "全部通过" if not failed else f"失败 {failed}")
    sys.exit(1 if failed else 0)
