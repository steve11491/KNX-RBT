# -*- coding: utf-8 -*-
"""TTS 可懂度（ASR 裁判）：合成 → 用 STT(fp32) 转写 → 与输入文本比较得到"听写字错率"。

用法: .venv/Scripts/python.exe -I -X utf8 scripts/bench_tts_intel.py [--tts kokoro|melo|sherpa_kokoro] [--voices ...]

解读: 裁判 ASR 自身在干净真人语音上有约 5~10% 的字错率（见 results/stt_bench.csv 的 CER），
      所以合成语音的听写 CER 明显高于该基线时，高出部分才是 TTS 读音/可懂度问题。
      这是自动指标，最终仍需人工试听（尤其老人试听）。
可续跑: 逐条写入 results/tts_intel_<tts>.jsonl。
"""
import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from tts_norm import normalize_health  # noqa: E402


def make_melo():
    import sherpa_onnx
    d = os.path.join(C.MODELS, "tts", "vits-melo-tts-zh_en")
    return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(vits=sherpa_onnx.OfflineTtsVitsModelConfig(
            model=os.path.join(d, "model.onnx"), lexicon=os.path.join(d, "lex.txt"),
            tokens=os.path.join(d, "tokens.txt"), data_dir=os.path.join(d, "espeak-ng-data")),
            num_threads=2)))


def synth_melo(tts, text, sid):
    a = tts.generate(text, sid=sid, speed=1.0)
    import numpy as np
    return np.asarray(a.samples, dtype=np.float32), tts.sample_rate


def main():
    C.utf8_stdout()
    import numpy as np
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", default="kokoro")
    ap.add_argument("--voices", default="zf_xiaoxiao,zm_yunyang")
    a = ap.parse_args()
    texts = C.load_lines(os.path.join(C.CONFIGS, "tts_health_texts.txt"))
    part = os.path.join(C.RESULTS, f"tts_intel_{a.tts}.jsonl")
    done = {(r["voice"], r["id"]) for r in C.read_jsonl(part)}
    judge = C.make_stt(quant="fp32", threads=2)
    out_dir = os.path.join(C.RESULTS, "tts_samples", f"{a.tts}_intel")
    os.makedirs(out_dir, exist_ok=True)

    if a.tts == "kokoro":
        voices = a.voices.split(",")
        k = C.make_kokoro(threads=4)
        k.create("预热", voice="zf_xiaoxiao", speed=1.0, lang="cmn")

        def synth(voice, text):
            audio, sr = k.create(text, voice=voice, speed=0.9, lang="cmn")
            return audio, sr
    else:
        tts = make_melo()
        voices = [int(v) for v in a.voices.split(",")]

        def synth(voice, text):
            return synth_melo(tts, text, voice)

    rows = []
    for voice in voices:
        for tid, text in texts:
            if (str(voice), tid) in done:
                continue
            inp = normalize_health(text)
            audio, sr = synth(voice, inp)
            x = C.resample_fft(audio, sr, 16000) if sr != 16000 else audio
            hyp = C.stt_decode(judge, x, 16000)
            r, h = C.norm_text(inp), C.norm_text(hyp)
            row = {"tts": a.tts, "voice": voice, "id": tid, "text": inp, "asr": hyp,
                   "n": len(r), "err": C.edit_distance(r, h), "cer": round(C.edit_distance(r, h) / len(r), 4),
                   "audio_s": round(len(audio) / sr, 2)}
            C.append_jsonl(part, row)
            rows.append(row)
            sf.write(os.path.join(out_dir, f"{tid}_{voice}.wav"), audio, sr)
            print(f"  {voice} {tid}: CER={row['cer']:.3f} | {inp} → {hyp}", flush=True)

    recs = C.read_jsonl(part)
    print(f"\n== {a.tts} 听写字错率（裁判: 流式 Zipformer small fp32）==")
    for voice in sorted({r["voice"] for r in recs}):
        sub = [r for r in recs if r["voice"] == voice]
        by = {}
        for r in sub:
            g = by.setdefault(r["id"][0], [0, 0])
            g[0] += r["err"]
            g[1] += r["n"]
        overall = sum(r["err"] for r in sub) / sum(r["n"] for r in sub)
        print(f"  {voice}: 总体 CER={overall:.3f} | " + " ".join(
            f"{g}:{e / n:.3f}" for g, (e, n) in sorted(by.items())) +
            "  (P=固定反馈 D=数据播报 M=用药提醒 C=闲聊)")
    print(f"逐条: {part}")


if __name__ == "__main__":
    main()
