# -*- coding: utf-8 -*-
"""换裁判：用指定的更强 ASR 模型重新评判此前已合成的全部 TTS 样本。

用法:
  .venv/Scripts/python.exe -I -X utf8 scripts/bench_tts_rejudge.py --judge pf_large_off:int8 [--threads 2]
背景:
  此前 TTS 可懂度的裁判是端侧 Zipformer small 模型，它在真人语音上的字错率约 5.6%，
  且不认识药名（"二甲双胍→而假双挂"），会高估 TTS 的读音错误。这里用更强的模型复核。
输入: results/tts_samples/{kokoro_intel, melo_fp32_intel, sherpa_kokoro_fp32_intel}/*.wav（文件名 = <文本id>_<音色>.wav）
输出: results/tts_rejudge_<judge>.jsonl（逐条）与屏幕汇总；同时并列打印旧裁判的结果。
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import stt_models as M  # noqa: E402
from tts_norm import normalize_health  # noqa: E402

SETS = {  # 目录名 → (方案名称, 旧裁判结果文件)
    "kokoro_intel": ("kokoro-onnx（espeak 前端）", "tts_intel_kokoro.jsonl"),
    "melo_fp32_intel": ("MeloTTS（sherpa）", "tts2_intel_melo_fp32_s0.jsonl"),
    "sherpa_kokoro_fp32_intel": ("Kokoro（sherpa 词典前端）", None),
}
GROUPS = {"P": "固定反馈", "D": "数据播报", "M": "用药提醒", "C": "闲聊"}


def old_cer(dirname, voice):
    """旧裁判（端侧 Zipformer small）对同一批样本的字错率；结果文件里音色字段名不统一（voice / sid）"""
    if dirname == "sherpa_kokoro_fp32_intel":
        p = os.path.join(C.RESULTS, f"tts2_intel_sherpa_kokoro_fp32_{voice}.jsonl")
        rs = [r for r in C.read_jsonl(p) if str(r.get("sid")) == voice]
    else:
        p = os.path.join(C.RESULTS, SETS[dirname][1])
        rs = [r for r in C.read_jsonl(p) if str(r.get("voice")) == voice]
    return round(sum(r["cer"] * r["n"] for r in rs) / sum(r["n"] for r in rs), 4) if rs else None


def main():
    C.utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="pf_large_off:int8")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    model, _, quant = a.judge.partition(":")
    rec = M.build(model, quant or "fp32", a.threads)
    out = os.path.join(C.RESULTS, f"tts_rejudge_{model}_{quant or 'fp32'}.jsonl")
    done = {(r["set"], r["wav"]) for r in C.read_jsonl(out)}
    texts = dict(C.load_lines(os.path.join(C.CONFIGS, "tts_health_texts.txt")))

    for dirname, (title, _) in SETS.items():
        d = os.path.join(C.RESULTS, "tts_samples", dirname)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".wav") or (dirname, fn) in done:
                continue
            tid, voice = fn[:-4].split("_", 1)
            ref = normalize_health(texts[tid])
            x, sr = C.read_wave(os.path.join(d, fn))
            if sr != 16000:
                x = C.resample_fft(x, sr, 16000)
            hyp = M.decode(model, rec, x, 16000)[0]
            r, h = C.norm_text(ref), C.norm_text(M.hyp_text(model, hyp))
            C.append_jsonl(out, {"set": dirname, "wav": fn, "id": tid, "voice": voice, "asr": h,
                                 "n": len(r), "err": C.edit_distance(r, h), "cer": round(C.edit_distance(r, h) / len(r), 4)})

    recs = C.read_jsonl(out)
    print(f"== TTS 可懂度换裁判：{M.LABELS[model]}（{quant}）==")
    print(f"{'方案':<28s}{'音色':<12s}{'新裁判CER':>10s}{'旧裁判CER':>10s}{'全对':>8s}   P / D / M / C 分组")
    for dirname, (title, _) in SETS.items():
        for voice in sorted({r["voice"] for r in recs if r["set"] == dirname}):
            sub = [r for r in recs if r["set"] == dirname and r["voice"] == voice]
            g = {}
            for r in sub:
                x = g.setdefault(r["id"][0], [0, 0])
                x[0] += r["err"]
                x[1] += r["n"]
            old = old_cer(dirname, voice)
            print(f"{title:<28s}{voice:<12s}{sum(r['err'] for r in sub) / sum(r['n'] for r in sub):>10.4f}"
                  f"{(f'{old:.4f}' if old is not None else '-'):>10s}{sum(1 for r in sub if r['err'] == 0):>4d}/{len(sub):<3d}   "
                  + "  ".join(f"{k}:{e / n:.2f}" for k, (e, n) in sorted(g.items())))
    print(f"\n逐条结果: {out}")


if __name__ == "__main__":
    main()
