# -*- coding: utf-8 -*-
"""TTS 基准：端到端合成耗时（音素化 + 模型推理）→ RTF，随线程数/音色/语速变化；原文 vs 归一化文本。

用法:
  线程扫描（固定 zf_xiaoxiao / zm_yunyang 两个音色、语速 1.0、归一化文本）:
    .venv/Scripts/python.exe -I -X utf8 scripts/bench_tts.py --mode scan --threads 1,2,4,6
  全矩阵（固定线程数，8 音色 × 语速 × 原文/归一化）:
    .venv/Scripts/python.exe -I -X utf8 scripts/bench_tts.py --mode full --threads 4 --speeds 0.8,1.0
结果:
  results/tts_bench_<mode>.csv        逐句记录（逐句追加，可断点续跑：中断后重跑同一命令）
  results/tts_summary_<mode>.csv      按 (模型, 线程, 音色, 输入类型) 汇总（每次运行结束重写）
  results/tts_phonemes.txt            前端实际读法（原文 vs 归一化），用于人工核对数字/单位
  results/tts_samples/<model>/        留档音频（full 模式，仅 zf_xiaoxiao / zm_yunyang）
说明:
  kokoro-onnx 是整句合成、非流式，因此"首包延迟"就等于该句的整句合成耗时；
  播放端若要降低等待，需由调用方按句切分后逐句合成。
"""
import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from tts_norm import normalize_health  # noqa: E402

SAVE_VOICES = ("zf_xiaoxiao", "zm_yunyang")
FIELDS = ["model", "threads", "voice", "speed", "input", "id", "chars", "synth_s", "audio_s", "rtf", "rms_dbfs", "peak"]


def synth(k, text, voice, speed):
    t0 = time.perf_counter()
    audio, sr = k.create(text, voice=voice, speed=speed, lang="cmn")
    return time.perf_counter() - t0, audio, sr


def summarize(bench_csv, summ_csv):
    rows = C.read_csv_rows(bench_csv, required=("rtf",))
    if not rows:
        return
    summ = []
    for model, th, v, inp in sorted({(r["model"], r["threads"], r["voice"], r["input"]) for r in rows}, key=str):
        sub = [r for r in rows if (r["model"], r["threads"], r["voice"], r["input"]) == (model, th, v, inp)]
        rtfs = sorted(float(r["rtf"]) for r in sub)
        summ.append({"model": model, "threads": th, "voice": v, "input": inp, "n": len(sub),
                     "rtf_median": round(statistics.median(rtfs), 3),
                     "rtf_p90": round(rtfs[int(0.9 * (len(rtfs) - 1))], 3),
                     "synth_s_mean": round(statistics.mean(float(r["synth_s"]) for r in sub), 3),
                     "audio_s_mean": round(statistics.mean(float(r["audio_s"]) for r in sub), 3),
                     "rms_dbfs_mean": round(statistics.mean(float(r["rms_dbfs"]) for r in sub), 1)})
    if os.path.exists(summ_csv):
        os.remove(summ_csv)
    C.write_csv(summ_csv, summ)
    print("\n== TTS 汇总 ==")
    print(f"{'模型':<18s}{'线程':>4s}{'音色':<12s}{'输入':<6s}{'RTF中位':>8s}{'RTF-P90':>9s}{'合成均秒':>9s}{'音频均秒':>9s}")
    for s in summ:
        print(f"{s['model']:<18s}{s['threads']:>4s}{s['voice']:<12s}{s['input']:<6s}{s['rtf_median']:>8.3f}"
              f"{s['rtf_p90']:>9.3f}{s['synth_s_mean']:>9.2f}{s['audio_s_mean']:>9.2f}")
    print(f"\n逐句: {bench_csv}\n汇总: {summ_csv}\n读法核对: results/tts_phonemes.txt")


def main():
    C.utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["scan", "full"], default="scan")
    ap.add_argument("--threads", default="1,2,4,6")
    ap.add_argument("--model", default="kokoro-v1.0.onnx")
    ap.add_argument("--voices", default="all")
    ap.add_argument("--speeds", default="0.8,1.0")
    ap.add_argument("--summary-only", action="store_true", help="只根据已有逐句结果重新汇总")
    a = ap.parse_args()

    texts = C.load_lines(os.path.join(C.CONFIGS, "tts_health_texts.txt"))
    voices = C.ZH_VOICES if a.voices == "all" else a.voices.split(",")
    threads = [int(t) for t in a.threads.split(",")]
    speeds = [float(s) for s in a.speeds.split(",")]
    tag = os.path.splitext(a.model)[0]
    bench_csv = os.path.join(C.RESULTS, f"tts_bench_{a.mode}.csv")
    summ_csv = os.path.join(C.RESULTS, f"tts_summary_{a.mode}.csv")
    if not a.summary_only:
        done = {(int(r["threads"]), r["voice"], float(r["speed"]), r["input"], r["id"])
                for r in C.read_csv_rows(bench_csv, required=("rtf",))}
        jobs = ([(v, 1.0, True) for v in SAVE_VOICES] if a.mode == "scan"
                else [(v, s, n) for v in voices for s in speeds for n in (True, False)])
        out_dir = os.path.join(C.RESULTS, "tts_samples", tag)
        os.makedirs(out_dir, exist_ok=True)
        import soundfile as sf
        total = sum(1 for th in threads for v, s, n in jobs for tid, _ in texts
                    if (th, v, s, "norm" if n else "raw", tid) not in done)
        print(f"待测 {total} 句（已完成 {len(done)} 句）", flush=True)
        cnt = 0
        for th in threads:
            pending = [(v, s, n) for v, s, n in jobs
                       if any((th, v, s, "norm" if n else "raw", tid) not in done for tid, _ in texts)]
            if not pending:
                continue
            k = C.make_kokoro(a.model, threads=th)
            synth(k, "预热", voices[0], 1.0)
            for v, s, use_norm in pending:
                inp_name = "norm" if use_norm else "raw"
                for tid, text in texts:
                    if (th, v, s, inp_name, tid) in done:
                        continue
                    inp = normalize_health(text) if use_norm else text
                    dt, audio, sr = synth(k, inp, v, s)
                    dur = len(audio) / sr
                    C.write_csv(bench_csv, [{
                        "model": a.model, "threads": th, "voice": v, "speed": s, "input": inp_name, "id": tid,
                        "chars": len(inp), "synth_s": round(dt, 3), "audio_s": round(dur, 3), "rtf": round(dt / dur, 3),
                        "rms_dbfs": round(C.rms_dbfs(audio), 1), "peak": round(float(abs(audio).max()), 3)}], FIELDS)
                    if a.mode == "full" and th == threads[0] and v in SAVE_VOICES and s == speeds[0]:
                        sf.write(os.path.join(out_dir, f"{tid}_{inp_name}_{v}_{s}.wav"), audio, sr)
                    cnt += 1
                    if cnt % 10 == 0:
                        print(f"  [{cnt}/{total}] threads={th} {v} speed={s} {inp_name} 最近一句 RTF={dt / dur:.2f}", flush=True)
            if not os.path.exists(os.path.join(C.RESULTS, "tts_phonemes.txt")):
                with open(os.path.join(C.RESULTS, "tts_phonemes.txt"), "w", encoding="utf-8") as f:
                    for tid, text in texts:
                        f.write(f"{tid} 原文: {text}\n   原文音素: {k.tokenizer.phonemize(text, 'cmn')}\n"
                                f"   归一化:   {normalize_health(text)}\n"
                                f"   归一化音素: {k.tokenizer.phonemize(normalize_health(text), 'cmn')}\n\n")
    summarize(bench_csv, summ_csv)


if __name__ == "__main__":
    main()
