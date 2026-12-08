# -*- coding: utf-8 -*-
"""sherpa-onnx 运行时 TTS 基准：中文音色筛选 + 可懂度（ASR 裁判）+ 速度（线程扫描）。

引擎:
  melo_fp32 / melo_int8        vits-melo-tts-zh_en（MIT，中英双语，1 个女声）
  sherpa_kokoro_fp32           kokoro-multi-lang-v1_0（Kokoro 权重 Apache-2.0，sherpa-onnx 的词典+拼音中文前端）

用法:
  .venv/Scripts/python.exe -I -X utf8 scripts/bench_tts2.py --scan-voices sherpa_kokoro_fp32
  .venv/Scripts/python.exe -I -X utf8 scripts/bench_tts2.py --intel melo_fp32 --sids 0 --threads 4
  .venv/Scripts/python.exe -I -X utf8 scripts/bench_tts2.py --speed melo_fp32 --sids 0 --threads 1,2,4
说明:
  - 可懂度 = 合成 → STT(fp32) 转写 → 与输入文本比较的听写字错率；裁判 ASR 自身在真人语音上的 CER
    见 results/stt_bench.csv，合成语音明显高于该基线的部分才是 TTS 的问题。
  - 速度: sherpa-onnx 的 generate 是整句合成、非流式，"首包延迟" = 整句合成耗时。
可续跑: 结果逐条写 results/tts2_*.jsonl，中断后重跑同一命令即接着测。
"""
import argparse
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from tts_norm import normalize_health  # noqa: E402

ENGINES = {
    "melo_fp32": ("vits-melo-tts-zh_en", "fp32"),
    "melo_int8": ("vits-melo-tts-zh_en", "int8"),
    "sherpa_kokoro_fp32": ("kokoro-multi-lang-v1_0", "fp32"),
}
PROBE = "好的，已经记录，晚上八点还有一次提醒。"


def synth(tts, text, sid, speed=1.0):
    t0, c0 = time.perf_counter(), time.process_time()
    a = tts.generate(text, sid=sid, speed=speed)
    # 返回 (墙钟耗时, 音频, 采样率, 进程CPU耗时)；CPU 耗时不受机器上其他作业影响
    return (time.perf_counter() - t0, np.asarray(a.samples, dtype=np.float32), tts.sample_rate,
            time.process_time() - c0)


def judge_cer(judge, audio, sr, text):
    x = C.resample_fft(audio, sr, 16000) if sr != 16000 else audio
    hyp = C.stt_decode(judge, x, 16000)
    r, h = C.norm_text(text), C.norm_text(hyp)
    return C.edit_distance(r, h) / len(r), hyp, len(audio) / sr


def cmd_scan(a):
    a.threads = int(a.threads)
    tts = C.make_sherpa_tts(*ENGINES[a.scan_voices], threads=a.threads)
    judge = C.make_stt(quant="fp32", threads=2)
    part = os.path.join(C.RESULTS, f"tts2_voicescan_{a.scan_voices}.jsonl")
    done = {r["sid"] for r in C.read_jsonl(part)}
    print(f"{a.scan_voices}: 共 {tts.num_speakers} 个音色，采样率 {tts.sample_rate}", flush=True)
    for sid in range(tts.num_speakers):
        if sid in done:
            continue
        dt, audio, sr, cpu = synth(tts, PROBE, sid)
        cer, hyp, dur = judge_cer(judge, audio, sr, PROBE)
        C.append_jsonl(part, {"sid": sid, "cer": round(cer, 4), "asr": hyp, "synth_s": round(dt, 3),
                              "audio_s": round(dur, 3), "rms_dbfs": round(C.rms_dbfs(audio), 1)})
    recs = sorted(C.read_jsonl(part), key=lambda r: r["cer"])
    print(f"\n== {a.scan_voices} 中文音色筛选（探针句听写 CER，越低越像中文）==")
    for r in recs[:12]:
        print(f"  sid={r['sid']:>3d} CER={r['cer']:.3f} 合成{r['synth_s']:.2f}s→{r['audio_s']:.1f}s RMS={r['rms_dbfs']}dBFS | {r['asr']}")
    good = [r["sid"] for r in recs if r["cer"] < 0.25]
    print(f"  CER<0.25 的音色: {good}")
    bad = sum(1 for r in recs if r["cer"] >= 0.9)
    print(f"  （{bad} 个音色 CER≥0.9，多为非中文音色）")


def cmd_intel(a):
    import soundfile as sf
    a.threads = int(a.threads)
    tts = C.make_sherpa_tts(*ENGINES[a.engine], threads=a.threads)
    judge = C.make_stt(quant="fp32", threads=2)
    texts = C.load_lines(os.path.join(C.CONFIGS, "tts_health_texts.txt"))
    out_dir = os.path.join(C.RESULTS, "tts_samples", f"{a.engine}_intel")
    os.makedirs(out_dir, exist_ok=True)
    for sid in (int(s) for s in a.sids.split(",")):
        part = os.path.join(C.RESULTS, f"tts2_intel_{a.engine}_s{sid}.jsonl")
        done = {r["id"] for r in C.read_jsonl(part)}
        for tid, text in texts:
            if tid in done:
                continue
            inp = normalize_health(text)
            dt, audio, sr, cpu = synth(tts, inp, sid)
            cer, hyp, dur = judge_cer(judge, audio, sr, inp)
            C.append_jsonl(part, {"id": tid, "sid": sid, "text": inp, "asr": hyp, "cer": round(cer, 4),
                                  "n": len(C.norm_text(inp)), "synth_s": round(dt, 3), "audio_s": round(dur, 3),
                                  "rtf": round(dt / dur, 3), "rms_dbfs": round(C.rms_dbfs(audio), 1)})
            sf.write(os.path.join(out_dir, f"{tid}_s{sid}.wav"), audio, sr)
            print(f"  s{sid} {tid}: CER={cer:.3f} RTF={dt / dur:.2f} | {inp} → {hyp}", flush=True)
        recs = C.read_jsonl(part)
        g = {}
        for r in recs:
            x = g.setdefault(r["id"][0], [0, 0])
            x[0] += round(r["cer"] * r["n"])
            x[1] += r["n"]
        print(f"\n== {a.engine} sid={sid}（threads={a.threads}）==")
        print(f"  听写 CER 总体={sum(r['cer'] * r['n'] for r in recs) / sum(r['n'] for r in recs):.3f} | "
              + " ".join(f"{k}:{e / n:.2f}" for k, (e, n) in sorted(g.items()))
              + "  (P=固定反馈 D=数据播报 M=用药提醒 C=闲聊)")
        print(f"  全对条数 {sum(1 for r in recs if r['cer'] == 0)}/{len(recs)} | RTF 中位数={statistics.median(r['rtf'] for r in recs):.3f}"
              f" | 单句合成耗时中位数={statistics.median(r['synth_s'] for r in recs):.2f}s | RMS 均值={statistics.mean(r['rms_dbfs'] for r in recs):.1f}dBFS")


def cmd_speed(a):
    texts = C.load_lines(os.path.join(C.CONFIGS, "tts_health_texts.txt"))[::3]
    part = os.path.join(C.RESULTS, f"tts2_speed_{a.engine}.jsonl")
    done = {(r["threads"], r["sid"], r["id"]) for r in C.read_jsonl(part)}
    for th in (int(t) for t in a.threads.split(",")):
        if all((th, int(s), tid) in done for s in a.sids.split(",") for tid, _ in texts):
            continue
        tts = C.make_sherpa_tts(*ENGINES[a.engine], threads=th)
        synth(tts, "预热", 0)
        for sid in (int(s) for s in a.sids.split(",")):
            for tid, text in texts:
                if (th, sid, tid) in done:
                    continue
                dt, audio, sr, cpu = synth(tts, normalize_health(text), sid)
                C.append_jsonl(part, {"engine": a.engine, "threads": th, "sid": sid, "id": tid,
                                      "synth_s": round(dt, 3), "audio_s": round(len(audio) / sr, 3),
                                      "rtf": round(dt / (len(audio) / sr), 3), "cpu_rtf": round(cpu / (len(audio) / sr), 3),
                                      "cpu_s": round(cpu, 3)})
    recs = C.read_jsonl(part)
    print(f"\n== {a.engine} 速度（{len(texts)} 句）==")
    print(f"{'线程':>4s}{'音色':>5s}{'RTF中位':>9s}{'RTF-P90':>9s}{'CPU-RTF中位':>12s}{'单句合成中位(s)':>16s}{'音频中位(s)':>12s}")
    for th, sid in sorted({(r["threads"], r["sid"]) for r in recs}):
        sub = [r for r in recs if r["threads"] == th and r["sid"] == sid]
        rtfs = sorted(r["rtf"] for r in sub)
        print(f"{th:>4d}{sid:>5d}{statistics.median(rtfs):>9.3f}{rtfs[int(0.9 * (len(rtfs) - 1))]:>9.3f}"
              f"{statistics.median(r.get('cpu_rtf', float('nan')) for r in sub):>12.3f}"
              f"{statistics.median(r['synth_s'] for r in sub):>16.2f}{statistics.median(r['audio_s'] for r in sub):>12.2f}")


def main():
    C.utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-voices", choices=list(ENGINES))
    ap.add_argument("--intel", choices=list(ENGINES))
    ap.add_argument("--speed", choices=list(ENGINES))
    ap.add_argument("--sids", default="0")
    ap.add_argument("--threads", default="4")
    a = ap.parse_args()
    if a.scan_voices:
        cmd_scan(a)
    elif a.intel:
        a.engine = a.intel
        cmd_intel(a)
    elif a.speed:
        a.engine = a.speed
        cmd_speed(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
