# -*- coding: utf-8 -*-
"""KWS 速度：在 MobvoiHotwords 真实正样本上测 RTF（线程数 / 量化扫描）。

用法: .venv/Scripts/python.exe -I -X utf8 scripts/bench_kws_speed.py --threads 1,2 --quant fp32,int8 --n 400
说明: 机器需空闲；同时记录进程 CPU 时间口径的 RTF。结果打印并写入 results/kws_speed.csv。
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def main():
    C.utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="1,2")
    ap.add_argument("--quant", default="fp32")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    res = os.path.join(C.DATASETS, "mobvoi", "mobvoi_hotword_dataset_resources", "p_test.json")
    wav_dir = os.path.join(C.DATASETS, "mobvoi", "mobvoi_hotword_dataset")
    P = json.load(open(res, encoding="utf-8"))
    files = [os.path.join(wav_dir, x["utt_id"] + ".wav") for x in P[::max(1, len(P) // a.n)]][:a.n]
    kw = os.path.join(C.CONFIGS, "kws_keywords_mobvoi.txt")
    for quant in a.quant.split(","):
        for th in (int(t) for t in a.threads.split(",")):
            ks = C.make_kws(quant=quant, chunk=a.chunk, threads=th, threshold=0.3, keywords_file=kw)
            x0, sr0 = C.read_wave(files[0])
            C.kws_decode(ks, x0, sr0)  # 预热
            wall = cpu = audio = 0.0
            for f in files:
                x, sr = C.read_wave(f)
                t = []
                c0 = time.process_time()
                C.kws_decode(ks, x, sr, timing=t)
                cpu += time.process_time() - c0
                wall += sum(t)
                audio += len(x) / sr
            print(f"  {quant} threads={th}: 墙钟 RTF={wall / audio:.4f} | CPU-RTF={cpu / audio:.4f} | "
                  f"音频 {audio / 60:.1f} 分钟（含尾垫）", flush=True)
            C.write_csv(os.path.join(C.RESULTS, "kws_speed.csv"), [
                {"quant": quant, "chunk": a.chunk, "threads": th, "n": len(files), "rtf": round(wall / audio, 4),
                 "cpu_rtf": round(cpu / audio, 4)}])


if __name__ == "__main__":
    main()
