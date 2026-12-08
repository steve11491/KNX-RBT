# -*- coding: utf-8 -*-
"""STT 基准：AISHELL-1 test 集 CER + RTF + 线程扫描 + fp32/int8 对比。

用法:
  .venv/Scripts/python.exe -I -X utf8 scripts/bench_stt.py --limit 1500 --quant fp32,int8 --threads 4
  .venv/Scripts/python.exe -I -X utf8 scripts/bench_stt.py --limit 400  --quant fp32 --threads 1,2,4
参数:
  --aishell   解压后的 data_aishell 目录（默认 datasets/aishell1/data_aishell）
  --limit N   等间隔抽样约 N 条（跨说话人均匀；0 = 全量 7176 条）
  --chunk-sec 分块送入大小，默认 0.32s（= 模型 16 帧 × 20ms）
指标定义:
  CER         = 总编辑距离 / 总参考字数（去空白与标点，统一小写）
  RTF         = 解码总耗时 / 音频总时长（不含读盘）
  首字计算延迟 = 自开始解码到首次出现非空识别结果时，累计的解码耗时
                （只反映计算侧；真实场景还要加上模型固有前瞻 + 网络）
  块耗时 P99  = 单次 decode_stream 耗时的 99 分位（1ms 精度直方图），必须小于块时长才能实时跟上
可续跑: 逐条结果写入 results/stt_partial_<quant>_t<线程>[_<变体>]_n<条数>.jsonl，中断后重跑同一命令即接着测。
结果: results/stt_bench.csv（每配置一行，每次运行后整体重写，仅含已测完的配置）
"""
import argparse
import ctypes
import ctypes.wintypes
import gc
import glob
import os
import re
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

BUCKET_MS = 1.0
MODEL = "zipformer-small-zh-en-2023-02-16"


def working_set_mb():
    """当前进程工作集（MB）。仅 Windows。"""
    if os.name != "nt":
        return float("nan")

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t),
                    ("e", ctypes.c_size_t), ("f", ctypes.c_size_t)]

    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / 1048576


def model_mb(variant, quant):
    ext = ".int8.onnx" if quant == "int8" else ".onnx"
    d = os.path.join(C.STT_DIR, variant) if variant else C.STT_DIR
    return round(sum(os.path.getsize(os.path.join(d, f"{r}-epoch-99-avg-1{ext}"))
                     for r in ("encoder", "decoder", "joiner")) / 1048576, 1)


def load_manifest(root, split="test"):
    """AISHELL-1 实际布局: wav/test/S0764/BAC009S0764W0121.wav；
    transcript 行格式 'BAC009S0002W0122 而 对 楼 市 ...'（说话人编号 = uid[6:11]）"""
    utts = {}
    for fn in os.listdir(os.path.join(root, "transcript")):
        for ln in open(os.path.join(root, "transcript", fn), encoding="utf-8"):
            uid, _, text = ln.strip().partition(" ")
            utts[uid] = text
    wav_dir = os.path.join(root, "wav", split)
    items = []
    for spk in sorted(os.listdir(wav_dir)):
        d = os.path.join(wav_dir, spk)
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.endswith(".wav") and fn[:-4] in utts:
                    items.append((fn[:-4], os.path.join(d, fn), utts[fn[:-4]]))
    return items


def decode_timed(rec, x, sr, chunk_sec):
    s = rec.create_stream()
    n = int(chunk_sec * sr)
    total, first, times = 0.0, None, []
    cpu0 = time.process_time()   # 进程 CPU 时间（含各线程），不受机器上其他作业影响

    def run():
        nonlocal total, first
        while rec.is_ready(s):
            t0 = time.perf_counter()
            rec.decode_stream(s)
            total += time.perf_counter() - t0
            times.append(total)
            if first is None and rec.get_result(s):
                first = total

    for i in range(0, len(x), n):
        s.accept_waveform(sr, x[i:i + n])
        run()
    s.accept_waveform(sr, np.zeros(int(C.STT_TAIL_SEC * sr), dtype=np.float32))
    s.input_finished()
    run()
    return (rec.get_result(s), total, first, [b - a for a, b in zip([0.0] + times[:-1], times)],
            time.process_time() - cpu0)


def aggregate(recs, quant, th, variant, ws_delta=float("nan")):
    errs = ref_chars = 0
    audio_s = tot = 0.0
    firsts, hist = [], {}
    for r in recs:
        a, b = C.norm_text(r["ref"]), C.norm_text(r["hyp"])
        errs += C.edit_distance(a, b)
        ref_chars += len(a)
        audio_s += r["audio_s"]
        tot += r["dt"]
        if r["first"] is not None:
            firsts.append(r["first"])
        for bk, c in r["chunk_hist"].items():
            hist[bk] = hist.get(bk, 0) + c
    return {"model": MODEL, "variant": variant or "root", "quant": quant, "threads": th, "n_utts": len(recs),
            "audio_h": round(audio_s / 3600, 2), "ref_chars": ref_chars, "errors": errs,
            "cer": round(errs / ref_chars, 4), "rtf": round(tot / audio_s, 3),
            "first_tok_ms_median": round(statistics.median(firsts) * 1000) if firsts else "",
            "chunk_ms_p50": round(C.hist_pct(hist, 0.5, BUCKET_MS), 1),
            "chunk_ms_p99": round(C.hist_pct(hist, 0.99, BUCKET_MS), 1),
            "cpu_rtf": round(sum(r.get("cpu", 0.0) for r in recs) / audio_s, 4),
            "model_mb": model_mb(variant, quant),
            "ws_delta_mb": round(ws_delta) if ws_delta == ws_delta else ""}


def partial_path(quant, th, variant, n):
    return os.path.join(C.RESULTS, f"stt_partial_{quant}_t{th}{('_' + variant) if variant else ''}_n{n}.jsonl")


def run_config(quant, th, variant, items, chunk_sec):
    part = partial_path(quant, th, variant, len(items))
    seen = {r["uid"] for r in C.read_jsonl(part)}
    todo = [it for it in items if it[0] not in seen]
    print(f"  [{quant} t{th}] 共 {len(items)} 条，已完成 {len(seen)}，待测 {len(todo)}", flush=True)
    ws_delta = float("nan")
    if todo:
        gc.collect()
        ws0 = working_set_mb()
        rec = C.make_stt(quant=quant, threads=th, variant=variant)
        decode_timed(rec, C.read_wave(todo[0][1])[0], 16000, chunk_sec)  # 预热
        ws_delta = working_set_mb() - ws0
        for k, (uid, path, ref) in enumerate(todo, 1):
            x, sr = C.read_wave(path)
            if sr != 16000:
                x = C.resample_fft(x, sr, 16000)
            hyp, dt, first, chunk_ms, cpu = decode_timed(rec, x, 16000, chunk_sec)
            h = {}
            for ms in chunk_ms:
                C.hist_add(h, ms * 1000, BUCKET_MS)
            C.append_jsonl(part, {"uid": uid, "ref": ref, "hyp": hyp, "dt": round(dt, 5),
                                  "first": None if first is None else round(first, 5),
                                  "audio_s": round(len(x) / 16000, 4), "chunk_hist": h, "cpu": round(cpu, 5)})
            if k % 200 == 0:
                print(f"    {k}/{len(todo)}", flush=True)
        del rec
    row = aggregate(C.read_jsonl(part), quant, th, variant, ws_delta)
    print(f"  → {row}", flush=True)


def main():
    C.utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--aishell", default=os.path.join(C.DATASETS, "aishell1", "data_aishell"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quant", default="fp32")
    ap.add_argument("--threads", default="2")
    ap.add_argument("--chunk-sec", type=float, default=0.32)
    ap.add_argument("--variant", default="")
    a = ap.parse_args()

    full = load_manifest(a.aishell)
    if not full:
        sys.exit(f"未找到 AISHELL-1 test 数据: {a.aishell}（先运行 bash scripts/extract_datasets.sh aishell）")
    print(f"AISHELL-1 {os.path.basename(a.aishell)} test: {len(full)} 条, {len({u[6:11] for u, _, _ in full})} 个说话人, "
          f"参考字数 {sum(len(C.norm_text(t)) for _, _, t in full)}", flush=True)
    items = full
    if a.limit and a.limit < len(full):
        step = len(full) / a.limit
        items = [full[int(i * step)] for i in range(a.limit)]

    for quant in a.quant.split(","):
        for th in (int(t) for t in a.threads.split(",")):
            run_config(quant, th, a.variant, items, a.chunk_sec)

    out_csv = os.path.join(C.RESULTS, "stt_bench.csv")
    if os.path.exists(out_csv):
        os.remove(out_csv)
    rows = []
    for p in sorted(glob.glob(os.path.join(C.RESULTS, "stt_partial_*.jsonl"))):
        m = re.match(r"stt_partial_(\w+?)_t(\d+)(?:_(.+?))?_n(\d+)\.jsonl", os.path.basename(p))
        quant, th, variant, n = m.group(1), int(m.group(2)), m.group(3) or "", int(m.group(4))
        rs = C.read_jsonl(p)
        if len(rs) >= n:  # 未测完的配置不进汇总
            rows.append(aggregate(rs, quant, th, variant))
    C.write_csv(out_csv, rows)
    print(f"\n== 汇总（仅含测完的配置）: {out_csv} ==")
    for r in rows:
        print("  ", {k: r[k] for k in ("quant", "threads", "variant", "n_utts", "cer", "rtf",
                                       "first_tok_ms_median", "chunk_ms_p99", "model_mb", "ws_delta_mb")})


if __name__ == "__main__":
    main()
