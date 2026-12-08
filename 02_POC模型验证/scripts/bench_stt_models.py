# -*- coding: utf-8 -*-
"""多模型 STT 基准：同一批 AISHELL-1 test 样本上比较各候选（准确率 / 速度 / 体积 / 内存）。

用法:
  .venv/Scripts/python.exe -I -X utf8 scripts/bench_stt_models.py --limit 1500 --threads 1 \
        --models zipformer:fp32,pf_large_off:fp32,pf_large_off:int8,pf_large_stream:int8,pf_small:int8,pf_chuan:int8,sensevoice:int8
  --models 写法为 "模型:量化"，逗号分隔；--itn 仅对 SenseVoice 生效（数字逆归一化）。
  准确率在任何负载下都可信；**速度与内存必须在本机空闲时测**（满载时数字会高估数倍）。
可续跑: results/sttm_partial_<模型>_<量化>[_itn]_t<线程>_n<条数>.jsonl，中断后重跑同一命令即接着测。
结果: results/stt_models_bench.csv（每次运行后整体重写，仅含已测完的配置）
指标:
  CER  总编辑距离 / 总参考字数（去空白与标点，统一小写）
  RTF  解码墙钟耗时 / 音频时长；CPU-RTF = 进程 CPU 耗时 / 音频时长
  首字计算延迟（仅流式）= 首次出现非空识别结果时累计的解码耗时
  "3 秒句解码耗时" = RTF × 3s：离线模型要等一句话说完再解码，这就是用户要多等的时间
"""
import argparse
import gc
import glob
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import stt_models as M  # noqa: E402
from bench_stt import BUCKET_MS, load_manifest, working_set_mb  # noqa: E402


def part_path(model, quant, th, n, itn):
    return os.path.join(C.RESULTS, f"sttm_partial_{model}_{quant}{'_itn' if itn else ''}_t{th}_n{n}.jsonl")


def aggregate(recs, model, quant, th, itn, ws_delta=float("nan")):
    errs = ref_chars = 0
    audio_s = tot = cpu = 0.0
    firsts, hist = [], {}
    for r in recs:
        a, b = C.norm_text(r["ref"]), C.norm_text(M.hyp_text(model, r["hyp"]))
        errs += C.edit_distance(a, b)
        ref_chars += len(a)
        audio_s += r["audio_s"]
        tot += r["dt"]
        cpu += r["cpu"]
        if r.get("first") is not None:
            firsts.append(r["first"])
        for bk, c in (r.get("chunk_hist") or {}).items():
            hist[bk] = hist.get(bk, 0) + c
    return {"model": model, "label": M.LABELS[model], "kind": M.kind(model), "quant": quant, "itn": int(itn),
            "threads": th, "n_utts": len(recs), "audio_h": round(audio_s / 3600, 2), "ref_chars": ref_chars,
            "errors": errs, "cer": round(errs / ref_chars, 4), "rtf": round(tot / audio_s, 4),
            "cpu_rtf": round(cpu / audio_s, 4),
            "first_tok_ms_median": round(statistics.median(firsts) * 1000) if firsts else "",
            "chunk_ms_p99": round(C.hist_pct(hist, 0.99, BUCKET_MS), 1) if hist else "",
            "decode_ms_per_3s": round(tot / audio_s * 3000), "model_mb": M.model_mb(model, quant),
            "ws_delta_mb": round(ws_delta) if ws_delta == ws_delta else ""}


def run_config(model, quant, th, itn, items):
    part = part_path(model, quant, th, len(items), itn)
    seen = {r["uid"] for r in C.read_jsonl(part)}
    todo = [it for it in items if it[0] not in seen]
    print(f"  [{model} {quant} t{th}{' itn' if itn else ''}] 共 {len(items)} 条，已完成 {len(seen)}，待测 {len(todo)}", flush=True)
    ws_delta = float("nan")
    if todo:
        gc.collect()
        ws0 = working_set_mb()
        rec = M.build(model, quant, th, use_itn=itn)
        M.decode(model, rec, C.read_wave(todo[0][1])[0], 16000)  # 预热
        ws_delta = working_set_mb() - ws0
        for k, (uid, path, ref) in enumerate(todo, 1):
            x, sr = C.read_wave(path)
            if sr != 16000:
                x = C.resample_fft(x, sr, 16000)
            hyp, dt, cpu, first, chunk_ms = M.decode(model, rec, x, 16000)
            h = {}
            for ms in chunk_ms or []:
                C.hist_add(h, ms * 1000, BUCKET_MS)
            C.append_jsonl(part, {"uid": uid, "ref": ref, "hyp": hyp, "dt": round(dt, 5), "cpu": round(cpu, 5),
                                  "first": None if first is None else round(first, 5),
                                  "audio_s": round(len(x) / 16000, 4), "chunk_hist": h or None})
            if k % 250 == 0:
                print(f"    {k}/{len(todo)}", flush=True)
        del rec
    row = aggregate(C.read_jsonl(part), model, quant, th, itn, ws_delta)
    print(f"  → {row}", flush=True)


def main():
    C.utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--aishell", default=os.path.join(C.DATASETS, "aishell1", "data_aishell"))
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--threads", default="1")
    ap.add_argument("--models", default="zipformer:fp32")
    ap.add_argument("--itn", action="store_true", help="SenseVoice: 开启数字逆归一化")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()

    full = load_manifest(a.aishell)
    if not full:
        sys.exit(f"未找到 AISHELL-1 test 数据: {a.aishell}")
    items = full
    if a.limit and a.limit < len(full):
        step = len(full) / a.limit               # 与 bench_stt.py 相同的等间隔抽样 → 与旧结果可直接比较
        items = [full[int(i * step)] for i in range(a.limit)]
    print(f"AISHELL-1 test 抽样 {len(items)} 条（全量 {len(full)}）, threads={a.threads}", flush=True)

    if not a.summary_only:
        for spec in a.models.split(","):
            model, _, quant = spec.partition(":")
            for th in (int(t) for t in a.threads.split(",")):
                run_config(model, quant or "fp32", th, a.itn, items)

    out = os.path.join(C.RESULTS, "stt_models_bench.csv")
    if os.path.exists(out):
        os.remove(out)
    rows = []
    for p in sorted(glob.glob(os.path.join(C.RESULTS, "sttm_partial_*.jsonl"))):
        m = re.match(r"sttm_partial_(\w+?)_(fp32|int8)(_itn)?_t(\d+)_n(\d+)\.jsonl", os.path.basename(p))
        model, quant, itn, th, n = m.group(1), m.group(2), bool(m.group(3)), int(m.group(4)), int(m.group(5))
        rs = C.read_jsonl(p)
        if len(rs) >= n:  # 未测完的配置不进汇总
            rows.append(aggregate(rs, model, quant, th, itn))
    rows.sort(key=lambda r: (r["n_utts"], r["cer"]))
    C.write_csv(out, rows)
    print(f"\n== STT 多模型汇总: {out} ==")
    print(f"{'模型':<14s}{'量化':<6s}{'线程':>3s}{'条数':>6s}{'字错率':>8s}{'RTF':>8s}{'CPU-RTF':>9s}{'首字ms':>7s}"
          f"{'3秒句ms':>9s}{'体积MB':>8s}{'内存MB':>7s}")
    for r in rows:
        print(f"{r['model']:<14s}{r['quant']:<6s}{r['threads']:>3d}{r['n_utts']:>6d}{r['cer']:>8.4f}{r['rtf']:>8.4f}"
              f"{r['cpu_rtf']:>9.4f}{str(r['first_tok_ms_median']):>7s}{r['decode_ms_per_3s']:>9d}"
              f"{r['model_mb']:>8.1f}{str(r['ws_delta_mb']):>7s}")


if __name__ == "__main__":
    main()
