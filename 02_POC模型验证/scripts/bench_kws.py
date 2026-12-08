# -*- coding: utf-8 -*-
"""KWS 基准：MobvoiHotwords test 集真实远场语音上的 FRR@FAR，按距离/噪声/年龄切片，阈值扫描。

用法:
  .venv/Scripts/python.exe -I -X utf8 scripts/bench_kws.py --thresholds 0.1,0.2,0.3,0.4,0.5 --pos-limit 2000 --neg-hours 4
参数:
  --keywords-file  关键词文件，关键词显示名必须是 kw0 / kw1（对应数据集 keyword_id 0 / 1）
  --pos-limit N    正样本按 (关键词 × 距离 × 噪声音量) 分层等量抽样，约 N 条
  --neg-hours H    负样本按 utt_id 顺序取满 H 小时
  --quant fp32|int8   --chunk 8|16   --threads 每进程线程数
指标定义:
  FRR = 未检出"对应关键词"的正样本比例（检出另一个关键词也算漏检）
  FAR = 负样本命中任意关键词的次数 / 负样本总时长（次/小时）
  阈值: 有效范围是 0~1（实测 3 米数据：阈值 ≤0.3 时 FRR 最低，≥0.8 几乎全部漏检）。
        注意不是 0~8：关键词得分不是各 token 概率的简单累加。
说明:
  Python API 不暴露关键词得分，只能每个阈值各解码一遍 → 多进程并行（每阈值一个进程）。
可续跑: 每个阈值的结果逐条写 results/kws_partial_<thr>.jsonl，中断后重跑同一命令即接着测。
结果: results/kws_bench.csv（每次运行后整体重写，仅含已测完的阈值）
"""
import argparse
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

MOBVOI = os.path.join(C.DATASETS, "mobvoi")
RES = os.path.join(MOBVOI, "mobvoi_hotword_dataset_resources")
WAV = os.path.join(MOBVOI, "mobvoi_hotword_dataset")
KW_NAME = {0: "kw0", 1: "kw1"}
AGE_GROUPS = (("<45", lambda a: a < 45), ("45-54", lambda a: 45 <= a < 55), (">=55", lambda a: a >= 55))


def partial_path(thr, quant, chunk):
    return os.path.join(C.RESULTS, f"kws_partial_t{thr}_{quant}_c{chunk}.jsonl")


def stratified(pos, limit):
    groups = {}
    for x in pos:
        groups.setdefault((x["keyword_id"], x["distance"], x["noise_volume"]), []).append(x)
    out = []
    for k in sorted(groups, key=str):
        v = sorted(groups[k], key=lambda x: x["utt_id"])
        take = max(1, round(limit * len(v) / len(pos)))
        step = len(v) / take
        out += [v[int(i * step)] for i in range(take)]
    return out


def select_items(pos_limit, neg_hours):
    import soundfile as sf
    pos = [x for x in json.load(open(os.path.join(RES, "p_test.json"), encoding="utf-8"))
           if os.path.exists(os.path.join(WAV, x["utt_id"] + ".wav"))]
    pos = stratified(pos, pos_limit)
    neg, secs = [], 0.0
    for x in sorted(json.load(open(os.path.join(RES, "n_test.json"), encoding="utf-8")), key=lambda x: x["utt_id"]):
        p = os.path.join(WAV, x["utt_id"] + ".wav")
        if not os.path.exists(p):
            continue
        neg.append(x)
        secs += sf.info(p).duration
        if secs >= neg_hours * 3600:
            break
    return pos, neg


def work(args):
    thr, quant, chunk, threads, keywords_file, items = args
    part = partial_path(thr, quant, chunk)
    done = {r["utt_id"] for r in C.read_jsonl(part)}
    ks = C.make_kws(quant=quant, chunk=chunk, threads=threads, threshold=thr, keywords_file=keywords_file)
    for n, (uid, meta) in enumerate(items, 1):
        if uid in done:
            continue
        x, sr = C.read_wave(os.path.join(WAV, uid + ".wav"))
        t = []
        hits = C.kws_decode(ks, x, sr, timing=t)
        C.append_jsonl(part, {"utt_id": uid, "dur": round(len(x) / sr, 3), "dt": round(sum(t), 4),
                              "hits": hits, **(meta or {})})
        if n % 200 == 0:
            print(f"    [thr={thr}] {n}/{len(items)}", flush=True)
    return thr


def summarize(thr, quant, chunk, items):
    recs = C.read_jsonl(partial_path(thr, quant, chunk))
    by = {r["utt_id"]: r for r in recs}
    if len(by) < len(items):
        return None
    pos = [by[u] for u, m in items if m]
    neg = [by[u] for u, m in items if not m]
    neg_h = sum(r["dur"] for r in neg) / 3600
    rows = []

    def add(slice_name, value, sub):
        miss = sum(1 for r in sub if KW_NAME[r["keyword_id"]] not in r["hits"])
        wrong = sum(1 for r in sub if r["hits"] and KW_NAME[r["keyword_id"]] not in r["hits"])
        rows.append({"threshold": thr, "quant": quant, "chunk": chunk, "slice": slice_name, "value": value,
                     "n_pos": len(sub), "miss": miss, "frr": round(miss / len(sub), 4) if sub else "",
                     "wrong_kw": wrong})

    add("overall", "", pos)
    for key in ("distance", "noise_volume", "noise_type", "keyword_id", "gender"):
        for v in sorted({r[key] for r in pos}):
            add(key, v, [r for r in pos if r[key] == v])
    for name, f in AGE_GROUPS:
        add("age", name, [r for r in pos if f(int(r["age"]))])
    for d in sorted({r["distance"] for r in pos}):   # 切片名用距离，取值用噪声音量
        for v in sorted({r["noise_volume"] for r in pos}):
            add(d, v, [r for r in pos if r["distance"] == d and r["noise_volume"] == v])
    fa = sum(len(r["hits"]) for r in neg)
    fa_by = {KW_NAME[i]: sum(1 for r in neg if KW_NAME[i] in r["hits"]) for i in (0, 1)}
    all_recs = pos + neg
    rows.append({"threshold": thr, "quant": quant, "chunk": chunk, "slice": "NEGATIVES", "value": "",
                 "n_pos": len(neg), "miss": fa, "frr": "", "wrong_kw": "",
                 "neg_hours": round(neg_h, 2), "far_per_hour": round(fa / neg_h, 3) if neg_h else "",
                 "fa_kw0": fa_by["kw0"], "fa_kw1": fa_by["kw1"],
                 "rtf": round(sum(r["dt"] for r in all_recs) / sum(r["dur"] for r in all_recs), 4)})
    return rows


def main():
    C.utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--pos-limit", type=int, default=2000)
    ap.add_argument("--neg-hours", type=float, default=4)
    ap.add_argument("--keywords-file", default=os.path.join(C.CONFIGS, "kws_keywords_mobvoi.txt"))
    ap.add_argument("--quant", default="fp32")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()

    pos, neg = select_items(a.pos_limit, a.neg_hours)
    items = ([(x["utt_id"], {k: x[k] for k in ("keyword_id", "distance", "noise_type", "noise_volume", "age", "gender")})
              for x in pos] + [(x["utt_id"], None) for x in neg])
    print(f"MobvoiHotwords test: 正样本 {len(pos)} 条, 负样本 {len(neg)} 条", flush=True)

    thrs = [float(t) for t in a.thresholds.split(",")]
    todo = [t for t in thrs if summarize(t, a.quant, a.chunk, items) is None]
    if todo and not a.summary_only:
        from multiprocessing import Pool
        with Pool(len(todo)) as pool:
            for t in pool.imap_unordered(work, [(t, a.quant, a.chunk, a.threads, a.keywords_file, items) for t in todo]):
                print(f"  阈值 {t} 完成", flush=True)

    rows = []
    for t in thrs:
        r = summarize(t, a.quant, a.chunk, items)
        if r:
            rows += r
    out = os.path.join(C.RESULTS, "kws_bench.csv")
    if os.path.exists(out):
        os.remove(out)
    C.write_csv(out, rows, fields=["threshold", "quant", "chunk", "slice", "value", "n_pos", "miss", "frr",
                                   "wrong_kw", "neg_hours", "far_per_hour", "fa_kw0", "fa_kw1", "rtf"])
    print(f"\n== KWS 汇总（fp32/int8={a.quant}, chunk={a.chunk}）: {out} ==")
    print(f"{'阈值':>5s}{'FRR':>8s}{'误检他词':>9s}{'负样本h':>8s}{'FAR/h':>8s}{'FA kw0':>7s}{'FA kw1':>7s}{'RTF':>7s}")
    for r in rows:
        if r["slice"] == "NEGATIVES":
            pos_r = next((x for x in rows if x["threshold"] == r["threshold"] and x["slice"] == "overall"), {})
            print(f"{r['threshold']:>5g}{pos_r.get('frr', ''):>8}{pos_r.get('wrong_kw', ''):>9}{r['neg_hours']:>8}{r['far_per_hour']:>8}"
                  f"{r['fa_kw0']:>7}{r['fa_kw1']:>7}{r['rtf']:>7}")
    print("\n分距离 × 噪声音量 FRR:")
    print(f"{'阈值':>5s}" + "".join(f"{d}/{v:>6s}" for d in ("1m", "3m", "5m") for v in ("00db", "15db", "30db")))
    for t in thrs:
        cells = [next((x for x in rows if x["threshold"] == t and x["slice"] == d and x["value"] == v), {})
                 for d in ("1m", "3m", "5m") for v in ("00db", "15db", "30db")]
        if any(cells):
            print(f"{t:>5g}" + "".join(f"{c.get('frr', ''):>10}" for c in cells))
    print("\n分年龄 FRR:")
    for t in thrs:
        cells = {x["value"]: x["frr"] for x in rows if x["threshold"] == t and x["slice"] == "age"}
        if cells:
            print(f"  thr={t:g}: " + "  ".join(f"{k}: {v} (n={next(x['n_pos'] for x in rows if x['threshold']==t and x['slice']=='age' and x['value']==k)})"
                                          for k, v in cells.items()))


if __name__ == "__main__":
    main()
