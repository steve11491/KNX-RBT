# -*- coding: utf-8 -*-
"""独立复核：流式 Zipformer small zh-en int8 模型，CER 66.7% 是否属实。

与 scripts/bench_stt.py、scripts/common.py 完全独立：不 import 它们，自己读 manifest、
自己算编辑距离（含 S/D/I 分解）、自己写流式解码循环、自己建 recognizer（可混搭 encoder/decoder/joiner 精度）。

用法（在项目根目录执行）:
  .venv/Scripts/python.exe -I -X utf8 review/verify_stt_int8.py --configs fp32_all,int8_all --n 300
  配置名见 CONFIGS；也可用 --enc/--dec/--join/--threads/--chunk-sec/--tail-sec/--variant 自定义
抽样: 从原 int8 结果文件 results/stt_partial_int8_t2_n1500.jsonl 中每 5 条取 1 条（跨全部 20 个说话人），
      只借用其 uid 列表；参考文本直接从 AISHELL transcript 读取，并与原文件的 ref 字段交叉核对。
输出: review/results/<配置名>.jsonl（逐条，可断点续跑）+ 终端汇总
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import sherpa_onnx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "stt", "sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16")
DATA_DIR = os.path.join(ROOT, "datasets", "aishell1", "data_aishell")
ORIG_INT8_JSONL = os.path.join(ROOT, "results", "stt_partial_int8_t2_n1500.jsonl")
OUT_DIR = os.path.join(ROOT, "review", "results")

CONFIGS = {
    #  name                         enc      dec      join     thr chunk  tail  variant
    "fp32_all_t1_c0.32":         ("fp32", "fp32", "fp32", 1, 0.32, 0.30, ""),
    "int8_all_t1_c0.32":         ("int8", "int8", "int8", 1, 0.32, 0.30, ""),
    "int8_all_t2_c0.32":         ("int8", "int8", "int8", 2, 0.32, 0.30, ""),   # 原项目完全相同的条件
    "int8_all_t1_c0.64":         ("int8", "int8", "int8", 1, 0.64, 0.30, ""),   # 对齐模型 T=32 帧
    "int8_all_t1_whole":         ("int8", "int8", "int8", 1, 0.0,  0.30, ""),   # 整段一次送入
    "int8_all_t1_c0.32_tail0.66": ("int8", "int8", "int8", 1, 0.32, 0.66, ""),
    "int8enc_fp32decjoin_t1":    ("int8", "fp32", "fp32", 1, 0.32, 0.30, ""),   # 组件隔离
    "fp32enc_int8decjoin_t1":    ("fp32", "int8", "int8", 1, 0.32, 0.30, ""),
    "int8_all_t1_c0.32_v64":     ("int8", "int8", "int8", 1, 0.32, 0.30, "64"),
    "int8_all_t1_c0.32_v96":     ("int8", "int8", "int8", 1, 0.32, 0.30, "96"),
    "int8enc_fp32dec_int8join_t1": ("int8", "fp32", "int8", 1, 0.32, 0.30, ""),  # 只换 joiner
    "fp32enc_fp32dec_int8join_t1": ("fp32", "fp32", "int8", 1, 0.32, 0.30, ""),
}


# ---------------- 文本 ----------------
def norm(s):
    """只保留字母与数字（含汉字），转小写。与原脚本的区别在实现，不在语义。"""
    return "".join(ch.lower() for ch in s if ch.isalnum())


def align(ref, hyp):
    """全矩阵 DP + 回溯，返回 (编辑距离, 替换 S, 删除 D, 插入 I)。"""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = D[i], D[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ri != hyp[j - 1]))
    S = Di = I = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                S += 1
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            Di += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return int(D[n, m]), S, Di, I


# ---------------- 数据 ----------------
def load_transcripts():
    tdir = os.path.join(DATA_DIR, "transcript")
    out = {}
    for fn in sorted(os.listdir(tdir)):
        with open(os.path.join(tdir, fn), encoding="utf-8") as f:
            for ln in f:
                uid, _, text = ln.strip().partition(" ")
                if uid:
                    out[uid] = text
    return out


def load_subset(every):
    """从原 int8 结果文件借 uid 列表（每 every 条取 1 条），音频路径与参考文本自行从数据集解析。"""
    uids = []
    with open(ORIG_INT8_JSONL, encoding="utf-8") as f:
        for ln in f:
            try:
                uids.append(json.loads(ln)["uid"])
            except json.JSONDecodeError:
                pass
    picked = uids[::every]
    trans = load_transcripts()
    wdir = os.path.join(DATA_DIR, "wav", "test")
    items = []
    for uid in picked:
        spk = uid[6:11]
        path = os.path.join(wdir, spk, uid + ".wav")
        if uid in trans and os.path.exists(path):
            items.append((uid, path, trans[uid]))
    return len(uids), items


# ---------------- 模型 ----------------
def build(enc, dec, join, threads, variant):
    d = os.path.join(MODEL_DIR, variant) if variant else MODEL_DIR
    ext = lambda q: ".int8.onnx" if q == "int8" else ".onnx"  # noqa: E731
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=os.path.join(d, "tokens.txt"),
        encoder=os.path.join(d, "encoder-epoch-99-avg-1" + ext(enc)),
        decoder=os.path.join(d, "decoder-epoch-99-avg-1" + ext(dec)),
        joiner=os.path.join(d, "joiner-epoch-99-avg-1" + ext(join)),
        num_threads=threads)


def transcribe(rec, path, chunk_sec, tail_sec):
    """自己写的流式解码：chunk_sec<=0 表示整段一次送入。"""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != 16000:
        raise RuntimeError(f"{path}: 采样率 {sr} != 16000")
    x = x[:, 0]
    s = rec.create_stream()
    if chunk_sec <= 0:
        s.accept_waveform(sr, x)
    else:
        n = int(round(chunk_sec * sr))
        for i in range(0, len(x), n):
            s.accept_waveform(sr, x[i:i + n])
    while rec.is_ready(s):
        rec.decode_stream(s)
    s.accept_waveform(sr, np.zeros(int(round(tail_sec * sr)), dtype=np.float32))
    s.input_finished()
    while rec.is_ready(s):
        rec.decode_stream(s)
    return rec.get_result(s), len(x) / sr


def run_config(name, cfg, items, tag=""):
    enc, dec, join, thr, chunk, tail, variant = cfg
    out = os.path.join(OUT_DIR, name + tag + ".jsonl")
    done = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                    done[r["uid"]] = r
                except json.JSONDecodeError:
                    pass
    todo = [it for it in items if it[0] not in done]
    print(f"\n=== {name}: enc={enc} dec={dec} join={join} threads={thr} chunk={chunk} tail={tail} variant={variant or 'root'}"
          f" | 共 {len(items)} 条，已完成 {len(done)}，待测 {len(todo)}", flush=True)
    if todo:
        rec = build(enc, dec, join, thr, variant)
        transcribe(rec, todo[0][1], chunk, tail)  # 预热
        t_audio = t_wall = 0.0
        with open(out, "a", encoding="utf-8") as f:
            for uid, path, ref in todo:
                t0 = time.perf_counter()
                hyp, dur = transcribe(rec, path, chunk, tail)
                t_wall += time.perf_counter() - t0
                t_audio += dur
                f.write(json.dumps({"uid": uid, "ref": ref, "hyp": hyp, "dur": round(dur, 3)}, ensure_ascii=False) + "\n")
            f.flush()
        print(f"    wall RTF(含读盘)={t_wall / t_audio:.3f}", flush=True)

    # 汇总
    with open(out, encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    tot = dict(N=len(rows), ref_chars=0, err=0, S=0, D=0, I=0, hyp_chars=0, empty=0, prefix=0)
    for r in rows:
        a, b = norm(r["ref"]), norm(r["hyp"])
        d, S, Di, I = align(a, b)
        tot["ref_chars"] += len(a)
        tot["err"] += d
        tot["S"] += S
        tot["D"] += Di
        tot["I"] += I
        tot["hyp_chars"] += len(b)
        tot["empty"] += (b == "")
        tot["prefix"] += a.startswith(b)
    cer = tot["err"] / max(tot["ref_chars"], 1)
    print(f"  → {name}{tag}: N={tot['N']} ref_chars={tot['ref_chars']} CER={cer:.4f} "
          f"(S={tot['S']} D={tot['D']} I={tot['I']}) hyp/ref 长度比={tot['hyp_chars'] / max(tot['ref_chars'], 1):.2f} "
          f"空输出={tot['empty']} hyp为ref前缀={tot['prefix']}", flush=True)
    return {"name": name, "cer": round(cer, 4), **tot}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="fp32_all_t1_c0.32,int8_all_t1_c0.32")
    ap.add_argument("--n", type=int, default=300, help="抽样条数（从原 1500 条等间隔取）")
    ap.add_argument("--enc", default="int8", choices=["fp32", "int8"])
    ap.add_argument("--dec", default="int8", choices=["fp32", "int8"])
    ap.add_argument("--join", default="int8", choices=["fp32", "int8"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--chunk-sec", type=float, default=0.32)
    ap.add_argument("--tail-sec", type=float, default=0.30)
    ap.add_argument("--variant", default="")
    ap.add_argument("--name", default="custom")
    ap.add_argument("--smoke", action="store_true", help="对官方 test_wavs 输出识别结果")
    ap.add_argument("--tag", default="", help="结果文件名后缀（如 _sherpa1.9.30），用于跨版本对照")
    ap.add_argument("--model-dir", default="", help="覆盖模型目录（旧版 sherpa-onnx 不支持含中文的路径）")
    a = ap.parse_args()
    ver = getattr(sherpa_onnx, "__version__", "?")
    if a.model_dir:
        global MODEL_DIR
        MODEL_DIR = a.model_dir
    os.makedirs(OUT_DIR, exist_ok=True)

    if a.smoke:
        for q in ("fp32", "int8"):
            rec = build(q, q, q, 1, "")
            for wav in sorted(os.listdir(os.path.join(MODEL_DIR, "test_wavs"))):
                if wav.endswith(".wav"):
                    hyp, dur = transcribe(rec, os.path.join(MODEL_DIR, "test_wavs", wav), 0.32, 0.30)
                    print(f"[smoke] {q:4s} {wav:8s} ({dur:.1f}s): {hyp}")
        return

    total, items = load_subset(max(1, 1500 // a.n))
    print(f"原 int8 结果文件 {total} 条；本次抽样 {len(items)} 条，{len({u[6:11] for u, _, _ in items})} 个说话人，"
          f"sherpa_onnx {ver}", flush=True)
    # 交叉核对：原文件里的 ref 与数据集 transcript 是否一致
    orig_ref = {}
    with open(ORIG_INT8_JSONL, encoding="utf-8") as f:
        for ln in f:
            try:
                r = json.loads(ln)
                orig_ref[r["uid"]] = r["ref"]
            except json.JSONDecodeError:
                pass
    mismatch = sum(1 for u, _, t in items if norm(orig_ref.get(u, "")) != norm(t))
    print(f"参考文本交叉核对：{len(items)} 条中与原脚本 ref 不一致 {mismatch} 条", flush=True)

    names = [c for c in a.configs.split(",") if c]
    if any(c == "custom" for c in names):
        CONFIGS["custom"] = (a.enc, a.dec, a.join, a.threads, a.chunk_sec, a.tail_sec, a.variant)
    summary = [run_config(n, CONFIGS[n], items, a.tag) for n in names]

    print("\n================ 汇总 ================")
    print(f"{'配置':30s} {'CER':>7s} {'S':>5s} {'D':>5s} {'I':>5s} {'长度比':>6s} {'空':>3s} {'前缀':>4s}")
    for s in summary:
        print(f"{s['name'] + a.tag:30s} {s['cer']:7.4f} {s['S']:5d} {s['D']:5d} {s['I']:5d} "
              f"{s['hyp_chars'] / max(s['ref_chars'], 1):6.2f} {s['empty']:3d} {s['prefix']:4d}")
    with open(os.path.join(OUT_DIR, "summary.jsonl"), "a", encoding="utf-8") as f:
        for s in summary:
            f.write(json.dumps({**s, "name": s["name"] + a.tag, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "sherpa": ver},
                               ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
