# -*- coding: utf-8 -*-
"""用 pip onnxruntime 直接跑 decoder / joiner（不经过 sherpa-onnx 的搜索逻辑），
在 fp32 贪心搜索访问的每一个状态上，记录 int8 decoder/joiner 的判决是否翻转。

目的：回答"坏的是 decoder 还是 joiner"、"翻转是否系统性偏向 blank（漏词）"。
用法（临时 venv：onnx、onnxruntime、kaldi-native-fbank、soundfile）:
  python -I -X utf8 review/dec_join_numeric_check.py <模型目录(ASCII路径)> <wav>
"""
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from enc_numeric_check import fbank, make_session, run_encoder  # noqa: E402

COMBOS = {  # 名称: (decoder 精度, joiner 精度)
    "int8 dec + int8 join": ("int8", "int8"),
    "int8 dec + fp32 join": ("int8", "fp32"),
    "fp32 dec + int8 join": ("fp32", "int8"),
}


def load_tokens(path):
    tok = {}
    for ln in open(path, encoding="utf-8"):
        t, _, i = ln.rstrip("\n").partition(" ")
        tok[int(i)] = t
    return tok


def logits(dec, join, enc_frame, ctx):
    d = dec.run(None, {"y": np.array([ctx], dtype=np.int64)})[0]          # [1, 512]
    return d[0], join.run(None, {"encoder_out": enc_frame[None], "decoder_out": d})[0][0]  # [6254]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d, wav = sys.argv[1], sys.argv[2]
    tok = load_tokens(os.path.join(d, "tokens.txt"))
    enc = make_session(os.path.join(d, "encoder-epoch-99-avg-1.onnx"))
    enc_out = run_encoder(enc, fbank(wav), 32)                              # fp32 encoder 输出 [T, 512]
    sess = {q: (make_session(os.path.join(d, f"decoder-epoch-99-avg-1{e}")),
                make_session(os.path.join(d, f"joiner-epoch-99-avg-1{e}")))
            for q, e in (("fp32", ".onnx"), ("int8", ".int8.onnx"))}
    dec = {q: s[0] for q, s in sess.items()}
    join = {q: s[1] for q, s in sess.items()}
    print(f"wav={os.path.basename(wav)} 帧数={len(enc_out)} onnxruntime={ort.__version__}")

    # fp32 贪心搜索；每个访问到的状态 (t, ctx) 上同时记录各组合的判决
    stats = {k: dict(both_blank=0, same_tok=0, tok_to_blank=0, blank_to_tok=0, other_tok=0,
                     d_blank=[], d_nonblank=[], margin_at_flip=[])
             for k in COMBOS}
    ctx, hyp = [0, 0], []
    dec32, join32 = dec["fp32"], join["fp32"]
    for t in range(len(enc_out)):
        for _ in range(10):                                                 # 每帧最多发射 10 个 token（防死循环）
            frame = enc_out[t]
            lg32 = logits(dec32, join32, frame, ctx)[1]
            k32 = int(lg32.argmax())
            for name, (qd, qj) in COMBOS.items():
                lg8 = logits(dec[qd], join[qj], frame, ctx)[1]
                k8 = int(lg8.argmax())
                s = stats[name]
                s["d_blank"].append(float(lg8[0] - lg32[0]))
                s["d_nonblank"].append(float((lg8[1:] - lg32[1:]).mean()))
                if k8 == 0:
                    s["tok_to_blank" if k32 != 0 else "both_blank"] += 1
                    if k32 != 0:
                        s["margin_at_flip"].append(float(lg32[k32] - lg32[0]))
                elif k32 == 0:
                    s["blank_to_tok"] += 1
                elif k8 == k32:
                    s["same_tok"] += 1
                else:
                    s["other_tok"] += 1
            if k32 == 0:
                break
            hyp.append(k32)
            ctx = ctx[1:] + [k32]

    def text(ids):
        return "".join(tok[i] for i in ids).replace("▁", " ")

    n_states = len(stats["int8 dec + int8 join"]["d_blank"])
    print(f"fp32 贪心搜索（自实现）: {text(hyp)}")
    print(f"共访问 {n_states} 个状态，其中 fp32 判为发射 token 的 {len(hyp)} 个\n")

    print(f"{'组合':22s} {'同为blank':>8s} {'同token':>8s} {'token→blank':>11s} {'blank→token':>11s} {'换token':>8s} | "
          f"{'Δblank':>7s} {'Δ非blank':>8s}")
    for name, s in stats.items():
        print(f"{name:22s} {s['both_blank']:8d} {s['same_tok']:8d} {s['tok_to_blank']:11d} {s['blank_to_tok']:11d} "
              f"{s['other_tok']:8d} | {np.mean(s['d_blank']):7.3f} {np.mean(s['d_nonblank']):8.3f}")
    print("  Δblank / Δ非blank = int8 与 fp32 在 blank 列 / 非 blank 列上的 logit 差均值（>0 表示 int8 系统性抬高 blank）")

    # 自实现 int8 全链路贪心搜索，确认与 sherpa-onnx 的截断现象一致
    for name in ("int8 dec + int8 join", "int8 dec + fp32 join", "fp32 dec + int8 join"):
        qd, qj = COMBOS[name]
        ctx2, hyp2 = [0, 0], []
        for t in range(len(enc_out)):
            for _ in range(10):
                k = int(logits(dec[qd], join[qj], enc_out[t], ctx2)[1].argmax())
                if k == 0:
                    break
                hyp2.append(k)
                ctx2 = ctx2[1:] + [k]
        print(f"\n[{name}] {text(hyp2)}")


if __name__ == "__main__":
    main()
