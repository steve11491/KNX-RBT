# -*- coding: utf-8 -*-
"""拆解 int8 decoder 的误差来源。

int8 decoder = ① embedding 表 uint8 量化(步长 0.337，为 embedding 标准差的 11%)
             + ② 投影层 MatMulInteger（权重 int8 + 激活 DynamicQuantizeLinear）
做法：在 fp32 decoder 图上分别把 ①/② 的权重换成"量化再反量化"的版本，看每一步单独引入多大偏差。
用法: python -I -X utf8 review/dec_error_breakdown.py <模型目录(ASCII路径)> <wav>
"""
import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from enc_numeric_check import fbank, make_session, run_encoder  # noqa: E402


def patched_fp32_decoder(d, name, new_vals):
    """返回 fp32 decoder 的副本，其中名为 name 的 initializer 被替换为 new_vals"""
    m = onnx.load(os.path.join(d, "decoder-epoch-99-avg-1.onnx"))
    for t in m.graph.initializer:
        if t.name == name:
            new_t = numpy_helper.from_array(new_vals.astype(np.float32), name)
            t.CopyFrom(new_t)
    p = os.path.join(tempfile.gettempdir(), f"stt_review_decoder_{name.replace('.', '_')}.onnx")
    onnx.save(m, p)
    return make_session(p)


def init(m, name):
    return numpy_helper.to_array(next(t for t in onnx.load(m).graph.initializer if t.name == name))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d, wav = sys.argv[1], sys.argv[2]
    m8 = os.path.join(d, "decoder-epoch-99-avg-1.int8.onnx")
    fp32_dec = os.path.join(d, "decoder-epoch-99-avg-1.onnx")
    # 反量化后的 int8 权重。注意 Gemm 的 B 在 int8 图里已物化为转置布局（与 joiner 的 [512,6254] 同理），
    # decoder_proj 是 512×512 方阵，形状上看不出转置，必须按 .T 还原。
    emb_q = (init(m8, "decoder.embedding.weight_quantized").astype(np.float32) - 128) * float(init(m8, "decoder.embedding.weight_scale"))
    proj_q = (init(m8, "decoder_proj.weight_quantized").astype(np.float32) * float(init(m8, "decoder_proj.weight_scale"))).T
    emb, proj = init(fp32_dec, "decoder.embedding.weight"), init(fp32_dec, "decoder_proj.weight")
    print(f"embedding 量化: 原值 std={emb.std():.3f} 量化误差 rms={np.sqrt(np.mean((emb_q - emb) ** 2)):.3f} "
          f"(相对 {np.sqrt(np.mean((emb_q - emb) ** 2)) / emb.std():.1%})，|值|<步长/2 的元素占比={(np.abs(emb) < 0.168).mean():.1%}")
    print(f"投影权重 量化: 原值 std={proj.std():.4f} max|w|={np.abs(proj).max():.3f} 量化误差 rms={np.sqrt(np.mean((proj_q - proj) ** 2)):.4f} "
          f"(相对 {np.sqrt(np.mean((proj_q - proj) ** 2)) / proj.std():.1%})")

    # Relu 输出（即 DynamicQuantizeLinear 的输入）的离群程度：少数大值把 step 撑大，其余非零值被压成 0
    mr = onnx.load(fp32_dec)
    mr.graph.output.append(onnx.helper.make_tensor_value_info("/Squeeze_output_0", onnx.TensorProto.FLOAT, None))
    pr = os.path.join(tempfile.gettempdir(), "stt_review_decoder_relu.onnx")
    onnx.save(mr, pr)
    # 测试上下文：[0, t] 对全部 t，以及随机 [a, b]
    rng = np.random.default_rng(0)
    ctxs = np.array([[0, t] for t in range(0, 6254, 3)] + [list(rng.integers(0, 6254, 2)) for _ in range(1000)], dtype=np.int64)
    relu = make_session(pr).run(None, {"y": ctxs})[1]
    mx = relu.max(1)
    nz = relu[relu > 0]
    step = mx / 255.0
    lost = [(r[r > 0] < s / 2).mean() for r, s in zip(relu, step) if (r > 0).any()]
    print(f"Relu 输出(投影层激活) 离群诊断: 每个上下文 max 中位={np.median(mx):.1f}，非零值 rms={np.sqrt(np.mean(nz ** 2)):.3f}，"
          f"非零值中位={np.median(nz):.3f}；按 per-tensor 动态量化 step=max/255，非零值被压成 0 的比例 中位={np.median(lost):.1%} "
          f"最小={np.min(lost):.1%}（全零的上下文 {int((~(relu > 0).any(1)).sum())} 个已排除）")

    enc = make_session(os.path.join(d, "encoder-epoch-99-avg-1.onnx"))
    enc_out = run_encoder(enc, fbank(wav), 32)
    join = make_session(os.path.join(d, "joiner-epoch-99-avg-1.onnx"))
    variants = {
        "fp32 decoder（基准）": make_session(fp32_dec),
        "① 只量化 embedding": patched_fp32_decoder(d, "decoder.embedding.weight", emb_q),
        "② 只量化投影权重": patched_fp32_decoder(d, "decoder_proj.weight", proj_q),
        "①+② 权重都量化": None,   # 下面构造
        "官方 int8 decoder": make_session(m8),
    }
    m = onnx.load(fp32_dec)
    for t in m.graph.initializer:
        if t.name == "decoder.embedding.weight":
            t.CopyFrom(numpy_helper.from_array(emb_q, t.name))
        if t.name == "decoder_proj.weight":
            t.CopyFrom(numpy_helper.from_array(proj_q, t.name))
    p = os.path.join(tempfile.gettempdir(), "stt_review_decoder_both.onnx")
    onnx.save(m, p)
    variants["①+② 权重都量化"] = make_session(p)

    def logit_bias(dec):
        """decoder_out 偏差 + 经 fp32 joiner 后的 logit 偏差（相对基准）"""
        out_base = variants["fp32 decoder（基准）"].run(None, {"y": ctxs})[0]
        out = dec.run(None, {"y": ctxs})[0]
        cos = (out * out_base).sum(1) / (np.linalg.norm(out, axis=1) * np.linalg.norm(out_base, axis=1) + 1e-9)
        rel = np.linalg.norm(out - out_base, axis=1) / (np.linalg.norm(out_base, axis=1) + 1e-9)
        # 任取 64 个 encoder 帧 × 128 个上下文，算 logit 偏差
        frames = enc_out[::4][:64]
        lg_b = np.concatenate([join.run(None, {"encoder_out": frames, "decoder_out": np.repeat(out_base[i:i + 1], len(frames), 0)})[0]
                               for i in range(0, len(ctxs), 16)])
        lg_v = np.concatenate([join.run(None, {"encoder_out": frames, "decoder_out": np.repeat(out[i:i + 1], len(frames), 0)})[0]
                               for i in range(0, len(ctxs), 16)])
        dl = lg_v - lg_b
        # 对 argmax 的影响：基准非 blank 的 (帧,上下文) 里被改成 blank 的比例（漏词），及反向（多词）
        kb, kv = lg_b.argmax(1), lg_v.argmax(1)
        nb = kb != 0
        return cos.mean(), np.median(rel), dl[:, 0].mean(), dl[:, 1:].mean(), (kv[nb] == 0).mean(), (kv[~nb] != 0).mean(), nb.mean()

    print(f"\n{'decoder 变体':18s} {'dec_out余弦':>10s} {'dec_out相对误差':>12s} {'Δblank':>7s} {'Δ非blank':>8s} "
          f"{'token→blank':>11s} {'blank→token':>11s}")
    for name, dec in variants.items():
        cos, rel, db, dn, flip_del, flip_ins, base_nb = logit_bias(dec)
        print(f"{name:18s} {cos:10.4f} {rel:12.3f} {db:7.3f} {dn:8.3f} {flip_del:11.1%} {flip_ins:11.1%}")
    print(f"（token→blank = 基准判为发射 token 的 (帧,上下文) 中被改成 blank 的比例，占全部的 {base_nb:.1%}；"
          f"blank→token = 基准判 blank 的中被改成发射的比例）")


if __name__ == "__main__":
    main()
