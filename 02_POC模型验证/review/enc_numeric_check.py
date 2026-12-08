# -*- coding: utf-8 -*-
"""用 pip onnxruntime 直接运行 encoder ONNX（不经过 sherpa-onnx），对比 fp32 与 int8 的数值偏差。

目的：给出第三个独立运行时的证据，并回答"偏差有多大、从哪来"。
  1) 流式模式：按 32 帧 chunk + 7 帧右上下文、缓存状态回灌，逐块对比 fp32/int8 的 encoder_out（逐帧余弦相似度）
  2) 整段模式：一次送入全部帧
  3) 量化诊断：把 int8 图里所有 DynamicQuantizeLinear 的输出接出来，统计每个张量量化后被压成 0 的比例
     和 max/rms 比——少数离群值把 scale 撑大、其余值全部量化为 0，就是动态量化掉点的典型机理

用法（在 review/ 临时 venv：需 onnx、onnxruntime、kaldi-native-fbank、soundfile）:
  python -I -X utf8 review/enc_numeric_check.py <模型目录(ASCII路径)> <wav>
"""
import os
import sys
import tempfile

import kaldi_native_fbank as knf
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf


def fbank(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x[:, 0]
    o = knf.FbankOptions()
    o.frame_opts.samp_freq = sr
    o.frame_opts.dither = 0.0
    o.frame_opts.snip_edges = False
    o.mel_opts.num_bins = 80
    o.use_energy = False
    fb = knf.OnlineFbank(o)
    fb.accept_waveform(sr, x)
    fb.input_finished()
    return np.stack([np.copy(fb.get_frame(i)) for i in range(fb.num_frames_ready)]).astype(np.float32)


def make_session(path, threads=1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


def init_states(sess):
    """按模型输入签名造零初始状态（名称 new_cached_* 回灌时改回 cached_*）"""
    st = {}
    for i in sess.get_inputs():
        if i.name == "x":
            continue
        shape = [d if isinstance(d, int) else 1 for d in i.shape]
        dt = {"tensor(float)": np.float32, "tensor(double)": np.float64,
              "tensor(int64)": np.int64, "tensor(int32)": np.int32}[i.type]
        st[i.name] = np.zeros(shape, dtype=dt)
    return st


def run_encoder(sess, feats, chunk):
    """流式：窗口固定为模型签名的 T 帧（本模型 39 = 32 chunk + 7 右上下文），状态回灌。
    最后一个窗口不足 T 帧时重复末帧补齐（fp32/int8 用完全相同的协议，只影响尾部一块）。chunk<=0 表示只跑第一个窗口。"""
    out_names = [o.name for o in sess.get_outputs()]
    win = sess.get_inputs()[0].shape[1]
    state = init_states(sess)
    pos, outs = 0, []
    while pos < len(feats):
        x = feats[pos:min(pos + win, len(feats))]
        if len(x) < win:
            x = np.concatenate([x, np.repeat(x[-1:], win - len(x), axis=0)], axis=0)
        res = sess.run(None, {"x": x[None], **state})
        outs.append(res[0])
        state = {("cached_" + n[len("new_cached_"):]): v for n, v in zip(out_names[1:], res[1:])}
        if chunk <= 0:
            break
        pos += chunk
    return np.concatenate(outs, axis=1)[0][:len(feats)]  # [T, 512]


def compare(a, b, label):
    """逐帧余弦相似度、相对误差"""
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    rel = np.linalg.norm(a - b, axis=1) / (np.linalg.norm(a, axis=1) + 1e-9)
    print(f"  {label}: 帧数={len(a)} 余弦相似度 均值={cos.mean():.4f} 最低={cos.min():.4f} "
          f"| 相对误差 中位={np.median(rel):.3f} 最大={rel.max():.3f} | 输出幅度 rms fp32={np.linalg.norm(a,axis=1).mean():.1f} int8={np.linalg.norm(b,axis=1).mean():.1f}")
    return cos


def quant_diag(model_path, feats):
    m = onnx.load(model_path)
    dql = [n for n in m.graph.node if n.op_type == "DynamicQuantizeLinear"]
    existing = {o.name for o in m.graph.output}
    dtypes = (onnx.TensorProto.UINT8, onnx.TensorProto.FLOAT, onnx.TensorProto.UINT8)  # y, scale, zero_point
    for n in dql:
        for out, dt in zip(n.output, dtypes):
            if out not in existing:
                m.graph.output.append(onnx.helper.make_tensor_value_info(out, dt, None))
    tmp = os.path.join(tempfile.gettempdir(), "stt_review_enc_int8_probe.onnx")
    onnx.save(m, tmp)
    sess = make_session(tmp)
    win = sess.get_inputs()[0].shape[1]
    res = sess.run(None, {"x": feats[None, :win, :], **init_states(sess)})
    vals = dict(zip([o.name for o in sess.get_outputs()], res))
    rows = []
    for n in dql:
        y, scale, zp = (vals[o] for o in n.output)
        y, scale = y.astype(np.float64), float(scale)
        x = (y - float(zp)) * scale                      # 反量化后的激活
        rows.append((float((y == float(zp)).mean()), float(np.abs(x).max() / (np.sqrt(np.mean(x * x)) + 1e-12)),
                     scale, n.input[0]))
    rows.sort(reverse=True)
    print(f"  int8 encoder 共 {len(dql)} 个 DynamicQuantizeLinear（作用于 {len({r[3] for r in rows})} 个不同输入张量，第一个窗口）")
    print(f"  {'被压成0的比例':>10s} {'max/rms':>8s} {'scale':>9s}  张量")
    for z, r, s, name in rows[:12]:
        print(f"  {z:10.1%} {r:8.0f} {s:9.4f}  {name[:70]}")
    zs = np.array([r[0] for r in rows])
    print(f"  被压成 0 的比例：中位={np.median(zs):.1%}  >50% 的张量数={(zs > 0.5).sum()}  >30% 的张量数={(zs > 0.3).sum()}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d, wav = sys.argv[1], sys.argv[2]
    feats = fbank(wav)
    print(f"wav={os.path.basename(wav)} 帧数={len(feats)} fbank rms={np.sqrt(np.mean(feats ** 2)):.2f}  onnxruntime={ort.__version__}")
    enc32, enc8 = (make_session(os.path.join(d, f"encoder-epoch-99-avg-1{e}")) for e in (".onnx", ".int8.onnx"))
    print(f"encoder 输入签名 x={enc32.get_inputs()[0].shape}（窗口长度固定）")

    print("\n[单窗口：第一个 39 帧，无缓存状态]")
    compare(run_encoder(enc32, feats, 0), run_encoder(enc8, feats, 0), "int8 vs fp32")

    print("\n[流式 32+7 帧，状态回灌]")
    a, b = run_encoder(enc32, feats, 32), run_encoder(enc8, feats, 32)
    cos = compare(a, b, "流式 int8 vs fp32")
    per_chunk = [cos[i:i + 32].mean() for i in range(0, len(cos), 32)]
    print("  逐块余弦相似度均值：" + " ".join(f"{c:.3f}" for c in per_chunk))

    print("\n[流式 fp32 线程 1 vs 线程 2 —— 浮点求和顺序带来的“正常偏差”参照]")
    compare(a, run_encoder(make_session(os.path.join(d, "encoder-epoch-99-avg-1.onnx"), 2), feats, 32), "fp32 t1 vs t2")

    print("\n[int8 量化诊断]")
    quant_diag(os.path.join(d, "encoder-epoch-99-avg-1.int8.onnx"), feats)


if __name__ == "__main__":
    main()
