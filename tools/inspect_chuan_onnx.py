import collections
import onnx

paths = [
    r"D:\project_PLF\Robot\02_POC模型验证\models\funasr\paraformer-large-chuan\model.int8.onnx",
    r"D:\project_PLF\Robot\02_POC模型验证\models\funasr\paraformer-large-offline\model.int8.onnx",
]
keys = ["Loop", "SplitToSequence", "ConcatFromSequence", "DynamicQuantizeLinear", "MatMulInteger"]
for p in paths:
    m = onnx.load(p)
    c = collections.Counter(n.op_type for n in m.graph.node)
    print("FILE", p.split("\\")[-2], "nodes", len(m.graph.node))
    for k in keys:
        print("   ", k, c.get(k, 0))
