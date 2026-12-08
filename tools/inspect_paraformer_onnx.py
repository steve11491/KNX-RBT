import collections
import sys

import onnx

p = sys.argv[1]
m = onnx.load(p)
print("ir_version", m.ir_version)
print("opsets", [(o.domain, o.version) for o in m.opset_import])
print("inputs", [(i.name, [d.dim_value if d.HasField("dim_value") else d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print("outputs", [(o.name, [d.dim_value if d.HasField("dim_value") else d.dim_param for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
c = collections.Counter(n.op_type for n in m.graph.node)
print("node_count", len(m.graph.node))
print("ops", c.most_common())
print("initializers", len(m.graph.initializer))
print("value_info", len(m.graph.value_info))
