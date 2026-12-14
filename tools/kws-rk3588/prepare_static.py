"""Freeze batch=1 for RKNN and compare complete streaming states to the source."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'kws-training/models/20261209/stage_12db'
OUTPUT=HERE/'runtime/static-onnx'


def session(path):
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    return ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261210)
    report={}
    for role in ['encoder','decoder','joiner']:
        source=SOURCE/f'{role}-trained-chunk-8-left-64.onnx'
        target=OUTPUT/f'{role}.onnx'
        model=onnx.load(source)
        shapes={}
        for value in model.graph.input:
            shape=[]
            for dimension in value.type.tensor_type.shape.dim:
                if dimension.dim_param:
                    if dimension.dim_param!='N':raise RuntimeError('Unexpected dynamic dimension')
                    shape.append(1)
                else:shape.append(dimension.dim_value)
            shapes[value.name]=shape
        simplified,valid=simplify(model,overwrite_input_shapes=shapes,check_n=0)
        if not valid:raise RuntimeError('ONNX simplifier validation failed')
        onnx.checker.check_model(simplified)
        onnx.save(simplified,target)
        original,fixed=session(source),session(target)
        states={name:np.zeros(shape,dtype=np.int64 if 'int64' in next(i.type for i in original.get_inputs() if i.name==name) else np.float32) for name,shape in shapes.items()}
        fixed_states={k:v.copy() for k,v in states.items()}
        maximum=0.0
        for step in range(6):
            if role=='encoder':
                value=rng.normal(size=shapes['x']).astype(np.float32)
                states['x']=value
                fixed_states['x']=value.copy()
            elif role=='decoder':
                value=rng.integers(0,263,size=shapes['y'],dtype=np.int64)
                states['y']=value
                fixed_states['y']=value.copy()
            else:
                for name,shape in shapes.items():
                    value=rng.normal(size=shape).astype(np.float32)
                    states[name]=value
                    fixed_states[name]=value.copy()
            a=original.run(None,states)
            b=fixed.run(None,{i.name:fixed_states[i.name] for i in fixed.get_inputs()})
            if len(a)!=len(b):raise RuntimeError('Output contract changed')
            for x,y in zip(a,b):
                if not np.allclose(x,y,atol=2e-4,rtol=1e-3):
                    raise RuntimeError(f'Static export mismatch: {role}, step={step}')
                maximum=max(maximum,float(np.max(np.abs(x-y))))
            if role=='encoder':
                for name,x,y in zip(list(shapes)[1:],a[1:],b[1:]):
                    states[name]=x
                    fixed_states[name]=y
        report[role]={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                      'static_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
                      'input_shapes':shapes,'six_step_stateful_comparison':'passed','max_absolute_error':maximum,
                      'nodes_before':len(model.graph.node),'nodes_after':len(simplified.graph.node)}
        print(json.dumps({role:report[role]},ensure_ascii=False),flush=True)
    (OUTPUT/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
