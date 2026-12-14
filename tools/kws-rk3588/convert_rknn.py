"""Compile the verified static KWS modules for RK3588 FP16, without INT8."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
from importlib.metadata import version

import onnx
from rknn.api import RKNN

HERE=Path(__file__).resolve().parent
STATIC=HERE/'runtime/static-onnx'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--role',choices=['encoder','decoder','joiner','all'],default='all')
    parser.add_argument('--output-subdir',choices=['rknn','rknn232','rknn232-opt3'],default='rknn232-opt3')
    parser.add_argument('--optimization-level',type=int,choices=[0,1,2,3],default=3)
    args=parser.parse_args()
    validation=json.loads((STATIC/'validation.json').read_text(encoding='utf-8'))
    encoder=onnx.load(STATIC/'encoder.onnx')
    metadata={p.key:p.value for p in encoder.metadata_props}
    metadata['context_size']='2'
    custom=';'.join(f'{k}={v}' for k,v in metadata.items())
    if len(custom.encode())>=1024:raise RuntimeError('RKNN custom metadata too long')
    target_dir=HERE/'runtime/bundle/models'/args.output_subdir
    target_dir.mkdir(parents=True,exist_ok=True)
    for name in ['tokens.txt','keywords_two.txt']:
        shutil.copyfile(HERE.parent/'kws-training/models/20261209/stage_12db'/name,target_dir/name)
    for role in ['decoder','joiner','encoder'] if args.role=='all' else [args.role]:
        source=STATIC/f'{role}.onnx'
        if hashlib.sha256(source.read_bytes()).hexdigest()!=validation[role]['static_sha256']:
            raise RuntimeError('Static model changed after numerical validation')
        target=target_dir/f'{role}.rknn'
        started=time.perf_counter()
        rknn=RKNN(verbose=False)
        try:
            result=rknn.config(target_platform='rk3588',optimization_level=args.optimization_level,custom_string=custom if role=='encoder' else None)
            if result!=0:raise RuntimeError(f'RKNN config failed: {result}')
            result=rknn.load_onnx(model=str(source))
            if result!=0:raise RuntimeError(f'RKNN ONNX import failed: {role}, code={result}')
            result=rknn.build(do_quantization=False)
            if result!=0:raise RuntimeError(f'RKNN build failed: {role}, code={result}')
            result=rknn.export_rknn(str(target))
            if result!=0:raise RuntimeError(f'RKNN export failed: {role}, code={result}')
            record={'role':role,'target_platform':'rk3588','do_quantization':False,
                    'toolkit':version('rknn-toolkit2'),'optimization_level':args.optimization_level,'static_onnx_sha256':validation[role]['static_sha256'],
                    'rknn_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
                    'bytes':target.stat().st_size,'compile_seconds':time.perf_counter()-started,
                    'board_validation':'not_yet_run'}
            (target_dir/f'{role}-conversion.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
            print(json.dumps(record),flush=True)
        finally:rknn.release()


if __name__=='__main__':main()
