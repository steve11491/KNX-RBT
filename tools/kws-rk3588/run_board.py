"""Push the isolated native runner and compare board KWS events to PC results."""
import argparse
import json
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ADB=ROOT/'tools/platform-tools/adb.exe'
REMOTE='/data/local/tmp/knx-kws-20261210'


def adb(*args,**kwargs):
    return subprocess.run([str(ADB),'-s','10.17.16.254:5555',*args],check=True,capture_output=True,encoding='utf-8',errors='replace',**kwargs)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--provider',choices=['cpu','rknn'],required=True)
    parser.add_argument('--runtime',choices=['vendor','bundled'],default='bundled')
    parser.add_argument('--threads',type=int)
    parser.add_argument('--experimental',action='store_true',help='Explicitly test the RKNN conversion that has not passed regression')
    parser.add_argument('--model-subdir',choices=['rknn','rknn232','rknn232-opt3'],default='rknn232-opt3')
    parser.add_argument('--limit',type=int,default=0,help='Use only the first N regression files; 0 means the complete set')
    args=parser.parse_args()
    if args.provider=='rknn' and not args.experimental:
        parser.error('RKNN conversion failed regression; use CPU, or pass --experimental for investigation')
    if args.threads is None:args.threads=1 if args.provider=='rknn' else 2
    if not 1<=args.threads<=8:parser.error('threads must be in [1,8]')
    if args.provider=='rknn' and args.threads!=1:parser.error('RKNN uses 1 for automatic NPU core selection')
    provider=args.provider
    manifest_name='manifest.tsv'
    selected_ids=None
    if args.limit:
        if args.limit<1:parser.error('limit must be non-negative')
        lines=(HERE/'runtime/bundle/manifest.tsv').read_text(encoding='utf-8').splitlines()[:args.limit]
        selected_ids={line.split('\t')[0] for line in lines}
        manifest_name=f'manifest-first{args.limit}.tsv'
        limited=HERE/'runtime'/manifest_name
        limited.write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
        adb('push',str(limited),REMOTE+'/'+manifest_name)
    binary=HERE/'runtime/bundle/bin/knx-kws'
    adb('push',str(binary),REMOTE+'/bin/knx-kws')
    if provider=='rknn':
        adb('shell','mkdir -p '+REMOTE+'/models/'+args.model_subdir+'-experimental')
        adb('push',str(HERE/'runtime/bundle/models'/args.model_subdir)+'/.',REMOTE+'/models/'+args.model_subdir+'-experimental/')
    libraries=f'{REMOTE}/lib-vendor:{REMOTE}/lib' if args.runtime=='vendor' else f'{REMOTE}/lib'
    model=args.model_subdir+'-experimental' if provider=='rknn' else 'onnx'
    result_name=f'{args.model_subdir if provider=="rknn" else provider}-{args.runtime}-{args.threads}threads'
    if args.limit:result_name+=f'-first{args.limit}'
    command=(f'cd {REMOTE} && chmod 755 bin/knx-kws && '
             f'LD_LIBRARY_PATH={libraries} ./bin/knx-kws {provider} models/{model} {manifest_name} {args.threads} '
             f'> {result_name}.jsonl 2> {result_name}.stderr; echo KWS_EXIT=$?')
    print(json.dumps({'starting':provider,'runtime':args.runtime,'threads':args.threads}),flush=True)
    completed=adb('shell',command,timeout=900)
    output=HERE/'runtime'/f'{result_name}.jsonl'
    error=HERE/'runtime'/f'{result_name}.stderr'
    adb('pull',REMOTE+'/'+output.name,str(output))
    adb('pull',REMOTE+'/'+error.name,str(error))
    if 'KWS_EXIT=0' not in completed.stdout:
        print(error.read_text(encoding='utf-8',errors='replace')[-6000:],flush=True)
        print(output.read_text(encoding='utf-8',errors='replace')[-6000:],flush=True)
        raise RuntimeError('Board process failed: '+completed.stdout)
    rows=[]
    for line in output.read_text(encoding='utf-8').splitlines():
        if line.startswith('{"id":'):rows.append(json.loads(line))
    expected=json.loads((HERE/'runtime/benchmark-reference.json').read_text(encoding='utf-8'))
    if selected_ids is not None:expected=[row for row in expected if row['id'] in selected_ids]
    reference={row['id']:row for row in expected}
    if len(rows)!=len(reference) or {row['id'] for row in rows}!=set(reference):
        raise RuntimeError('Board result coverage mismatch')
    pos=[r for r in rows if reference[r['id']]['label']!='non_wake']
    neg=[r for r in rows if reference[r['id']]['label']=='non_wake']
    mismatches=[{'id':r['id'],'pc_events':reference[r['id']]['pc_events'],'board_events':r['events']} for r in rows if r['events']!=reference[r['id']]['pc_events']]
    hits=sum(reference[r['id']]['label'] in r['events'] for r in pos)
    total_audio=sum(r['audio_s'] for r in rows)
    total_decode=sum(r['decode_ms'] for r in rows)
    report={'provider':provider,'runtime':args.runtime,'threads':args.threads,'examples':len(rows),
            'positive_examples':len(pos),'positive_hits':hits,'recall':hits/len(pos),
            'negative_examples':len(neg),'negative_seconds':sum(r['audio_s'] for r in neg),
            'false_activation_events':sum(len(r['events']) for r in neg),
            'total_audio_seconds':total_audio,'total_decode_ms':total_decode,'aggregate_rtf':total_decode/1000/total_audio,
            'pc_event_disagreements':len(mismatches),'disagreements':mismatches,
            'migration_regression_passed':not mismatches,
            'real_product_acceptance':False,'scope':'synthetic_migration_regression',
            'model_load_ms':None}
    match=re.search(r'model_load_ms=([\d.]+)',error.read_text(encoding='utf-8',errors='replace'))
    if match:report['model_load_ms']=float(match.group(1))
    (HERE/'runtime'/f'{result_name}-summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    main()
