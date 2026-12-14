"""Capture the installed demo's own status and verify its packaged model files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
ADB=HERE.parents[1]/'tools/platform-tools/adb.exe'
PACKAGE='com.knx.wakeupdemo'
SERIAL=None


def adb(*args):
    result=subprocess.run([str(ADB),*(['-s',SERIAL] if SERIAL else []),*args],capture_output=True,check=True)
    return result.stdout.decode('utf-8',errors='replace')


def main():
    global SERIAL
    parser=argparse.ArgumentParser()
    parser.add_argument('--capture',default='current')
    parser.add_argument('--expect',choices=['listening','stopped','command_wait','command_speech','command_processing'])
    parser.add_argument('--serial',default=os.environ.get('ANDROID_SERIAL'))
    args=parser.parse_args()
    SERIAL=args.serial
    if not args.capture.replace('-','').replace('_','').isalnum():parser.error('invalid capture name')
    state=json.loads(adb('shell','run-as',PACKAGE,'cat','files/kws-status.json'))
    if args.expect and state['phase']!=args.expect:raise RuntimeError('Unexpected app state: '+state['phase'])
    if state['running'] and not state['usb_route_confirmed']:raise RuntimeError('USB route not confirmed')
    source=HERE.parents[1]/'tools/kws-training/models/20261209/stage_12db'
    hashes={}
    if state['events'] or state['running']:
        for name in ['encoder-trained-chunk-8-left-64.onnx','decoder-trained-chunk-8-left-64.onnx','joiner-trained-chunk-8-left-64.onnx']:
            actual=adb('shell','run-as',PACKAGE,'sha256sum','files/models/stage_12db/'+name).split()[0]
            if actual!=hashlib.sha256((source/name).read_bytes()).hexdigest():raise RuntimeError('App model hash mismatch')
            hashes[name]=actual
    if state.get('command_model') and state['running']:
        metadata=json.loads((HERE/'runtime/commands/config.json').read_text(encoding='utf-8'))
        for name,expected in metadata['files'].items():
            actual=adb('shell','run-as',PACKAGE,'sha256sum','files/models/commands_positive_v3/'+name).split()[0]
            if actual!=expected:raise RuntimeError('App command model hash mismatch: '+name)
            hashes[name]=actual
    report={'package':PACKAGE,'state':state,'app_model_sha256':hashes}
    (HERE/'runtime'/(args.capture+'.json')).write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    main()
