"""Write aggregate handoff status and verify the deployed CPU artifact hashes."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUNTIME=HERE/'runtime'
REMOTE='/data/local/tmp/knx-kws-20261210'
ADB=ROOT/'tools/platform-tools/adb.exe'


def read(name):return json.loads((RUNTIME/name).read_text(encoding='utf-8'))


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def command(*args):
    return subprocess.run([str(ADB),'-s','10.17.16.254:5555',*args],check=True,capture_output=True,encoding='utf-8',errors='replace').stdout


def main():
    cpu=read('cpu-bundled-2threads-summary.json')
    if not cpu['migration_regression_passed'] or cpu['positive_hits']!=65 or cpu['false_activation_events']:
        raise RuntimeError('CPU migration was not verified')
    tests=[]
    for name in ['cpu-bundled-2threads-summary.json','cpu-bundled-1threads-summary.json',
                 'rknn-bundled-1threads-summary.json','rknn232-opt3-vendor-1threads-first3-summary.json']:
        data=read(name)
        data.pop('disagreements',None)
        data['test_record']=name
        data['migration_regression_passed']=data['pc_event_disagreements']==0
        tests.append(data)
    archive=RUNTIME/'knx-kws-rk3588-cpu-20261210.tar.gz'
    report={'date':'2026-12-10','device':'10.17.16.254:5555','board':'ZC-3588A',
            'os':'Android 12','abi':'arm64-v8a','remote_directory':REMOTE,
            'model_stage':'stage_12db','keywords':['小诺小诺','康伴康伴'],
            'recommended_provider':'cpu','recommended_threads':2,'threshold':0.25,'keywords_score':1.0,
            'native_file_streaming_ready':True,'microphone_application_integrated':False,
            'rknn_conversion_accepted':False,'real_product_acceptance':False,
            'vendor_rknn_runtime':'2.3.2 (429f97ae6b@2025-04-09T09:08:16)',
            'bundled_rknn_runtime':'2.2.0 (c195366594@2024-09-14T12:16:37)',
            'system_libraries_or_existing_apk_modified':False,
            'rknn_findings':['Toolkit 2.1 export returned success but logged unsupported dataconvert type -1',
                             'Vendor runtime 2.3.2 crashed in rknn_run for the Toolkit 2.1 model',
                             'Bundled runtime 2.2.0 executed the Toolkit 2.1 model but missed all 65 positives',
                             'Toolkit 2.3.2 optimization 0 and 3 logged Unkown op target: 0',
                             'Toolkit 2.3.2 optimization 3 plus vendor runtime missed all 3 positive smoke samples',
                             'Precise conversion/operator/numerical root cause remains unconfirmed'],
            'tests':tests,'package':{'filename':archive.name,'bytes':archive.stat().st_size,
                                     'sha256':digest(archive),'datasets_included':False},
            'onnx_files':{},'native_binary_sha256':digest(RUNTIME/'bundle/bin/knx-kws')}
    for path in (RUNTIME/'bundle/models/onnx').glob('*.onnx'):
        remote=REMOTE+'/models/onnx/'+path.name
        actual=command('shell','sha256sum '+remote).split()[0]
        if actual!=digest(path):raise RuntimeError('Board model integrity failure')
        report['onnx_files'][path.name]=actual
    microphone_summary=HERE/'microphone-test-summary.json'
    if microphone_summary.is_file():
        microphone=json.loads(microphone_summary.read_text(encoding='utf-8'))
        report['native_usb_microphone_ready']=microphone['native_usb_microphone_ready']
        report['real_microphone_smoke_test_observed']=True
        report['microphone_test_summary']='microphone-test-summary.json'
    actual=command('shell','sha256sum '+REMOTE+'/bin/knx-kws').split()[0]
    if actual!=report['native_binary_sha256']:raise RuntimeError('Board executable changed')
    text=json.dumps(report,ensure_ascii=False,indent=2)+'\n'
    (HERE/'deployment-summary.json').write_bytes(text.encode('utf-8'))
    command('push',str(HERE/'deployment-summary.json'),REMOTE+'/DEPLOYMENT_STATUS.json')
    command('push',str(RUNTIME/'knx-kws-rk3588-cpu-20261210/run.sh'),REMOTE+'/run-cpu.sh')
    for name in ['rknn','rknn232','rknn232-opt3']:
        folder=RUNTIME/'bundle/models'/name
        state={'accepted':False,'scope':'experimental_only','reason':'RKNN accuracy validation failed or compilation diagnostics unresolved'}
        (folder/'VALIDATION_FAILED.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    print(json.dumps({'status':'CPU file-streaming deployment verified','remote_directory':REMOTE,
                      'onnx_sha256_checks':'passed','native_binary_sha256_check':'passed',
                      'recommended_threads':2,'rknn_accepted':False,'package_sha256':report['package']['sha256']},ensure_ascii=False))


if __name__=='__main__':main()
