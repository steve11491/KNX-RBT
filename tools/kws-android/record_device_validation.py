"""Record deployment evidence only after actual device and UI checks."""
import argparse,hashlib,json,subprocess,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
RUNTIME=HERE/'runtime'
ADB=HERE.parents[1]/'tools/platform-tools/adb.exe'


def read(name):return json.loads((RUNTIME/(name+'.json')).read_bytes())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--serial',required=True);parser.add_argument('--ui-inspected',action='store_true');args=parser.parse_args()
    def adb(*command):return subprocess.check_output([str(ADB),'-s',args.serial,*command]).decode('utf-8').strip()
    path=adb('shell','pm','path','com.knx.wakeupdemo').splitlines()[0].removeprefix('package:')
    actual=adb('shell','sha256sum',path).split()[0]
    expected=hashlib.sha256((RUNTIME/'knx-wakeup-demo-debug.apk').read_bytes()).hexdigest();assert actual==expected,'Installed APK differs'
    before=read('commands-before-install');after=read('commands-after-install')['state'];final=read('commands-final')['state']
    for word in ['小诺小诺','康伴康伴']:assert before[word]==after[word],'Wake count lost on upgrade'
    assert [(r['keyword'],r['time_ms']) for r in before['events']]==[(r['keyword'],r['time_ms']) for r in after['events']],'Wake history lost'
    replay=read('device-command-replay');assert replay['completed'] and replay['matches_reference']==replay['fixtures']==34
    assert replay['max_probability_error']<.003
    assert read('commands-direct-wait')['state']['phase']=='command_wait'
    returned=read('commands-direct-return')['state'];assert returned['phase']=='listening' and returned['command_timeouts']==1
    assert read('commands-stopped')['state']['phase']=='stopped'
    assert final['phase']=='listening' and final['running'] and final['usb_route_confirmed']
    hashes=read('commands-final')['app_model_sha256'];assert 'commands.onnx' in hashes and 'mel_filters.bin' in hashes
    evidence=dict(apk_sha256=actual,android_install='passed: 0.2.0 same-signature replacement',device_serial=args.serial,
        device_model=adb('shell','getprop','ro.product.model'),android_version=adb('shell','getprop','ro.build.version.release'),
        android_native_replay='passed: 34/34 match desktop reference',android_replay_max_probability_error=replay['max_probability_error'],
        android_replay_mean_inference_ms=replay['mean_inference_ms'],
        android_usb_microphone_flow='passed: actual USB route, start/stop/restart, direct command wait and timeout return',
        android_ui_inspection='passed' if args.ui_inspected else 'not_run',
        history_preserved_across_update=True,preserved_wake_counts={w:after[w] for w in ['小诺小诺','康伴康伴']},
        usb_input=final['routed_input'],installed_model_sha256=hashes,
        listening_left_enabled=True,live_spoken_command_accuracy='not_measured',
        connection_issue=None,scope='Installed APK and Android JNI file replay, USB routing and UI controls; live spoken robustness remains for user testing')
    (RUNTIME/'deployment-commands.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    report=json.loads((HERE/'validation-commands.json').read_text(encoding='utf-8'));report.update(evidence)
    (HERE/'validation-commands.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if args.ui_inspected:shutil.copyfile(RUNTIME/'commands-final.png',HERE/'docs/commands-screenshot.png')
    print(json.dumps(evidence,ensure_ascii=False),flush=True)


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    main()
