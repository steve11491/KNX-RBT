"""Run JNI/ONNX file regression on an already connected debug Android device."""
import argparse,json,os,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ADB=HERE.parents[1]/'tools/platform-tools/adb.exe'
PACKAGE='com.knx.wakeupdemo'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--serial',default=os.environ.get('ANDROID_SERIAL'));args=parser.parse_args()
    prefix=[str(ADB),*(['-s',args.serial] if args.serial else [])]
    def adb(*command,check=True):return subprocess.run([*prefix,*command],capture_output=True,check=check,timeout=45).stdout
    fixtures=HERE/'runtime/command-validation';manifest=json.loads((fixtures/'replay.json').read_text(encoding='utf-8'))
    # Preserve a running test session. Replay is deliberately performed with capture stopped.
    adb('shell','am','force-stop',PACKAGE)
    adb('shell','run-as',PACKAGE,'mkdir','-p','files/replay')
    for name in ['replay.json']+[r['file'] for r in manifest]:
        temporary='/data/local/tmp/knx-command-fixture'
        adb('push',str(fixtures/name),temporary)
        adb('shell','run-as',PACKAGE,'cp',temporary,'files/replay/'+name)
    adb('shell','rm','-f','/data/local/tmp/knx-command-fixture')
    adb('shell','run-as',PACKAGE,'rm','-f','files/command-replay-result.json')
    adb('shell','am','start','-n',PACKAGE+'/.MainActivity','--ez','command_replay','true')
    deadline=time.monotonic()+360
    while time.monotonic()<deadline:
        raw=adb('shell','run-as',PACKAGE,'cat','files/command-replay-result.json',check=False)
        if raw.strip().startswith(b'{'):
            report=json.loads(raw);(HERE/'runtime/device-command-replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            if not report.get('completed') or report['matches_reference']!=len(manifest) or report['max_probability_error']>.003:
                raise RuntimeError('Device replay mismatch: '+str(report))
            adb('shell','run-as',PACKAGE,'rm','-f',*['files/replay/'+r['file'] for r in manifest],'files/replay/replay.json')
            adb('shell','run-as',PACKAGE,'rmdir','files/replay')
            print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False));return
        time.sleep(2)
    raise RuntimeError('Device replay timed out')


if __name__=='__main__':main()
