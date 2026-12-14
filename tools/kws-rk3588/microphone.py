"""Start/status/stop the isolated live USB microphone wake-word test."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
ADB=HERE.parents[1]/'tools/platform-tools/adb.exe'
REMOTE='/data/local/tmp/knx-kws-20261210'


def adb(*args):
    return subprocess.run([str(ADB),'-s','10.17.16.254:5555',*args],check=True,capture_output=True,encoding='utf-8',errors='replace')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['start','status','stop'])
    parser.add_argument('--card',type=int)
    parser.add_argument('--seconds',type=int,default=900,help='Bounded test duration; 0 means until explicitly stopped')
    args=parser.parse_args()
    if args.seconds<0:parser.error('seconds must be non-negative')
    if args.action=='start':
        cards=adb('shell','cat /proc/asound/cards').stdout
        usb=[int(n) for n in re.findall(r'^\s*(\d+)\s+\[[^\]]+\]:\s+USB-Audio\b',cards,re.MULTILINE)]
        if args.card is None:
            if len(usb)!=1:raise RuntimeError(f'Expected one USB card, found {usb}; select --card explicitly')
            args.card=usb[0]
        if args.card not in usb:raise RuntimeError('Selected card is not a detected USB audio device')
        capabilities=adb('shell',f'cat /proc/asound/card{args.card}/stream0').stdout
        capture=capabilities.split('Capture:',1)[-1]
        if '48000' not in capture or 'Channels: 1' not in capture:
            raise RuntimeError('This runner requires mono 48kHz capture; adapt to the actual USB format')
        # Check status before updating a running binary.
        current=adb('shell',f'if [ -f {REMOTE}/mic_control.sh ]; then su 0 sh {REMOTE}/mic_control.sh status; fi')
        if '"running":true' in current.stdout:
            print(current.stdout)
            return
        adb('push',str(HERE/'runtime/bundle/bin/knx-kws-mic'),REMOTE+'/bin/knx-kws-mic')
        adb('push',str(HERE/'mic_control.sh'),REMOTE+'/mic_control.sh')
        adb('shell',f'chmod 755 {REMOTE}/bin/knx-kws-mic')
        started=adb('shell',f'su 0 sh {REMOTE}/mic_control.sh start {args.card} 0 {args.seconds}')
        print(started.stdout,flush=True)
        for _ in range(12):
            time.sleep(0.5)
            status=adb('shell',f'su 0 sh {REMOTE}/mic_control.sh status')
            if '"type":"listening"' in status.stdout and '"running":true' in status.stdout:
                session={'device':'10.17.16.254:5555','card':args.card,'capture_hz':48000,'model_hz':16000,
                         'requested_seconds':args.seconds,'raw_audio_saved':False,'status':'listening',
                         'observed_listening_at_utc':datetime.now(timezone.utc).isoformat(),
                         'verification':'USB capture and inference loop active; human wake-word check pending'}
                (HERE/'runtime/microphone-session.json').write_text(json.dumps(session,ensure_ascii=False,indent=2),encoding='utf-8')
                print(status.stdout,flush=True)
                return
        raise RuntimeError('Microphone process did not report listening: '+status.stdout+status.stderr)
    else:
        result=adb('shell',f'su 0 sh {REMOTE}/mic_control.sh {args.action}')
        print(result.stdout,flush=True)
        if result.stderr:print(result.stderr,flush=True)


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    main()
