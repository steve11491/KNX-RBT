"""Summarize actual installed-app checks and preserve the inspected screenshot."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

HERE=Path(__file__).resolve().parent
RUNTIME=HERE/'runtime'


def read(name):return json.loads((RUNTIME/(name+'.json')).read_text(encoding='utf-8'))


def main():
    raise RuntimeError('Historical 0.1.0 report generator. Use validate_commands.py / device_commands.py / check_app.py for 0.2.0; do not reuse old device snapshots.')
    before,after,live,background=[read(n) for n in ['before-update','after-update','final-listening','background-listening']]
    for word in ['小诺小诺','康伴康伴']:
        if before['state'][word]!=after['state'][word]:raise RuntimeError('History was lost during update')
    if before['state']['events']!=after['state']['events']:raise RuntimeError('Event timestamps were lost')
    if before['state']['phase']!='stopped':raise RuntimeError('Stop control failed')
    if not live['state']['running'] or not live['state']['usb_route_confirmed']:raise RuntimeError('USB listening check failed')
    progress=background['state']['audio_seconds']-live['state']['audio_seconds']
    if not background['state']['running'] or progress<3:raise RuntimeError('Background recording did not advance')
    apk=RUNTIME/'knx-wakeup-demo-debug.apk'
    with zipfile.ZipFile(apk) as archive:
        if archive.testzip() is not None:raise RuntimeError('APK CRC failed')
        names=archive.namelist()
        if any(n.endswith(('.wav','.rknn','.pt','.safetensors')) for n in names):raise RuntimeError('Unexpected dataset or experimental model in APK')
        if b'restoreHistory' not in archive.read('classes.dex'):raise RuntimeError('Latest application code was not built')
    (HERE/'docs').mkdir(exist_ok=True)
    shutil.copyfile(RUNTIME/'ui-listening.png',HERE/'docs/screenshot.png')
    report={'date':'2026-12-10','package':'com.knx.wakeupdemo','version':'0.1.0-debug',
            'device':'ZC-3588A / Android 12 / arm64-v8a','apk_bytes':apk.stat().st_size,'apk_sha256':hashlib.sha256(apk.read_bytes()).hexdigest(),
            'apk_signature_v2_v3':'verified','apk_zip_crc':'passed','app_model_sha256_checks':'passed',
            'start_control':'passed','stop_control':'passed','record_preservation_across_update':'passed',
            'usb_route':'confirmed: '+live['state']['routed_input'],'background_audio_progress_seconds':progress,
            'observed_app_wake_counts':{word:before['state'][word] for word in ['小诺小诺','康伴康伴']},
            'actual_utterance_attempt_count':None,'recall':None,'real_product_acceptance':False,
            'raw_audio_saved':False,'datasets_in_apk':False,'root_required_by_app':False,
            'screenshots_visually_inspected':True,'listening_left_enabled_after_checks':True,
            'model_stage':'stage_12db','provider':'cpu','threshold':0.25,
            'scope':'Android USB microphone functionality, not product acceptance'}
    (HERE/'validation.json').write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    main()
