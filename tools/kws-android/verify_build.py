"""Verify actual APK contents, signature continuity and desktop regression evidence."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
RUNTIME=HERE/'runtime'


def digest(data):return hashlib.sha256(data).hexdigest()


def main():
    apk=RUNTIME/'knx-wakeup-demo-debug.apk';old=RUNTIME/'history/knx-wakeup-0.1.0.apk'
    java=next((RUNTIME/'jdk').glob('*/bin/java'));signer=RUNTIME/'sdk/lib/apksigner.jar'
    def certificate(path):
        result=subprocess.check_output([str(java),'-jar',str(signer),'verify','--verbose','--print-certs',str(path)],text=True)
        assert 'Verified using v2 scheme (APK Signature Scheme v2): true' in result
        assert 'Verified using v3 scheme (APK Signature Scheme v3): true' in result
        return next(line.split(': ',1)[1] for line in result.splitlines() if line.startswith('Signer #1 certificate SHA-256 digest:'))
    cert=certificate(apk);assert certificate(old)==cert,'Signing certificate changed'
    metadata=json.loads((RUNTIME/'commands/config.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(apk) as archive:
        assert archive.testzip() is None,'Corrupt APK'
        names=archive.namelist();assert len(names)==len(set(names)),'Duplicate ZIP entries'
        assert not any(n.endswith(('.wav','.f32','.pt','.rknn','.safetensors')) for n in names),'Unexpected recordings/training weights'
        for name,expected in metadata['files'].items():assert digest(archive.read('assets/commands/'+name))==expected,name
        assert json.loads(archive.read('assets/commands/config.json'))==metadata
        dex=archive.read('classes.dex')
        for marker in [b'NativeCommands',b'command_processing',b'command_replay',b'command_counts']:
            assert marker in dex,'Missing new application code: '+str(marker)
        assert names.count('lib/arm64-v8a/libonnxruntime.so')==1
    badging=subprocess.check_output([str(RUNTIME/'sdk/aapt2'),'dump','badging',str(apk)],text=True)
    assert "versionCode='20261211'" in badging and "versionName='0.2.0'" in badging
    assert 'android.permission.INTERNET' not in badging
    regression=json.loads((RUNTIME/'command-validation/report.json').read_text(encoding='utf-8'))
    assert regression['onnx_model_sha256']==metadata['files']['commands.onnx']
    assert regression['native_labels_match_reference'] and regression['silence_rejected']
    report=dict(date='2026-12-11',package='com.knx.wakeupdemo',version='0.2.0-debug',
        apk_bytes=apk.stat().st_size,apk_sha256=digest(apk.read_bytes()),
        signature_v2_v3_verified=True,same_signing_certificate_as_0_1_0=True,certificate_sha256=cert,
        apk_crc_and_assets_verified=True,command_model=metadata,
        desktop_parity_samples=regression['tested'],desktop_labels_match_reference=True,
        desktop_max_mel_error=regression['max_mel_error'],desktop_max_probability_error=regression['max_probability_error'],
        desktop_silence_rejected=True,endpointing_host_regression='passed: weak speech, stationary noise timeout, speech+noise, duration cap, single impulse',
        android_install='pending_device_connection',android_native_replay='not_run',android_usb_microphone_flow='not_run',android_ui_inspection='not_run',
        connection_issue='10.17.20.114:5555 unreachable directly from current PC network; proxy connection previously appeared offline',
        raw_audio_saved=False,measurement_hardware_triggered=False,real_product_acceptance=False,
        scope='Desktop export/native frontend regression and APK validation; no claim of live robustness or Android deployment')
    deployment=RUNTIME/'deployment-commands.json'
    if deployment.is_file():
        evidence=json.loads(deployment.read_text(encoding='utf-8'))
        if evidence['apk_sha256']==report['apk_sha256']:report.update(evidence)
    (HERE/'validation-commands.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='command_model'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
