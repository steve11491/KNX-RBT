"""Record observed live wake events; do not infer a recall denominator."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    evidence=HERE/'runtime/microphone-events-check.jsonl'
    rows=[json.loads(line) for line in evidence.read_text(encoding='utf-8').splitlines() if line.strip()]
    wakes=[r for r in rows if r.get('type')=='wake']
    levels=[r for r in rows if r.get('type')=='level']
    counts=Counter(r['keyword'] for r in wakes)
    if not counts['小诺小诺'] or not counts['康伴康伴']:
        raise RuntimeError('Both wake phrases have not been observed from the microphone')
    report={'date':'2026-12-10','device':'10.17.16.254:5555','usb_audio_device':'UGREEN CM564 USB Audio',
            'alsa_card_at_test':4,'alsa_pcm_device':0,'capture_hz':48000,'channels':1,'model_hz':16000,
            'provider':'cpu','threads':2,'threshold':0.25,'human_reported_test_done':True,
            'observation_scope':'initial_user_confirmed_snapshot_not_cumulative_session_total',
            'observed_wake_events':len(wakes),'observed_counts':dict(counts),
            'observed_audio_seconds':{word:[r['audio_s'] for r in wakes if r['keyword']==word] for word in counts},
            'actual_utterance_attempt_count':None,'recall':None,'real_product_acceptance':False,
            'maximum_observed_peak':max(r['peak'] for r in levels),
            'maximum_observed_clipped_fraction':max(r['clipped_fraction'] for r in levels),
            'latest_observed_processing_rtf':levels[-1]['processing_rtf'],
            'raw_audio_saved_by_live_process':False,'probe_recording_saved_separately':True,
            'default_test_duration_seconds':900,'native_usb_microphone_ready':True,
            'android_microphone_apk_integrated':False,'source_log_sha256':hashlib.sha256(evidence.read_bytes()).hexdigest()}
    latest=HERE/'runtime/microphone-events-latest.jsonl'
    if latest.is_file():
        recent=[json.loads(line) for line in latest.read_text(encoding='utf-8').splitlines() if line.strip()]
        recent_counts=Counter(r['keyword'] for r in recent if r.get('type')=='wake')
        report['later_session_snapshot']={'observed_wake_events':sum(recent_counts.values()),
                                          'observed_counts':dict(recent_counts),
                                          'source_log_sha256':hashlib.sha256(latest.read_bytes()).hexdigest()}
    (HERE/'microphone-test-summary.json').write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    overall_path=HERE/'deployment-summary.json'
    overall=json.loads(overall_path.read_text(encoding='utf-8'))
    overall['native_usb_microphone_ready']=True
    overall['real_microphone_smoke_test_observed']=True
    overall['microphone_test_summary']='microphone-test-summary.json'
    package=HERE/'runtime/knx-kws-rk3588-cpu-20261210.tar.gz'
    overall['package'].update(bytes=package.stat().st_size,sha256=hashlib.sha256(package.read_bytes()).hexdigest())
    overall_path.write_bytes((json.dumps(overall,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    main()
