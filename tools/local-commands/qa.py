"""Final data integrity and leakage checks, independent of training metrics."""
from collections import defaultdict,Counter
from common import *
import soundfile as sf


def main():
    global OUT
    OUT=active_dataset_root()
    records=read_records(OUT/'dataset.jsonl')
    summary=json.loads((OUT/'dataset-summary.json').read_text(encoding='utf-8'))
    assert len(records)==summary['total']
    if not (OUT/'policy.json').exists():
        assert len(records)==summary['parents']*93+720
    else:
        policy=json.loads((OUT/'policy.json').read_text(encoding='utf-8'))
        assert not any(r.get('snr_target_db') in policy.get('excluded_snr_db',[0]) or r['family']=='cosy_clone' for r in records)
    assert len({r['id'] for r in records})==len(records)
    group_splits=defaultdict(set)
    hash_splits=defaultdict(set)
    parent_splits=defaultdict(set)
    original_test_parents=set()
    maximum_duration=0
    for i,r in enumerate(records):
        path=OUT/r['wav']
        assert sha(path)==r['sha256'],f'Hash mismatch: {path}'
        info=sf.info(path)
        assert info.samplerate==SR and info.channels==1 and info.subtype=='PCM_16'
        assert abs(info.duration-r['duration'])<1/SR
        maximum_duration=max(maximum_duration,info.duration)
        assert r['class_key']==CLASSES[r['class_id']][0]
        group_splits[r['split_group']].add(r['split'])
        hash_splits[r['sha256']].add(r['split'])
        parent_splits[r['parent_id']].add(r['split'])
        if r['split_group']=='real3':
            assert r['split']=='test'
            original_test_parents.add(r['parent_id'])
        meta=r.get('noise_metadata')
        if meta and 'split_region' in meta:
            lo,hi=meta['split_region']
            assert lo<=meta['crop_start'] and meta['crop_start']+meta['crop_samples']<=hi
        if r.get('snr_target_db') is not None:
            assert abs(r['snr_target_db']-r.get('snr_measured_db',r.get('snr_measured_saved_pcm_active_db')))<.2
        if i%4000==0:
            print(f'QA {i+1}/{len(records)}',flush=True)
    assert len(original_test_parents)==12
    assert all(len(v)==1 for v in group_splits.values())
    assert all(len(v)==1 for v in parent_splits.values())
    assert all(len(v)==1 for v in hash_splits.values())
    for split in ('train','val','test'):
        assert {r['class_id'] for r in records if r['split']==split}==set(range(7))
    result=dict(status='passed',samples=len(records),test_original_parents=12,
        source_group_leakage=False,parent_leakage=False,exact_waveform_leakage=False,
        all_hashes_checked=True,all_formats_checked=True,max_saved_duration_seconds=maximum_duration,
        snr_max_error_db=max(abs(r['snr_target_db']-r.get('snr_measured_db',r.get('snr_measured_saved_pcm_active_db'))) for r in records if r.get('snr_target_db') is not None))
    write_json(OUT/'qa.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
