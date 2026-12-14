"""Remove -6dB generated clips, merge the latest age-voice variants, and reuse valid features."""
from collections import Counter,defaultdict
import os
import shutil
from common import *
from curate_policy import safe_path,write_lines
from sampling import balanced_weights

REVISION='positive-snr-designed-primary-v3'
PREVIOUS=OUT.parent/'当前训练集_合成年龄为主_无0dB_20261211'
LATEST=OUT.parent/'合成年龄人声_多噪声多距离_33660条_20261211'
ACTIVE=OUT.parent/'当前训练集_6至30dB_20261211'
BATCHES=[OUT,OUT.parent/'场景距离补充43728条_20261211',LATEST]
ALLOWED=[6,12,18,24,30]


def snapshot(folder):
    target=folder/'metadata-history/before-positive-snr-v3'
    target.mkdir(parents=True,exist_ok=True)
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in ('.json','.jsonl','.md','.html','.js') and not (target/p.name).exists():
            shutil.copy2(p,target/p.name)
    return target


def summarize(rows):
    errors=[abs(r['snr_target_db']-r.get('snr_measured_db',r.get('snr_measured_saved_pcm_active_db'))) for r in rows if r.get('snr_target_db') is not None]
    return dict(total=len(rows),generated=len(rows),complete=True,revision=REVISION,
        hours=sum(r['duration'] for r in rows)/3600,total_hours=sum(r['duration'] for r in rows)/3600,
        split=dict(Counter(r['split'] for r in rows)),classes=dict(Counter(r['class_key'] for r in rows)),
        families=dict(Counter(r['family'] for r in rows)),age_styles=dict(Counter(r['age_style'] for r in rows)),
        scenes=dict(Counter(r['scene'] for r in rows)),snr_target_db=dict(Counter(str(r.get('snr_target_db')) for r in rows)),
        snr_db=dict(Counter(str(r.get('snr_target_db')) for r in rows)),max_snr_error_db=max(errors),
        human_review_completed=False)


def set_weights(rows):
    training=[r for r in rows if r['split']=='train']
    for r,w in zip(training,balanced_weights(training)):
        r['sampling_weight']=float(w)
    return training


def reuse_previous_features(records,old_records):
    import numpy as np
    from model import FEATURE_DIM
    cache=ACTIVE/'features'
    cache.mkdir(exist_ok=True)
    desired=hashlib.sha256(json.dumps(dict(items=[dict(id=r['id'],sha256=r['sha256']) for r in records],frontend_sha256=sha(HERE/'model.py')),sort_keys=True).encode()).hexdigest()
    target_meta=cache/'metadata.json'
    if target_meta.exists():
        info=json.loads(target_meta.read_text(encoding='utf-8'))
        assert info['fingerprint']==desired
        return info.get('reused_prefix_samples',0)
    source_meta=json.loads((PREVIOUS/'features/metadata.json').read_text(encoding='utf-8'))
    old_fingerprint=hashlib.sha256(json.dumps(dict(items=[dict(id=r['id'],sha256=r['sha256']) for r in old_records],frontend_sha256=sha(HERE/'model.py')),sort_keys=True).encode()).hexdigest()
    assert source_meta['fingerprint']==old_fingerprint and source_meta['completed']==len(old_records)
    indices=[i for i,r in enumerate(old_records) if r.get('snr_target_db') in (None,*ALLOWED)]
    assert len(indices)==44925
    assert [(records[j]['id'],records[j]['sha256']) for j in range(len(indices))]==[(old_records[i]['id'],old_records[i]['sha256']) for i in indices]
    source=np.memmap(PREVIOUS/'features/pooled.f16',dtype='float16',mode='r',shape=(len(old_records),FEATURE_DIM))
    target=np.memmap(cache/'pooled.f16',dtype='float16',mode='w+',shape=(len(records),FEATURE_DIM))
    for start in range(0,len(indices),2048):
        target[start:start+len(indices[start:start+2048])]=source[indices[start:start+2048]]
    target.flush()
    write_json(target_meta,dict(fingerprint=desired,completed=len(indices),shape=[len(records),FEATURE_DIM],
        frontend_version=1,encoder='Whisper base multilingual frozen',pooling='mean_std_1_2_4_bins',
        reused_prefix_samples=len(indices),reused_from=str(PREVIOUS/'features'),
        original_manifest=str(PREVIOUS/'metadata-history/before-positive-snr-v3/dataset.jsonl')))
    print(f'Reused {len(indices)} verified, retained speech features',flush=True)
    return len(indices)


def main():
    import soundfile as sf
    import augment
    ACTIVE.mkdir(parents=True,exist_ok=True)
    old_snapshot=snapshot(PREVIOUS)
    old_records=read_records(old_snapshot/'dataset.jsonl')
    assert len(old_records)==50277
    combined=[]
    removed_total=0
    for batch in BATCHES:
        history=snapshot(batch)
        original=read_records(history/'dataset.jsonl')
        retained=[]
        removed=[]
        for number,r in enumerate(original,1):
            if number%5000==0:
                print(f'Checking {batch.name}: {number}/{len(original)}',flush=True)
            path=safe_path(batch,r['wav'])
            if r.get('snr_target_db')==-6:
                if path.exists():
                    assert sha(path)==r['sha256']
                    path.unlink()
                    if path.parent.name=='snr-6' and not any(path.parent.iterdir()):
                        path.parent.rmdir()
                removed.append(r)
                continue
            assert r.get('snr_target_db') in (None,*ALLOWED) and r['family']!='cosy_clone'
            assert path.is_file() and sha(path)==r['sha256']
            info=sf.info(path)
            assert info.samplerate==SR and info.channels==1 and info.subtype=='PCM_16'
            item=dict(r,duration=info.duration)
            item.pop('sampling_weight',None)
            retained.append(item)
            combined.append(dict(item,wav=os.path.relpath(path,ACTIVE).replace('\\','/'),source_batch=batch.name,
                age_style='壮年感' if item['age_style']=='中年感' else item['age_style']))
        summary=summarize(retained)
        summary.update(previous_total=len(original),removed_minus6_db=len(removed),retained_snr_db=ALLOWED)
        if batch==LATEST:
            summary.update(baseline_synthetic_utterances=187,baseline_description_groups=12,real_voice_foregrounds=0,new_timbres_generated=0)
        write_lines(batch/'dataset.jsonl',retained)
        if (batch/'manifest.jsonl').exists():
            write_lines(batch/'manifest.jsonl',retained)
        write_lines(batch/'removed-minus6-db.jsonl',removed)
        write_json(batch/'summary.json',summary)
        write_json(batch/'dataset-summary.json',summary)
        write_json(batch/'active-policy.json',dict(revision=REVISION,exclude_snr_db=[-6,0],exclude_families=['cosy_clone'],
            retained_snr_db=ALLOWED,historical_generation_config='metadata-history/before-positive-snr-v3'))
        write_json(batch/'qa.json',dict(status='passed',samples=len(retained),negative_or_zero_snr_samples=0,
            all_hashes_checked=True,all_formats_checked=True))
        previous_out=augment.OUT
        try:
            if batch==LATEST:
                from augment_synthetic_voices import index as synthetic_index
                synthetic_index(batch,retained,json.loads((batch/'parents.json').read_text(encoding='utf-8')))
            else:
                augment.OUT=batch
                augment.write_index(retained)
        finally:
            augment.OUT=previous_out
        (batch/'README.md').write_text(f'''# 当前保留音频 · SNR 6/12/18/24/30dB

本批现保留{len(retained):,}条，移除{len(removed):,}条-6dB。0dB已在前次修订中删除。
其余波形保持原样，原始真人录音未改写。纯背景与干净语音的SNR为空值，均保留。
历史生成配置与原始说明在 `metadata-history`；目录名中的旧数量是批次编号，当前数量以 `summary.json` 为准。
本批与其他两批已合入同级 `当前训练集_6至30dB_20261211`，按原声音分组训练和测试。
''',encoding='utf-8')
        removed_total+=len(removed)
        print(json.dumps(dict(batch=batch.name,removed_minus6=len(removed),retained=len(retained)),ensure_ascii=False),flush=True)
    assert len(combined)==72975 and removed_total==10962
    assert len({r['id'] for r in combined})==len(combined) and len({r['sha256'] for r in combined})==len(combined)
    groups=defaultdict(set)
    for r in combined:
        groups[r['split_group']].add(r['split'])
        assert r.get('snr_target_db') in (None,*ALLOWED)
        if r['split_group']=='real3':
            assert r['split']=='test'
    assert all(len(s)==1 for s in groups.values())
    training=set_weights(combined)
    write_lines(ACTIVE/'dataset.jsonl',combined)
    write_lines(ACTIVE/'train-balanced.jsonl',training)
    for split in ('val','test'):
        write_lines(ACTIVE/f'{split}.jsonl',[r for r in combined if r['split']==split])
    policy=json.loads((old_snapshot/'policy.json').read_text(encoding='utf-8'))
    policy.update(revision=REVISION,excluded_snr_db=[-6,0],allowed_snr_db=ALLOWED,
        latest_synthetic_noise_variants_included=True,negative_snr_samples_allowed=False)
    write_json(ACTIVE/'policy.json',policy)
    (ACTIVE/'labels.json').write_bytes((OUT/'labels.json').read_bytes())
    summary=summarize(combined)
    summary.update(removed_minus6_db=removed_total,removed_zero_db=10752,quarantined_clones=7227,
        previous_retained_samples=44925,latest_synthetic_variants_added=28050)
    write_json(ACTIVE/'dataset-summary.json',summary)
    write_json(ACTIVE/'qa.json',dict(status='passed',samples=len(combined),zero_db_samples=0,minus6_db_samples=0,
        all_hashes_checked=True,all_formats_checked=True,exact_wave_duplicates=0,group_leakage=False,
        test_speaker_in_training=False,sampling_probability_sum=sum(r['sampling_weight'] for r in training)))
    # Retire the former current manifest too, so it cannot reintroduce -6dB on a later merge.
    previous_rows=[dict(r,wav=os.path.relpath((ACTIVE/r['wav']).absolute(),PREVIOUS).replace('\\','/')) for r in combined[:44925]]
    previous_train=set_weights(previous_rows)
    write_lines(PREVIOUS/'dataset.jsonl',previous_rows)
    write_lines(PREVIOUS/'train-balanced.jsonl',previous_train)
    for split in ('val','test'):
        write_lines(PREVIOUS/f'{split}.jsonl',[r for r in previous_rows if r['split']==split])
    write_json(PREVIOUS/'dataset-summary.json',summarize(previous_rows))
    old_policy=json.loads((PREVIOUS/'policy.json').read_text(encoding='utf-8'))
    old_policy.update(excluded_snr_db=[-6,0],superseded_by=str(ACTIVE))
    write_json(PREVIOUS/'policy.json',old_policy)
    write_json(PREVIOUS/'qa.json',dict(status='passed',samples=len(previous_rows),negative_or_zero_snr_samples=0,superseded_by=str(ACTIVE)))
    (PREVIOUS/'README.md').write_text('# 历史模型目录\n\n该目录原模型为包含-6dB的历史实验。现保留44,925条正值SNR及干净/背景样本清单，当前完整训练集及新模型位于：\n\n'+str(ACTIVE)+'\n\n原清单和报告保存在 metadata-history。\n',encoding='utf-8')
    (PREVIOUS/'模型已更新.md').write_text('该目录模型是历史版本。当前模型与完整保留数据位于：\n\n'+str(ACTIVE)+'\n',encoding='utf-8')
    previous_out=augment.OUT
    try:
        for directory,rows in [(PREVIOUS,previous_rows),(ACTIVE,combined)]:
            augment.OUT=directory
            augment.write_index(rows)
    finally:
        augment.OUT=previous_out
    summary['reused_feature_samples']=reuse_previous_features(combined,old_records)
    write_json(ACTIVE/'dataset-summary.json',summary)
    write_json(HERE/'active-dataset.json',dict(root=str(ACTIVE),revision=REVISION))
    (ACTIVE/'README.md').write_text(f'''# 当前六功能训练集 · 保留6至30dB并训练

移除了三批数据中全部{removed_total:,}条-6dB，继续排除0dB和真人参考克隆派生项。
其余波形保留，并合入最新28,050条合成年龄人声的噪声/距离变体，当前共72,975条。
保留SNR：6/12/18/24/30dB，以及干净语音、纯背景的空SNR值。
训练/验证/测试：{summary['split']['train']:,}/{summary['split']['val']:,}/{summary['split']['test']:,}。

功能指令采样仍是合成年龄音色80%、真人20%；合成内部按年龄、男女、声音描述与父语音均衡。
真人1、2用于训练，真人3及其所有变体只作固定测试。声音描述分组和背景时间分区沿用之前设置。
相同父语音的更多变体不会增加它作为独立说话人的采样权重。

`dataset.jsonl` 引用三批现存WAV，`train-balanced.jsonl` 带训练采样权重。
`policy.json` 和 `qa.json` 记录过滤及隔离校验；`试听索引.html` 支持筛选。
模型训练和推理默认由 `tools/local-commands/active-dataset.json` 指向本目录。
历史缓存中仅复用仍保留、哈希及前端版本均匹配的44,925条特征；最新28,050条重新提取。
固定真人测试组之前已被查看，属于开发回归，不是全新盲测；正式验收仍需更多独立真人和实机场地。
''',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
