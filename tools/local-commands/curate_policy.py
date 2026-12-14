"""Remove 0dB generated WAVs, quarantine real-voice clones, and publish revised data."""
from collections import Counter,defaultdict
import os
import shutil
from functools import lru_cache
from common import *
from sampling import balanced_weights

REVISION='no-zero-designed-primary-v2'
ACTIVE=OUT.parent/'当前训练集_合成年龄为主_无0dB_20261211'
HISTORY=ROOT/'音频/本地功能/历史排除/真人克隆派生_20261211'
BATCHES=[(OUT,'dataset.jsonl'),(OUT.parent/'场景距离补充43728条_20261211','manifest.jsonl')]


@lru_cache(maxsize=4096)
def resolved_directory(path):
    return Path(path).resolve()


def safe_path(root,relative):
    root=resolved_directory(str(root))
    candidate=root/relative
    path=resolved_directory(str(candidate.parent))/candidate.name
    path.relative_to(root)
    if path.suffix.lower()!='.wav':
        raise ValueError(f'Expected generated WAV, got {path}')
    return path


def snapshot(batch,manifest):
    destination=batch/'metadata-history/before-policy-v2'
    destination.mkdir(parents=True,exist_ok=True)
    for p in batch.iterdir():
        if p.is_file() and p.suffix.lower() in ('.json','.jsonl','.md','.html','.js'):
            target=destination/p.name
            if not target.exists():
                shutil.copy2(p,target)
    return read_records(destination/manifest)


def write_lines(path,rows):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')


def update_batch(batch,records,original,removed,moved):
    summary=dict(total=len(records),generated=len(records),revision=REVISION,
        split=dict(Counter(r['split'] for r in records)),classes=dict(Counter(r['class_key'] for r in records)),
        family=dict(Counter(r['family'] for r in records)),age_styles=dict(Counter(r['age_style'] for r in records)),
        snr_target_db=dict(Counter(str(r.get('snr_target_db')) for r in records)),
        hours=sum(r.get('duration',r.get('duration_seconds',0)) for r in records)/3600,
        previous_total=len(original),removed_zero_db=len(removed),quarantined_clones=len(moved),
        source_group_leakage=False,human_review_completed=False,original_model_status='historical_pre_policy_v2')
    write_json(batch/'dataset-summary.json',summary)
    write_json(batch/'summary.json',summary)
    write_lines(batch/'dataset.jsonl',records)
    if (batch/'manifest.jsonl').exists():
        write_lines(batch/'manifest.jsonl',records)
    write_lines(batch/'removed-zero-db.jsonl',removed)
    write_lines(batch/'excluded-real-clones.jsonl',moved)
    config=json.loads((batch/('augmentation-config.json' if batch==OUT else 'generation-config.json')).read_text(encoding='utf-8'))
    write_json(batch/'active-policy.json',dict(revision=REVISION,exclude_snr_db=[0],exclude_families=['cosy_clone'],
        retained_snr_db=sorted({r['snr_target_db'] for r in records if r.get('snr_target_db') is not None}),
        historical_generation_config='metadata-history/before-policy-v2',generation_config_status='historical_not_active'))
    # Keep the original generator config as provenance; current selection is explicit.
    for name in ('README.md','训练报告.md'):
        p=batch/name
        if p.exists():
            old=(batch/'metadata-history/before-policy-v2'/name).read_text(encoding='utf-8')
            p.write_text('> 数据已按用户要求修订：已移除0dB及真人参考克隆派生项。下文为历史生成/训练记录，当前数量请看 summary.json；当前训练集见同级“当前训练集_合成年龄为主_无0dB_20261211”。\n\n'+old,encoding='utf-8')
    # Rebuild the batch-level index instead of leaving links to deleted files.
    import augment
    old_out=augment.OUT
    try:
        augment.OUT=batch
        augment.write_index(records)
    finally:
        augment.OUT=old_out
    write_json(batch/'qa.json',dict(status='passed',revision=REVISION,samples=len(records),zero_db_samples=0,cosy_clone_samples=0,
        all_hashes_checked=True,all_formats_checked=True,source_group_leakage=False))
    return summary


def main():
    if (HERE/'active-dataset.json').exists() and json.loads((HERE/'active-dataset.json').read_text(encoding='utf-8')).get('revision')=='positive-snr-designed-primary-v3':
        from prepare_positive_training import main as prepare_positive
        prepare_positive()
        return
    import soundfile as sf
    ACTIVE.mkdir(parents=True,exist_ok=True)
    HISTORY.mkdir(parents=True,exist_ok=True)
    combined=[]
    summaries=[]
    for batch,manifest in BATCHES:
        originals=snapshot(batch,manifest)
        retained,zero,clones=[],[],[]
        for number,r in enumerate(originals,1):
            if number%5000==0:
                print(f'Curating {batch.name}: {number}/{len(originals)}',flush=True)
            relative=r.get('wav',r.get('wav16k'))
            source=safe_path(batch,relative)
            if r.get('snr_target_db')==0:
                zero.append(r)
                if source.exists():
                    assert sha(source)==r.get('sha256',r.get('sha256_16k'))
                    source.unlink() # finite, verified generated file; original recordings untouched
                    if source.parent.name=='snr0' and not any(source.parent.iterdir()):
                        source.parent.rmdir()
                continue
            if r['family']=='cosy_clone':
                clones.append(r)
                target=safe_path(HISTORY/batch.name,relative)
                target.parent.mkdir(parents=True,exist_ok=True)
                if source.exists():
                    assert sha(source)==r.get('sha256',r.get('sha256_16k'))
                    if target.exists():
                        assert sha(target)==sha(source)
                        source.unlink()
                    else:
                        source.replace(target)
                else:
                    assert target.exists() and sha(target)==r.get('sha256',r.get('sha256_16k'))
                continue
            assert source.is_file() and sha(source)==r.get('sha256',r.get('sha256_16k'))
            info=sf.info(source)
            assert info.channels==1 and info.samplerate==SR and info.subtype=='PCM_16'
            item=dict(r,wav=relative,sha256=r.get('sha256',r.get('sha256_16k')),duration=info.duration)
            retained.append(item)
            combined.append(dict(item,wav=os.path.relpath(source,ACTIVE).replace('\\','/'),source_batch=batch.name,
                age_style='壮年感' if item['age_style']=='中年感' else item['age_style']))
        summaries.append(update_batch(batch,retained,originals,zero,clones))
        print(json.dumps(dict(batch=batch.name,remaining=len(retained),removed_zero_db=len(zero),quarantined_clones=len(clones)),ensure_ascii=False),flush=True)
    assert len(combined)==50277
    assert not any(r.get('snr_target_db')==0 or r['family']=='cosy_clone' for r in combined)
    groups=defaultdict(set)
    for r in combined:
        groups[r['split_group']].add(r['split'])
        if r['family']=='real':
            assert r['split']==('test' if r['split_group']=='real3' else 'train')
    assert all(len(s)==1 for s in groups.values())
    assert len({r['sha256'] for r in combined})==len(combined)
    training=[r for r in combined if r['split']=='train']
    weights=balanced_weights(training)
    for r,w in zip(training,weights):
        r['sampling_weight']=float(w)
    family_mass=defaultdict(float)
    age_mass=defaultdict(float)
    for r in training:
        if r['class_id']<6:
            family_mass[r['family']]+=r['sampling_weight']*7/6
            if r['family']=='qwen_design':
                age_mass[r['age_style']]+=r['sampling_weight']*7/6/.8
    assert abs(family_mass['qwen_design']-.8)<1e-6 and abs(family_mass['real']-.2)<1e-6
    assert all(abs(v-1/3)<1e-6 for v in age_mass.values())
    write_lines(ACTIVE/'dataset.jsonl',combined)
    write_lines(ACTIVE/'train-balanced.jsonl',training)
    for split in ('val','test'):
        write_lines(ACTIVE/f'{split}.jsonl',[r for r in combined if r['split']==split])
    (ACTIVE/'labels.json').write_bytes((OUT/'labels.json').read_bytes())
    policy=dict(revision=REVISION,excluded_snr_db=[0],excluded_families=['cosy_clone'],
        command_training_probability={'qwen_design':.8,'real':.2},synthetic_age_probability=dict(age_mass),
        hierarchy=['class','source_family','synthetic_age','synthetic_gender','voice_profile_or_real_speaker','parent_utterance','augmentation'],
        real_speakers={'real1':'train','real2':'train','real3':'test'},synthetic_profile_identity_verified=False)
    write_json(ACTIVE/'policy.json',policy)
    summary=dict(total=len(combined),hours=sum(r['duration'] for r in combined)/3600,
        split=dict(Counter(r['split'] for r in combined)),classes=dict(Counter(r['class_key'] for r in combined)),
        families=dict(Counter(r['family'] for r in combined)),age_styles=dict(Counter(r['age_style'] for r in combined)),
        removed_zero_db=sum(s['removed_zero_db'] for s in summaries),quarantined_clones=sum(s['quarantined_clones'] for s in summaries),
        snr_target_db=dict(Counter(str(r.get('snr_target_db')) for r in combined)),
        command_sampling_family_mass=dict(family_mass),synthetic_sampling_age_mass=dict(age_mass),
        human_review_completed=False,revision=REVISION)
    write_json(ACTIVE/'dataset-summary.json',summary)
    write_json(ACTIVE/'qa.json',dict(status='passed',samples=len(combined),zero_db_samples=0,cosy_clone_samples=0,
        all_wave_hashes_checked=True,exact_wave_duplicates=0,group_leakage=False,test_speaker_in_training=False,
        sampling_probability_sum=float(weights.sum())))
    import augment
    previous=augment.OUT
    try:
        augment.OUT=ACTIVE
        augment.write_index(combined)
    finally:
        augment.OUT=previous
    write_json(HERE/'active-dataset.json',dict(root=str(ACTIVE),revision=REVISION))
    (ACTIVE/'README.md').write_text(f'''# 当前六功能训练集 · 合成年龄音色为主、无0dB

已删除两批中全部10,752条0dB波形，纯背景的SNR为空值、干净语音均保留。
已将7,227条非0dB真人参考克隆派生项移到 `音频/本地功能/历史排除/真人克隆派生_20261211`，不加入当前训练集。
当前包含50,277条：187条由12组声音描述生成的合成父音频、36条真人父录音的扩增及两批纯背景。
三种年龄听感为青年、壮年、老年；这是合成请求属性，未经真人年龄验证。

功能指令采样：合成年龄音色80%、真人原录音派生20%；合成内部按年龄、性别、声音描述、父语音均衡。
每个功能采样概率相同；非指令按合成语句80%、纯背景20%，按场景均衡。
同一父语音不因扩增条数更多而获得更大采样概率。训练各阶段重新归一这些权重。
真人1、2参与训练；真人3及其全部扩增只用于固定测试。生成声音描述同组不跨训练/验证。
这些措施降低对单一声音的依赖，不能证明不会过拟合；独立真人仍只有三个，固定测试只有一人。

`dataset.jsonl` 引用同级两批数据的相对路径，`train-balanced.jsonl` 包含采样权重；
`val.jsonl`、`test.jsonl` 为固定划分。`试听索引.html` 可筛选当前保留的数据。
历史原清单、统计、报告保存在两批各自 `metadata-history/before-policy-v2/`，不是当前可用清单。

训练：`& .\\tools\\qwen3-local\\.venv\\Scripts\\python.exe tools/local-commands/train.py`。
推理与训练默认通过 `tools/local-commands/active-dataset.json` 选择本目录。
''',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
