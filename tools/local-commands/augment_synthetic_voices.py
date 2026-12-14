"""Create new noise/distance WAVs from existing designed age voices only."""
import argparse
from collections import Counter,defaultdict
import itertools
import time
from common import *
import numpy as np
import soundfile as sf
import augment
import extend_scenes as room_engine

OUTPUT=OUT.parent/'合成年龄人声_多噪声多距离_33660条_20261211'
SCENES={'crowd':'人群喧哗','market':'市场','tv':'电视播放','traffic':'道路交通',
        'office':'办公室','rain':'雨声','fan_recorded':'实录风扇',
        'white':'白噪声','pink':'粉红噪声','fan_simulated':'模拟风扇'}
SNRS=[6,12,18,24,30]
DISTANCES=[1,3,5]
VERSION='existing-designed-voice-noise-distance-v4-positive-snr'
EXPECTED=187*len(SCENES)*len(SNRS)*len(DISTANCES)


def load_inputs():
    parents=[r for r in read_records(OUT/'design-verified.jsonl') if r['content_check']=='asr_pass']
    assert len(parents)==187
    assert all(r['family']=='qwen_design' and r['synthetic'] and not r.get('reference_wav') for r in parents)
    assets=[]
    for directory,regions in [(ROOT/'tools/kws-augment/backgrounds',{'train':(0.,.55),'val':(.55,.78),'test':(.78,1.)}),
                              (room_engine.ASSETS,{'train':(0.,.4),'val':(.4,.7),'test':(.7,1.)})]:
        for item in json.loads((directory/'sources.json').read_text(encoding='utf-8')):
            path=directory/item['wav16k']
            assert sha(path)==item['sha256_16k']
            y,sr=sf.read(path,dtype='float64')
            assert sr==SR and y.ndim==1
            assets.append(dict(item,samples=y,regions=regions,asset_directory=str(directory)))
    return parents,assets


def make_noise(scene,split,count,seed,assets):
    rng=np.random.default_rng(seed)
    if scene in ('white','pink','fan_simulated'):
        mapped='fan' if scene=='fan_simulated' else scene
        y,_=augment.noise(mapped,count,split,rng,[])
        return y,dict(asset_id='procedural_'+scene,seed=seed,generator='numpy.PCG64',simulated=True)
    mapped='fan' if scene=='fan_recorded' else scene
    choices=[]
    for a in assets:
        if a['scene']!=mapped:
            continue
        left,right=a['regions'][split]
        lo,hi=int(left*len(a['samples'])),int(right*len(a['samples']))
        if hi-lo>=count:
            choices.append((a,lo,hi))
    if not choices:
        raise ValueError(f'Background region too short: {scene}/{split}/{count/SR:.2f}s')
    a,lo,hi=choices[int(rng.integers(len(choices)))]
    start=int(rng.integers(lo,hi-count+1))
    y=a['samples'][start:start+count].copy()
    return y-y.mean(),dict(asset_id=a['id'],asset_sha256=a['sha256_16k'],seed=seed,
        crop_start_sample=start,crop_samples=count,split=split,split_region_samples=[lo,hi],
        license=a['license'],page_url=a['page_url'],simulated=False)


def index(output,records,parents):
    data=[{k:r.get(k) for k in ('id','wav','text','class_key','family','age_style','gender_style','scene',
         'distance_m_simulated','snr_target_db','split','parent_id','parent_path')} for r in records]
    # Present different existing age voices first, rather than hundreds of one parent.
    buckets=defaultdict(list)
    for r in data:
        buckets[r['parent_id']].append(r)
    profiles=defaultdict(list)
    for p in parents:
        profiles[(p['age_style'],p['gender_style'])].append(p['id'])
    order=[p for row in itertools.zip_longest(*(profiles[k] for k in sorted(profiles))) for p in row if p is not None]
    ordered=[r for row in itertools.zip_longest(*(buckets[p] for p in order)) for r in row if r is not None]
    (output/'试听数据.js').write_text('window.samples='+json.dumps(ordered,ensure_ascii=False)+';',encoding='utf-8')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>合成年龄人声 · 噪声与距离变体</title>
<style>body{font:15px system-ui;margin:28px;color:#24364a;background:#f5f8fc}select,button{padding:8px;margin:6px}table{width:100%;border-collapse:collapse;background:white}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}audio{width:240px}</style>
<h1>已有合成年龄人声 · 新生成噪声与距离变体</h1><p>本批前景全部来自此前直接合成的青年、壮年、老年人声，没有用真人录音或真人参考克隆作前景。可对照播放“干净基线”和“新混音”。SNR只保留6/12/18/24/30dB，距离为未校准模拟。</p>
<div id="filters"></div><p id="count"></p><button id="prev">上一页</button><button id="next">下一页</button>
<table><thead><tr><th>功能 / 文字</th><th>合成年龄 / 性别</th><th>场景 / 距离 / SNR</th><th>干净基线</th><th>新混音</th></tr></thead><tbody></tbody></table>
<script src="试听数据.js"></script><script>
const classes=CLASS_MAP,scenes=SCENE_MAP,fields={class_key:'功能',age_style:'年龄听感',gender_style:'性别听感',scene:'噪声类型',distance_m_simulated:'模拟距离',snr_target_db:'信噪比',split:'分组'};let page=0,filtered=samples;
Object.keys(fields).forEach(k=>{let s=document.createElement('select');s.id=k;s.add(new Option(fields[k],''));[...new Set(samples.map(r=>r[k]))].sort().forEach(v=>s.add(new Option(classes[v]||scenes[v]||v,v)));s.onchange=filter;document.querySelector('#filters').append(s)});
function filter(){filtered=samples.filter(r=>Object.keys(fields).every(k=>!document.getElementById(k).value||String(r[k])===document.getElementById(k).value));page=0;render()}
function render(){let b=document.querySelector('tbody');b.innerHTML='';document.querySelector('#count').textContent=`共 ${filtered.length} 条，第 ${page+1} 页`;filtered.slice(page*30,page*30+30).forEach(r=>{let tr=document.createElement('tr');[`${classes[r.class_key]} / ${r.text}`,`${r.age_style} ${r.gender_style}`,`${scenes[r.scene]} / ${r.distance_m_simulated}m / ${r.snr_target_db}dB`].forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});[r.parent_path,r.wav].forEach(path=>{let td=document.createElement('td'),a=document.createElement('audio');a.controls=true;a.preload='none';a.src=path;td.append(a);tr.append(td)});b.append(tr)})}
document.querySelector('#prev').onclick=()=>{page=Math.max(0,page-1);render()};document.querySelector('#next').onclick=()=>{if((page+1)*30<filtered.length){page++;render()}};render();</script></html>'''
    page=page.replace('CLASS_MAP',json.dumps({k:a for k,a,_ in CLASSES},ensure_ascii=False)).replace('SCENE_MAP',json.dumps(SCENES,ensure_ascii=False))
    (output/'试听索引.html').write_text(page,encoding='utf-8')


def finish(output,records,parents,assets,previous_hashes):
    hashes=set()
    groups=defaultdict(set)
    errors=[]
    for i,r in enumerate(records):
        path=output/r['wav']
        assert sha(path)==r['sha256']
        info=sf.info(path)
        assert info.samplerate==SR and info.channels==1 and info.subtype=='PCM_16'
        assert r['family']=='qwen_design' and r['snr_target_db'] in SNRS and r['real_voice_used_as_foreground'] is False
        assert r['sha256'] not in hashes and r['sha256'] not in previous_hashes
        hashes.add(r['sha256'])
        groups[r['split_group']].add(r['split'])
        errors.append(abs(r['snr_target_db']-r['snr_measured_saved_pcm_active_db']))
        meta=r['noise']
        if 'split_region_samples' in meta:
            lo,hi=meta['split_region_samples']
            assert lo<=meta['crop_start_sample'] and meta['crop_start_sample']+meta['crop_samples']<=hi
        if i%6000==0:
            print(f'QA {i+1}/{len(records)}',flush=True)
    assert all(len(v)==1 for v in groups.values())
    summary=dict(generated=len(records),expected=EXPECTED,complete=len(records)==EXPECTED,
        baseline_synthetic_utterances=len(parents),baseline_description_groups=len({p['split_group'] for p in parents}),
        real_voice_foregrounds=0,new_timbres_generated=0,scenes=dict(Counter(r['scene'] for r in records)),
        age_styles=dict(Counter(r['age_style'] for r in records)),classes=dict(Counter(r['class_key'] for r in records)),
        snr_db=dict(Counter(str(r['snr_target_db']) for r in records)),distance_m_simulated=dict(Counter(str(r['distance_m_simulated']) for r in records)),
        split=dict(Counter(r['split'] for r in records)),hours=sum(r['duration'] for r in records)/3600,
        wav_bytes=sum((output/r['wav']).stat().st_size for r in records),max_snr_error_db=max(errors),
        overlap_with_current_dataset=0,unique_waveform_hashes=len(hashes),human_review_completed=False,
        distance_calibrated=False)
    write_json(output/'summary.json',summary)
    write_json(output/'qa.json',dict(status='passed',samples=len(records),all_hashes_checked=True,all_formats_checked=True,
        foreground_source='previous_Qwen_designed_age_voices_only',real_voice_foregrounds=0,zero_db_samples=0,
        waveform_overlap_with_current_dataset=0,source_group_leakage=False,max_snr_error_db=max(errors)))
    (output/'manifest.jsonl').write_bytes((output/'dataset.jsonl').read_bytes())
    index(output,records,parents)
    sources=[{k:v for k,v in a.items() if k not in ('samples','regions')} for a in assets]
    write_json(output/'background_sources.json',sources)
    lines='\n'.join(f"- [{a['id']} · {a['title']}]({a['page_url']})：{a['license']}，公开有损HQ预览。" for a in sources)
    (output/'背景来源说明.md').write_text('# 背景来源\n\n'+lines+'\n\n白噪声、粉红噪声和模拟风扇为程序生成。所有场景尚未完整人工核听；录音地域不代表产品本地场地。\n',encoding='utf-8')
    (output/'README.md').write_text(f'''# 已有合成年龄人声的噪声与距离变体

本次实际生成新的混音WAV，以此前的187条直接合成年龄人声作为前景基线。
基线来自12组青年/壮年/老年男女声描述，含不同发声节奏；未使用任何真人原录音或真人参考克隆作前景。
三组真人原录音及其训练/测试划分保留在当前训练集，本批不会改变它们。

组合：187条合成人声 × 10种噪声 × 5个正值SNR × 3个模拟距离 = {EXPECTED:,}条新WAV。
当前完成 {len(records):,}条，{summary['hours']:.2f}小时。
噪声类型：人群、市场、电视、交通、办公室、雨声、实录风扇、白噪声、粉红噪声、模拟风扇。
SNR：6/12/18/24/30 dB，不生成-6或0dB。距离：1/3/5米模拟。
保留原有语音节奏，不通过反复改音高伪造新的独立说话人。

使用原声有效段校准、距离衰减、低通与镜像声源混响，再叠加匹配RMS的噪声。
距离未经实机校准，SNR为前景波形与新增背景的比例，不能视作测得的声压级dB SPL。
保存PCM后复核SNR，最大误差{summary['max_snr_error_db']:.4f}dB；全量哈希、格式与当前数据集去重通过。
真实背景沿用此前每个来源的训练/验证/测试时间分区，避免背景裁剪跨入原真人测试区间。
新数据只有合成训练/验证分组，没有新造真人测试人数。

`试听索引.html` 可并排试听“干净合成基线”和“新混音”，并筛选功能、年龄、性别、场景、SNR、距离。
`parents.json` 记录全部前景来源和哈希；`dataset.jsonl`、`manifest.jsonl` 为同一组音频的两份兼容清单，不重复计数。
年龄与性别是请求的听感，未经人工验证。更多混音不会增加独立说话人数；后续训练应继续按父语音均衡抽样。
本批数据尚未重新用于模型训练，当前模型指标不代表本批全部条件的表现。

复现：`& .\\tools\\qwen3-local\\.venv\\Scripts\\python.exe tools/local-commands/augment_synthetic_voices.py`。
''',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def main():
    import os
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if (output/'active-policy.json').exists():
        print('This batch was already filtered to positive SNR. Use prepare_positive_training.py to merge retained audio; choose a new --output for new generation.',flush=True)
        return
    parents,assets=load_inputs()
    config=dict(version=VERSION,expected=EXPECTED,scenes=SCENES,snr_db=SNRS,distances_m_simulated=DISTANCES,
        foreground_source='existing_designed_age_voices_only',real_voice_conditioning=False,
        parent_metadata=[{k:p[k] for k in ('id','sha256','class_id','split_group','split')} for p in parents],
        background_hashes={a['id']:a['sha256_16k'] for a in assets},script_sha256=sha(Path(__file__)),
        acoustic_script_sha256=sha(ROOT/'tools/kws-augment/build_dataset.py'))
    config_path=output/'generation-config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8'))!=config:
        raise ValueError('Generation configuration changed; choose a new output folder')
    write_json(config_path,config)
    write_json(output/'parents.json',parents)
    (output/'labels.json').write_bytes((OUT/'labels.json').read_bytes())
    previous_hashes={r['sha256'] for r in read_records(active_dataset_root()/'dataset.jsonl')}
    manifest=output/'dataset.jsonl'
    records=read_records(manifest)
    done={r['id'] for r in records}
    hashes={r['sha256'] for r in records}
    for r in records:
        assert sha(output/r['wav'])==r['sha256']
    count=0
    for parent in parents:
        foreground_source,calibration=room_engine.calibrated_speech(parent)
        for distance in DISTANCES:
            room_seed=int(hashlib.sha256(f"{VERSION}/{parent['id']}/room".encode()).hexdigest()[:16],16)
            foreground,mask,room=room_engine.acoustics.room_signal(foreground_source,distance,room_seed)
            for scene,snr in itertools.product(SCENES,SNRS):
                identity=f"agevoice_{parent['id']}_{scene}_{distance}m_{snr}db"
                if identity in done:
                    continue
                seed=int(hashlib.sha256((VERSION+identity).encode()).hexdigest()[:16],16)
                noise,meta=make_noise(scene,parent['split'],len(foreground),seed,assets)
                nrms=float(np.sqrt(np.mean(noise[mask]**2)))
                assert nrms>1e-7
                gain=float(np.sqrt(np.mean(foreground[mask]**2))/(nrms*10**(snr/20)))
                fields={k:parent[k] for k in ('text','class_id','class_key','family','split','split_group','gender_style','delivery')}
                base=dict(fields,id=identity,parent_id=parent['id'],parent_sha256=parent['sha256'],
                    parent_path=os.path.relpath(OUT/parent['wav'],output).replace('\\','/'),
                    age_style='壮年感' if parent['age_style']=='中年感' else parent['age_style'],
                    source_model='Qwen3-TTS VoiceDesign',synthetic=True,real_voice_used_as_foreground=False,
                    parent_content_check=parent['content_check'],parent_asr_transcript=parent['asr_transcript'],
                    scene=scene,snr_target_db=snr,distance_m_simulated=distance,noise=meta,noise_gain=gain,room=room,
                    sample_rate=SR,channels=1,speed=1.,human_review_completed=False,**calibration)
                relative=f"wav16k/{scene}/{distance}m/snr{snr}/{parent['class_key']}__{identity}.wav"
                record=room_engine.acoustics.save_wave(output,relative,foreground+noise*gain,base,foreground,mask,snr)
                record.update(wav=record['wav16k'],sha256=record['sha256_16k'],duration=record['duration_seconds'])
                assert record['sha256'] not in hashes and record['sha256'] not in previous_hashes
                append(manifest,record)
                records.append(record)
                hashes.add(record['sha256'])
                done.add(identity)
                count+=1
                if len(records)%1000==0:
                    print(f'Generated {len(records)}/{EXPECTED}',flush=True)
                if args.limit and count>=args.limit:
                    finish(output,records,parents,assets,previous_hashes)
                    return
    finish(output,records,parents,assets,previous_hashes)


if __name__=='__main__':
    main()
