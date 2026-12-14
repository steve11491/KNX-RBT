"""Extend six health commands using wake-dataset scene/distance/SNR conventions."""
import argparse
from collections import Counter,defaultdict
import importlib.util
import itertools
import time
from common import *
import numpy as np
import soundfile as sf

BASE=OUT
OUTPUT=BASE.parent/'场景距离补充43728条_20261211'
ASSETS=ROOT/'tools/kws-augment/backgrounds-extension-20261211'
SCENES={'rain':'雨声','traffic':'道路交通','office':'办公室','fan':'实录风扇'}
SNRS=[6,12,18,24,30]
DISTANCES=[1,3,5]
VARIANTS=[1,2]
VERSION='local-command-extra-scenes-v3-positive-snr-no-clone'
EXPECTED=223*len(SCENES)*len(SNRS)*len(DISTANCES)*len(VARIANTS)+720
sys.path.insert(0,str(ROOT/'tools/kws-augment'))
spec=importlib.util.spec_from_file_location('wake_acoustics',ROOT/'tools/kws-augment/build_dataset.py')
acoustics=importlib.util.module_from_spec(spec)
spec.loader.exec_module(acoustics)


def seed_for(identity):
    return int(hashlib.sha256((VERSION+identity).encode()).hexdigest()[:16],16)


def load_parents():
    parents=read_records(BASE/'originals-verified.jsonl')
    parents += [r for f in ('design',) for r in read_records(BASE/f'{f}-verified.jsonl') if r['content_check']=='asr_pass']
    config=json.loads((BASE/'augmentation-config.json').read_text(encoding='utf-8'))
    assert all(config['parent_hashes'][r['id']]['sha256']==r['sha256'] for r in parents)
    assert len(parents)==223
    return parents


def load_assets():
    assets=json.loads((ASSETS/'sources.json').read_text(encoding='utf-8'))
    assert {a['scene'] for a in assets}==set(SCENES)
    for a in assets:
        assert sha(ASSETS/a['wav16k'])==a['sha256_16k']
        a['samples'],sr=sf.read(ASSETS/a['wav16k'],dtype='float64')
        assert sr==SR and a['samples'].ndim==1
    return assets


def background(scene,split,count,seed,variant,assets):
    rng=np.random.default_rng(seed)
    left,right={'train':(0.,.4),'val':(.4,.7),'test':(.7,1.)}[split]
    candidates=[a for a in assets if a['scene']==scene and int(right*len(a['samples']))-int(left*len(a['samples']))>=count]
    if not candidates:
        raise RuntimeError(f'No sufficiently long background region: {scene}/{split}/{count/SR:.2f}s')
    asset=candidates[(variant-1)%len(candidates)]
    lo,hi=int(left*len(asset['samples'])),int(right*len(asset['samples']))
    start=int(rng.integers(lo,hi-count+1))
    y=asset['samples'][start:start+count].copy()
    return y-y.mean(),dict(asset_id=asset['id'],asset_sha256=asset['sha256_16k'],
        crop_start_sample=start,crop_samples=count,split=split,split_region_samples=[lo,hi],
        license=asset['license'],page_url=asset['page_url'],seed=seed)


def calibrated_speech(parent):
    y,sr=sf.read(BASE/parent['wav'],dtype='float64')
    assert sr==SR and y.ndim==1 and np.isfinite(y).all()
    assert sha(BASE/parent['wav'])==parent['sha256']
    y-=y.mean()
    active=np.flatnonzero(acoustics.active_mask(y))
    first=max(0,int(active[0])-1600)
    end=min(len(y),int(active[-1])+1601)
    y=y[first:end]
    mask=acoustics.active_mask(y)
    gain=min(10**(-21/20)/np.sqrt(np.mean(y[mask]**2)),.8/max(abs(y).max(),1e-12))
    return y*gain,dict(source_calibration_gain=float(gain),source_trim_start_sample=first,source_trim_end_sample=end)


def generate_speech(parents,assets):
    for parent in parents:
        y,calibration=calibrated_speech(parent)
        for distance,variant in itertools.product(DISTANCES,VARIANTS):
            room_seed=seed_for(f"{parent['id']}_room_v{variant}")
            foreground,mask,room=acoustics.room_signal(y,distance,room_seed)
            for scene,snr in itertools.product(SCENES,SNRS):
                identity=f"extra_{parent['id']}_{scene}_{distance}m_{snr}db_v{variant}"
                seed=seed_for(identity)
                noise,meta=background(scene,parent['split'],len(foreground),seed,variant,assets)
                noise_rms=float(np.sqrt(np.mean(noise[mask]**2)))
                assert noise_rms>1e-7
                gain=float(np.sqrt(np.mean(foreground[mask]**2))/(noise_rms*10**(snr/20)))
                base={k:parent[k] for k in ('text','class_id','class_key','split','split_group','family','age_style','gender_style','delivery','synthetic')}
                record=dict(base,id=identity,parent_id=parent['id'],parent_sha256=parent['sha256'],
                    parent_path=str(BASE/parent['wav']),parent_content_check=parent['content_check'],
                    parent_asr_transcript=parent['asr_transcript'],source_model=parent['family'],
                    scene=scene,distance_m_simulated=distance,snr_target_db=snr,variant=variant,
                    room=room,noise=meta,noise_gain=gain,active_speech_samples=int(mask.sum()),
                    sample_rate=SR,channels=1,speed=1.,human_review_completed=False,
                    training_status='development_candidate_automatic_content_checked_not_human_reviewed',**calibration)
                relative=f"wav16k/{scene}/{distance}m/snr{snr}/{parent['class_key']}__{identity}.wav"
                yield identity,relative,foreground+noise*gain,record,foreground,mask,snr


def generate_negatives(assets):
    for split,count in [('train',480),('val',120),('test',120)]:
        for i in range(count):
            identity=f'extra_noise_{split}_{i:04d}'
            seed=seed_for(identity)
            rng=np.random.default_rng(seed)
            scene=list(SCENES)[i%len(SCENES)]
            y,meta=background(scene,split,int(rng.uniform(1.5,5)*SR),seed,1+i%2,assets)
            gain=float(rng.uniform(.005,.12)/max(np.sqrt(np.mean(y*y)),1e-12))
            record=dict(id=identity,parent_id=identity,parent_sha256=None,parent_path=None,
                text='[仅背景噪声]',class_id=6,class_key='unknown',split=split,split_group=f'noise_{split}',
                family='noise_only',source_model='noise_only',synthetic=True,age_style='无',gender_style='无',
                delivery='无',scene=scene,distance_m_simulated=None,snr_target_db=None,variant=None,
                sample_rate=SR,channels=1,speed=1.,noise=meta,noise_gain=gain,human_review_completed=False,
                training_status='background_negative_candidate_not_human_reviewed')
            yield identity,f'wav16k/noise_only/{scene}/{split}/{identity}.wav',y*gain,record,None,None,None


def index_and_docs(output,records,summary,asset_metadata):
    keys=['id','wav16k','text','class_key','age_style','gender_style','scene','distance_m_simulated','snr_target_db','split']
    entries=[{k:r.get(k) for k in keys} for r in records]
    (output/'试听数据.js').write_text('window.samples='+json.dumps(entries,ensure_ascii=False)+';',encoding='utf-8')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>六功能场景与距离补充</title>
<style>body{font:15px system-ui;margin:28px;background:#f5f8fc;color:#203148}select,button{padding:8px;margin:6px}table{width:100%;border-collapse:collapse;background:white}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}audio{width:255px}</style>
<h1>六功能指令 · 场景、距离与信噪比补充</h1><p>沿用唤醒数据的场景/距离/SNR目录格式。1/3/5米是未校准的声学模拟，年龄与性别为请求的目标听感。新增雨声、道路交通、办公室和实录风扇；SNR仅保留6/12/18/24/30dB。每页30条。</p>
<div id="filters"></div><p id="count"></p><button id="prev">上一页</button><button id="next">下一页</button>
<table><thead><tr><th>功能 / 文字</th><th>音色</th><th>场景 / 距离 / SNR</th><th>划分</th><th>试听</th></tr></thead><tbody></tbody></table>
<script src="试听数据.js"></script><script>
const classes=CLASS_MAP,scenes=SCENE_MAP,names={train:'训练',val:'验证',test:'测试'},fields={class_key:'功能',age_style:'年龄听感',gender_style:'性别听感',scene:'场景',distance_m_simulated:'模拟距离',snr_target_db:'信噪比',split:'数据划分'};let page=0,filtered=samples;
Object.keys(fields).forEach(k=>{let s=document.createElement('select');s.id=k;s.add(new Option(fields[k],''));[...new Set(samples.map(r=>r[k]).filter(v=>v!==null))].sort().forEach(v=>s.add(new Option(classes[v]||scenes[v]||names[v]||v,v)));s.onchange=filter;document.querySelector('#filters').append(s)});
function filter(){filtered=samples.filter(r=>Object.keys(fields).every(k=>!document.getElementById(k).value||String(r[k])===document.getElementById(k).value));page=0;render()}
function render(){let b=document.querySelector('tbody');b.innerHTML='';document.querySelector('#count').textContent=`共 ${filtered.length} 条，第 ${page+1} 页`;filtered.slice(page*30,page*30+30).forEach(r=>{let tr=document.createElement('tr');[`${classes[r.class_key]} / ${r.text}`,`${r.age_style} ${r.gender_style}`,`${scenes[r.scene]} / ${r.distance_m_simulated??'—'}m / ${r.snr_target_db??'—'}dB`,names[r.split]].forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});let td=document.createElement('td'),a=document.createElement('audio');a.controls=true;a.preload='none';a.src=r.wav16k;td.append(a);tr.append(td);b.append(tr)})}
document.querySelector('#prev').onclick=()=>{page=Math.max(0,page-1);render()};document.querySelector('#next').onclick=()=>{if((page+1)*30<filtered.length){page++;render()}};render();</script></html>'''
    page=page.replace('CLASS_MAP',json.dumps({k:a for k,a,_ in CLASSES},ensure_ascii=False)).replace('SCENE_MAP',json.dumps(SCENES,ensure_ascii=False))
    (output/'试听索引.html').write_text(page,encoding='utf-8')
    sources='\n'.join(f"- [{a['id']} · {a['title']}]({a['page_url']})：作者 {a['author']}，许可 {a['license']}，公开有损HQ预览，{a['duration_seconds']:.2f}秒。" for a in asset_metadata)
    (output/'背景来源说明.md').write_text('# 新增场景素材\n\n'+sources+'\n\n来源页面快照及下载/转换哈希保留在 tools/kws-augment/backgrounds-extension-20261211。办公室为作者构建的工作日声景；交通素材来自伦敦，不能视作本地中文设备场景。全部尚未完成人工核听。\n',encoding='utf-8')
    readme=f'''# 六功能场景与距离补充 · {len(records):,} 条

本批处理六个测量功能及非指令，不包含“小诺小诺”或“康伴康伴”。
复用223个父音频：36条真人原录音、187条通过自动内容核对的目标音色。不使用真人参考克隆。
父音频覆盖青年、中年、老年男女声及不同发声节奏。原始录音和上一批数据不覆盖。

新增组合为223父音频 × 4种实录场景 × 3个模拟距离 × 5档正值SNR × 2个变体 = 26,760条，
另加720条纯背景非指令样本，共27,480条。已完成 {len(records):,} 条，时长 {summary['total_hours']:.2f} 小时。
场景：雨声、道路交通、办公室、实录风扇；SNR：6/12/18/24/30 dB；距离：1/3/5米模拟。
目录遵循唤醒数据格式：`wav16k/场景/距离/snr档/功能__父ID_场景_距离_SNR_变体.wav`。
纯背景位于 `wav16k/noise_only/场景/划分/`。

全部为16kHz单声道PCM16。使用现有镜像声源、弥散混响、1/r衰减和距离低通模型，距离未经实机校准。
前景先按有效语音段校准，使用混响后有效语音段匹配新增背景；两者共同缩放防削波。
保存PCM后重新核对SNR，最大误差 {summary['maximum_saved_pcm_snr_error_db']:.4f} dB。
前景基准包含原始录音自带噪声；受控SNR不能直接换算实机声压级。

沿用上一批分组：真人1、2及八个生成描述用于训练；四个生成描述用于验证；真人3只用于测试。
同一父音频和同一声音组的所有衍生版本必须留在原划分。背景文件按前40%/中30%/后30%分配训练/验证/测试，裁剪不跨边界。
没有新增独立真人说话人，也不把衍生条数当作独立测试人数。合成和背景仍未完成人工核听。
本轮生成扩增数据，已有训练模型的指标不代表本批场景下的表现。

文件：`manifest.jsonl` 保留唤醒字段与六功能标签、原始路径/哈希、说话组、背景裁剪、种子、SNR、房间配置；
同时提供兼容前批字段的 `dataset.jsonl`。两份清单描述同一组音频，不重复计数。
`labels.json`、`summary.json`、`generation-config.json`、`qa.json` 为标签、统计、配置与全量校验；
`试听索引.html` 支持按功能、音色、场景、距离、SNR和划分筛选。

复现：在工程根目录执行
`& .\\tools\\CosyVoice\\.venv\\Scripts\\python.exe tools/kws-augment/prepare_extra_backgrounds.py`，
再执行 `& .\\tools\\qwen3-local\\.venv\\Scripts\\python.exe tools/local-commands/extend_scenes.py`。
支持 `--limit 168` 小批检查和同配置断点续跑。后续合并训练时按父音频均衡抽样，并保留干净语音，避免增强条数主导训练。
'''
    (output/'README.md').write_text(readme,encoding='utf-8')


def finish(output,records,parents,asset_metadata,previous_hashes):
    hashes=set()
    groups=defaultdict(set)
    noise_regions=defaultdict(dict)
    for i,r in enumerate(records):
        path=output/r['wav16k']
        assert sha(path)==r['sha256_16k']
        info=sf.info(path)
        assert info.samplerate==SR and info.channels==1 and info.subtype=='PCM_16'
        assert r['sha256_16k'] not in hashes and r['sha256_16k'] not in previous_hashes
        hashes.add(r['sha256_16k'])
        assert r['class_key']==CLASSES[r['class_id']][0]
        groups[r['split_group']].add(r['split'])
        noise=r['noise']
        lo,hi=noise['split_region_samples']
        assert lo<=noise['crop_start_sample'] and noise['crop_start_sample']+noise['crop_samples']<=hi
        noise_regions[noise['asset_id']][r['split']]=[lo,hi]
        if r['snr_target_db'] is not None:
            assert abs(r['snr_target_db']-r['snr_measured_saved_pcm_active_db'])<.2
        if i%6000==0:
            print(f'QA {i+1}/{len(records)}',flush=True)
    assert all(len(v)==1 for v in groups.values())
    for regions in noise_regions.values():
        if 'train' in regions and 'val' in regions: assert regions['train'][1]<=regions['val'][0]
        if 'val' in regions and 'test' in regions: assert regions['val'][1]<=regions['test'][0]
    measured=[r for r in records if r['snr_target_db'] is not None]
    summary=dict(generated=len(records),expected=EXPECTED,parent_audio=len(parents),
        keywords=dict(Counter(r['text'] for r in records)),classes=dict(Counter(r['class_key'] for r in records)),
        scenes=dict(Counter(r['scene'] for r in records)),split=dict(Counter(r['split'] for r in records)),
        distance_m_simulated=dict(Counter(str(r['distance_m_simulated']) for r in records)),
        snr_target_db=dict(Counter(str(r['snr_target_db']) for r in records)),
        maximum_saved_pcm_snr_error_db=max(abs(r['snr_target_db']-r['snr_measured_saved_pcm_active_db']) for r in measured),
        total_hours=sum(r['duration_seconds'] for r in records)/3600,
        wav_bytes=sum((output/r['wav16k']).stat().st_size for r in records),unique_waveform_hashes=len(hashes),
        previous_batch_samples=len(previous_hashes),combined_samples=len(previous_hashes)+len(records),distance_calibrated=False,
        human_review_completed=False,independent_real_speakers_added=0,complete=len(records)==EXPECTED)
    write_json(output/'summary.json',summary)
    write_json(output/'qa.json',dict(status='passed',samples=len(records),all_hashes_checked=True,
        all_formats_checked=True,overlap_with_previous_batch=0,source_group_leakage=False,
        background_region_leakage=False,maximum_saved_pcm_snr_error_db=summary['maximum_saved_pcm_snr_error_db']))
    (output/'dataset.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
    index_and_docs(output,records,summary,asset_metadata)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if (output/'active-policy.json').exists():
        print('This batch is already curated without 0dB and clones. Use curate_policy.py for current manifests, or choose a new --output.',flush=True)
        return
    parents=load_parents()
    assets=load_assets()
    metadata=[{k:v for k,v in a.items() if k!='samples'} for a in assets]
    config=dict(version=VERSION,expected=EXPECTED,scenes=SCENES,snrs_active_db=SNRS,distances_m_simulated=DISTANCES,
        variants=VARIANTS,parent_metadata=[{k:p[k] for k in ('id','sha256','class_id','split','split_group')} for p in parents],
        background_hashes={a['id']:a['sha256_16k'] for a in assets},script_sha256=sha(Path(__file__)),
        acoustic_script_sha256=sha(ROOT/'tools/kws-augment/build_dataset.py'),background_split_ratios=[.4,.3,.3])
    config_path=output/'generation-config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8'))!=config:
        raise RuntimeError('Existing extension configuration differs; use a new output folder')
    write_json(config_path,config)
    write_json(output/'parents.json',parents)
    write_json(output/'background_sources.json',metadata)
    (output/'labels.json').write_bytes((BASE/'labels.json').read_bytes())
    previous_hashes={r['sha256'] for r in read_records(BASE/'dataset.jsonl')}
    manifest=output/'manifest.jsonl'
    records=read_records(manifest)
    done={r['id'] for r in records}
    assert len(done)==len(records)
    known_hashes={r['sha256_16k'] for r in records}
    for r in records:
        assert sha(output/r['wav16k'])==r['sha256_16k']
    generated=0
    for identity,relative,y,record,foreground,mask,snr in itertools.chain(generate_speech(parents,assets),generate_negatives(assets)):
        if identity in done:
            continue
        saved=acoustics.save_wave(output,relative,y,record,foreground,mask,snr)
        saved.update(wav=saved['wav16k'],sha256=saved['sha256_16k'],duration=saved['duration_seconds'])
        assert saved['sha256_16k'] not in known_hashes and saved['sha256_16k'] not in previous_hashes
        append(manifest,saved)
        records.append(saved)
        known_hashes.add(saved['sha256_16k'])
        done.add(identity)
        generated+=1
        if len(records)%1000==0:
            print(f'Generated {len(records)}/{EXPECTED}',flush=True)
        if args.limit and generated>=args.limit:
            break
    finish(output,records,parents,metadata,previous_hashes)


if __name__=='__main__':
    main()
