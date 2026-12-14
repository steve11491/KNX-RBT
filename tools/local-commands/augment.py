"""Build grouped, SNR-verified clean/noisy command datasets and a listening index."""
from collections import Counter,defaultdict
import argparse
import html
import itertools
import time
from common import *
import numpy as np
import soundfile as sf
from scipy import signal

SCENES = ['crowd', 'market', 'tv', 'white', 'pink', 'fan']
SNRS = [6, 12, 18, 24]
SPEEDS = [.8, 1., 1.2]
ASSETS = ROOT / 'tools/kws-augment/backgrounds'
SOURCE_ROOT=OUT


def active_mask(y):
    frame = 320
    z = np.pad(y, (0, (-len(y))%frame))
    energy = np.sqrt(np.mean(z.reshape(-1,frame)**2, axis=1))
    selected = energy > max(float(energy.max())*.1, 1e-5)
    selected = np.convolve(selected.astype(int), np.ones(3, dtype=int), mode='same') > 0
    mask = np.repeat(selected, frame)[:len(y)]
    if mask.sum() < frame:
        raise ValueError('No active speech')
    return mask


def trim(y):
    mask = active_mask(y)
    indices = np.flatnonzero(mask)
    return y[max(0,indices[0]-1600):min(len(y),indices[-1]+1601)]


def load_assets():
    records = json.loads((ASSETS/'sources.json').read_text(encoding='utf-8'))
    for r in records:
        assert sha(ASSETS/r['wav16k']) == r['sha256_16k']
        r['samples'], sr = sf.read(ASSETS/r['wav16k'], dtype='float64')
        assert sr == SR
    return records


def noise(scene, count, split, rng, assets):
    if scene in ('crowd','market','tv'):
        left, right = {'train':(0.,.55),'val':(.55,.78),'test':(.78,1.)}[split]
        options = [r for r in assets if r['scene']==scene and int(right*len(r['samples']))-int(left*len(r['samples']))>=count]
        if not options:
            raise ValueError('No background split region is long enough')
        asset = options[int(rng.integers(len(options)))]
        full = asset['samples']
        # Entirely separate temporal regions for training, validation and test.
        lo, hi = int(left*len(full)), int(right*len(full))
        if hi-lo < count:
            raise ValueError('Background split region shorter than utterance')
        start = int(rng.integers(lo, hi-count+1))
        y = full[start:start+count].copy()
        meta = dict(asset_id=asset['id'], asset_sha256=asset['sha256_16k'], crop_start=start,
            crop_samples=count, split_region=[lo,hi], license=asset['license'], page_url=asset['page_url'])
    else:
        y = rng.normal(size=count)
        if scene=='pink':
            spectrum = np.fft.rfft(y)
            spectrum /= np.sqrt(np.maximum(np.fft.rfftfreq(count), 1/count))
            y = np.fft.irfft(spectrum,n=count)
        if scene=='fan':
            y = signal.sosfilt(signal.butter(3, 900, fs=SR, output='sos'), y)
            t = np.arange(count)/SR
            y += .2*np.sin(2*np.pi*100*t)+.1*np.sin(2*np.pi*200*t)
        meta = dict(asset_id=f'procedural_{scene}', generator='PCG64', simulated=True)
    return y-y.mean(), meta


def save(relative, y, record, foreground=None, mask=None, snr=None):
    target = OUT/relative
    target.parent.mkdir(parents=True, exist_ok=True)
    gain = min(1., .94/max(float(np.max(np.abs(y))),1e-10))
    sf.write(target, y*gain, SR, subtype='PCM_16')
    saved, sr = sf.read(target, dtype='float64')
    if not np.isfinite(saved).all() or np.max(np.abs(saved)) >= .999:
        raise ValueError(f'Invalid PCM: {target}')
    measured = None
    if snr is not None:
        clean = foreground[mask]*gain
        residual = saved[mask]-clean
        measured = float(10*np.log10(np.mean(clean**2)/np.mean(residual**2)))
        if abs(measured-snr) > .2:
            raise ValueError(f'SNR mismatch: {measured} vs {snr}')
    return dict(record, wav=relative, sha256=sha(target), sample_rate=sr, channels=1,
        duration=len(saved)/sr, snr_measured_db=measured, peak=float(np.max(np.abs(saved))), common_gain=gain)


def sources():
    # User-provided original labels are retained even when the small ASR disagrees.
    real = read_records(SOURCE_ROOT/'originals-verified.jsonl')
    assert len(real)==36, 'Finish reviewing all 36 originals first'
    for family in ('design',):
        assert {r['id'] for r in read_records(SOURCE_ROOT/f'{family}.jsonl')} == {r['id'] for r in read_records(SOURCE_ROOT/f'{family}-verified.jsonl')}, f'Incomplete {family} content review'
    synthetic = [r for family in ('design',) for r in read_records(SOURCE_ROOT/f'{family}-verified.jsonl')
                 if r['content_check']=='asr_pass']
    records = real + synthetic
    ids = [r['id'] for r in records]
    assert len(set(ids)) == len(ids)
    return records


def write_index(records):
    parents=defaultdict(list)
    for r in records:
        parents[r['parent_id']].append(r)
    styles=defaultdict(list)
    other=[]
    for identity,items in parents.items():
        r=items[0]
        if r['family']=='qwen_design':
            styles[(r['age_style'],r['gender_style'])].append(identity)
        else:
            other.append(identity)
    age_order={'老年感':0,'壮年感':1,'中年感':1,'年轻成人感':2}
    style_keys=sorted(styles,key=lambda k:(age_order.get(k[0],9),k[1]))
    queues=[]
    for i,key in enumerate(style_keys):
        queues.append(sorted(styles[key],key=lambda identity:((parents[identity][0]['class_id']-i)%7,identity)))
    ordered=[p for row in itertools.zip_longest(*queues) for p in row if p is not None]
    ordered+=sorted(other,key=lambda identity:(0 if parents[identity][0]['family']=='real' else 1,identity))
    preview=[r for row in itertools.zip_longest(*(parents[p] for p in ordered)) for r in row if r is not None]
    entries = [{k:r.get(k) for k in ('id','text','class_key','family','age_style','gender_style','scene','distance_m_simulated','snr_target_db','speed','split','wav')}
               for r in preview]
    (OUT/'试听数据.js').write_text('window.samples='+json.dumps(entries,ensure_ascii=False)+';',encoding='utf-8')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>六功能语音试听</title>
<style>body{font:15px system-ui;margin:28px;background:#f5f7fa;color:#203040}select,button{padding:8px;margin:6px}table{border-collapse:collapse;width:100%;background:white}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}audio{width:260px}</style>
<h1>六功能指令 · 合成与增强试听</h1><p>青年、壮年/中年、老年为生成请求的目标听感，尚未人工确认。白噪声、粉红噪声及部分风扇为程序模拟；其他场景及实录风扇保留素材来源。距离为未校准模拟值。每页30条。</p>
<div id="filters"></div><p id="count"></p><button id="prev">上一页</button><button id="next">下一页</button>
<table><thead><tr><th>类别 / 内容</th><th>音色 / 语速</th><th>场景 / 模拟距离 / SNR</th><th>划分</th><th>试听</th></tr></thead><tbody></tbody></table>
<script src="试听数据.js"></script><script>
const keys=['class_key','family','age_style','gender_style','scene','distance_m_simulated','snr_target_db','speed','split'];let page=0,filtered=samples;
const classes=CLASS_MAP,fields={class_key:'功能',family:'语音来源',age_style:'年龄听感',gender_style:'性别听感',scene:'场景',distance_m_simulated:'模拟距离',snr_target_db:'信噪比',speed:'语速',split:'数据划分'},names={qwen_design:'合成年龄音色',real:'采集真人原录音',noise_only:'纯背景',crowd:'喧哗',market:'市场',tv:'电视',white:'白噪声',pink:'粉红噪声',fan:'风扇',fan_recorded:'实录风扇',fan_simulated:'模拟风扇',rain:'雨声',traffic:'道路交通',office:'办公室',clean:'干净语音',train:'训练',val:'验证',test:'测试'};
keys.forEach(k=>{let s=document.createElement('select');s.id=k;s.add(new Option(fields[k],''));[...new Set(samples.map(r=>r[k]).filter(x=>x!==null&&x!==undefined))].sort().forEach(v=>s.add(new Option(classes[v]||names[v]||v,v)));s.onchange=filter;document.querySelector('#filters').append(s)});
function filter(){filtered=samples.filter(r=>keys.every(k=>!document.getElementById(k).value||String(r[k])===document.getElementById(k).value));page=0;render()}
function render(){let b=document.querySelector('tbody');b.innerHTML='';document.querySelector('#count').textContent=`共 ${filtered.length} 条，第 ${page+1} 页`;filtered.slice(page*30,page*30+30).forEach(r=>{let tr=document.createElement('tr');[`${classes[r.class_key]} / ${r.text}`,`${r.age_style} ${r.gender_style} / ${r.speed}`,`${names[r.scene]} / ${r.distance_m_simulated??'—'}m / ${r.snr_target_db??'—'} dB`,names[r.split]].forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});let td=document.createElement('td'),a=document.createElement('audio');a.controls=true;a.preload='none';a.src=r.wav;td.append(a);tr.append(td);b.append(tr)})}
document.querySelector('#prev').onclick=()=>{page=Math.max(0,page-1);render()};document.querySelector('#next').onclick=()=>{if((page+1)*30<filtered.length){page++;render()}};render();</script></html>'''
    page=page.replace('CLASS_MAP',json.dumps({key:action for key,action,_ in CLASSES},ensure_ascii=False))
    (OUT/'试听索引.html').write_text(page,encoding='utf-8')


def main():
    global OUT
    import librosa
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int)
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    OUT=args.output.resolve()
    if (OUT/'active-policy.json').exists():
        print('This batch is already curated without 0dB and clones. Use curate_policy.py for current manifests, or choose a new --output.',flush=True)
        return
    parents = sources()
    config = dict(version=1, parent_hashes={r['id']:dict(sha256=r['sha256'],class_id=r['class_id'],split=r['split'],split_group=r['split_group']) for r in parents},
        scenes=SCENES, snrs=SNRS, speeds=SPEEDS, train_real=['real1','real2'],test_real=['real3'])
    config_path = OUT/'augmentation-config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != config:
        raise RuntimeError('Augmentation inputs changed; use a new output directory')
    write_json(config_path,config)
    assets = load_assets()
    write_json(OUT/'background-sources.json',[{k:v for k,v in r.items() if k!='samples'} for r in assets])
    manifest = OUT/'dataset.jsonl'
    done = {r['id']:r for r in read_records(manifest)}
    records = list(done.values())
    generated = 0
    for pi, parent in enumerate(parents):
        if sha(SOURCE_ROOT/parent['wav']) != parent['sha256']:
            raise RuntimeError('Parent audio changed')
        y, sr = sf.read(SOURCE_ROOT/parent['wav'], dtype='float64')
        y = trim(y)
        # Fixed foreground active RMS; preserve SNR with common peak protection.
        y *= .07/max(float(np.sqrt(np.mean(y[active_mask(y)]**2))),1e-8)
        for si, speed in enumerate(SPEEDS):
            warped = librosa.effects.time_stretch(y, rate=speed) if speed != 1 else y.copy()
            rng = np.random.default_rng(20261211+pi*1000+si)
            foreground = np.pad(warped, (int(rng.uniform(.12,.35)*SR),int(rng.uniform(.12,.35)*SR)))
            mask = active_mask(foreground)
            for scene, snr in [('clean',None)]+list(itertools.product(SCENES,SNRS)):
                identity = f"{parent['id']}_v{int(speed*100)}_{scene}_{snr}"
                if identity in done:
                    continue
                seed = 20261211+int(hashlib.sha256(identity.encode()).hexdigest()[:8],16)
                rng = np.random.default_rng(seed)
                mixed = foreground.copy()
                meta = None
                if snr is not None:
                    background, meta = noise(scene, len(foreground), parent['split'], rng, assets)
                    ratio = np.sqrt(np.mean(foreground[mask]**2)/max(np.mean(background[mask]**2),1e-12))*10**(-snr/20)
                    mixed += background*ratio
                base = {k:v for k,v in parent.items() if k not in ('id','wav','sha256')}
                record = dict(base,id=identity,parent_id=parent['id'],parent_sha256=parent['sha256'],
                    speed=speed,scene=scene,snr_target_db=snr,noise_metadata=meta,seed=seed)
                relative = f"dataset/{parent['split']}/{parent['class_key']}/{identity}.wav"
                record = save(relative,mixed,record,foreground,mask,snr)
                append(manifest,record)
                records.append(record)
                generated += 1
                if args.limit and generated >= args.limit:
                    write_index(records)
                    return
        print(f"[{pi+1}/{len(parents)}] augmented {parent['id']} total={len(records)}",flush=True)
    # Noise-only negatives, split by background time segment with unrelated seeds.
    for split, count in [('train',480),('val',120),('test',120)]:
        for i in range(count):
            identity = f'noise_{split}_{i:04d}'
            if identity in done:
                continue
            scene = SCENES[i%len(SCENES)]
            seed = 900000+i+{'train':0,'val':10000,'test':20000}[split]
            rng = np.random.default_rng(seed)
            y,meta = noise(scene,int(rng.uniform(1.5,5)*SR),split,rng,assets)
            y *= rng.uniform(.005,.12)/max(float(np.sqrt(np.mean(y*y))),1e-8)
            record = dict(id=identity,parent_id=identity,parent_sha256=None,class_id=6,class_key='unknown',text='[仅背景噪声]',
                split=split,split_group=f'noise_{split}',family='noise_only',synthetic=True,
                age_style='无',gender_style='无',delivery='无',scene=scene,speed=1.,snr_target_db=None,
                noise_metadata=meta,seed=seed)
            record = save(f'dataset/{split}/unknown/{identity}.wav',y,record)
            append(manifest,record)
            records.append(record)
    groups = {split:{r['split_group'] for r in records if r['split']==split} for split in ('train','val','test')}
    assert not (groups['train']&groups['val'] or groups['train']&groups['test'] or groups['val']&groups['test'])
    snr_errors = [abs(r['snr_measured_db']-r['snr_target_db']) for r in records if r.get('snr_measured_db') is not None]
    summary = dict(total=len(records),parents=len(parents),hours=sum(r['duration'] for r in records)/3600,
        split=dict(Counter(r['split'] for r in records)),classes=dict(Counter(r['class_key'] for r in records)),
        age_styles=dict(Counter(r.get('age_style') for r in records)), max_snr_error_db=max(snr_errors),
        groups={k:sorted(v) for k,v in groups.items()},human_review_completed=False)
    write_json(OUT/'dataset-summary.json',summary)
    write_index(records)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
