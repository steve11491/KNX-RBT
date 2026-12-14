"""Extract frozen speech features, train with held-out voices, and evaluate once."""
import argparse
from collections import Counter, defaultdict
import csv
import random
import time
from common import *
import numpy as np
import soundfile as sf
import torch
from torch import nn
from model import Classifier, FEATURE_DIM, MAX_SECONDS, embeddings, load_encoder, prepare_wave
from sampling import balanced_weights


def extract(records, batch_size):
    cache = OUT/'features'
    cache.mkdir(exist_ok=True)
    metadata = [dict(id=r['id'],sha256=r['sha256']) for r in records]
    fingerprint = hashlib.sha256(json.dumps(dict(items=metadata,frontend_sha256=sha(HERE/'model.py')),sort_keys=True).encode()).hexdigest()
    cached_info = cache/'metadata.json'
    shape = (len(records),FEATURE_DIM)
    if cached_info.exists():
        info = json.loads(cached_info.read_text(encoding='utf-8'))
        if info['fingerprint'] != fingerprint:
            raise RuntimeError('Feature cache refers to different dataset')
        completed = info['completed']
        features = np.memmap(cache/'pooled.f16',dtype='float16',mode='r+',shape=shape)
        cache_provenance={k:v for k,v in info.items() if k in ('reused_prefix_samples','reused_from','original_manifest')}
    else:
        features = np.memmap(cache/'pooled.f16',dtype='float16',mode='w+',shape=shape)
        completed = 0
        cache_provenance={}
    if completed < len(records):
        encoder = load_encoder()
        for first in range(completed,len(records),batch_size):
            waves,lengths=[],[]
            for item in records[first:first+batch_size]:
                path=OUT/item['wav']
                if sha(path)!=item['sha256']:
                    raise RuntimeError(f'Audio hash changed: {path}')
                y,sr=sf.read(path,dtype='float32')
                y,length=prepare_wave(y,sr)
                waves.append(y)
                lengths.append(length)
            values=embeddings(encoder,waves,lengths)
            features[first:first+len(values)]=values.astype('float16')
            features.flush()
            write_json(cached_info,dict(fingerprint=fingerprint,completed=first+len(values),shape=shape,
                frontend_version=1,encoder='Whisper base multilingual frozen',pooling='mean_std_1_2_4_bins',**cache_provenance))
            if first//batch_size % 20 == 0 or first+len(values)==len(records):
                print(f'Features {first+len(values)}/{len(records)}',flush=True)
        del encoder
        torch.cuda.empty_cache()
    return features


def report_metrics(records, probs, threshold):
    labels=np.array([r['class_id'] for r in records])
    pred=probs.argmax(1)
    raw=pred.copy()
    pred[probs.max(1)<threshold]=6
    conf=np.zeros((7,7),dtype=int)
    for a,b in zip(labels,pred):
        conf[a,b]+=1
    known=labels<6
    unknown=labels==6
    return dict(n=len(records),accuracy=float(np.mean(pred==labels)),
        six_class_raw_accuracy=float(np.mean(raw[known]==labels[known])) if known.any() else None,
        command_accuracy_with_rejection=float(np.mean(pred[known]==labels[known])) if known.any() else None,
        non_command_false_trigger_rate=float(np.mean(pred[unknown]!=6)) if unknown.any() else None,
        confusion_matrix=conf.tolist(), class_support=np.bincount(labels,minlength=7).tolist(),
        per_class_recall=[float(conf[i,i]/conf[i].sum()) if conf[i].sum() else None for i in range(7)])


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset-root',type=Path,default=active_dataset_root())
    parser.add_argument('--epochs',type=int,default=80)
    parser.add_argument('--extract-batch',type=int,default=48)
    args=parser.parse_args()
    OUT=args.dataset_root.resolve()
    policy=json.loads((OUT/'policy.json').read_text(encoding='utf-8')) if (OUT/'policy.json').exists() else None
    torch.set_num_threads(4)
    random.seed(20261211)
    np.random.seed(20261211)
    torch.manual_seed(20261211)
    torch.cuda.manual_seed_all(20261211)
    records=read_records(OUT/'dataset.jsonl')
    assert records and (OUT/'dataset-summary.json').is_file(), 'Complete augmentation first'
    if policy:
        excluded=policy.get('excluded_snr_db',[0])
        assert not any(r.get('snr_target_db') in excluded or r['family']=='cosy_clone' for r in records)
        if policy.get('negative_snr_samples_allowed') is False:
            assert all(r.get('snr_target_db') in (None,6,12,18,24,30) for r in records)
        assert not any(r['split_group']=='real3' and r['split']!='test' for r in records)
    groups={s:{r['split_group'] for r in records if r['split']==s} for s in ('train','val','test')}
    assert not (groups['train']&groups['val'] or groups['train']&groups['test'] or groups['val']&groups['test'])
    features=extract(records,args.extract_batch)
    index={s:np.array([i for i,r in enumerate(records) if r['split']==s]) for s in ('train','val','test')}
    # Fit all normalization exclusively on training examples.
    train_np=np.asarray(features[index['train']],dtype='float32')
    mean=train_np.mean(0)
    std=np.maximum(train_np.std(0),.05)
    x={s:torch.as_tensor(np.clip((np.asarray(features[idx],dtype='float32')-mean)/std,-8,8),device='cuda') for s,idx in index.items()}
    y={s:torch.tensor([records[i]['class_id'] for i in idx],dtype=torch.long,device='cuda') for s,idx in index.items()}
    del train_np
    model=Classifier().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.02)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=.00002)
    counts=torch.bincount(y['train'],minlength=7)
    weights=1/counts.float().clamp(min=1)
    sample_weights=weights[y['train']]
    best_score=-1
    history=[]
    target=OUT/'model'
    target.mkdir(exist_ok=True)
    train_records=[records[i] for i in index['train']]
    # First train clean speech; then introduce easier noise, finally all SNRs.
    stages=[torch.tensor([r['scene']=='clean' or r['family']=='noise_only' for r in train_records],device='cuda'),
            torch.tensor([r.get('snr_target_db') in (None,18,24,30) for r in train_records],device='cuda'),
            torch.ones(len(train_records),dtype=torch.bool,device='cuda')]
    stage_weights=[]
    for mask in stages:
        selected_indices=np.flatnonzero(mask.cpu().numpy())
        if policy:
            values=balanced_weights([train_records[i] for i in selected_indices])
            sampling=torch.zeros(len(train_records),device='cuda')
            sampling[torch.as_tensor(selected_indices,device='cuda')]=torch.as_tensor(values,dtype=torch.float32,device='cuda')
        else:
            sampling=sample_weights*mask
        stage_weights.append(sampling)
    for epoch in range(args.epochs):
        started=time.perf_counter()
        model.train()
        stage=0 if epoch<8 else 1 if epoch<18 else 2
        sampling=stage_weights[stage]
        draws=max(2048,int(stages[stage].sum().item())) if policy else len(train_records)
        selected=torch.multinomial(sampling,draws,replacement=True)
        total=0.
        for batch in selected.split(256):
            values=x['train'][batch]
            # Mild feature perturbation discourages memorizing synthetic variants.
            values=values+torch.randn_like(values)*.025
            logits=model(values)
            loss=nn.functional.cross_entropy(logits,y['train'][batch],label_smoothing=.03)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            total+=loss.item()*len(batch)
        scheduler.step()
        model.eval()
        with torch.inference_mode():
            val_logits=torch.cat([model(b) for b in x['val'].split(512)])
            val_probs=val_logits.softmax(1).cpu().numpy()
        val_records=[records[i] for i in index['val']]
        m=report_metrics(val_records,val_probs,0.)
        recalls=[v for v in m['per_class_recall'] if v is not None]
        macro=float(np.mean(recalls))
        row=dict(epoch=epoch+1,stage=stage,train_loss=total/len(selected),val_accuracy=m['accuracy'],val_macro_recall=macro,seconds=round(time.perf_counter()-started,2))
        history.append(row)
        # Select exclusively from the full-noise training stage.
        if stage==2 and macro>best_score:
            best_score=macro
            torch.save(dict(classifier={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},mean=torch.from_numpy(mean),std=torch.from_numpy(std),
                encoder_name='base',encoder_sha256=sha(ROOT/'tools/cosyvoice-local/runtime/asr-models/base.pt'),
                classes=CLASSES,feature_version=1,max_seconds=MAX_SECONDS,feature_dim=FEATURE_DIM,
                frontend_sha256=sha(HERE/'model.py'),epoch=epoch+1,val_macro_recall=macro),target/'classifier.pt')
        if epoch%5==0 or epoch+1==args.epochs:
            print(json.dumps(row),flush=True)
        write_json(target/'history.json',history)
    checkpoint=torch.load(target/'classifier.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['classifier'])
    model.cuda().eval()
    with torch.inference_mode():
        val_probs=torch.cat([model(b).softmax(1) for b in x['val'].split(512)]).cpu().numpy()
    val_records=[records[i] for i in index['val']]
    # Maximize balanced recall on validation only. Test data never sets this threshold.
    candidates=[]
    for threshold in np.arange(.3,.91,.02):
        m=report_metrics(val_records,val_probs,float(threshold))
        candidates.append((np.mean([v for v in m['per_class_recall'] if v is not None]),float(threshold)))
    threshold=max(candidates,key=lambda pair:pair[0])[1]
    with torch.inference_mode():
        test_probs=torch.cat([model(b).softmax(1) for b in x['test'].split(512)]).cpu().numpy()
    test_records=[records[i] for i in index['test']]
    evaluation=dict(selected_epoch=checkpoint['epoch'],threshold=threshold,
        validation=report_metrics(val_records,val_probs,threshold),test=report_metrics(test_records,test_probs,threshold),
        test_clean=report_metrics([r for r in test_records if r['scene']=='clean'],test_probs[[r['scene']=='clean' for r in test_records]],threshold),
        by_snr={},by_scene={},test_speakers=['real3'],
        limitation='One held-out real speaker with 12 original utterances; augmented test clips are correlated. No real elderly cohort or continuous microphone acceptance test.')
    for field,key in [('snr_target_db','by_snr'),('scene','by_scene')]:
        for value in sorted({str(r.get(field)) for r in test_records}):
            selected=np.array([str(r.get(field))==value for r in test_records])
            evaluation[key][value]=report_metrics([r for r,k in zip(test_records,selected) if k],test_probs[selected],threshold)
    write_json(target/'evaluation.json',evaluation)
    checkpoint['threshold']=threshold
    checkpoint['data_policy']=policy
    checkpoint['dataset_root']=str(OUT)
    checkpoint['dataset_sha256']=sha(OUT/'dataset.jsonl')
    torch.save(checkpoint,target/'classifier.pt')
    torch.save(model.cpu().state_dict(),target/'classifier-state.pt')
    with (target/'test-predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['id','wav','expected','predicted','confidence','scene','snr_db','speed'])
        for r,p in zip(test_records,test_probs):
            cid=int(p.argmax()) if p.max()>=threshold else 6
            writer.writerow([r['id'],r['wav'],r['class_key'],CLASSES[cid][0],float(p.max()),r['scene'],r.get('snr_target_db'),r['speed']])
    write_json(target/'checksums.json',{p.name:sha(p) for p in target.glob('*') if p.is_file() and p.name!='checksums.json'})
    print(json.dumps(evaluation,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
