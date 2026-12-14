"""Local Qwen voice design and CosyVoice reference cloning, with resumable provenance."""
import argparse
import math
import os
import time
from common import *

RUNTIME = ROOT / 'tools/qwen3-local/runtime'
for key, value in {'HF_HOME': str(RUNTIME/'huggingface'), 'HF_HUB_OFFLINE':'1',
    'TOKENIZERS_PARALLELISM':'false', 'NUMBA_CACHE_DIR':str(RUNTIME/'numba')}.items():
    os.environ[key] = value


def design_plan():
    import importlib.util
    spec = importlib.util.spec_from_file_location('old_design', ROOT/'tools/qwen3-local/generate_dataset.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Two requested timbres per age x gender; hold out four complete profiles for validation.
    profiles = [module.PROFILES[i] for i in (0,3,5,8,10,12,13,15,16,17,18,19)]
    validation = {'om04','of04','mm03','yf02'}
    plan = []
    for pi, (profile, gender, age, years, features) in enumerate(profiles):
        phrases = [(text, cid) for cid, (_,_,texts) in enumerate(CLASSES[:6]) for text in texts]
        phrases += [(NEGATIVES[(pi*4+j) % len(NEGATIVES)], 6) for j in range(4)]
        for j, (text, cid) in enumerate(phrases):
            delivery, instruction = [('正常','正常语速，清楚自然地说话'),
                ('慢速轻声','稍慢语速，轻声说话，保持吐字完整'),
                ('快速连读','较快语速，自然连读，保持每个字完整')][(pi+j)%3]
            plan.append(dict(id=f'design_{profile}_{j:02d}', text=text, class_id=cid,
                class_key=CLASSES[cid][0], split_group=f'design_{profile}',
                split='val' if profile in validation else 'train', family='qwen_design',
                age_style=age, gender_style=gender, delivery=delivery, synthetic=True,
                human_review_completed=False, seed=20261211+len(plan)*37,
                instruction=f'中国普通话{gender}声，{years}{age}听感，{features}。{instruction}。只说输入文字。'))
    return plan


def clone_plan():
    # Test speaker real3 is never used as a conditioning reference for training.
    # Keep reference selection fixed to the first Whisper review for repeatable resume.
    originals = [r for r in read_records(OUT/'originals.jsonl') if r['split']=='train' and r['content_check']=='asr_pass']
    plan = []
    for r in originals:
        for speed in (0.85, 1.15):
            plan.append(dict(id=f"clone_{r['id']}_{int(speed*100)}", text=r['text'], class_id=r['class_id'],
                class_key=r['class_key'], split_group=r['split_group'], split=r['split'],
                family='cosy_clone', reference_wav=r['wav'], reference_sha256=r['sha256'],
                age_style='原参考音色', gender_style='原参考音色', delivery=f'克隆语速{speed}',
                speed=speed, synthetic=True, human_review_completed=False, seed=20261211+len(plan)*41))
    return plan


def main():
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    parser = argparse.ArgumentParser()
    parser.add_argument('family', choices=['design','clone'])
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan = design_plan() if args.family=='design' else clone_plan()
    plan_path = OUT / f'{args.family}-plan.json'
    plan_hash = hashlib.sha256(json.dumps(plan, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if plan_path.exists() and json.loads(plan_path.read_text(encoding='utf-8'))['sha256'] != plan_hash:
        raise RuntimeError('Generation plan changed: use a new output directory')
    write_json(plan_path, dict(sha256=plan_hash, items=plan))
    manifest = OUT / f'{args.family}.jsonl'
    done = {r['id']: r for r in read_records(manifest)}
    for r in done.values():
        if sha(OUT/r['wav']) != r['sha256']:
            raise RuntimeError(f"Changed generated file: {r['wav']}")
    if len(done) == len(plan):
        print('Already complete', flush=True)
        return
    if args.family=='design':
        from qwen_tts import Qwen3TTSModel
        from transformers import set_seed
        model_dir = ROOT/'tools/qwen3-local/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign'
        model = Qwen3TTSModel.from_pretrained(str(model_dir), device_map='cuda:0', dtype=torch.bfloat16,
            attn_implementation='sdpa', low_cpu_mem_usage=True, local_files_only=True)
    else:
        sys.path.insert(0, str(ROOT/'tools/cosyvoice-local'))
        from app import load_model, MODEL_DIR
        from cosyvoice.utils.common import set_all_random_seed
        model_dir = MODEL_DIR
        model = load_model()
    model_info = json.loads((model_dir/'download-info.json').read_text(encoding='utf-8'))
    count = 0
    for index, item in enumerate(plan, 1):
        if item['id'] in done:
            continue
        if args.limit is not None and count >= args.limit:
            break
        start = time.perf_counter()
        for attempt in range(3):
            seed = item['seed']+attempt*10000
            if args.family=='design':
                set_seed(seed)
                with torch.inference_mode():
                    waves, sr = model.generate_voice_design(text=item['text']+'。', language='Chinese',
                        instruct=item['instruction'], max_new_tokens=150, do_sample=True)
                y = np.asarray(waves[0], dtype=np.float32).reshape(-1)
            else:
                set_all_random_seed(seed)
                if sha(OUT/item['reference_wav']) != item['reference_sha256']:
                    raise RuntimeError('Reference changed')
                with torch.inference_mode():
                    chunks = model.inference_zero_shot(item['text']+'。',
                        'You are a helpful assistant.<|endofprompt|>'+item['text']+'。',
                        str(OUT/item['reference_wav']), stream=False, speed=item['speed'], text_frontend=False)
                    waves = [r['tts_speech'].detach().float().cpu().numpy().reshape(-1) for r in chunks]
                y = np.concatenate(waves) if waves else np.zeros(0, dtype=np.float32)
                sr = model.sample_rate
            duration = len(y)/sr
            if np.isfinite(y).all() and 0.5 < duration < 5.8 and np.sqrt(np.mean(y*y)) > 0.0001:
                break
        else:
            raise RuntimeError(f"Invalid generated speech: {item['id']}")
        y *= min(1., .95/max(float(np.abs(y).max()), 1e-8))
        divisor = math.gcd(sr, SR)
        y = resample_poly(y, SR//divisor, sr//divisor)
        relative = f"clean/{args.family}/{item['class_key']}/{item['id']}.wav"
        target = OUT/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, y, SR, subtype='PCM_16')
        record = dict(item, wav=relative, sha256=sha(target), seed_used=seed,
            duration=len(y)/SR, elapsed_seconds=round(time.perf_counter()-start, 2),
            model_revision=model_info.get('revision'), model_repo=model_info.get('repo',str(model_dir)))
        append(manifest, record)
        count += 1
        print(f"[{index}/{len(plan)}] {item['id']} {item['text']} {duration:.2f}s {record['elapsed_seconds']:.1f}s", flush=True)
    write_json(OUT/f'{args.family}-summary.json', dict(expected=len(plan), completed=len(read_records(manifest))))


if __name__=='__main__':
    main()
