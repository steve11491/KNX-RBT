"""Convert and transcribe original recordings locally; preserve all source files."""
import argparse
import subprocess
import time
from common import *


def main():
    import imageio_ffmpeg
    import soundfile as sf
    import numpy as np
    import torch
    import whisper
    parser = argparse.ArgumentParser()
    parser.add_argument('--review', type=Path, help='Review an existing synthesis manifest instead of originals')
    parser.add_argument('--device', default='cuda', choices=['cpu','cuda'])
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    export_labels()
    if args.review:
        records = read_records(args.review)
        review_path = args.review.with_name(args.review.stem + '-review.jsonl')
    else:
        records = []
        for group in (1, 2, 3):
            folder = ROOT / f'音频/本地功能/人声/本地语音{group}'
            for source in sorted(folder.iterdir()):
                if source.suffix.lower() not in ('.m4a', '.mp3', '.wav'):
                    continue
                text = re.sub(r'\d+$', '', source.stem)
                cid = classify_text(text)
                if cid is None:
                    raise ValueError(f'Unmapped original filename: {source}')
                identity = sha(source)
                target = OUT / 'originals16k' / f'real{group}' / (source.stem + '.wav')
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-hide_banner',
                        '-loglevel', 'error', '-y', '-i', str(source), '-ac', '1', '-ar', str(SR),
                        '-c:a', 'pcm_s16le', str(target)], check=True)
                records.append(dict(id=f'real{group}_{identity[:12]}', text=text, class_id=cid,
                    class_key=CLASSES[cid][0], source=str(source), source_sha256=identity,
                    wav=str(target.relative_to(OUT).as_posix()), sha256=sha(target),
                    split_group=f'real{group}', split='test' if group == 3 else 'train',
                    family='real', age_style='未标注', gender_style='未标注', delivery='原始',
                    synthetic=False, human_review_completed=False))
        write_json(OUT / 'source-inventory.json', records)
        review_path = OUT / 'originals.jsonl'
    previous = {r['id']: r for r in read_records(review_path)}
    model = None
    for i, item in enumerate(records, 1):
        old = previous.get(item['id'])
        if old and old['sha256'] == item['sha256']:
            continue
        if model is None:
            model = whisper.load_model('base', device=args.device, download_root=str(ROOT / 'tools/cosyvoice-local/runtime/asr-models'))
        start = time.perf_counter()
        y, sr = sf.read(OUT / item['wav'], dtype='float32')
        assert sr == SR and y.ndim == 1 and np.isfinite(y).all()
        result = model.transcribe(y, language='zh', fp16=args.device=='cuda', temperature=0,
                                  condition_on_previous_text=False)
        transcript = normalized(result['text'])
        matched = classify_text(transcript) == item['class_id']
        if item['class_id'] == 6:
            matched = classify_text(transcript) is None and len(transcript) >= 2
        # Phonetic matching handles common short-command homophone transcription errors.
        if not matched and item['class_id'] < 6:
            sys.path.append(str(ROOT/'tools/qwen3-local/.venv/Lib/site-packages'))
            from pypinyin import lazy_pinyin
            expected = [p for p, cid in ALIASES.items() if cid == item['class_id']]
            matched = any(lazy_pinyin(transcript) == lazy_pinyin(p) for p in expected)
        record = dict(item, asr_transcript=result['text'], content_check='asr_pass' if matched else 'review_required',
                      duration=len(y)/sr, rms=float(np.sqrt(np.mean(y*y))), peak=float(np.max(np.abs(y))),
                      review_method='local_whisper_base_unprompted_not_human', asr_seconds=round(time.perf_counter()-start, 2))
        append(review_path, record)
        print(f"[{i}/{len(records)}] {item['id']} {item['text']} -> {result['text']} [{record['content_check']}]", flush=True)
    reviewed = {r['id']: r for r in read_records(review_path)}
    write_json(review_path.with_suffix('.summary.json'), {'total':len(records), 'passed':sum(r['content_check']=='asr_pass' for r in reviewed.values()),
               'review_required':[r for r in reviewed.values() if r['content_check']!='asr_pass']})


if __name__ == '__main__':
    main()
