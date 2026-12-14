"""Unprompted SenseVoice review; download the official small int8 ASR once."""
import argparse
import tarfile
import time
import urllib.request
from common import *

ASR = HERE/'runtime/sensevoice'
URL = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2'


def download():
    ASR.mkdir(parents=True,exist_ok=True)
    model=ASR/'model.int8.onnx'
    tokens=ASR/'tokens.txt'
    if model.is_file() and tokens.is_file():
        return
    archive=ASR/'sensevoice.tar.bz2'
    if not archive.exists():
        temporary=archive.with_suffix('.part')
        print('Downloading official SenseVoice int8 review model (163 MB)...',flush=True)
        with urllib.request.urlopen(URL,timeout=45) as response, temporary.open('wb') as out:
            expected=int(response.headers.get('Content-Length','0'))
            downloaded=0
            while True:
                data=response.read(4*1024*1024)
                if not data:
                    break
                out.write(data)
                downloaded+=len(data)
                print(f'download {downloaded/1024/1024:.1f} MB',flush=True)
        if expected and downloaded!=expected:
            raise RuntimeError('Incomplete download')
        temporary.replace(archive)
    # Extract only named regular model files, never arbitrary archive paths.
    with tarfile.open(archive,'r:bz2') as tar:
        for member in tar:
            if member.isfile() and Path(member.name).name in ('model.int8.onnx','tokens.txt'):
                target=ASR/Path(member.name).name
                with tar.extractfile(member) as source,target.open('wb') as out:
                    import shutil
                    shutil.copyfileobj(source,out)
    write_json(ASR/'download-info.json',dict(url=URL,archive_sha256=sha(archive),
        model_sha256=sha(model),tokens_sha256=sha(tokens),purpose='local_unprompted_content_review'))


def main():
    import numpy as np
    import soundfile as sf
    import sherpa_onnx
    from pypinyin import lazy_pinyin
    parser=argparse.ArgumentParser()
    parser.add_argument('family',choices=['originals','design','clone'])
    args=parser.parse_args()
    download()
    records=read_records(OUT/f'{args.family}.jsonl')
    target=OUT/f'{args.family}-verified.jsonl'
    previous={r['id']:r for r in read_records(target)}
    review_hash=sha(ASR/'model.int8.onnx')
    recognizer=None
    for index,item in enumerate(records,1):
        if item['id'] in previous and previous[item['id']]['sha256']==item['sha256']:
            continue
        if recognizer is None:
            recognizer=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(ASR/'model.int8.onnx'),
                tokens=str(ASR/'tokens.txt'),num_threads=4,language='zh',use_itn=False,provider='cpu')
        y,sr=sf.read(OUT/item['wav'],dtype='float32')
        started=time.perf_counter()
        stream=recognizer.create_stream()
        stream.accept_waveform(sr,y)
        recognizer.decode_stream(stream)
        transcript=re.sub(r'<\|[^|]*\|>','',stream.result.text)
        normalized_text=normalized(transcript)
        cid=classify_text(normalized_text)
        matched=cid==item['class_id']
        if item['class_id']==6:
            # Negative speech must match the requested words phonetically too.
            matched=cid is None and lazy_pinyin(normalized_text)==lazy_pinyin(normalized(item['text']))
        if not matched and item['class_id']<6:
            matched=any(lazy_pinyin(normalized_text)==lazy_pinyin(p) for p,c in ALIASES.items() if c==item['class_id'])
        record=dict(item,whisper_transcript=item.get('asr_transcript'),asr_transcript=transcript,
            content_check='asr_pass' if matched else 'review_required',review_method='local_SenseVoice_int8_unprompted_not_human',
            review_model_sha256=review_hash,duration=len(y)/sr,
            asr_seconds=round(time.perf_counter()-started,3))
        append(target,record)
        print(f"[{index}/{len(records)}] {item['id']} {item['text']} -> {transcript} [{record['content_check']}]",flush=True)
    all_records={r['id']:r for r in read_records(target)}
    write_json(target.with_suffix('.summary.json'),dict(total=len(all_records),passed=sum(r['content_check']=='asr_pass' for r in all_records.values()),
        review_required=[r for r in all_records.values() if r['content_check']!='asr_pass']))


if __name__=='__main__':
    main()
