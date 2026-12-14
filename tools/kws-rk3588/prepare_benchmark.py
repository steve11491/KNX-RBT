"""Stage a fixed synthetic migration regression set, without changing its audio."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent/'kws-training'
REMOTE='/data/local/tmp/knx-kws-20261210'


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]


def main():
    comparisons=TRAIN/'runtime/comparisons'
    rows={}
    for name in ['heldout_balanced60.jsonl','heldout_core76.jsonl']:
        for row in lines(comparisons/name):rows[row['id']]=row
    pc={r['id']:r['events'] for r in lines(comparisons/'stage_12db_full2776-events.jsonl')}
    bundle=HERE/'runtime/bundle'
    (bundle/'wav').mkdir(parents=True,exist_ok=True)
    manifest=[]
    expected=[]
    for uid,row in rows.items():
        source=Path(row['path'])
        actual=hashlib.sha256(source.read_bytes()).hexdigest()
        if actual!=row['sha256']:raise RuntimeError('Source audio changed')
        shutil.copyfile(source,bundle/'wav'/f'{uid}.wav')
        manifest.append(f"{uid}\t{REMOTE}/wav/{uid}.wav\t{row['label']}")
        expected.append({'id':uid,'label':row['label'],'sha256':actual,'pc_events':pc[uid]})
    (bundle/'manifest.tsv').write_bytes(('\n'.join(manifest)+'\n').encode('utf-8'))
    (HERE/'runtime/benchmark-reference.json').write_text(json.dumps(expected,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'files':len(rows),'positives':sum(r['label']!='non_wake' for r in rows.values()),
                      'negatives':sum(r['label']=='non_wake' for r in rows.values())},ensure_ascii=False))


if __name__=='__main__':main()
