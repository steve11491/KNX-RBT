"""Shared configuration for the six local health command classes."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / '音频/本地功能/合成声音/六功能_20261211'
SR = 16000
CLASSES = [
    ('blood_pressure', '测量血压', ['测量血压', '帮我测量血压']),
    ('blood_glucose', '测量血糖', ['测量血糖', '帮我测量血糖']),
    ('body_fat', '测量体脂', ['测量体脂', '帮我测量体脂率']),
    ('waist', '测量腰围', ['测量腰围', '帮我测量腰围']),
    ('blood_oxygen', '测量血氧', ['测量血氧', '帮我测量血氧']),
    ('ecg', '测量心电图', ['测量心电图', '检测心率']),
    ('unknown', '非指令', []),
]
ALIASES = {phrase: i for i, (_, _, phrases) in enumerate(CLASSES) for phrase in phrases}
ALIASES.update({'帮我测量体脂': 2, '测量体脂率': 2, '测量心率': 5})
NEGATIVES = ['你好小诺', '现在几点了', '今天天气怎么样', '播放音乐',
             '取消测量', '停止测量', '打开灯光', '我的血压正常吗',
             '血糖是什么意思', '我的体脂率是多少', '腰围太大怎么办', '血氧仪在哪里']

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, 'reconfigure'):
        stream.reconfigure(encoding='utf-8', errors='replace')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_records(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()] if path.exists() else []


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def append(path, record):
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def normalized(text):
    return re.sub(r'[^\u4e00-\u9fff]', '', text).replace('體', '体').replace('幫', '帮').replace('測', '测').replace('檢', '检').replace('圍', '围').replace('壓', '压').replace('圖', '图')


def classify_text(text):
    return ALIASES.get(normalized(text))


def export_labels():
    write_json(OUT / 'labels.json', [dict(id=i, key=key, action=action,
        phrases=[p for p, cid in ALIASES.items() if cid == i])
        for i, (key, action, _) in enumerate(CLASSES)])


def active_dataset_root():
    pointer=HERE/'active-dataset.json'
    return Path(json.loads(pointer.read_text(encoding='utf-8'))['root']) if pointer.exists() else OUT
