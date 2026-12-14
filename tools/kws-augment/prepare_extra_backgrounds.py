"""Fetch CC0 recordings for four additional scenes, using the existing checked preview workflow."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ASSETS=HERE/'backgrounds-extension-20261211'
SOURCES=[
    ('rain01','rain','Q.K.','56306','Rain_01.wav: light rainfall'),
    ('traffic01','traffic','kiefspoon','269405','Road traffic ambience in Richmond, London'),
    ('office01','office','DiArchangeli','108695','Office Ambience.wav: working-day office soundscape'),
    ('fan01','fan','thegoose09','125552','Fan_01.wav: fan recording'),
    ('fan02','fan','shyguy014','537881','Fan 1.wav: fan recorded using Zoom H4N'),
]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    spec=importlib.util.spec_from_file_location('background_fetch_engine',HERE/'prepare_backgrounds.py')
    engine=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    ASSETS.mkdir(parents=True,exist_ok=True)
    engine.ASSETS=ASSETS
    def fetch(source):
        record=engine.fetch(source)
        record['retrieval_date']='2026-12-11'
        record['language_note']='Not verified as a Chinese local environment; office source is a constructed working-day soundscape'
        (ASSETS/f"{record['id']}.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f"Ready {record['id']}: {record['duration_seconds']:.2f}s",flush=True)
        return record
    with ThreadPoolExecutor(max_workers=2) as pool:
        records=list(pool.map(fetch,SOURCES))
    (ASSETS/'sources.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(sources=len(records),seconds=sum(r['duration_seconds'] for r in records)),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
