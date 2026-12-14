"""Create a board deployment archive without source audio or training data."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent
BUNDLE=HERE/'runtime/bundle'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--provider',choices=['cpu','rknn'],default='cpu')
    args=parser.parse_args()
    provider=args.provider
    if provider=='rknn':
        summary=json.loads((HERE/'runtime/rknn-bundled-1threads-summary.json').read_text(encoding='utf-8'))
        if summary['pc_event_disagreements'] or summary['positive_hits']!=summary['positive_examples']:
            raise RuntimeError('RKNN failed migration regression; no deployable package will be produced')
    model='onnx' if provider=='cpu' else 'rknn'
    folder=HERE/'runtime'/f'knx-kws-rk3588-{provider}-20261210'
    folder.mkdir(exist_ok=True)
    libraries='${ROOT}/lib'
    default_threads=2 if provider=='cpu' else 1
    script=f'''#!/system/bin/sh
set -eu
ROOT=$(CDPATH= cd "$(dirname "$0")" && pwd)
if [ "$#" -lt 1 ]; then echo "Usage: sh $0 /absolute/path/manifest.tsv [threads]" >&2; exit 2; fi
export LD_LIBRARY_PATH="{libraries}"
exec "$ROOT/bin/knx-kws" {provider} "$ROOT/models/{model}" "$1" "${{2:-{default_threads}}}"
'''
    (folder/'run.sh').write_bytes(script.encode('utf-8'))
    readme=f'''RK3588 Android arm64 KWS / 2026-12-10

Provider: {provider}; recommended trained stage: stage_12db.
Keywords: 小诺小诺 / 康伴康伴. Threshold 0.25, score 1.0.

Unpack this archive on the PC, then push its contents to a new writable
Android directory under /data/local/tmp. Keep bin/, lib/ and models/ together.
Run chmod 755 bin/knx-kws. Runtime libraries are supplied in lib/.
The delivered CPU model passed the migration regression. Experimental
RKNN conversion did not pass and is not included in the CPU package.

Prepare a UTF-8 TSV manifest (no header), one line per mono PCM16/16kHz WAV:
test001<TAB>/absolute/path/on/device/test001.wav

Run: sh run.sh /absolute/path/to/manifest.tsv {default_threads}
The result is one JSON row per audio file. Empty events means no wake phrase.
File-based streaming inference uses run.sh. Live USB microphone testing uses
su 0 sh mic_control.sh start CARD 0 900; status/stop are also supported.
The live runner requires the device's existing system TinyALSA library.
It logs keywords and levels without saving continuous raw audio. This is
native userdebug testing; integration into a microphone Android APK is separate.

No audio dataset or training checkpoint is included. Synthetic migration
regression does not establish real-person accuracy or product acceptance.
Original model source: pkufool/icefall-kws-zipformer-zh-en-3M-2025-12-20.
Runtime source: k2-fsa/sherpa-onnx v1.12.40 android-rknn release.
'''
    (folder/'DEPLOY.txt').write_bytes(readme.encode('utf-8'))
    files=[(BUNDLE/'bin/knx-kws','bin/knx-kws')]
    files += [(p,'lib/'+p.name) for p in sorted((BUNDLE/'lib').glob('*.so'))]
    files += [(p,f'models/{model}/'+p.name) for p in sorted((BUNDLE/'models'/model).iterdir()) if p.is_file()]
    files += [(folder/'run.sh','run.sh'),(folder/'DEPLOY.txt','DEPLOY.txt')]
    microphone=BUNDLE/'bin/knx-kws-mic'
    if microphone.is_file():
        files += [(microphone,'bin/knx-kws-mic'),(HERE/'mic_control.sh','mic_control.sh'),
                  (HERE/'MICROPHONE.md','MICROPHONE.md'),(HERE/'THIRD_PARTY_NOTICES.txt','THIRD_PARTY_NOTICES.txt')]
    for p,name in files:
        if p.suffix.lower() in {'.wav','.mp3','.flac','.pt','.safetensors'}:
            raise RuntimeError('Unexpected dataset or checkpoint in deployment package')
    checks='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+name for p,name in files)+'\n'
    (folder/'SHA256SUMS').write_bytes(checks.encode('utf-8'))
    files.append((folder/'SHA256SUMS','SHA256SUMS'))
    archive=folder.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=3) as handle:
        for p,name in files:handle.add(p,arcname=name,recursive=False)
    with tarfile.open(archive,'r:gz') as handle:
        for entry in handle.getmembers():
            actual=hashlib.sha256(handle.extractfile(entry).read()).hexdigest()
            source=next(p for p,name in files if name==entry.name)
            if actual!=hashlib.sha256(source.read_bytes()).hexdigest():raise RuntimeError('Archive integrity failure')
    (HERE/'runtime'/(archive.name+'.sha256')).write_bytes((hashlib.sha256(archive.read_bytes()).hexdigest()+'  '+archive.name+'\n').encode('utf-8'))
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,
                      'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'datasets_included':False}))


if __name__=='__main__':main()
