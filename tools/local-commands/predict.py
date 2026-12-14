"""Offline WAV/file inference with an explicit non-command outcome."""
import argparse
import subprocess
import tempfile
from common import *
import numpy as np
import soundfile as sf
import torch
from model import Classifier, MAX_SECONDS, embeddings, load_encoder, prepare_wave


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--model',type=Path,default=active_dataset_root()/'model/classifier.pt')
    args=parser.parse_args()
    torch.set_num_threads(4)
    checkpoint=torch.load(args.model,map_location='cpu',weights_only=False)
    if checkpoint['max_seconds']!=MAX_SECONDS or checkpoint['frontend_sha256']!=sha(HERE/'model.py'):
        raise RuntimeError('Classifier frontend version mismatch')
    if sha(ROOT/'tools/cosyvoice-local/runtime/asr-models/base.pt')!=checkpoint['encoder_sha256']:
        raise RuntimeError('Encoder checkpoint checksum mismatch')
    encoder=load_encoder(args.device)
    model=Classifier().to(args.device).eval()
    model.load_state_dict(checkpoint['classifier'])
    paths=sorted(p for p in args.input.rglob('*') if p.suffix.lower() in ('.wav','.m4a','.mp3','.flac')) if args.input.is_dir() else [args.input]
    records=[]
    for path in paths:
        if path.suffix.lower() in ('.wav','.flac'):
            y,sr=sf.read(path,dtype='float32')
        else:
            # Match the original-data conversion exactly; native compressed-audio
            # decoders and resamplers can otherwise produce different waveforms.
            import imageio_ffmpeg
            with tempfile.TemporaryDirectory() as temporary:
                wav=Path(temporary)/'input.wav'
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error','-y','-i',str(path),'-vn','-ac','1','-ar',str(SR),'-c:a','pcm_s16le',str(wav)],check=True,capture_output=True)
                y,sr=sf.read(wav,dtype='float32')
        rms=float(np.sqrt(np.mean(y*y)))
        wave,length=prepare_wave(y,sr)
        if rms<1e-5:
            row=dict(file=str(path),class_id=6,class_key='unknown',action=None,confidence=1.,reason='silence')
        else:
            feature=embeddings(encoder,[wave],[length],args.device)
            feature=np.clip((feature-checkpoint['mean'].numpy())/checkpoint['std'].numpy(),-8,8)
            with torch.inference_mode():
                probs=model(torch.as_tensor(feature,device=args.device)).softmax(1)[0].cpu().numpy()
            cid=int(probs.argmax()) if probs.max()>=checkpoint['threshold'] else 6
            row=dict(file=str(path),class_id=cid,class_key=CLASSES[cid][0],action=CLASSES[cid][1] if cid<6 else None,
                confidence=float(probs.max()),threshold=checkpoint['threshold'],probabilities={CLASSES[i][0]:float(p) for i,p in enumerate(probs)})
        records.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    if args.output:
        write_json(args.output,records)


if __name__=='__main__':
    main()
