"""Cross-check deployed C log-mel + ONNX against the training Python frontend.

Run with the existing Windows GPU Python; calls WSL only for the native C frontend.
Writes private Android replay fixtures and a machine-readable validation report.
"""
import sys, json, subprocess, ctypes
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tools/local-commands'))
from common import active_dataset_root,read_records,write_json,sha
from model import load_encoder,prepare_wave,embeddings,Classifier,whisper_module
import numpy as np
import torch
import soundfile as sf
import onnxruntime as ort


def linux(path):return '/mnt/'+str(path)[0].lower()+str(path)[2:].replace('\\','/')


def main():
    torch.set_num_threads(4)
    out=HERE/'runtime/command-validation';out.mkdir(exist_ok=True)
    dataset=active_dataset_root()
    records=read_records(dataset/'test.jsonl')
    chosen=[]
    # Twelve original utterances, then matched noisy/distance samples across classes.
    parents=set()
    for row in records:
        if row['class_id']<6 and row.get('scene')=='clean' and row.get('speed')==1.0 and row['parent_id'] not in parents:
            parents.add(row['parent_id']);chosen.append(row)
    for cid in range(7):
        for snr in (6,18,30):
            candidates=[r for r in records if r['class_id']==cid and r.get('snr_target_db')==snr]
            if candidates:chosen.append(candidates[(cid*43+snr)%len(candidates)])
    # Unknown/background records often have a separate SNR schema.
    for row in [r for r in records if r['class_id']==6][:3]:
        if row not in chosen:chosen.append(row)
    filters=HERE/'runtime/commands/mel_filters.bin'
    for i,row in enumerate(chosen):
        wave,sr=sf.read(dataset/row['wav'],dtype='float32')
        if sr!=16000 or wave.ndim!=1:raise RuntimeError('Unexpected fixture format')
        wave.astype('<f4').tofile(out/f'{i:03}.f32')
    np.zeros(16000,dtype='<f4').tofile(out/f'{len(chosen):03}.f32')
    script='''import ctypes, numpy as np
from pathlib import Path
directory=Path(__import__('sys').argv[1])
lib=ctypes.CDLL(__import__('sys').argv[2]); fn=lib.command_mel
fp=ctypes.POINTER(ctypes.c_float)
fn.argtypes=[fp,ctypes.c_int,fp,fp,ctypes.POINTER(ctypes.c_int64)];fn.restype=ctypes.c_int
filters=np.fromfile(__import__('sys').argv[3],dtype='<f4')
for file in sorted(directory.glob('*.f32')):
    pcm=np.fromfile(file,dtype='<f4');mel=np.empty((1,80,800),dtype=np.float32);length=ctypes.c_int64()
    result=fn(pcm.ctypes.data_as(fp),len(pcm),filters.ctypes.data_as(fp),mel.ctypes.data_as(fp),ctypes.byref(length))
    np.savez(file.with_suffix('.npz'),mel=mel,length=np.array([length.value],np.int64),status=result)
'''
    helper=out/'native_frontend_check.py';helper.write_text(script,encoding='utf-8')
    subprocess.run(['wsl','-d','Ubuntu','--exec','/mnt/d/DDRC/tap_machine/tools/kws-training/.venv-wsl/bin/python',linux(helper),linux(out),linux(HERE/'runtime/frontend.so'),linux(filters)],check=True)
    ckpt=torch.load(dataset/'model/classifier.pt',map_location='cpu',weights_only=False)
    encoder=load_encoder('cpu');head=Classifier().eval();head.load_state_dict(ckpt['classifier'])
    options=ort.SessionOptions();options.intra_op_num_threads=4
    session=ort.InferenceSession(str(HERE/'runtime/commands/commands.onnx'),options,providers=['CPUExecutionProvider'])
    results=[];fixtures=[]
    for i,row in enumerate(chosen):
        wave=np.fromfile(out/f'{i:03}.f32',dtype='<f4');padded,length=prepare_wave(wave)
        reference_mel=whisper_module().log_mel_spectrogram(torch.from_numpy(padded)).numpy()[None]
        native=np.load(out/f'{i:03}.npz')
        if native['status']!=0 or native['length'][0]!=length:raise RuntimeError('Native trim mismatch')
        mel_error=float(np.abs(reference_mel-native['mel']).max())
        features=embeddings(encoder,[padded],[length],device='cpu')
        x=np.clip((features-ckpt['mean'].numpy())/ckpt['std'].numpy(),-8,8)
        with torch.inference_mode():expected=head(torch.from_numpy(x)).softmax(1).numpy()[0]
        actual=session.run(None,{'mel':native['mel'],'length':native['length']})[0][0]
        error=float(np.abs(actual-expected).max())
        if mel_error>.003 or error>.002 or expected.argmax()!=actual.argmax():
            raise RuntimeError(f'Native parity failed {i}: mel={mel_error} probabilities={error}')
        cid=int(actual.argmax()) if actual.max()>=.3 else 6
        result=dict(id=i,expected_class=row['class_id'],class_id=cid,reference_class_id=int(expected.argmax()),
            confidence=float(actual.max()),mel_max_error=mel_error,probability_max_error=error,
            source=row['id'],scene=row.get('scene'),snr=row.get('snr_target_db'),probabilities=actual.tolist())
        results.append(result);fixtures.append(dict(file=f'{i:03}.f32',expected=cid,label=row['class_id'],probabilities=actual.tolist(),sha256=sha(out/f'{i:03}.f32')))
        print(json.dumps(result,ensure_ascii=False),flush=True)
    zero=np.load(out/f'{len(chosen):03}.npz');assert int(zero['status'])==1
    fixtures.append(dict(file=f'{len(chosen):03}.f32',expected=6,label=6,probabilities=[0,0,0,0,0,0,1],sha256=sha(out/f'{len(chosen):03}.f32')))
    write_json(out/'replay.json',fixtures)
    write_json(out/'report.json',dict(tested=len(results),onnx_model_sha256=sha(HERE/'runtime/commands/commands.onnx'),
        max_mel_error=max(r['mel_max_error'] for r in results),max_probability_error=max(r['probability_max_error'] for r in results),
        native_labels_match_reference=all(r['class_id']==r['reference_class_id'] for r in results),
        labeled_correct=sum(r['class_id']==r['expected_class'] for r in results),silence_rejected=True,results=results))


if __name__=='__main__':main()
