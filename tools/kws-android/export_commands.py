"""Export the active, positive-SNR classifier without changing its weights."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE/'runtime/export-deps'))
sys.path.insert(0, str(ROOT/'tools/local-commands'))
from common import active_dataset_root, sha, write_json, CLASSES
from model import Classifier, load_encoder, whisper_module
import torch
from torch import nn
import numpy as np
import onnx
import onnxruntime as ort


class Deployment(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.encoder = load_encoder('cpu')
        self.head = Classifier().eval()
        self.head.load_state_dict(checkpoint['classifier'])
        self.register_buffer('mean', checkpoint['mean'])
        self.register_buffer('std', checkpoint['std'])
        self.register_buffer('positions', torch.arange(400).reshape(1,400,1))

    def forward(self, mel, length):
        hidden = self.encoder(mel).float()
        features = []
        for bins in (1,2,4):
            for i in range(bins):
                start = length*i//bins
                end = torch.maximum(start+1, length*(i+1)//bins)
                mask = ((self.positions >= start.reshape(1,1,1)) &
                        (self.positions < end.reshape(1,1,1))).float()
                count = mask.sum(1).clamp(min=1)
                mean = (hidden*mask).sum(1)/count
                # Centered variance also matches torch.std for very short bins.
                variance = (((hidden-mean.unsqueeze(1))*mask)**2).sum(1)/count
                features.extend([mean, variance.clamp(min=0).sqrt()])
        x = ((torch.cat(features,1)-self.mean)/self.std).clamp(-8,8)
        return self.head(x).softmax(1)


def main():
    torch.set_num_threads(4)
    source = active_dataset_root()/'model/classifier.pt'
    checkpoint = torch.load(source,map_location='cpu',weights_only=False)
    if checkpoint['frontend_sha256'] != sha(ROOT/'tools/local-commands/model.py'):
        raise RuntimeError('Frontend mismatch')
    if checkpoint['encoder_sha256'] != sha(ROOT/'tools/cosyvoice-local/runtime/asr-models/base.pt'):
        raise RuntimeError('Encoder mismatch')
    whisper_module()
    from whisper.model import MultiHeadAttention
    MultiHeadAttention.use_sdpa = False
    model = Deployment(checkpoint).eval()
    out = HERE/'runtime/commands'; out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(12)
    sample = torch.randn(1,80,800)
    length = torch.tensor([163],dtype=torch.int64)
    target = out/'commands.onnx'
    torch.onnx.export(model,(sample,length),str(target),opset_version=17,
        input_names=['mel','length'],output_names=['probabilities'],do_constant_folding=True,
        dynamo=False)
    onnx.checker.check_model(str(target))
    opts=ort.SessionOptions();opts.intra_op_num_threads=4
    session=ort.InferenceSession(str(target),opts,providers=['CPUExecutionProvider'])
    errors=[]
    for n in [1,3,97,163,399,400]:
        lens=torch.tensor([n],dtype=torch.int64)
        with torch.inference_mode(): expected=model(sample,lens).numpy()
        actual=session.run(None,{'mel':sample.numpy(),'length':lens.numpy()})[0]
        error=float(np.max(np.abs(actual-expected)));errors.append(error)
        if error>1e-4: raise RuntimeError(f'Export probability mismatch: {n}: {error}')
    whisper_module().audio.mel_filters('cpu',80).numpy().astype('<f4').tofile(out/'mel_filters.bin')
    metadata=dict(revision='positive-snr-designed-primary-v3',source_checkpoint_sha256=sha(source),
        encoder_sha256=checkpoint['encoder_sha256'],frontend_sha256=checkpoint['frontend_sha256'],
        threshold=float(checkpoint['threshold']),sample_rate=16000,max_seconds=8,
        classes=[dict(id=i,key=c[0],label=c[1],phrases=c[2]) for i,c in enumerate(CLASSES)],
        excluded_snr_db=[-6,0],onnx_opset=17,export_max_probability_error=max(errors),
        files={name:sha(out/name) for name in ['commands.onnx','mel_filters.bin']})
    write_json(out/'config.json',metadata)
    print(metadata,flush=True)


if __name__=='__main__': main()
