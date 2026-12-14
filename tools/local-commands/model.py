"""Frozen multilingual Whisper encoder plus a trainable health-command classifier."""
import sys
from common import ROOT, SR
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

MAX_SECONDS = 8
FEATURE_DIM = 512 * 2 * 7


def whisper_module():
    # Both existing environments use CPython 3.10; reuse the local pure-Python package.
    sys.path.append(str(ROOT/'tools/CosyVoice/.venv/Lib/site-packages'))
    import whisper
    return whisper


def load_encoder(device='cuda'):
    whisper = whisper_module()
    model = whisper.load_model('base', device=device,
        download_root=str(ROOT/'tools/cosyvoice-local/runtime/asr-models'))
    encoder = model.encoder
    # This offline command classifier accepts at most eight seconds of speech.
    encoder.positional_embedding = encoder.positional_embedding[:MAX_SECONDS*50].clone()
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def prepare_wave(y, sr=SR):
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        import math
        divisor = math.gcd(sr, SR)
        y = resample_poly(y, SR//divisor, sr//divisor)
    if not len(y) or not np.isfinite(y).all():
        raise ValueError('Audio is empty or contains invalid samples')
    # Remove boundary silence without cutting words; the same operation is used at inference.
    frame = 320
    z = np.pad(y,(0,(-len(y))%frame))
    energy = np.sqrt(np.mean(z.reshape(-1,frame)**2,axis=1))
    selected = np.flatnonzero(energy > max(float(energy.max())*.06,1e-5))
    if len(selected):
        first = max(0,int(selected[0]*frame)-1600)
        last = min(len(y),int((selected[-1]+1)*frame)+1600)
        y = y[first:last]
    if len(y) > MAX_SECONDS*SR:
        raise ValueError(f'Command exceeds {MAX_SECONDS} seconds after trimming: {len(y)/SR:.2f}s')
    count = len(y)
    return np.pad(y.astype(np.float32),(0,MAX_SECONDS*SR-count)), min(MAX_SECONDS*50,max(1,(count+319)//320))


@torch.inference_mode()
def embeddings(encoder, waves, lengths, device='cuda'):
    whisper = whisper_module()
    audio = torch.as_tensor(np.stack(waves), device=device)
    mels = whisper.log_mel_spectrogram(audio)
    with torch.autocast(device_type=device.split(':')[0], enabled=device.startswith('cuda'), dtype=torch.float16):
        hidden = encoder(mels)
    result = []
    for tokens, length in zip(hidden.float(),lengths):
        tokens = tokens[:length]
        features = []
        for bins in (1,2,4):
            for i in range(bins):
                start = i*len(tokens)//bins
                end = max(start+1,(i+1)*len(tokens)//bins)
                part = tokens[start:end]
                features.extend([part.mean(0),part.std(0,unbiased=False)])
        result.append(torch.cat(features))
    return torch.stack(result).cpu().numpy()


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(FEATURE_DIM,256),nn.LayerNorm(256),nn.GELU(),
            nn.Dropout(.3),nn.Linear(256,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,7))

    def forward(self,x):
        return self.layers(x)
