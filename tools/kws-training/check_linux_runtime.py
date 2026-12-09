"""Synthetic forward/backward integration checks, without an optimizer update."""
import json
from pathlib import Path
import subprocess
import sys
import time
import hashlib
import os
from importlib.metadata import version

from model_adapter import HERE, MODEL_ARGS, CHECKPOINT, load_model
from rnnt_objective import rnnt_losses, blank_path_nll


def main():
    import numpy as np
    import torch
    import torchaudio
    import k2
    import lhotse
    from lhotse import Fbank, FbankConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available inside WSL")
    torch.set_num_threads(2)
    torch.manual_seed(20261209)
    started = time.perf_counter()
    model, trainer, params, symbols = load_model("cuda")
    original = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.train()
    # Genuine target token sequence on random features + empty transcription for
    # synthetic background. No source candidate is treated as human-reviewed.
    labels = [[symbols[t] for t in ["x", "iǎo", "n", "uò", "x", "iǎo", "n", "uò"]], []]
    x = torch.randn(2, 120, 80, device="cuda")
    lengths = torch.tensor([120,112], device="cuda",dtype=torch.int64)
    losses = rnnt_losses(model,x,lengths,labels)
    loss = 0.5 * losses[0] + losses[1]
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite integration loss")
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("Invalid gradients")
    # Check all-empty labels separately because pure-background batches occur.
    model.zero_grad(set_to_none=True)
    empty = rnnt_losses(model,x,lengths,[[],[]])
    empty_loss = 0.5 * empty[0] + empty[1]
    if not torch.isfinite(empty_loss):
        raise RuntimeError("Non-finite all-background loss")
    empty_loss.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError("Invalid all-background gradients")
    logits = torch.tensor([[[0.8,0.2],[0.6,0.4],[0.01,0.99]],[[0.9,0.1],[0.2,0.8],[0.3,0.7]]],device="cuda").log().requires_grad_()
    blank_loss = blank_path_nll(logits,torch.tensor([2,1],device="cuda"),0)
    expected = -torch.tensor(0.8*0.6*0.9,device="cuda").log()
    if not torch.allclose(blank_loss,expected,atol=1e-6):
        raise RuntimeError("Exact blank-path analytical regression failed")
    blank_loss.backward()
    if torch.count_nonzero(logits.grad[0,2:]) or torch.count_nonzero(logits.grad[1,1:]):
        raise RuntimeError("Padded frames contributed to blank-path loss")
    # Training-mode running buffers may change, but no model parameter may change.
    unchanged = all(torch.equal(original[name], p.detach().cpu()) for name,p in model.named_parameters())
    if not unchanged:
        raise RuntimeError("Parameters unexpectedly changed without optimizer.step")
    extractor = Fbank(FbankConfig(num_mel_bins=80,dither=0.0,snip_edges=False))
    features = extractor.extract(np.zeros(16000,dtype=np.float32),16000)
    if features.ndim != 2 or features.shape[1] != 80 or not np.isfinite(features).all():
        raise RuntimeError("Invalid training frontend")
    storage = {name:os.environ[name] for name in ["TMPDIR","UV_CACHE_DIR","UV_PYTHON_INSTALL_DIR","CUDA_CACHE_PATH","PYTHONPYCACHEPREFIX"]}
    storage["python_prefix"] = sys.prefix
    if not all(Path(path).resolve().is_relative_to(Path("/mnt/d")) for path in storage.values()):
        raise RuntimeError("Training runtime or cache is outside D drive")
    report = {"python":sys.version.split()[0], "torch":torch.__version__, "torchaudio":torchaudio.__version__,
              "k2":version("k2"), "lhotse":version("lhotse"), "cuda":torch.version.cuda,
              "gpu":torch.cuda.get_device_name(0), "icefall_commit":subprocess.check_output(["git","-C",str(HERE/"icefall"),"rev-parse","HEAD"],text=True).strip(),
              "strict_checkpoint_load":"passed", "mixed_speech_background_rnnt_backward":"passed",
              "all_background_rnnt_backward":"passed", "fbank80_frontend":"passed",
              "exact_blank_path_loss_and_padding":"passed",
              "parameter_update_performed":False, "training_started":False,
              "random_input_test_loss":float(loss.detach()), "random_background_test_loss":float(empty_loss.detach()),
              "parameters":sum(p.numel() for p in model.parameters()), "model_args":MODEL_ARGS,
              "checkpoint_sha256":hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
              "adapter_sha256":hashlib.sha256((HERE/"model_adapter.py").read_bytes()).hexdigest(),
              "objective_sha256":hashlib.sha256((HERE/"rnnt_objective.py").read_bytes()).hexdigest(),
              "storage_paths":storage,
              "peak_gpu_memory_mb":torch.cuda.max_memory_allocated()/1024**2,
              "elapsed_seconds":time.perf_counter()-started}
    destination = HERE / "runtime/linux-runtime-check.json"
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()
