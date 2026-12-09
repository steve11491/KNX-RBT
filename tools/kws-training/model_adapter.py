"""Load the upstream tiny streaming KWS model with verified checkpoint shapes."""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RECIPE = HERE / "icefall/egs/wenetspeech/KWS/zipformer"
CHECKPOINT = HERE / "trainable-model/checkpoint/pretrained-epoch-13-avg-2.pt"
TOKEN_FILE = HERE / "trainable-model/data/lang_phone/tokens.txt"
MODEL_ARGS = [
    "--num-encoder-layers", "1,1,1,1,1,1",
    "--feedforward-dim", "192,192,192,192,192,192",
    "--encoder-dim", "128,128,128,128,128,128",
    "--encoder-unmasked-dim", "128,128,128,128,128,128",
    "--cnn-module-kernel", "15,15,15,15,15,15",
    "--num-heads", "4,4,4,8,4,4",
    "--decoder-dim", "320", "--joiner-dim", "320",
    "--context-size", "2", "--causal", "true",
    "--chunk-size", "8", "--left-context-frames", "64",
]


def load_model(device="cuda", checkpoint=CHECKPOINT):
    import torch
    sys.path.insert(0, str(HERE / "icefall"))
    sys.path.insert(0, str(RECIPE))
    spec = importlib.util.spec_from_file_location("kws_upstream_trainer", RECIPE / "train.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    params = trainer.get_params()
    params.update(vars(trainer.get_parser().parse_args(MODEL_ARGS)))
    symbols = {line.split()[0]: int(line.split()[1]) for line in TOKEN_FILE.read_text(encoding="utf-8").splitlines() if line.strip()}
    params.vocab_size = max(symbols.values()) + 1
    params.blank_id = symbols["<blk>"]
    model = trainer.get_model(params)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # The published checkpoint retains an auxiliary CTC projection. Preserve it
    # exactly while fine tuning the RNN-T path used by the KWS decoder.
    if "ctc_output.1.weight" in data["model"] and not hasattr(model,"ctc_output"):
        vocabulary, dimension = data["model"]["ctc_output.1.weight"].shape
        model.ctc_output = torch.nn.Sequential(torch.nn.Dropout(0.1),torch.nn.Linear(dimension,vocabulary),torch.nn.LogSoftmax(dim=-1))
    model.load_state_dict(data["model"], strict=True)
    model.to(device)
    return model, trainer, params, symbols
