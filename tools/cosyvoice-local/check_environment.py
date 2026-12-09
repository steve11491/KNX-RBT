"""Check the local runtime without loading or downloading model weights."""
import importlib
import json
from pathlib import Path
import sys

from app import CODE, MODEL_DIR, RUNTIME, audio_sources, prepare_reference

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    report = {"python": sys.version, "code": str(CODE), "model_dir": str(MODEL_DIR)}
    for name in ["torch", "torchaudio", "onnxruntime", "transformers", "gradio",
                 "pyworld", "pyarrow", "whisper", "imageio_ffmpeg"]:
        module = importlib.import_module(name)
        report[name] = getattr(module, "__version__", "import OK")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    probe = torch.arange(16, device="cuda", dtype=torch.float32)
    assert int(probe.sum().item()) == 120
    report["gpu"] = torch.cuda.get_device_name(0)
    report["cuda_version"] = torch.version.cuda
    from cosyvoice.cli.cosyvoice import AutoModel  # noqa: F401
    report["cosyvoice_import"] = "OK"
    report["references"] = []
    for source in audio_sources():
        converted, digest, duration = prepare_reference(source)
        report["references"].append({
            "source": source, "converted": str(converted), "sha256": digest,
            "duration_seconds": round(duration, 3),
        })
    required = ["cosyvoice3.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx",
                "speech_tokenizer_v3.onnx", "CosyVoice-BlankEN/model.safetensors"]
    missing = [name for name in required if not (MODEL_DIR / name).is_file()]
    report["model_weights"] = {"ready": not missing, "missing": missing}
    RUNTIME.mkdir(parents=True, exist_ok=True)
    (RUNTIME / "environment-check.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
