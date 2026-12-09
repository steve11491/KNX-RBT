"""Download the official VoiceDesign checkpoint with the verified local downloader."""
import importlib.util
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
TARGET = Path(__file__).resolve().parent / "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

if __name__ == "__main__":
    os.environ["HF_HOME"] = str(TARGET / ".hf-home")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import HfApi
    spec = importlib.util.spec_from_file_location("verified_download", ROOT / "tools/cosyvoice-local/download_model.py")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.REPO, engine.TARGET = REPO, TARGET
    info = HfApi().model_info(REPO, files_metadata=True)
    selected = [item for item in info.siblings if item.rfilename != ".gitattributes"]
    print(f"Downloading {REPO} revision {info.sha}", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(engine.download_from_modelscope, selected))
    (TARGET / "download-info.json").write_text(json.dumps({
        "repo": REPO, "revision": info.sha, "source": "official ModelScope mirror",
        "files": [{"name": s.rfilename, "size": s.size,
                   "sha256": s.lfs.sha256 if s.lfs else None} for s in selected],
    }, indent=2), encoding="utf-8")
    print("VoiceDesign model verified and ready", flush=True)
