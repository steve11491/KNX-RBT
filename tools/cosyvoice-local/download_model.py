"""Download only the files required for regular CosyVoice 3 inference."""
import json
import argparse
import os
import fnmatch
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
TARGET = ROOT / "tools/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B"

PATTERNS = [
    "README.md", "LICENSE*", "config*.json", "cosyvoice3.yaml",
    "campplus.onnx", "speech_tokenizer_v3.onnx", "flow.pt",
    "hift.pt", "llm.pt", "CosyVoice-BlankEN/*",
]


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_from_modelscope(item):
    import requests
    target = TARGET / item.rfilename
    expected_sha = item.lfs.sha256 if item.lfs else None
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == item.size:
        if expected_sha is None or digest_file(target) == expected_sha:
            print(f"Verified existing: {item.rfilename}", flush=True)
            return
    partial = target.with_name(target.name + ".download")
    url = f"https://modelscope.cn/api/v1/models/{REPO}/repo"
    for attempt in range(3):
        start = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={start}-"} if start else {}
        try:
            with requests.get(url, params={"Revision": "master", "FilePath": item.rfilename},
                              headers=headers, stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                if start and response.status_code == 200:
                    start = 0
                if response.status_code == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {start}-"):
                        raise RuntimeError(f"Unexpected range: {content_range}")
                mode = "ab" if start else "wb"
                last_report = time.monotonic()
                current = start
                print(f"Downloading {item.rfilename}: {current}/{item.size}", flush=True)
                with partial.open(mode) as handle:
                    for chunk in response.iter_content(4 * 1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                            current += len(chunk)
                        if time.monotonic() - last_report >= 15:
                            print(f"{item.rfilename}: {current / 1048576:.0f}/{item.size / 1048576:.0f} MiB", flush=True)
                            last_report = time.monotonic()
            if partial.stat().st_size != item.size:
                raise RuntimeError(f"Incomplete file {item.rfilename}: {partial.stat().st_size}/{item.size}")
            actual_sha = digest_file(partial)
            if expected_sha and actual_sha != expected_sha:
                raise RuntimeError(f"SHA256 mismatch: {item.rfilename}")
            partial.replace(target)
            print(f"Verified download: {item.rfilename}", flush=True)
            return
        except Exception as exc:
            print(f"Attempt {attempt + 1} failed for {item.rfilename}: {exc}", flush=True)
            if attempt == 2:
                raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=TARGET,
                        help="模型存放目录，可指定外置硬盘路径")
    parser.add_argument("--source", choices=["huggingface", "modelscope"], default="huggingface")
    args = parser.parse_args()
    TARGET = args.model_dir.expanduser().resolve()
    os.environ["HF_HOME"] = str(TARGET / ".hf-home")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(REPO, files_metadata=True)
    print(f"Downloading {REPO} revision {info.sha} to {TARGET}", flush=True)
    selected = [s for s in info.siblings if any(fnmatch.fnmatch(s.rfilename, p) for p in PATTERNS)]
    if args.source == "modelscope":
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(download_from_modelscope, selected))
    else:
        snapshot_download(REPO, revision=info.sha, local_dir=str(TARGET),
                          allow_patterns=PATTERNS, max_workers=2)
    (TARGET / "download-info.json").write_text(
        json.dumps({"repo": REPO, "revision": info.sha, "source": args.source,
                    "files": [{"name": s.rfilename, "size": s.size,
                               "sha256": s.lfs.sha256 if s.lfs else None} for s in selected]},
                   indent=2), encoding="utf-8"
    )
    print("Model download complete", flush=True)
