"""Safely unpack the official inference baseline and prepare exactly two wake phrases."""
import json
from pathlib import Path
import sys
import tarfile
import shutil

from workflow import ROOT, HERE, RUNTIME, sha, atomic_json, KEYWORDS

MODEL_NAME = "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
MODEL_ROOT = ROOT / "02_POC模型验证/models/kws"
MODEL = MODEL_ROOT / MODEL_NAME
CONFIG = HERE / "keywords_two.txt"


def main():
    archive = MODEL_ROOT / f"{MODEL_NAME}.tar.bz2"
    partial = archive.with_suffix(archive.suffix + ".part")
    source = archive if archive.exists() else partial
    with tarfile.open(source, "r:bz2") as handle:
        members = handle.getmembers()
        for member in members:
            path = (MODEL_ROOT / member.name).resolve()
            if not path.is_relative_to(MODEL_ROOT.resolve()) or not (member.isfile() or member.isdir()):
                raise RuntimeError("Unsafe archive member")
        handle.extractall(MODEL_ROOT, members=members, filter="data")
    if source == partial:
        partial.replace(archive)
    sys.path.insert(0, str(ROOT / "02_POC模型验证/scripts"))
    import common
    bad = common.write_keywords(str(CONFIG), KEYWORDS, str(MODEL / "tokens.txt"))
    if bad:
        raise RuntimeError(f"Keyword token alignment failed: {bad}")
    # The C++ token reader on Windows does not reliably open non-ASCII paths.
    shutil.copyfile(MODEL / "tokens.txt", RUNTIME / "baseline-tokens.txt")
    info = {"model": MODEL_NAME, "source_url": f"https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/{MODEL_NAME}.tar.bz2",
            "archive_sha256": sha(archive), "verification": "HTTPS origin, complete tar read, local SHA256; no separately published digest verified",
            "keywords": KEYWORDS, "kind": "pretrained_inference_baseline_not_finetuned",
            "files": [{"path": str(p.relative_to(MODEL)), "sha256": sha(p)} for p in MODEL.rglob("*") if p.is_file()]}
    atomic_json(RUNTIME / "baseline-model.json", info)
    print(json.dumps({"model": str(MODEL), "files": len(info["files"]), "keywords": KEYWORDS}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
