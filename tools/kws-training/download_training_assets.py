"""Fetch matching upstream model weights and lexicon with ModelScope SHA256 checks."""
import json
from pathlib import Path
import sys
from urllib.parse import quote
import urllib.request

from workflow import HERE, RUNTIME, atomic_json, sha

REPO = "pkufool/icefall-kws-zipformer-zh-en-3M-2025-12-20"
TARGET = HERE / "trainable-model"
FILES = ["README.md", "configuration.json", "checkpoint/pretrained-epoch-13-avg-2.pt", "data/lang_phone/g2p.dict", "data/lang_phone/tokens.txt"]


def main():
    api = f"https://modelscope.cn/api/v1/models/{REPO}/repo/files?Revision=master&Recursive=true"
    with urllib.request.urlopen(api, timeout=30) as response:
        metadata = json.load(response)
    indexed = {r["Path"]: r for r in metadata["Data"]["Files"]}
    entries = []
    for name in FILES:
        meta = indexed[name]
        path = TARGET / name
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://modelscope.cn/api/v1/models/{REPO}/repo?Revision=master&FilePath={quote(name,safe='')}"
        if not path.exists() or sha(path) != meta["Sha256"]:
            temporary = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as handle:
                while chunk := response.read(262144):
                    handle.write(chunk)
            if temporary.stat().st_size != meta["Size"] or sha(temporary) != meta["Sha256"]:
                raise RuntimeError(f"Upstream hash check failed: {name}")
            temporary.replace(path)
        entries.append({"path": name, "size": meta["Size"], "sha256": meta["Sha256"], "file_revision": meta["Revision"], "url": url})
        print(f"Verified {name} ({meta['Size']} bytes)", flush=True)
    atomic_json(TARGET / "download-info.json", {"repo": REPO, "metadata_url": api, "files": entries,
                "checkpoint_kind": "averaged_model_weights_for_finetuning_not_optimizer_resume", "training_started": False})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
