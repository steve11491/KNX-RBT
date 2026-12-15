"""Prepare pinned arm64 native dependencies for the Android Studio/Gradle build.

Python 3.8+, no pip dependencies; uses system curl when available.
This script prepares runtime files; install SDK/NDK through Android Studio.
All downloaded files stay under the project runtime directory.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request

HERE = Path(__file__).resolve().parent
BOARD_CACHE = HERE.parent / "kws-rk3588/runtime"
DEST = HERE / "runtime/gradle-native"
ARCHIVE_NAME = "sherpa-onnx-v1.12.40-android-rknn.tar.bz2"
ARCHIVE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.12.40/" + ARCHIVE_NAME
ARCHIVE_SHA256 = "60767dd864f00b0ea7c2ecdbaa0bcbb42296dc2e5890eb1de832f9ca9246f4dc"
HEADER_URL = "https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v1.12.40/sherpa-onnx/c-api/c-api.h"
HEADER_SHA256 = "437b1279047877167d8fadc74a60d47f3df514d703fdac1c1b6851da9bc2fdb4"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fetch(url, name, expected):
    cached = BOARD_CACHE / name
    if cached.is_file() and digest(cached) == expected:
        return cached
    target = DEST / name
    if not target.is_file() or digest(target) != expected:
        temporary = target.with_suffix(target.suffix + ".part")
        print("Downloading " + url, flush=True)
        curl = shutil.which("curl.exe" if os.name == "nt" else "curl")
        if curl:
            # Some local proxy stacks truncate urllib streams; curl handles those reliably.
            subprocess.run([curl, "--fail", "--location", "--silent", "--show-error",
                            "--retry", "2", "--connect-timeout", "30", "--max-time", "180",
                            "--output", str(temporary), url], check=True)
        else:
            with urllib.request.urlopen(url, timeout=60) as response:
                # read() also detects truncated responses with a declared Content-Length.
                temporary.write_bytes(response.read())
        if digest(temporary) != expected:
            temporary.unlink()
            raise RuntimeError("SHA-256 mismatch: " + name)
        temporary.replace(target)
    return target


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    archive = fetch(ARCHIVE_URL, ARCHIVE_NAME, ARCHIVE_SHA256)
    header = fetch(HEADER_URL, "sherpa-c-api.h", HEADER_SHA256)
    include = DEST / "include"
    include.mkdir(exist_ok=True)
    (include / "sherpa-c-api.h").write_bytes(header.read_bytes())
    library_dir = DEST / "lib/arm64-v8a"
    library_dir.mkdir(parents=True, exist_ok=True)
    # Extract only explicit files; never extract archive paths onto the filesystem.
    with tarfile.open(archive, "r:bz2") as source:
        for name in ["libsherpa-onnx-c-api.so", "libonnxruntime.so", "librknnrt.so"]:
            members = [m for m in source.getmembers() if m.isfile()
                       and m.name.endswith("/jniLibs/arm64-v8a/" + name)]
            if len(members) != 1:
                raise RuntimeError("Missing or ambiguous native library: " + name)
            with source.extractfile(members[0]) as stream:
                (library_dir / name).write_bytes(stream.read())
    files = [include / "sherpa-c-api.h"] + sorted(library_dir.glob("*.so"))
    report = {
        "sherpa_version": "1.12.40", "abi": "arm64-v8a", "provider": "cpu",
        "archive_url": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256,
        "header_url": HEADER_URL, "header_sha256": HEADER_SHA256,
        "files": {p.relative_to(DEST).as_posix(): digest(p) for p in files},
    }
    (DEST / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    model = HERE.parent / "kws-training/models/20261209/stage_12db"
    info = json.loads((model / "export-info.json").read_text(encoding="utf-8"))
    for name, expected in info["files"].items():
        if digest(model / name) != expected:
            raise RuntimeError("Model checksum mismatch; check Git LFS/download: " + name)
    print("Native dependencies and tracked wake models verified. Open this directory in Android Studio.")


if __name__ == "__main__":
    main()
