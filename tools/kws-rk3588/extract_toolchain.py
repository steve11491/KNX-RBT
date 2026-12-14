"""Extract only the Android arm64 C compiler pieces; preserve Linux symlinks."""
from pathlib import Path
import os
import stat
import zipfile

ROOT = Path(__file__).resolve().parent / "runtime"
PREFIX = "android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/"


def needed(name):
    if not name.startswith(PREFIX): return False
    tail = name[len(PREFIX):]
    return (tail.startswith("bin/clang") or tail in {"bin/lld", "bin/ld.lld"}
            or tail.startswith("lib64/")
            or tail.startswith("lib/libxml2") or tail.startswith("lib/libc++")
            or tail.startswith("lib/clang/18/include/")
            or tail.startswith("lib/clang/18/lib/linux/")
            or tail.startswith("sysroot/usr/include/")
            or tail.startswith("sysroot/usr/lib/aarch64-linux-android/"))


def main():
    links=[]
    count=0
    with zipfile.ZipFile(ROOT/"android-ndk-r27c-linux.zip") as archive:
        for entry in archive.infolist():
            if not needed(entry.filename): continue
            target=ROOT/entry.filename
            if not Path(os.path.abspath(target)).is_relative_to(Path(os.path.abspath(ROOT))):
                raise RuntimeError("Unexpected archive path")
            if entry.is_dir():
                target.mkdir(parents=True,exist_ok=True)
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            mode=entry.external_attr >> 16
            if stat.S_ISLNK(mode):
                links.append((target,archive.read(entry).decode()))
            else:
                if not target.exists() or target.stat().st_size!=entry.file_size:
                    target.write_bytes(archive.read(entry))
                    if mode: target.chmod(stat.S_IMODE(mode))
            count+=1
        for target,link in links:
            if not (target.parent/link).resolve().is_relative_to(ROOT.resolve()):
                raise RuntimeError("Unexpected toolchain symlink")
            if not target.is_symlink(): os.symlink(link,target)
    print(f"Extracted {count} compiler and arm64 sysroot files",flush=True)


if __name__=="__main__":main()
