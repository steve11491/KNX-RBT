"""Fetch explicitly CC0 public audio previews for offline KWS augmentation."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "backgrounds"
RUNTIME = HERE / "runtime"
for folder in (ASSETS, RUNTIME / "temp"):
    folder.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(RUNTIME / "temp")
os.environ["TMP"] = str(RUNTIME / "temp")
SOURCES = [
    ("crowd01", "crowd", "thetrain1919", "182738", "Medium Crowd Chatter.mp3"),
    ("crowd02", "crowd", "evsecrets", "135729", "Crowd chatter and talking"),
    ("market01", "market", "SamuelGremaud", "544338", "MARKET, Sault France"),
    ("market02", "market", "alchemical", "26332", "Farmer's market, Bali"),
    ("tv01", "tv", "o_ciz", "475477", "TV.wav, indistinct television ambience"),
    ("tv02", "tv", "milcahrawr", "883486", "Muffled Fantasy Program; uploader identifies public-domain Voodoo Macbeth (1937)"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(item):
    import requests
    import soundfile as sf
    import imageio_ffmpeg
    key, scene, author, sound_id, title = item
    page_url = f"https://freesound.org/people/{author}/sounds/{sound_id}/"
    meta_path = ASSETS / f"{key}.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if (ASSETS / old["wav16k"]).is_file() and sha(ASSETS / old["wav16k"]) == old["sha256_16k"]:
            return old
    response = requests.get(page_url, timeout=(15, 40))
    response.raise_for_status()
    page = response.text
    if "creativecommons.org/publicdomain/zero/1.0" not in page:
        raise RuntimeError(f"CC0 not verified on source page: {page_url}")
    matches = sorted(set(re.findall(r'https://cdn\.freesound\.org/[^"\s<>]+-hq\.mp3', page)))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one public HQ preview: {page_url}")
    url = matches[0]
    original = ASSETS / f"{key}.mp3"
    temporary = original.with_suffix(".mp3.part")
    with requests.get(url, stream=True, timeout=(15, 60)) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(262144):
                handle.write(chunk)
                if handle.tell() > 20 * 1024 * 1024:
                    raise RuntimeError("Unexpectedly large preview")
    temporary.replace(original)
    wave = ASSETS / f"{key}_16k.wav"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(original), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wave)], check=True, capture_output=True)
    info = sf.info(wave)
    if info.duration < 20:
        raise RuntimeError(f"Background too short: {key}")
    record = {"id": key, "scene": scene, "author": author, "title": title,
              "page_url": page_url, "download_url": url,
              "license": "CC0-1.0", "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
              "retrieval_date": "2026-12-09", "download_kind": "public_hq_mp3_preview_lossy",
              "original_download": original.name, "download_sha256": sha(original),
              "wav16k": wave.name, "sha256_16k": sha(wave), "duration_seconds": info.duration,
              "language_note": "Foreign-language ambience; not verified Chinese market/TV audio",
              "content_review": "Source description checked; full audio not manually audited for wake words"}
    (ASSETS / f"{key}_source.html").write_text(page, encoding="utf-8")
    meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(fetch, SOURCES))
    (ASSETS / "sources.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"sources": len(records), "seconds": sum(r["duration_seconds"] for r in records), "bytes": sum(p.stat().st_size for p in ASSETS.glob("*.mp3"))}, ensure_ascii=False))
