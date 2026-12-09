"""Validate saved audio and annotate automatic ASR results without accepting samples."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

from generate_dataset import OUTPUT, load_records, sha256, write_review

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    import numpy as np
    import soundfile as sf
    from pypinyin import lazy_pinyin, Style
    records = load_records(output / "manifest.jsonl")
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate sample IDs")
    asr_file = output / "asr-review.json"
    asr = json.loads(asr_file.read_text(encoding="utf-8-sig")) if asr_file.exists() else []
    asr_by_name = {Path(r["reference"]).name: r for r in asr}
    def normalize(text):
        return "".join(c for c in text if "\u4e00" <= c <= "\u9fff")
    for record in records:
        path = output / record["wav16k"]
        info = sf.info(path)
        samples, sr = sf.read(path, dtype="float32")
        if (sr != 16000 or info.channels != 1 or info.subtype != "PCM_16"
                or not np.isfinite(samples).all() or not 0.45 <= info.duration <= 9
                or float(np.sqrt(np.mean(samples ** 2))) < 1e-4
                or sha256(path) != record["sha256_16k"]):
            raise RuntimeError(f"Audio validation failed: {path}")
        result = asr_by_name.get(path.name)
        if result:
            transcript = result["transcript"]
            clean = normalize(transcript)
            target = record["text"]
            if clean == target:
                review = "自动转写文字一致，待核听"
            elif clean and lazy_pinyin(clean, style=Style.NORMAL) == lazy_pinyin(target, style=Style.NORMAL):
                review = "自动转写近音一致，待核听"
            else:
                review = "自动转写有歧义，优先核听"
            record["asr_transcript"] = transcript
            record["content_review"] = review
        record["audio_format_check"] = "passed"
        record["quality_status"] = "待人工核听"
    (output / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    summary = {
        "generated": len(records), "expected": 80, "audio_format_checks": "passed",
        "keywords": dict(Counter(r["text"] for r in records)),
        "gender_style_requested": dict(Counter(r["gender_style_requested"] for r in records)),
        "age_style_requested": dict(Counter(r["age_style_requested"] for r in records)),
        "automatic_content_review": dict(Counter(r["content_review"] for r in records)),
        "total_audio_seconds": round(sum(r["duration"] for r in records), 2),
        "unique_waveform_hashes": len(set(r["sha256_16k"] for r in records)),
        "human_review_completed": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_review(output, records)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
