"""Local automatic transcription for reviewing reference/generated audio."""
import argparse
import json
from pathlib import Path
import sys

from app import ROOT, RUNTIME, prepare_reference

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=ROOT / "raw音频/人声音频/普通话")
    parser.add_argument("--pattern", default="*.m4a")
    parser.add_argument("--output", type=Path, default=RUNTIME / "reference-transcripts.json")
    parser.add_argument("--no-prompt", action="store_true", help="不提供唤醒词提示，减少转写偏置")
    parser.add_argument("--resume", action="store_true", help="按文件哈希跳过已有转写")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    import torch
    import soundfile as sf
    import whisper
    torch.set_num_threads(args.threads)
    model = whisper.load_model("base", device="cpu", download_root=str(RUNTIME / "asr-models"))
    previous = json.loads(args.output.read_text(encoding="utf-8-sig")) if args.resume and args.output.exists() else []
    cached = {r["reference"]: r for r in previous}
    records = []
    for source in sorted(args.input_dir.glob(args.pattern)):
        reference, digest, _ = prepare_reference(source)
        source_key = str(source.resolve())
        old = cached.get(source_key)
        if old and old.get("source_sha256") == digest and old.get("prompted") == (not args.no_prompt):
            records.append(old)
            continue
        audio, sr = sf.read(reference, dtype="float32")
        assert sr == 16000
        result = model.transcribe(audio, language="zh", fp16=False,
                                  initial_prompt=None if args.no_prompt else "唤醒词：小诺小诺，康伴康伴。",
                                  condition_on_previous_text=False, temperature=0)
        record = {"reference": str(source.resolve()), "transcript": result["text"],
                  "method": "Whisper base automatic transcript; not human verification",
                  "prompted": not args.no_prompt, "sample_rate": sr,
                  "source_sha256": digest,
                  "duration": len(audio) / sr, "rms": float((audio ** 2).mean() ** 0.5),
                  "peak": float(abs(audio).max())}
        records.append(record)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(record, ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
