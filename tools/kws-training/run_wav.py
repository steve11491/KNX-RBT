"""Run an exported development KWS model on one or more 16 kHz mono WAVs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile


def main():
    import numpy as np
    import sherpa_onnx
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("wav", nargs="+", type=Path)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("threshold must be in (0, 1]")
    info = json.loads((args.model_dir / "export-info.json").read_text(encoding="utf-8"))
    for name, digest in info["files"].items():
        if hashlib.sha256((args.model_dir / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Model integrity check failed: {name}")

    # The native token reader on Windows needs an ASCII path. Copy only the
    # small text files to a temporary child of the installed Python directory.
    with tempfile.TemporaryDirectory(prefix="kws-text-", dir=Path(sys.executable).parent) as scratch:
        scratch = Path(scratch)
        for name in ["tokens.txt", "keywords_two.txt"]:
            (scratch / name).write_bytes((args.model_dir / name).read_bytes())
        model = sherpa_onnx.KeywordSpotter(
            encoder=str(args.model_dir / "encoder-trained-chunk-8-left-64.onnx"),
            decoder=str(args.model_dir / "decoder-trained-chunk-8-left-64.onnx"),
            joiner=str(args.model_dir / "joiner-trained-chunk-8-left-64.onnx"),
            tokens=str(scratch / "tokens.txt"), keywords_file=str(scratch / "keywords_two.txt"),
            num_threads=2, keywords_threshold=args.threshold, keywords_score=1.0)
        for path in args.wav:
            wave, sr = sf.read(path, dtype="float32")
            if sr != 16000 or wave.ndim != 1:
                raise ValueError(f"Expected 16 kHz mono WAV: {path}")
            stream = model.create_stream()
            events = []

            def drain():
                while model.is_ready(stream):
                    model.decode_stream(stream)
                    keyword = model.get_result(stream)
                    if keyword:
                        events.append(str(keyword))
                        model.reset_stream(stream)

            for start in range(0, len(wave), 1280):
                stream.accept_waveform(16000, wave[start:start + 1280])
                drain()
            stream.accept_waveform(16000, np.zeros(10560, dtype=np.float32))
            stream.input_finished()
            drain()
            print(json.dumps({"path":str(path), "threshold":args.threshold,
                              "duration_seconds":len(wave)/16000, "events":events}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
