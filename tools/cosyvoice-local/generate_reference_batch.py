"""Clone the four newly supplied reference tracks into an 80-item KWS candidate set."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import sys
import time
from urllib.parse import quote

from app import ROOT, RUNTIME, MODEL_DIR, prepare_reference, load_model

OUTPUT = ROOT / "raw音频/合成音频/CosyVoice3/新增参考音轨80条_20261209"
SOURCES = ["普通话小诺男声.m4a", "普通话康伴.m4a", "男声小诺普通.m4a", "男声普通.m4a"]
SPEEDS = [0.8, 0.9, 1.0, 1.1, 1.2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records_from(path):
    if not path.exists():
        return []
    records = []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    return records


def build_plan():
    plan = []
    transcription_path = RUNTIME / "new-reference-transcripts-20261209.json"
    transcription = {Path(r["reference"]).name: r for r in json.loads(transcription_path.read_text(encoding="utf-8"))}
    for source_index, name in enumerate(SOURCES, 1):
        source = ROOT / "raw音频/人声音频/普通话" / name
        reference, source_hash, duration = prepare_reference(source)
        # Uncertain trailing characters in ASR are not used as clone conditioning.
        clone_transcript = "康伴康伴。" if name in {"普通话康伴.m4a", "男声普通.m4a"} else ""
        mode = "zero_shot" if clone_transcript else "instruct2"
        for speed in SPEEDS:
            for text in ["小诺小诺", "康伴康伴"]:
                for repeat in [1, 2]:
                    number = len(plan) + 1
                    plan.append({
                        "id": f"newref_{number:03d}", "number": number,
                        "reference_id": f"ref{source_index:02d}", "reference_name": name,
                        "reference": str(source), "reference_sha256": source_hash,
                        "prepared_reference": str(reference), "reference_duration": duration,
                        "reference_asr_transcript": transcription[name]["transcript"],
                        "clone_transcript_used": clone_transcript, "mode": mode,
                        "text": text, "speed": speed, "repeat": repeat,
                        "seed": 20261209 + 10000 + number * 37,
                        "synthetic": True, "speaker_identity_verified": False,
                    })
    if len(plan) != 80:
        raise RuntimeError("Unexpected plan size")
    return plan


def write_index(output, records):
    rows = []
    for r in sorted(records, key=lambda x: x["number"]):
        review = r.get("content_review", "待核听")
        rows.append("<tr data-ref='{ref}' data-keyword='{keyword}' data-review='{priority}'>"
                    "<td>{id}</td><td>{name}</td><td>{keyword}</td><td>{speed:.1f}</td>"
                    "<td><audio controls preload='none' src='{url}'></audio></td><td>{review}</td></tr>".format(
                        ref=html.escape(r["reference_id"]), id=r["id"],
                        name=html.escape(r["reference_name"]), keyword=html.escape(r["text"]), speed=r["speed"],
                        url=quote(r["wav16k"], safe="/"), review=html.escape(review),
                        priority="priority" if "优先核听" in review else "other",
                    ))
    options = "".join(f"<option value='ref{i:02d}'>{html.escape(name)}</option>" for i, name in enumerate(SOURCES, 1))
    page = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>新增参考录音 · 唤醒词试听</title><style>body{font:15px system-ui;margin:28px;background:#f5f8fc;color:#1f2d40}table{width:100%;border-collapse:collapse;background:white}th,td{padding:12px;border-bottom:1px solid #dfe7f0;text-align:left}th{background:#e7eef7;position:sticky;top:0}audio{width:255px}select{padding:8px;margin:8px}p{line-height:1.7}</style>
<h1>新增参考音轨合成 · COUNT / 80</h1><p>四段新录音作为音色参考，两个唤醒词、五档语速、每档两次生成。参考轨不代表已确认的独立说话人；这些样本仍需核听。</p>
<label>参考录音<select id='reference'><option value=''>全部</option>OPTIONS</select></label>
<label>唤醒词<select id='keyword'><option value=''>全部</option><option>小诺小诺</option><option>康伴康伴</option></select></label>
<label>核听优先级<select id='review'><option value=''>全部</option><option value='priority'>自动转写有歧义</option><option value='other'>其余样本</option></select></label>
<table><thead><tr><th>编号</th><th>参考录音</th><th>目标词</th><th>语速</th><th>试听 · 16kHz</th><th>自动核对</th></tr></thead><tbody>ROWS</tbody></table>
<script>function f(){let a=document.querySelector('#reference').value,b=document.querySelector('#keyword').value,c=document.querySelector('#review').value;document.querySelectorAll('tbody tr').forEach(r=>r.hidden=(a&&r.dataset.ref!==a)||(b&&r.dataset.keyword!==b)||(c&&r.dataset.review!==c))}document.querySelectorAll('select').forEach(e=>e.onchange=f)</script></html>"""
    (output / "试听索引.html").write_text(page.replace("COUNT", str(len(records))).replace("OPTIONS", options).replace("ROWS", "\n".join(rows)), encoding="utf-8")


def summarize(output, records):
    summary = {
        "generated": len(records), "expected": 80,
        "keywords": dict(Counter(r["text"] for r in records)),
        "reference_tracks": dict(Counter(r["reference_name"] for r in records)),
        "speed_distribution": dict(Counter(str(r["speed"]) for r in records)),
        "total_audio_seconds": round(sum(r["duration"] for r in records), 2),
        "human_review_completed": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run(output, limit):
    import numpy as np
    import soundfile as sf
    import torch
    from torchaudio.functional import resample
    from cosyvoice.utils.common import set_all_random_seed
    plan = build_plan()
    output.mkdir(parents=True, exist_ok=True)
    for folder in ["wav16k", "original24k"]:
        (output / folder).mkdir(exist_ok=True)
    plan_hash = hashlib.sha256(json.dumps(plan, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    plan_path = output / "generation-plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8"))["plan_sha256"] != plan_hash:
        raise RuntimeError("Reference tracks or plan changed; choose a new output folder")
    plan_path.write_text(json.dumps({"plan_sha256": plan_hash, "items": plan}, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = output / "manifest.jsonl"
    previous = {r["id"]: r for r in records_from(manifest)}
    records = [r for r in previous.values() if (output / r["wav16k"]).is_file()
               and (output / r["native_wav"]).is_file() and digest(output / r["wav16k"]) == r["sha256_16k"]]
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    done = {r["id"] for r in records}
    if len(done) == 80:
        write_index(output, records)
        print(json.dumps(summarize(output, records), ensure_ascii=False), flush=True)
        return
    model = load_model()
    model_info = json.loads((MODEL_DIR / "download-info.json").read_text(encoding="utf-8"))
    seen_hashes = {r["sha256_16k"] for r in records}
    generated = 0
    for item in plan:
        if item["id"] in done:
            continue
        if limit is not None and generated >= limit:
            break
        start = time.perf_counter()
        for attempt in range(3):
            seed = item["seed"] + attempt * 10000
            set_all_random_seed(seed)
            common = {"stream": False, "speed": item["speed"], "text_frontend": False}
            if item["mode"] == "zero_shot":
                chunks = model.inference_zero_shot(item["text"] + "。", "You are a helpful assistant.<|endofprompt|>" + item["clone_transcript_used"], item["prepared_reference"], **common)
            else:
                chunks = model.inference_instruct2(item["text"] + "。", "You are a helpful assistant.<|endofprompt|>", item["prepared_reference"], **common)
            with torch.inference_mode():
                parts = [r["tts_speech"].detach().float().cpu() for r in chunks]
            if not parts:
                continue
            wave = torch.cat(parts, dim=1)
            duration = wave.shape[1] / model.sample_rate
            if torch.isfinite(wave).all() and 0.4 <= duration <= 9 and wave.square().mean().item() >= 1e-8:
                break
        else:
            raise RuntimeError(f"Invalid audio: {item['id']}")
        peak = wave.abs().max().item()
        gain = min(1.0, 0.98 / peak) if peak else 1.0
        wave *= gain
        stem = f"{item['number']:03d}_{item['reference_id']}_{item['text']}_语速{item['speed']:.1f}_采样{item['repeat']}"
        native = output / "original24k" / f"{stem}.wav"
        target = output / "wav16k" / f"{stem}.wav"
        sf.write(native, wave.squeeze(0).numpy(), model.sample_rate, subtype="PCM_16")
        speech16 = resample(wave, model.sample_rate, 16000).squeeze(0).numpy()
        sf.write(target, speech16, 16000, subtype="PCM_16")
        file_hash = digest(target)
        if file_hash in seen_hashes:
            raise RuntimeError(f"Duplicate waveform: {item['id']}")
        record = {
            **item, "seed_used": seed, "generation_attempt": attempt + 1,
            "quality_status": "待人工核听", "content_review": "待自动核对",
            "model_repo": model_info["repo"], "model_revision": model_info["revision"],
            "wav16k": target.relative_to(output).as_posix(), "native_wav": native.relative_to(output).as_posix(),
            "sample_rate": 16000, "native_sample_rate": model.sample_rate, "channels": 1,
            "duration": duration, "rms": float(np.sqrt(np.mean(speech16 ** 2))),
            "peak_protection_gain": gain, "sha256_16k": file_hash,
            "elapsed_seconds": round(time.perf_counter() - start, 3),
        }
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        records.append(record)
        done.add(item["id"])
        seen_hashes.add(file_hash)
        generated += 1
        write_index(output, records)
        print(f"[{len(records):02d}/80] {stem} | {duration:.2f}s", flush=True)
    print(json.dumps(summarize(output, records), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.output.resolve(), args.limit)
