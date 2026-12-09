"""160 Qwen speech negatives + 20 background candidates, all pending human review."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from workflow import ROOT, NEGATIVE, RUNTIME, atomic_json, read_jsonl, sha

sys.path.insert(0, str(ROOT / "tools/qwen3-local"))
from generate_dataset import PROFILES, MODEL

PHRASES = [
    ("小诺", "partial_phrase"), ("康伴", "partial_phrase"),
    ("小罗小罗", "near_phrase"), ("开饭开饭", "near_phrase"),
    ("今天天气怎么样", "ordinary_speech"), ("请把电视声音调小一点", "ordinary_speech"),
    ("我要给家里打个电话", "ordinary_speech"), ("下午三点提醒我喝水", "ordinary_speech"),
]


def run(limit=None):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from pypinyin import lazy_pinyin, Style
    import torch
    from transformers import set_seed
    from qwen_tts import Qwen3TTSModel
    NEGATIVE.mkdir(parents=True, exist_ok=True)
    (NEGATIVE / "wav16k").mkdir(exist_ok=True)
    manifest = NEGATIVE / "manifest.jsonl"
    records = read_jsonl(manifest)
    by_id = {r["id"]: r for r in records}
    for r in records:
        if sha(NEGATIVE / r["wav16k"]) != r["sha256_16k"]:
            raise RuntimeError("Saved negative audio changed")
    hashes = {r["sha256_16k"] for r in records}
    def append(r):
        if r["sha256_16k"] in hashes:
            raise RuntimeError("Duplicate negative waveform")
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        hashes.add(r["sha256_16k"])
        records.append(r)
        by_id[r["id"]] = r
    def save(item_id, wave, metadata):
        if not np.isfinite(wave).all() or np.sqrt(np.mean(wave**2)) < 1e-5:
            raise RuntimeError("Invalid audio")
        gain = min(1.0, 0.95/max(float(np.max(np.abs(wave))), 1e-12))
        path = NEGATIVE / "wav16k" / f"{item_id}.wav"
        sf.write(path, wave * gain, 16000, subtype="PCM_16")
        append({**metadata, "id": item_id, "wav16k": path.relative_to(NEGATIVE).as_posix(),
                "sha256_16k": sha(path), "duration_seconds": len(wave)/16000,
                "peak_protection_gain": gain, "quality_status": "待人工核听",
                "human_review_completed": False, "proposed_label": "non_wake",
                "label_rule": "Neither complete repeated wake phrase may occur",
                "sample_rate": 16000, "channels": 1})
    # Independent non-overlapping background excerpts; never auto-certified as negative.
    assets_dir = ROOT / "tools/kws-augment/backgrounds"
    assets = json.loads((assets_dir / "sources.json").read_text(encoding="utf-8"))
    for asset in assets:
        full, sr = sf.read(assets_dir / asset["wav16k"], dtype="float32")
        for crop in (0, 1):
            item_id = f"negative_bg_{asset['id']}_{crop+1}"
            if item_id in by_id:
                continue
            wave = full[crop*10*sr:(crop+1)*10*sr]
            save(item_id, wave, {"source_model": "recorded_background", "negative_type": "background",
                 "split_group": "background_" + asset["id"], "background_source": asset["page_url"],
                 "license": asset["license"], "source_sha256": asset["sha256_16k"], "crop_start_sample": crop*10*sr})
    for index in range(8):
        item_id = f"negative_white_{index+1:02d}"
        if item_id not in by_id:
            rng = np.random.default_rng(20261209+index)
            rms_db = -38 + (index % 4)*4
            wave = rng.normal(size=160000).astype(np.float32) * 10**(rms_db/20)
            save(item_id, wave, {"source_model": "procedural_noise", "negative_type": "white_noise",
                 "split_group": f"white_seed_{20261209+index}", "seed": 20261209+index, "rms_dbfs_requested": rms_db})
    plan = []
    targets = [lazy_pinyin(t, style=Style.TONE3) for t in ["小诺小诺", "康伴康伴"]]
    for profile_id, gender, age, age_range, features in PROFILES:
        for text, kind in PHRASES:
            if any(t in text for t in ["小诺小诺", "康伴康伴"]) or lazy_pinyin(text, style=Style.TONE3) in targets:
                raise RuntimeError("A proposed negative is a target or exact tonal homophone")
            number = len(plan)+1
            plan.append({"id": f"negative_qwen_{number:03d}", "text": text, "negative_type": kind,
                         "split_group": "qwen_profile_" + profile_id, "profile_group": profile_id,
                         "instruction": f"中国普通话{gender}声，具有{age_range}的{age}听感；{features}。以正常语速清楚读出输入文字。",
                         "seed": 20261209 + 70000 + number*19, "source_model": "qwen"})
    plan_info = {"items": plan, "expected": 180, "model_sha256": sha(MODEL / "download-info.json")}
    plan_file = NEGATIVE / "generation-plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text(encoding="utf-8")) != plan_info:
        raise RuntimeError("Negative generation plan changed")
    atomic_json(plan_file, plan_info)
    todo = [r for r in plan if r["id"] not in by_id]
    if todo:
        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        print("Loading existing Qwen3-TTS VoiceDesign; no new model download", flush=True)
        model = Qwen3TTSModel.from_pretrained(str(MODEL), device_map="cuda:0", dtype=torch.bfloat16,
                 attn_implementation="sdpa", low_cpu_mem_usage=True, local_files_only=True)
        model_info = json.loads((MODEL / "download-info.json").read_text(encoding="utf-8"))
        for i, item in enumerate(todo):
            if limit is not None and i >= limit:
                break
            started = time.perf_counter()
            for attempt in range(3):
                seed = item["seed"] + attempt*10000
                set_seed(seed)
                with torch.inference_mode():
                    waves, sr = model.generate_voice_design(text=item["text"]+"。", language="Chinese",
                        instruct=item["instruction"], max_new_tokens=210, do_sample=True)
                wave = np.asarray(waves[0], dtype=np.float32).reshape(-1)
                if np.isfinite(wave).all() and 0.25 <= len(wave)/sr <= 13 and np.sqrt(np.mean(wave**2)) >= 1e-4:
                    break
            else:
                raise RuntimeError(f"Invalid TTS negative: {item['id']}")
            import math
            divisor = math.gcd(sr,16000)
            wave16 = resample_poly(wave, 16000//divisor, sr//divisor)
            wave16 = np.pad(wave16, (2400, 4000))
            save(item["id"], wave16, {**item, "seed_used": seed, "model_repo": model_info["repo"],
                 "model_revision": model_info["revision"], "generation_attempt": attempt+1})
            print(f"[{len(records)}/180] {item['id']} {item['text']} {time.perf_counter()-started:.1f}s", flush=True)
    summary = {"generated": len(records), "expected": 180, "types": dict(Counter(r["negative_type"] for r in records)),
               "total_seconds": sum(r["duration_seconds"] for r in records), "human_review_completed": False}
    atomic_json(NEGATIVE / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    import argparse
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    run(parser.parse_args().limit)
