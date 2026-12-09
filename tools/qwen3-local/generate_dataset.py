"""Generate a resumable, auditable 80-item synthetic wake-word candidate set."""
import argparse
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = HERE / "runtime"
TEMP = RUNTIME / "temp"
TEMP.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TEMP)
os.environ["TMP"] = str(TEMP)
os.environ["HF_HOME"] = str(RUNTIME / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["NUMBA_CACHE_DIR"] = str(RUNTIME / "numba")
MODEL = HERE / "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
OUTPUT = ROOT / "raw音频/合成音频/Qwen3TTS/多特征80条_20261209"

# Requested perceptual styles, not real speaker identities or verified demographics.
PROFILES = [
    ("om01", "男", "老年感", "65～70岁", "低沉、厚实，略带沙哑，声音稳重"),
    ("om02", "男", "老年感", "75～80岁", "中低音，气息感明显，音色轻柔但字音完整"),
    ("om03", "男", "老年感", "68～73岁", "音调偏高，清亮、略带鼻音，语气温和"),
    ("om04", "男", "老年感", "78～83岁", "低音、粗粝，字音之间稍有停顿，发声连贯"),
    ("om05", "男", "老年感", "65～72岁", "中音、温暖，嗓音轻微颤动，咬字清楚"),
    ("of01", "女", "老年感", "65～70岁", "中音、温柔，带少许沙哑，发音清楚"),
    ("of02", "女", "老年感", "75～80岁", "气息轻柔，声音偏薄，中低音，语气平和"),
    ("of03", "女", "老年感", "68～73岁", "音调较高、明亮，略带鼻音，呼叫感自然"),
    ("of04", "女", "老年感", "78～83岁", "音调偏低、略粗哑，语句连贯、发音完整"),
    ("of05", "女", "老年感", "65～72岁", "中高音、亲切，声音轻微颤动，尾音平稳"),
    ("mm01", "男", "中年感", "40～48岁", "低音、浑厚有共鸣，发音清晰"),
    ("mm02", "男", "中年感", "50～58岁", "中音，略带鼻音，语气沉稳"),
    ("mm03", "男", "中年感", "45～55岁", "中低音，略沙哑、朴实，呼叫自然"),
    ("mf01", "女", "中年感", "40～48岁", "中音、饱满温暖，发音利落"),
    ("mf02", "女", "中年感", "50～58岁", "中低音，轻微沙哑，语气亲切"),
    ("mf03", "女", "中年感", "45～55岁", "中高音、清亮，稍带鼻音，字音清楚"),
    ("ym01", "男", "年轻成人感", "22～28岁", "低沉、圆润，发声有力但自然"),
    ("ym02", "男", "年轻成人感", "30～35岁", "中高音、明亮，字音轻快清晰"),
    ("yf01", "女", "年轻成人感", "22～28岁", "中高音、清脆，声音自然干净"),
    ("yf02", "女", "年轻成人感", "30～35岁", "中低音、柔和有磁性，语气自然"),
]
DELIVERIES = [
    ("normal", "自然呼叫", "以日常呼叫设备的正常音量、正常语速，清楚连贯地读出输入文字。"),
    ("soft_slow", "轻声慢读", "以日常轻声呼叫的音量、稍慢的语速，清楚连贯地读出输入文字。"),
]
KEYWORDS = ["小诺小诺", "康伴康伴"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_plan():
    items = []
    for profile_id, gender, age, age_range, features in PROFILES:
        for delivery_id, delivery_name, delivery in DELIVERIES:
            for keyword in KEYWORDS:
                number = len(items) + 1
                instruction = (f"中国普通话{gender}声，具有{age_range}的{age}听感；"
                               f"{features}。{delivery}声音接近日常真人录音。")
                items.append({
                    "id": f"qwen80_{number:03d}", "number": number,
                    "profile_group": profile_id, "gender_style_requested": gender,
                    "age_style_requested": age, "age_range_requested": age_range,
                    "voice_features_requested": features,
                    "delivery_id": delivery_id, "delivery_requested": delivery_name,
                    "text": keyword, "tts_text": keyword + "。", "instruction": instruction,
                    "seed": 20261209 + number * 17,
                    "speaker_identity_verified": False, "synthetic": True,
                })
    assert len(items) == 80
    return items


def load_records(path):
    if not path.exists():
        return []
    records = []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for index, line in enumerate(lines):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                print("Ignoring an interrupted final manifest line", flush=True)
    return records


def write_review(output, records):
    rows = []
    for r in sorted(records, key=lambda item: item["number"]):
        url = quote(r["wav16k"].replace("\\", "/"), safe="/")
        rows.append("<tr data-gender='{gender}' data-age='{age}' data-review='{review}'><td>{id}</td><td>{text}</td>"
                    "<td>{gender}</td><td>{age}</td><td>{features}</td><td>{delivery}</td>"
                    "<td><audio controls preload='none' src='{url}'></audio></td>"
                    "<td>{check}</td></tr>".format(
                        id=html.escape(r["id"]), text=html.escape(r["text"]),
                        gender=html.escape(r["gender_style_requested"]),
                        age=html.escape(r["age_style_requested"]),
                        features=html.escape(r["voice_features_requested"]),
                        delivery=html.escape(r["delivery_requested"]), url=url,
                        review="priority" if "优先核听" in r.get("content_review", "") else "other",
                        check=html.escape(r.get("content_review", "待核听")),
                    ))
    page = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>80条多特征唤醒词试听</title>
<style>body{font:15px system-ui;margin:28px;color:#192537;background:#f6f8fb}h1{font-size:25px}
table{border-collapse:collapse;background:white;width:100%}th,td{text-align:left;padding:12px;border-bottom:1px solid #e1e7ef}
th{background:#eaf0f7;position:sticky;top:0}audio{width:240px}select{padding:8px;margin:8px}p{line-height:1.7}</style>
<h1>多特征唤醒词试听 · COUNT / 80</h1><p>声音属性来自生成指令，代表目标听感，尚未人工验证。每组描述的两次生成不保证是同一说话人身份。请核听是否完整说出目标唤醒词。</p>
<label>性别风格<select id='gender'><option value=''>全部</option><option>男</option><option>女</option></select></label>
<label>年龄风格<select id='age'><option value=''>全部</option><option>老年感</option><option>中年感</option><option>年轻成人感</option></select></label>
<label>核听优先级<select id='review'><option value=''>全部</option><option value='priority'>自动转写有歧义</option><option value='other'>其余样本</option></select></label>
<table><thead><tr><th>编号</th><th>唤醒词</th><th>性别风格</th><th>年龄风格</th><th>声音描述</th><th>发声方式</th><th>试听 · 16kHz</th><th>自动核对</th></tr></thead><tbody>ROWS</tbody></table>
<script>function filter(){let g=document.querySelector('#gender').value,a=document.querySelector('#age').value,c=document.querySelector('#review').value;document.querySelectorAll('tbody tr').forEach(r=>r.hidden=(g&&r.dataset.gender!==g)||(a&&r.dataset.age!==a)||(c&&r.dataset.review!==c))}document.querySelectorAll('select').forEach(s=>s.onchange=filter)</script></html>"""
    (output / "试听索引.html").write_text(page.replace("COUNT", str(len(records))).replace("ROWS", "\n".join(rows)), encoding="utf-8")


def generate(output, limit=None):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    import torch
    from transformers import set_seed
    from qwen_tts import Qwen3TTSModel
    plan = build_plan()
    plan_hash = hashlib.sha256(json.dumps(plan, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("wav16k", "original24k"):
        (output / name).mkdir(exist_ok=True)
    plan_file = output / "generation-plan.json"
    if plan_file.exists():
        existing = json.loads(plan_file.read_text(encoding="utf-8"))
        if existing["plan_sha256"] != plan_hash:
            raise RuntimeError("已有数据的生成计划不同，请使用新的输出目录。")
    else:
        plan_file.write_text(json.dumps({"plan_sha256": plan_hash, "items": plan}, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = output / "manifest.jsonl"
    by_id = {r["id"]: r for r in load_records(manifest)}
    records = [r for r in by_id.values() if (output / r["wav16k"]).is_file()
               and (output / r["native_wav"]).is_file()
               and sha256(output / r["wav16k"]) == r["sha256_16k"]]
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    done = {r["id"] for r in records}
    if len(done) == 80:
        write_review(output, records)
        print("All 80 samples already exist", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    print("Loading Qwen3-TTS VoiceDesign in BF16 / SDPA...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        str(MODEL), device_map="cuda:0", dtype=torch.bfloat16,
        attn_implementation="sdpa", low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model_info = json.loads((MODEL / "download-info.json").read_text(encoding="utf-8"))
    generated = 0
    known_hashes = {r["sha256_16k"] for r in records}
    for item in plan:
        if item["id"] in done:
            continue
        if limit is not None and generated >= limit:
            break
        started = time.perf_counter()
        for attempt in range(3):
            seed = item["seed"] + attempt * 10000
            set_seed(seed)
            with torch.inference_mode():
                waves, sr = model.generate_voice_design(
                    text=item["tts_text"], language="Chinese", instruct=item["instruction"],
                    max_new_tokens=120, do_sample=True,
                )
            wave = np.asarray(waves[0], dtype=np.float32).reshape(-1)
            duration = len(wave) / sr
            rms = float(np.sqrt(np.mean(wave ** 2))) if len(wave) else 0
            if np.isfinite(wave).all() and 0.45 <= duration <= 9 and rms >= 1e-4:
                break
            print(f"Retry {item['id']}: duration={duration:.2f}, rms={rms:.6f}", flush=True)
        else:
            raise RuntimeError(f"Invalid audio after three attempts: {item['id']}")
        peak = float(np.max(np.abs(wave)))
        gain = min(1.0, 0.98 / peak) if peak else 1.0
        wave = wave * gain
        stem = f"{item['number']:03d}_{item['age_style_requested']}{item['gender_style_requested']}声_{item['text']}_{item['delivery_requested']}"
        native = output / "original24k" / f"{stem}.wav"
        kws = output / "wav16k" / f"{stem}.wav"
        sf.write(native, wave, sr, subtype="PCM_16")
        import math
        divisor = math.gcd(sr, 16000)
        speech16 = resample_poly(wave, 16000 // divisor, sr // divisor).astype(np.float32)
        sf.write(kws, speech16, 16000, subtype="PCM_16")
        digest = sha256(kws)
        if digest in known_hashes:
            raise RuntimeError(f"Duplicate waveform detected: {item['id']}")
        record = {
            **item, "seed_used": seed, "generation_attempt": attempt + 1,
            "quality_status": "待人工核听", "content_review": "待自动核对",
            "model_repo": model_info["repo"], "model_revision": model_info["revision"],
            "wav16k": kws.relative_to(output).as_posix(),
            "native_wav": native.relative_to(output).as_posix(),
            "native_sample_rate": sr, "sample_rate": 16000, "channels": 1,
            "duration": duration, "native_rms": rms, "native_peak": peak,
            "peak_protection_gain": gain, "sha256_16k": digest,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        records.append(record)
        done.add(item["id"])
        known_hashes.add(digest)
        generated += 1
        write_review(output, records)
        print(f"[{len(done):02d}/80] {stem} | {duration:.2f}s | {record['elapsed_seconds']:.1f}s", flush=True)
    summary = {
        "generated": len(records), "expected": 80,
        "keywords": dict(Counter(r["text"] for r in records)),
        "gender_style_requested": dict(Counter(r["gender_style_requested"] for r in records)),
        "age_style_requested": dict(Counter(r["age_style_requested"] for r in records)),
        "total_audio_seconds": round(sum(r["duration"] for r in records), 2),
        "human_review_completed": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    generate(args.output.resolve(), args.limit)
