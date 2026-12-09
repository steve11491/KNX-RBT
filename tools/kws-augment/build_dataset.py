"""Deterministic distance/scene/SNR augmentation with lineage and saved-PCM QA."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

from prepare_backgrounds import ROOT, HERE, ASSETS, sha

import numpy as np
import soundfile as sf
from scipy import signal

SR = 16000
OUTPUT = ROOT / "raw音频/合成音频/KWS增强/距离背景增强12160条_20261209"
BATCHES = [
    ("cosy", ROOT / "raw音频/合成音频/CosyVoice3/新增参考音轨80条_20261209"),
    ("qwen", ROOT / "raw音频/合成音频/Qwen3TTS/多特征80条_20261209"),
]
SCENES = {"crowd": "喧哗", "market": "市场", "tv": "电视播放", "white": "白噪声"}
SNRS = [12, 18, 24]
DISTANCES = [1, 3, 5]
VERSION = "kws-distance-noise-v1"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_sources():
    result = []
    for family, folder in BATCHES:
        records = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(records) != 80:
            raise RuntimeError(f"Incomplete source batch: {folder}")
        for record in records:
            path = folder / record["wav16k"]
            if sha(path) != record["sha256_16k"]:
                raise RuntimeError(f"Source changed: {path}")
            # Group by shared reference hash across tracks, or requested voice profile.
            group = "cosy_ref_" + record["reference_sha256"] if family == "cosy" else "qwen_profile_" + record["profile_group"]
            result.append({"id": f"{family}_{record['id']}", "family": family,
                           "source": path, "record": record, "split_group": group})
    if len({r["record"]["sha256_16k"] for r in result}) != 160:
        raise RuntimeError("Duplicate base audio across batches")
    return result


def room_signal(source, distance, seed):
    """Shoebox early image sources plus diffuse decay; a simulation, not calibrated metres."""
    rng = np.random.default_rng(seed)
    room = np.array([rng.uniform(8.5, 11), rng.uniform(5.5, 8), rng.uniform(2.7, 3.6)])
    mic = np.array([1.2, room[1] * 0.47, 1.2])
    talker = mic + np.array([distance, 0.0, 0.25])
    rt60 = float(rng.uniform(0.25, 0.5))
    beta = float(rng.uniform(0.48, 0.68))
    rir = np.zeros(int((rt60 + distance / 343 + 0.05) * SR), dtype=np.float64)
    for indices in itertools.product(range(-1, 2), repeat=3):
        for parity in itertools.product((0, 1), repeat=3):
            n, p = np.array(indices), np.array(parity)
            order = int(np.abs(2 * n - p).sum())
            if order > 3:
                continue
            image = 2 * n * room + (1 - 2 * p) * talker
            length = float(np.linalg.norm(image - mic))
            delay = round(length / 343 * SR)
            if delay < len(rir):
                rir[delay] += beta ** order / length
    late_start = int((distance / 343 + 0.05) * SR)
    t = np.arange(len(rir) - late_start) / SR
    tail = rng.normal(size=len(t)) * np.exp(-6.907755 * t / rt60)
    tail *= 0.06 / max(float(np.linalg.norm(tail)), 1e-12)
    rir[late_start:] += tail
    reverbed = signal.fftconvolve(source, rir)
    # Gentle heuristic distance-dependent high-frequency loss, explicitly uncalibrated.
    cutoff = {1: 7000, 3: 6500, 5: 6000}[distance]
    reverbed = signal.sosfilt(signal.butter(2, cutoff, fs=SR, output="sos"), reverbed)
    pre = int(rng.uniform(0.2, 0.45) * SR)
    post = int(rng.uniform(0.2, 0.4) * SR)
    foreground = np.pad(reverbed, (pre, post))
    mask = active_mask(foreground)
    return foreground, mask, {"model": "shoebox_image_sources_order3_plus_diffuse_decay_v1",
                              "calibrated_distance": False, "room_dimensions_m": room.tolist(),
                              "rt60_requested_s": rt60, "reflection_coefficient": beta,
                              "direct_path_distance_m": float(np.linalg.norm(talker - mic)),
                              "nominal_free_field_attenuation_db": -20 * math.log10(distance),
                              "lowpass_cutoff_hz": cutoff, "prepad_samples": pre,
                              "postpad_samples": post, "seed": seed}


def active_mask(x):
    frame = 320
    padded = np.pad(x, (0, (-len(x)) % frame))
    rms = np.sqrt(np.mean(padded.reshape(-1, frame) ** 2, axis=1))
    selected = rms > max(float(rms.max()) * 0.1, 1e-6)
    selected = np.convolve(selected.astype(int), np.ones(3, dtype=int), mode="same") > 0
    mask = np.repeat(selected, frame)[:len(x)]
    if mask.sum() < 320:
        raise RuntimeError("Insufficient active speech")
    return mask


def background(scene, variant, seed, count, assets):
    rng = np.random.default_rng(seed)
    if scene == "white":
        x = rng.normal(size=count)
        meta = {"asset_id": "procedural_gaussian_white_noise", "generator": "numpy.random.PCG64.normal", "seed": seed}
    else:
        available = [r for r in assets if r["scene"] == scene]
        info = available[(variant - 1) % len(available)]
        full = info["samples"]
        start = int(rng.integers(0, len(full) - count + 1))
        x = full[start:start + count].copy()
        meta = {"asset_id": info["id"], "asset_sha256": info["sha256_16k"], "crop_start_sample": start,
                "crop_samples": count, "license": info["license"], "page_url": info["page_url"], "seed": seed}
    return x - x.mean(), meta


def base_metadata(source):
    r = source["record"]
    return {"parent_id": source["id"], "parent_sha256": r["sha256_16k"],
            "parent_path": str(source["source"].relative_to(ROOT)), "source_model": source["family"],
            "text": r["text"], "parent_content_review": r["content_review"],
            "parent_asr_transcript": r.get("asr_transcript", ""),
            "split_group": source["split_group"], "speaker_identity_verified": False,
            "human_review_completed": False, "training_status": "candidate_requires_parent_and_augmented_audio_review",
            "priority_review": "优先核听" in r["content_review"], "sample_rate": SR, "channels": 1}


def save_wave(output, relative, waveform, record, foreground=None, mask=None, snr=None):
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.abs(waveform).max())
    gain = min(1.0, 0.95 / max(peak, 1e-12))
    sf.write(path, waveform * gain, SR, subtype="PCM_16")
    saved, sr = sf.read(path, dtype="float64")
    info = sf.info(path)
    if sr != SR or info.channels != 1 or info.subtype != "PCM_16" or not np.isfinite(saved).all() or np.max(np.abs(saved)) >= 0.999:
        raise RuntimeError(f"Invalid saved audio {path}")
    if float(np.sqrt(np.mean(saved ** 2))) < 1e-5:
        raise RuntimeError(f"Silent audio {path}")
    measured = None
    if foreground is not None and snr is not None:
        clean = foreground[mask] * gain
        residual = saved[mask] - clean
        measured = float(10 * np.log10(np.mean(clean ** 2) / np.mean(residual ** 2)))
        if abs(measured - snr) > 0.2:
            raise RuntimeError(f"Saved PCM SNR mismatch {measured}: {path}")
    record.update(wav16k=relative, duration_seconds=len(saved) / SR, sha256_16k=sha(path),
                  peak=float(np.abs(saved).max()), rms=float(np.sqrt(np.mean(saved ** 2))),
                  peak_protection_common_gain=gain, snr_measured_saved_pcm_active_db=measured,
                  audio_format_check="passed")
    return record


def index_and_docs(output, records, summary):
    # JSON fetched locally via a separate script tag, so the page also works from file://.
    entries = [{k: r.get(k) for k in ["id", "wav16k", "text", "scene", "distance_m_simulated", "snr_target_db", "priority_review", "source_model"]} for r in records]
    (output / "试听数据.js").write_text("window.samples=" + json.dumps(entries, ensure_ascii=False) + ";", encoding="utf-8")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>KWS 距离与背景增强</title>
<style>body{font:16px system-ui;margin:25px;background:#f4f7fc;color:#203148}select,button{padding:8px;margin:6px}table{background:white;width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}audio{width:270px}p{line-height:1.7}</style>
<h1>KWS 距离与背景增强 · 12,160 条候选</h1><p>1m / 3m / 5m 为未校准模拟，不能代替实际距离测试。信噪比按有效语音段计算，为 12 / 18 / 24 dB。原始及增强音频均需人工核听。</p>
<label>背景<select id="scene"><option value="">全部</option><option value="original">原始</option><option value="quiet">仅距离/混响</option><option value="crowd">喧哗</option><option value="market">市场</option><option value="tv">电视播放</option><option value="white">白噪声</option></select></label>
<label>模拟距离<select id="distance"><option value="">全部</option><option>1</option><option>3</option><option>5</option></select></label>
<label>SNR<select id="snr"><option value="">全部</option><option>12</option><option>18</option><option>24</option></select></label>
<label>目标词<select id="text"><option value="">全部</option><option>小诺小诺</option><option>康伴康伴</option></select></label>
<label>来源<select id="model"><option value="">全部</option><option value="cosy">CosyVoice</option><option value="qwen">Qwen</option></select></label>
<label><input type="checkbox" id="priority">原音频优先核听</label><p id="count"></p><button id="prev">上一页</button><button id="next">下一页</button>
<table><thead><tr><th>编号</th><th>词</th><th>背景 / 距离 / SNR</th><th>试听</th><th>核听</th></tr></thead><tbody></tbody></table>
<script src="试听数据.js"></script><script>
let page=0,filtered=[];const labels={original:'原始',quiet:'仅距离/混响',crowd:'喧哗',market:'市场',tv:'电视播放',white:'白噪声'};
function render(){document.querySelector('tbody').innerHTML='';document.querySelector('#count').textContent=`匹配 ${filtered.length} 条 · 第 ${page+1} 页，每页 30 条`;filtered.slice(page*30,page*30+30).forEach(r=>{let tr=document.createElement('tr');[r.id,r.text,`${labels[r.scene]} / ${r.distance_m_simulated??'—'}m / ${r.snr_target_db??'—'}dB`].forEach(t=>{let td=document.createElement('td');td.textContent=t;tr.append(td)});let td=document.createElement('td'),a=document.createElement('audio');a.controls=true;a.preload='none';a.src=r.wav16k;td.append(a);tr.append(td);td=document.createElement('td');td.textContent=r.priority_review?'原音频优先核听':'待核听';tr.append(td);document.querySelector('tbody').append(tr)})}
function filter(){const v=id=>document.getElementById(id).value;filtered=samples.filter(r=>(!v('scene')||r.scene===v('scene'))&&(!v('distance')||r.distance_m_simulated===+v('distance'))&&(!v('snr')||r.snr_target_db===+v('snr'))&&(!v('text')||r.text===v('text'))&&(!v('model')||r.source_model===v('model'))&&(!document.querySelector('#priority').checked||r.priority_review));page=0;render()}
document.querySelectorAll('select,input').forEach(x=>x.onchange=filter);document.querySelector('#prev').onclick=()=>{page=Math.max(0,page-1);render()};document.querySelector('#next').onclick=()=>{if((page+1)*30<filtered.length)page++;render()};filter();</script></html>"""
    (output / "试听索引.html").write_text(page, encoding="utf-8")
    readme = f"""# 距离、背景与信噪比增强：{len(records):,} 条候选

输入为 CosyVoice 80 条和 Qwen3-TTS 80 条，生成日期 2026-12-09。总音频时长 {summary['total_hours']:.2f} 小时。全部为 16kHz 单声道 PCM16。

组成：原始 160 条；仅距离/混响模拟 480 条；背景增强 11,520 条。增强组合为 160 原音频 × 3 距离 × 4 背景 × 3 信噪比 × 2 场景/房间变体。每个唤醒词 6,080 条。

## 距离与信噪比的含义

1m、3m、5m 是未校准的距离模拟标记。采用三阶镜像声源早期反射、指数衰减弥散尾音、1/r 直达声衰减及温和的距离频谱变化。原始合成波形已经可能带有混响，叠加效果是近似，不代表真实产品声学。RT60 参数 0.25～0.5 秒是请求值，未经实测拟合。保持相同源响度校准，远距离音量不会被独立拉回近距离音量。

信噪比是 12、18、24 dB，使用混响后前景中 20ms 帧能量高于峰值帧 -20dB 的区间、向前后各扩展一帧计算。每条混音重新裁剪背景并匹配有效语音 RMS；同时衰减前景和背景以防削波。保存后以量化 PCM 残差重新核对，误差要求小于 0.2dB。受控 SNR 与距离独立交叉，不代表固定环境里距离增大但噪声不变的自然关系，也不能直接换算声压级。

## 背景来源

喧哗、市场、电视播放各使用两段 Freesound CC0 来源的公开高质量 MP3 预览；保留了来源页面快照、作者、许可、下载与转换哈希，见 `background_sources.json` 和 `背景来源说明.md`。预览为有损格式，转换 PCM 不会恢复原始质量。市场素材来自法国与巴厘岛，不能视作中国菜市场代表录音；电视及人群也不是中国本地化评测素材。白噪声由 NumPy 高斯随机数生成。背景片段未完整人工审听，仍需排查意外出现目标词的片段。

## 训练前怎么筛选

原始 160 条中有 88 条自动转写存在歧义，增强不能修正发音。每条保留父样本转写、核听优先级和 `training_status`；全部仍是候选。先在原始音频确认四个字及重复次数，剔除错误父样本及其所有子样本，再核听增强效果。{summary['priority_review_samples']} 条继承父样本的优先核听标记。自动转写一致也不能当作人工通过。

建议先使用人工确认的干净样本和 24dB 增强，再逐步加入 18dB、12dB；保留足够干净数据，使用按父样本均衡抽样，避免把大量相关增强当成新的独立说话人。是否提高精度需用固定验证集比较，不能由数据量或 SNR 保证。

`split_group` 将同一 CosyVoice 参考哈希、同一 Qwen 音色描述组的所有目标词/语速/增强版本归为同组。参考轨未核实真人身份，如果多个参考轨来自同一个人，还应人工合并分组。合成音色分组不是经过认证的独立说话人划分。应先分组划分原音频，再增强；正式测试使用单独采集、未参与训练调参的真人实机 1m/3m/5m 数据。没有自动生成或声称独立真人测试集，也没有自动训练模型。

## 文件

- `wav16k/`：12,160 条，包含原始副本，不需再叠加原来两批重复计数。
- `manifest.jsonl`：来源、目标词、房间模型、随机种子、背景裁剪、信噪比、防削波增益、哈希和核听状态。
- `parents.json`：160 条父样本原始元数据。
- `试听索引.html`：分页试听，按背景/距离/SNR/目标词/模型筛选，与 `试听数据.js` 放在同目录。
- `summary.json`、`generation-config.json`：统计与可复现配置。脚本版本由哈希记录。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")


def run(output, limit, package):
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    sources = load_sources()
    assets = json.loads((ASSETS / "sources.json").read_text(encoding="utf-8"))
    asset_metadata = [dict(r) for r in assets]
    for asset in assets:
        path = ASSETS / asset["wav16k"]
        if sha(path) != asset["sha256_16k"]:
            raise RuntimeError(f"Background changed: {path}")
        asset["samples"], sr = sf.read(path, dtype="float64")
        if sr != SR:
            raise RuntimeError("Background sample rate")
    config = {"version": VERSION, "seed": 20261209, "distances_m_simulated": DISTANCES,
              "snrs_active_db": SNRS, "variants": 2, "expected": 12160,
              "source_hashes": [s["record"]["sha256_16k"] for s in sources],
              "background_hashes": [a["sha256_16k"] for a in assets],
              "script_sha256": sha(Path(__file__)), "distance_calibrated": False,
              "snr_mask": "20ms RMS > max_frame_RMS * 0.1, dilated one frame each side",
              "foreground_target_active_rms_dbfs": -21, "foreground_max_peak": 0.8}
    config_path = output / "generation-config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise RuntimeError("Generation settings changed: select a fresh output folder")
    write_json(config_path, config)
    write_json(output / "background_sources.json", asset_metadata)
    write_json(output / "parents.json", [{**base_metadata(s), "original_generation": s["record"]} for s in sources])
    attribution = "# 背景素材来源\n\n各来源页面标注 CC0-1.0；本批下载公开 HQ MP3 预览，非原始无损文件。处理：重采样16k、转单声道、去直流、随机裁剪、调节增益、与前景混音。来源页面快照及下载文件保存在工程 tools/kws-augment/backgrounds。\n\n"
    for a in asset_metadata:
        attribution += f"- **{a['id']}** · {a['title']} · 作者 {a['author']} · [来源]({a['page_url']}) · [CC0]({a['license_url']})\n"
    (output / "背景来源说明.md").write_text(attribution, encoding="utf-8")
    manifest = output / "manifest.jsonl"
    previous = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()] if manifest.exists() else []
    done = {r["id"]: r for r in previous}
    if len(done) != len(previous):
        raise RuntimeError("Duplicate manifest IDs")
    for r in previous:
        if not (output / r["wav16k"]).is_file() or sha(output / r["wav16k"]) != r["sha256_16k"]:
            raise RuntimeError("Saved output changed; select a fresh output folder")
    records = list(previous)
    hashes = {r["sha256_16k"] for r in previous}
    if len(hashes) != len(records):
        raise RuntimeError("Duplicate saved waveforms")
    new_count = 0

    def append(record):
        nonlocal new_count
        if record["sha256_16k"] in hashes:
            raise RuntimeError(f"Duplicate waveform: {record['id']}")
        hashes.add(record["sha256_16k"])
        records.append(record)
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        done[record["id"]] = record
        new_count += 1
        if len(records) % 400 == 0:
            print(f"[{len(records)}/12160] {time.perf_counter()-started:.1f}s", flush=True)

    for source_index, source in enumerate(sources):
        base = base_metadata(source)
        key = source["id"]
        raw, sr = sf.read(source["source"], dtype="float64")
        if sr != SR or raw.ndim != 1 or not np.isfinite(raw).all():
            raise RuntimeError("Invalid foreground format")
        original_id = f"{key}_original"
        if original_id not in done:
            relative = f"wav16k/original/{original_id}.wav"
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source["source"], target)
            append({**base, "id": original_id, "scene": "original", "distance_m_simulated": None,
                    "snr_target_db": None, "wav16k": relative, "duration_seconds": len(raw)/SR,
                    "sha256_16k": sha(target), "audio_format_check": "passed", "peak": float(abs(raw).max())})
        raw = raw - raw.mean()
        mask = active_mask(raw)
        calibration = min(10 ** (-21 / 20) / np.sqrt(np.mean(raw[mask] ** 2)), 0.8 / max(abs(raw).max(), 1e-12))
        calibrated = raw * calibration
        for distance in DISTANCES:
            for variant in (1, 2):
                room_seed = 20261209 + source_index * 100 + variant
                foreground, mask, room = room_signal(calibrated, distance, room_seed)
                if variant == 1:
                    item_id = f"{key}_quiet_{distance}m"
                    if item_id not in done:
                        append(save_wave(output, f"wav16k/quiet/{distance}m/{item_id}.wav", foreground,
                                         {**base, "id": item_id, "scene": "quiet", "distance_m_simulated": distance,
                                          "snr_target_db": None, "room": room, "source_calibration_gain": float(calibration)}))
                for scene_index, scene in enumerate(SCENES):
                    for snr in SNRS:
                        if limit is not None and new_count >= limit:
                            print(json.dumps({"generated": len(records), "expected": 12160, "partial": True}), flush=True)
                            return
                        item_id = f"{key}_{scene}_{distance}m_{snr}db_v{variant}"
                        if item_id in done:
                            continue
                        noise_seed = 20261209 + source_index * 10000 + distance * 1000 + variant * 100 + scene_index * 10 + snr
                        noise, noise_meta = background(scene, variant, noise_seed, len(foreground), assets)
                        noise_rms = float(np.sqrt(np.mean(noise[mask] ** 2)))
                        if noise_rms < 1e-7:
                            raise RuntimeError(f"Silent background crop {item_id}")
                        noise_gain = float(np.sqrt(np.mean(foreground[mask] ** 2)) / (noise_rms * 10 ** (snr/20)))
                        mixed = foreground + noise * noise_gain
                        record = {**base, "id": item_id, "scene": scene, "distance_m_simulated": distance,
                                  "snr_target_db": snr, "variant": variant, "room": room,
                                  "noise": noise_meta, "noise_gain": noise_gain,
                                  "source_calibration_gain": float(calibration), "active_speech_samples": int(mask.sum())}
                        append(save_wave(output, f"wav16k/{scene}/{distance}m/snr{snr}/{item_id}.wav", mixed,
                                         record, foreground, mask, snr))
    if len(records) != 12160 or len(hashes) != 12160:
        raise RuntimeError("Incomplete output")
    measured = [r for r in records if r.get("snr_measured_saved_pcm_active_db") is not None]
    summary = {"generated": len(records), "base_audio": 160, "augmented_added": 12000,
               "keywords": dict(Counter(r["text"] for r in records)),
               "scenes": dict(Counter(r["scene"] for r in records)),
               "distance_m_simulated": dict(Counter(str(r["distance_m_simulated"]) for r in records)),
               "snr_target_db": dict(Counter(str(r["snr_target_db"]) for r in records)),
               "unique_waveform_hashes": len(hashes), "split_groups": len({r["split_group"] for r in records}),
               "priority_review_samples": sum(r["priority_review"] for r in records),
               "maximum_saved_pcm_snr_error_db": max(abs(r["snr_target_db"]-r["snr_measured_saved_pcm_active_db"]) for r in measured),
               "total_hours": sum(r["duration_seconds"] for r in records) / 3600,
               "wav_bytes": sum((output/r["wav16k"]).stat().st_size for r in records),
               "audio_format_checks": "passed", "human_review_completed": False,
               "distance_calibrated": False, "independent_real_speakers_added": 0}
    write_json(output / "summary.json", summary)
    index_and_docs(output, records, summary)
    if package:
        archive = output.parent / f"{output.name}_16k.zip"
        temporary = archive.with_suffix(".zip.part")
        extras = ["README.md", "背景来源说明.md", "background_sources.json", "parents.json", "manifest.jsonl", "summary.json", "generation-config.json", "试听索引.html", "试听数据.js"]
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as handle:
            for r in records:
                handle.write(output / r["wav16k"], r["wav16k"])
            for name in extras:
                handle.write(output / name, name)
        with zipfile.ZipFile(temporary) as handle:
            if handle.testzip() is not None or sum(n.endswith(".wav") for n in handle.namelist()) != 12160:
                raise RuntimeError("Archive validation failed")
        temporary.replace(archive)
        summary["archive"] = str(archive)
        summary["archive_bytes"] = archive.stat().st_size
        # Keep packaged summary and external summary consistent; archive facts printed separately.
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    run(args.output.resolve(), args.limit, args.package)
