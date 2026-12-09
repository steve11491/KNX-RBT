"""Cross-platform admission checks for reviewed KWS manifests and phone labels."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from approval_policy import user_approved

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CURATED = ROOT / "raw音频/合成音频/KWS训练准备/人工筛选与分阶段清单_20261209"
AUGMENTED = ROOT / "raw音频/合成音频/KWS增强/距离背景增强12160条_20261209"
NEGATIVE = ROOT / "raw音频/合成音频/KWS训练准备/负样本候选180条_20261209"
STAGES = ["baseline_clean", "stage_24db", "stage_18db", "stage_12db"]


class DataNotReady(RuntimeError):
    pass


def local_path(value):
    value = str(value)
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", value):
        value = "/mnt/" + value[0].lower() + "/" + value[3:].replace("\\", "/")
    return Path(value)


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()] if path.exists() else []


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024*1024):
            h.update(block)
    return h.hexdigest()


def load_reviewed_stage(stage, verify_audio=True):
    if stage not in STAGES:
        raise ValueError("Unknown training stage")
    rows = read_lines(CURATED / (stage + ".jsonl"))
    if not rows:
        raise DataNotReady("No reviewed training data: save explicit approvals in http://127.0.0.1:7864 and export the reviewed manifests first")
    state_path = HERE / "runtime/human-review.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"decisions": {}}
    lineage = {r["id"]: r for r in read_lines(AUGMENTED / "manifest.jsonl")}
    negatives = {r["id"]: r for r in read_lines(NEGATIVE / "manifest.jsonl")}
    allowed_snr = {"baseline_clean": set(), "stage_24db": {24}, "stage_18db": {24,18}, "stage_12db": {24,18,12}}[stage]
    seen = set()
    for r in rows:
        if r["id"] in seen:
            raise DataNotReady("Duplicate training example")
        seen.add(r["id"])
        if r["split"] != "train":
            raise DataNotReady("Non-training example in training manifest")
        if r["label"] == "non_wake":
            original = negatives.get(r["id"])
            if not original or r["sha256"] != original["sha256_16k"]:
                raise DataNotReady("Unknown or changed negative")
            parent_hash = original["sha256_16k"]
            canonical_path = NEGATIVE / original["wav16k"]
            expected_transcript = "" if original["negative_type"] in {"background", "white_noise"} else original["text"]
        else:
            original = lineage.get(r["id"])
            if not original or r["sha256"] != original["sha256_16k"] or r["label"] != original["text"] or r["parent_id"] != original["parent_id"]:
                raise DataNotReady("Unknown or changed positive lineage")
            if original["scene"] != "original" and not (allowed_snr and original["scene"] == "quiet") and original["snr_target_db"] not in allowed_snr:
                raise DataNotReady("Noise level is outside the requested curriculum stage")
            parent_hash = original["parent_sha256"]
            canonical_path = AUGMENTED / original["wav16k"]
            expected_transcript = original["text"]
        decision = state["decisions"].get(r["parent_id"], {})
        if not user_approved(decision) or decision.get("sha256") != parent_hash:
            raise DataNotReady("A parent lacks a current explicit human approval")
        if r["transcript"] != expected_transcript:
            raise DataNotReady("Transcript differs from the reviewed source")
        r["path"] = str(local_path(r["path"]))
        # These canonical names come from our generated lineage. Compare them
        # lexically and verify file contents below; resolving every parent
        # component twice per WAV is extremely slow on WSL/NTFS. A symlink to
        # different content still fails the SHA256 check.
        manifest_name = os.path.normcase(os.path.normpath(str(Path(r["path"]).absolute())))
        canonical_name = os.path.normcase(os.path.normpath(str(canonical_path.absolute())))
        if manifest_name != canonical_name:
            raise DataNotReady("Manifest audio path differs from source lineage")
        if verify_audio and digest(canonical_path) != r["sha256"]:
            raise DataNotReady("An approved waveform changed")
        if not isinstance(r.get("sampling_weight"), (int,float)) or r["sampling_weight"] <= 0:
            raise DataNotReady("Missing positive sampling weight")
    labels = set(r["label"] for r in rows)
    if labels != {"non_wake", "小诺小诺", "康伴康伴"}:
        raise DataNotReady("Training needs reviewed examples for both wake phrases and non-wake audio")
    if abs(sum(r["sampling_weight"] for r in rows) - 1) > 1e-6:
        raise DataNotReady("Sampling weights do not sum to one")
    dev = read_lines(CURATED / "synthetic_dev.jsonl")
    if {r["split_group"] for r in rows} & {r["split_group"] for r in dev}:
        raise DataNotReady("Train/development source-group leakage")
    if not dev:
        raise DataNotReady("A fixed development manifest is required")
    return rows


def phone_ids(transcript, symbols):
    if not transcript:
        return []
    from icefall.utils import text_to_pinyin
    phones = text_to_pinyin(transcript, mode="partial_with_tone", errors="split")
    unknown = [p for p in phones if p not in symbols]
    if unknown:
        raise DataNotReady(f"Unmapped phone symbols in reviewed transcript: {unknown}")
    return [symbols[p] for p in phones]


def cached_features(row):
    """Lhotse's Kaldi-compatible 80-bin frontend, preserving distance/gain effects."""
    import numpy as np
    import soundfile as sf
    from lhotse import Fbank, FbankConfig
    cache = HERE / "linux-runtime/features-fbank80-v1"
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / (row["sha256"] + ".npy")
    if destination.exists():
        return np.load(destination,allow_pickle=False)
    wave, sr = sf.read(row["path"], dtype="float32")
    if sr != 16000 or wave.ndim != 1 or not np.isfinite(wave).all():
        raise DataNotReady("Training requires finite mono 16kHz audio")
    features = Fbank(FbankConfig(num_mel_bins=80,dither=0.0,snip_edges=False)).extract(wave,sr).astype(np.float32,copy=False)
    if features.ndim != 2 or features.shape[1] != 80 or not np.isfinite(features).all():
        raise DataNotReady("Invalid fbank features")
    temporary = destination.with_suffix(".npy.part")
    with temporary.open("wb") as handle:
        np.save(handle,features,allow_pickle=False)
    temporary.replace(destination)
    return features


if __name__ == "__main__":
    import argparse
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",choices=STAGES,default="baseline_clean")
    args = parser.parse_args()
    try:
        rows = load_reviewed_stage(args.stage)
        print(json.dumps({"stage":args.stage,"examples":len(rows),"labels":dict(Counter(r["label"] for r in rows)),"admission_check":"passed"},ensure_ascii=False))
    except DataNotReady as error:
        print(json.dumps({"stage":args.stage,"admission_check":"waiting_for_reviewed_data","reason":str(error),"training_started":False},ensure_ascii=False))
        raise SystemExit(2)
