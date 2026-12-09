"""Human-review state and model-neutral, leakage-grouped curriculum exports."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
RUNTIME.mkdir(parents=True, exist_ok=True)
STATE = RUNTIME / "human-review.json"
LOCK = threading.RLock()
AUGMENTED = ROOT / "raw音频/合成音频/KWS增强/距离背景增强12160条_20261209"
NEGATIVE = ROOT / "raw音频/合成音频/KWS训练准备/负样本候选180条_20261209"
CURATED = ROOT / "raw音频/合成音频/KWS训练准备/人工筛选与分阶段清单_20261209"
KEYWORDS = ["小诺小诺", "康伴康伴"]


def read_jsonl(path):
    if not path.exists():
        return []
    result = []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for i, line in enumerate(lines):
        if line.strip():
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(lines) - 1:
                    raise
    return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def candidates():
    result = []
    for parent in json.loads((AUGMENTED / "parents.json").read_text(encoding="utf-8")):
        r = parent["original_generation"]
        result.append({"id": parent["parent_id"], "kind": "positive", "text": parent["text"],
                       "path": str(ROOT / parent["parent_path"]), "sha256": parent["parent_sha256"],
                       "split_group": parent["split_group"], "source_model": parent["source_model"],
                       "priority": parent["priority_review"], "asr": parent["parent_asr_transcript"],
                       "note": r.get("reference_name", r.get("instruction", ""))})
    for r in read_jsonl(NEGATIVE / "manifest.jsonl"):
        result.append({"id": r["id"], "kind": "negative", "text": r.get("text", "纯背景，无目标唤醒词"),
                       "path": str(NEGATIVE / r["wav16k"]), "sha256": r["sha256_16k"],
                       "split_group": r["split_group"], "source_model": r["source_model"],
                       "priority": r["negative_type"] in {"partial_phrase", "near_phrase"} or r.get("automatic_target_detected", False), "asr": r.get("asr_transcript", "未自动判定"),
                       "note": r.get("instruction", r.get("background_source", "")), "negative_type": r["negative_type"]})
    ids = [r["id"] for r in result]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate candidate IDs")
    return result


def state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"schema_version": 1, "decisions": {}}


def current_decision(item, saved):
    d = saved["decisions"].get(item["id"], {})
    return d if d.get("sha256") == item["sha256"] else {}


def statistics(items=None):
    items = candidates() if items is None else items
    saved = state()
    counts = Counter((r["kind"], current_decision(r, saved).get("status", "pending")) for r in items)
    return {kind: {s: counts[kind, s] for s in ["approved", "rejected", "pending"]} for kind in ["positive", "negative"]}


def decide(item_id, status, confirmed, note=""):
    if status not in {"approved", "rejected", "pending"}:
        raise ValueError("Unknown decision")
    if status != "pending" and not confirmed:
        raise ValueError("请先试听并勾选人工确认。")
    if status == "rejected" and not note.strip():
        raise ValueError("请填写剔除原因，便于追溯。")
    with LOCK:
        item = next(r for r in candidates() if r["id"] == item_id)
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("音频已变化，请刷新清单后重新核听。")
        saved = state()
        entry = {"id": item_id, "sha256": item["sha256"], "status": status, "note": note.strip(),
                 "reviewer": "local_user", "explicit_listening_confirmation": bool(confirmed),
                 "updated_at": datetime.now(timezone.utc).isoformat()}
        saved["decisions"][item_id] = entry
        atomic_json(STATE, saved)
        with (RUNTIME / "review-audit.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


@lru_cache(maxsize=None)
def group_split(group):
    # Shared Qwen voice profiles use the same split for positive and negative speech.
    # This is a synthetic development split; no independent real test set is fabricated.
    if group.startswith("qwen_profile_"):
        profile = group.removeprefix("qwen_profile_")
        return "synthetic_dev" if profile in {"om05", "of05", "mm03", "yf02"} else "train"
    if group.startswith("cosy_ref_"):
        groups = sorted({r["split_group"] for r in candidates() if r["kind"] == "positive" and r["source_model"] == "cosy"})
        return "synthetic_dev" if group == groups[-1] else "train"
    if group.startswith("background_"):
        return "synthetic_dev" if group.endswith("02") else "train"
    return "synthetic_dev" if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5 == 0 else "train"


def runtime_validated():
    report_path = RUNTIME / "linux-runtime-check.json"
    checkpoint = HERE / "trainable-model/checkpoint/pretrained-epoch-13-avg-2.pt"
    if not report_path.is_file() or not checkpoint.is_file():
        return False
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return (report.get("checkpoint_sha256") == sha(checkpoint)
            and report.get("adapter_sha256") == sha(HERE/"model_adapter.py")
            and report.get("objective_sha256") == sha(HERE/"rnnt_objective.py")
            and all(report.get(key) == "passed" for key in ["strict_checkpoint_load", "mixed_speech_background_rnnt_backward", "all_background_rnnt_backward", "fbank80_frontend", "exact_blank_path_loss_and_padding"]))


def export_reviewed():
    with LOCK:
        items, saved = candidates(), state()
        approved = {r["id"]: r for r in items if current_decision(r, saved).get("status") == "approved"}
        for item in approved.values():
            if sha(Path(item["path"])) != item["sha256"]:
                raise RuntimeError("An approved source has changed")
        CURATED.mkdir(parents=True, exist_ok=True)
        lineage = read_jsonl(AUGMENTED / "manifest.jsonl")
        positive = []
        for r in lineage:
            if r["parent_id"] not in approved:
                continue
            positive.append({"id": r["id"], "path": str(AUGMENTED / r["wav16k"]), "label": r["text"],
                             "transcript": r["text"], "parent_id": r["parent_id"], "sha256": r["sha256_16k"],
                             "split_group": r["split_group"], "split": group_split(r["split_group"]),
                             "scene": r["scene"], "snr_db": r["snr_target_db"],
                             "distance_m_simulated": r["distance_m_simulated"],
                             "parent_human_approved": True,
                             "approval_method": saved["decisions"][r["parent_id"]].get("approval_method","individual_ui"),
                             "augmented_audio_individually_reviewed": r["scene"] == "original" and saved["decisions"][r["parent_id"]].get("explicit_listening_confirmation",False),
                             "use_requires_augmentation_spot_check": r["scene"] != "original"})
        negative = [{"id": r["id"], "path": r["path"], "label": "non_wake", "transcript": r["text"] if r.get("negative_type") not in {"background", "white_noise"} else "",
                     "parent_id": r["id"], "sha256": r["sha256"], "split_group": r["split_group"],
                     "split": group_split(r["split_group"]), "scene": "negative", "snr_db": None,
                     "human_approved": True,
                     "approval_method":saved["decisions"][r["id"]].get("approval_method","individual_ui"),
                     "individual_listening_confirmed":saved["decisions"][r["id"]].get("explicit_listening_confirmation",False)} for r in approved.values() if r["kind"] == "negative"]
        def dump(name, rows):
            target=CURATED/name
            temporary=target.with_suffix(target.suffix+".tmp")
            temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),encoding="utf-8")
            temporary.replace(target)
        # Fixed dev data for every curriculum stage; never a product acceptance test.
        dev = [r for r in positive + negative if r["split"] == "synthetic_dev"]
        dump("synthetic_dev.jsonl", dev)
        stages = {}
        for name, allowed in [("baseline_clean", set()), ("stage_24db", {24}), ("stage_18db", {24, 18}), ("stage_12db", {24, 18, 12})]:
            rows = [r for r in positive if r["split"] == "train" and (r["scene"] == "original" or (allowed and r["scene"] == "quiet") or r["snr_db"] in allowed)]
            rows += [r for r in negative if r["split"] == "train"]
            # Balance labels and parent utterances rather than counting all augmented
            # siblings as independent examples. Consume with a weighted sampler.
            parents_by_label = {label: {r["parent_id"] for r in rows if r["label"] == label} for label in {r["label"] for r in rows}}
            siblings = Counter(r["parent_id"] for r in rows)
            priors = {"non_wake": 0.5, "小诺小诺": 0.25, "康伴康伴": 0.25}
            total_prior = sum(priors[label] for label in parents_by_label)
            for r in rows:
                r["sampling_weight"] = priors[r["label"]] / total_prior / len(parents_by_label[r["label"]]) / siblings[r["parent_id"]]
            dump(name + ".jsonl", rows)
            stages[name] = dict(Counter(r["label"] for r in rows))
        train_groups = {r["split_group"] for r in positive + negative if r["split"] == "train"}
        dev_groups = {r["split_group"] for r in dev}
        if train_groups & dev_groups:
            raise RuntimeError("Group leakage")
        stats = statistics(items)
        experiments = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RUNTIME/"experiments").glob("*/run.json"))]
        runtime_ready=runtime_validated()
        development_ready=runtime_ready and set(stages["baseline_clean"])=={"non_wake","小诺小诺","康伴康伴"} and {r["label"] for r in dev}=={"non_wake","小诺小诺","康伴康伴"}
        report = {"review": stats, "stages": stages, "synthetic_dev_examples": len(dev),
                  "train_dev_group_overlap": 0, "background_assets_may_overlap_positive_train_dev": True,
                  "real_validation_available": False, "real_test_available": False,
                  "training_started": bool(experiments), "training_ready": development_ready, "false_activations_limit_per_hour": None,
                  "readiness_scope":"synthetic_development_only","product_validation_ready":False,
                  "development_experiments":len(experiments),
                  "development_training_ready":development_ready,
                  "matching_checkpoint_available": (HERE / "trainable-model/checkpoint/pretrained-epoch-13-avg-2.pt").is_file(),
                  "training_runtime_validated":runtime_ready,
                  "reason": "User-approved data only; individual listening provenance retained; product acceptance still needs independent real validation"}
        atomic_json(CURATED / "workflow-status.json", report)
        return report


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(export_reviewed(), ensure_ascii=False, indent=2))
