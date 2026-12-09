"""Evaluate only explicitly reviewed sources; synthetic results are diagnostic."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

from workflow import ROOT, RUNTIME, candidates, current_decision, state, atomic_json
from prepare_baseline import MODEL, CONFIG
from approval_policy import user_approved
from training_data import local_path


def create(threshold,model_dir=MODEL):
    import sherpa_onnx
    def role(name):
        files = sorted(p for p in model_dir.glob(f"{name}-*-chunk-8-left-64.onnx") if ".int8." not in p.name)
        if not files:
            raise RuntimeError(f"Missing {name} model")
        return str(files[0])
    return sherpa_onnx.KeywordSpotter(encoder=role("encoder"), decoder=role("decoder"), joiner=role("joiner"),
        tokens=str(RUNTIME / "baseline-tokens.txt" if model_dir.resolve()==MODEL.resolve() else model_dir/"tokens.txt"), keywords_file=str(CONFIG), num_threads=2,
        keywords_threshold=threshold, keywords_score=1.0)


def decode(spotter, wave):
    import numpy as np
    stream = spotter.create_stream()
    events = []
    def drain():
        while spotter.is_ready(stream):
            spotter.decode_stream(stream)
            result = spotter.get_result(stream)
            if result:
                events.append(str(result))
                spotter.reset_stream(stream)
    for start in range(0, len(wave), 1280):
        stream.accept_waveform(16000, wave[start:start+1280])
        drain()
    stream.accept_waveform(16000, np.zeros(10560, dtype=np.float32))
    stream.input_finished()
    drain()
    return events


def main(smoke=False,model_dir=MODEL,manifest=None,thresholds=None,output_prefix=None):
    import numpy as np
    import soundfile as sf
    import sherpa_onnx
    if smoke:
        spotter = create(0.25,model_dir)
        hits = decode(spotter, np.zeros(16000, dtype=np.float32))
        if hits:
            raise RuntimeError("Unexpected activation on silence smoke test")
        report = {"model_load": "passed", "silence_decode": "passed", "keywords": CONFIG.read_text(encoding="utf-8"),
                  "sherpa_onnx_version": sherpa_onnx.__version__, "training_started": False}
        atomic_json(RUNTIME / "baseline-smoke.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    saved = state()
    items = [r for r in candidates() if current_decision(r, saved).get("status") == "approved"]
    if manifest:
        from workflow import read_jsonl, CURATED
        train_groups = {r["split_group"] for r in read_jsonl(CURATED/"baseline_clean.jsonl")}
        dev = read_jsonl(manifest)
        if not dev or any(r.get("split") != "synthetic_dev" or r["split_group"] in train_groups for r in dev):
            raise RuntimeError("Comparison manifest must use held-out development source groups")
        items = []
        for r in dev:
            if not user_approved(saved["decisions"].get(r["parent_id"],{})):
                raise RuntimeError("Development parent no longer approved")
            items.append({"id":r["id"],"kind":"negative" if r["label"]=="non_wake" else "positive",
                          "text":r["transcript"] if r["label"]=="non_wake" else r["label"],
                          "path":str(local_path(r["path"])),"sha256":r["sha256"],"scene":r.get("scene"),
                          "distance_m_simulated":r.get("distance_m_simulated"),"snr_db":r.get("snr_db")})
    if not any(r["kind"] == "positive" for r in items) or not any(r["kind"] == "negative" for r in items):
        raise SystemExit("评测尚未启动：请先在核听页面人工通过正、负样本。自动转写一致不视为人工通过。")
    from workflow import sha
    for item in items:
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("Reviewed audio changed")
    rows, summaries = [], []
    for threshold in thresholds or [0.1, 0.2, 0.3, 0.4, 0.5]:
        spotter = create(threshold,model_dir)
        for number,item in enumerate(items,1):
            wave, sr = sf.read(item["path"], dtype="float32")
            if sr != 16000 or wave.ndim != 1:
                raise RuntimeError("Unexpected audio format")
            started = time.perf_counter()
            hits = decode(spotter, wave)
            rows.append({"id": item["id"], "kind": item["kind"], "expected": item["text"],
                         "threshold": threshold, "events": hits, "duration_seconds": len(wave)/sr,
                         "elapsed_seconds": time.perf_counter()-started, "sha256": item["sha256"],
                         "scene":item.get("scene"),"distance_m_simulated":item.get("distance_m_simulated"),"snr_db":item.get("snr_db")})
            if number%200==0:
                print(json.dumps({"threshold":threshold,"processed":number,"total":len(items)}),flush=True)
        current = [r for r in rows if r["threshold"] == threshold]
        pos = [r for r in current if r["kind"] == "positive"]
        neg = [r for r in current if r["kind"] == "negative"]
        hours = sum(r["duration_seconds"] for r in neg)/3600
        summary = {"threshold": threshold, "positive_examples": len(pos), "negative_hours": hours,
                   "positive_hits":sum(r["expected"] in r["events"] for r in pos),
                   "negative_examples":len(neg),"false_activation_events":sum(len(r["events"]) for r in neg),
                   "recall_on_reviewed_synthetic": sum(r["expected"] in r["events"] for r in pos)/len(pos),
                   "false_activation_events_per_hour_on_reviewed_candidates": sum(len(r["events"]) for r in neg)/hours,
                   "real_product_acceptance": False, "false_activations_limit_per_hour": None,
                   "source_group_held_out":bool(manifest),"model_dir":str(model_dir),"comparison_manifest":str(manifest) if manifest else None}
        for field in ["expected","scene","distance_m_simulated","snr_db"]:
            groups={}
            for value in sorted({str(r.get(field)) for r in pos}):
                subset=[r for r in pos if str(r.get(field))==value]
                hit=sum(r["expected"] in r["events"] for r in subset)
                groups[value]={"positive_examples":len(subset),"hits":hit,"recall":hit/len(subset)}
            summary["by_"+field]=groups
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    prefix = output_prefix or RUNTIME/"reviewed-baseline"
    prefix.parent.mkdir(parents=True,exist_ok=True)
    Path(str(prefix)+"-events.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
    atomic_json(Path(str(prefix)+"-summary.json"), summaries)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model-dir",type=Path,default=MODEL)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--thresholds",default="0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--output-prefix",type=Path)
    args=parser.parse_args()
    main(args.smoke,args.model_dir,args.manifest,[float(t) for t in args.thresholds.split(',')],args.output_prefix)
