"""Publish verified ONNX copies and aggregate metrics without audio datasets."""
import json
from pathlib import Path
import shutil

from workflow import HERE, RUNTIME, sha

PHASES = ["baseline_clean", "stage_24db", "stage_18db", "stage_12db"]
DESTINATION = HERE / "models/20261209"


def write_text(path, text):
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    checksums = []
    for phase in PHASES:
        source = RUNTIME / "exports" / phase
        target = DESTINATION / phase
        info = json.loads((source / "export-info.json").read_text(encoding="utf-8"))
        if info["onnx_format_check"] != "passed" or info["pytorch_onnx_cpu_comparison"] != "passed":
            raise RuntimeError(f"Export validation missing: {phase}")
        target.mkdir(parents=True, exist_ok=True)
        names = list(info["files"]) + ["tokens.txt", "keywords_two.txt"]
        if len(info["files"]) != 3:
            raise RuntimeError("Expected exactly three ONNX files")
        for name in names:
            original = source / name
            if name in info["files"] and sha(original) != info["files"][name]:
                raise RuntimeError(f"Model hash changed: {phase}/{name}")
            if name.endswith(".onnx"):
                shutil.copyfile(original, target / name)
                if sha(original) != sha(target / name):
                    raise RuntimeError("Copy integrity failure")
            else:
                write_text(target / name, original.read_text(encoding="utf-8"))
            checksums.append(f"{sha(target / name)}  {phase}/{name}")
        info["checkpoint"] = f"not-distributed:{phase}/best.pt"
        info.update(stage=phase, training_date="2026-12-09", development_candidate=phase == "stage_12db")
        write_json(target / "export-info.json", info)
        checksums.append(f"{sha(target / 'export-info.json')}  {phase}/export-info.json")

    metrics = []
    for phase in ["pretrained"] + PHASES:
        source = RUNTIME / "comparisons" / f"{phase}_full2776-summary.json"
        row = json.loads(source.read_text(encoding="utf-8"))[0]
        if row["threshold"] != 0.25 or not row["source_group_held_out"]:
            raise RuntimeError("Evaluation settings changed")
        row.pop("model_dir")
        row.pop("comparison_manifest")
        row["stage"] = phase
        metrics.append(row)
    result = {"date":"2026-12-09", "recommended_stage":"stage_12db", "threshold":0.25,
              "training_steps_per_stage":100, "cumulative_steps_final":400,
              "positive_base_utterances":36, "positive_augmented_examples":2736,
              "negative_examples":40, "negative_seconds":157.76,
              "datasets_included":False, "production_accepted":False,
              "evaluation_scope":"synthetic_development_source_groups_held_out",
              "limitations":["Development data used for checkpoint and stage selection",
                             "Background assets may overlap training and development",
                             "Distances are uncalibrated simulations",
                             "Sequential stages differ in both data and cumulative optimization steps",
                             "No independent real-speaker product test is available"],
              "stages":metrics}
    write_json(DESTINATION / "evaluation-summary.json", result)
    checksums.append(f"{sha(DESTINATION / 'evaluation-summary.json')}  evaluation-summary.json")
    card = (HERE / "trainable-model/README.md").read_text(encoding="utf-8")
    write_text(DESTINATION / "UPSTREAM_MODEL_CARD.md", "\n".join(line.rstrip() for line in card.splitlines()) + "\n")
    checksums.append(f"{sha(DESTINATION / 'UPSTREAM_MODEL_CARD.md')}  UPSTREAM_MODEL_CARD.md")
    write_text(DESTINATION / "SHA256SUMS", "\n".join(checksums) + "\n")
    print(json.dumps({"destination":str(DESTINATION), "onnx_files":12,
                      "model_bytes":sum(p.stat().st_size for p in DESTINATION.glob('*/*.onnx')),
                      "datasets_included":False}, ensure_ascii=False))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
