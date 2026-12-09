"""Reviewed-data synthetic-development fine tuning; no product acceptance claims."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys

from model_adapter import HERE, CHECKPOINT, load_model
from training_data import STAGES, CURATED, AUGMENTED, NEGATIVE, DataNotReady, load_reviewed_stage, local_path, read_lines, digest, cached_features, phone_ids
from rnnt_objective import rnnt_losses
from approval_policy import user_approved
from development_subset import PRIORS, select_development


def reviewed_development():
    rows = read_lines(CURATED / "synthetic_dev.jsonl")
    saved = json.loads((HERE/"runtime/human-review.json").read_text(encoding="utf-8"))["decisions"]
    parent_info = {r["parent_id"]:(r["parent_sha256"],r["text"]) for r in json.loads((AUGMENTED/"parents.json").read_text(encoding="utf-8"))}
    for r in read_lines(NEGATIVE/"manifest.jsonl"):
        parent_info[r["id"]] = (r["sha256_16k"], "" if r["negative_type"] in {"background","white_noise"} else r["text"])
    for r in rows:
        approval = saved.get(r["parent_id"],{})
        expected_hash, text = parent_info[r["parent_id"]]
        if (not user_approved(approval)
                or approval.get("sha256") != expected_hash or r["transcript"] != text):
            raise DataNotReady("Development data includes stale or missing human approvals")
        r["path"] = str(local_path(r["path"]))
        if digest(Path(r["path"])) != r["sha256"]:
            raise DataNotReady("Development audio changed")
    if {r["label"] for r in rows} != {"小诺小诺","康伴康伴","non_wake"}:
        raise DataNotReady("Fixed synthetic development data needs all three labels")
    return rows


def main(args):
    rows = load_reviewed_stage(args.stage)
    dev = reviewed_development()
    if args.check_only:
        print(json.dumps({"data_admission":"passed","stage":args.stage,"train_examples":len(rows),"fixed_synthetic_dev_examples":len(dev),"training_started":False}))
        return
    if not args.synthetic_development:
        raise DataNotReady("This entry point supports development experiments only. Explicit --synthetic-development is required; independent real-device acceptance is not available yet")
    if args.stage != "baseline_clean" and not (args.confirm_augmentation_spot_check or args.use_bulk_source_approval):
        raise DataNotReady("Listen to representative distance/noise variants before confirming the augmentation spot check")
    if args.stage != "baseline_clean" and args.use_bulk_source_approval:
        decisions = json.loads((HERE/"runtime/human-review.json").read_text(encoding="utf-8"))["decisions"]
        if not all(user_approved(decisions.get(r["parent_id"],{})) and decisions[r["parent_id"]].get("approval_method") == "user_chat_bulk" for r in rows):
            raise DataNotReady("Bulk source authorization must be present for every training parent")
    if args.stage != "baseline_clean" and args.initial_checkpoint is None:
        raise DataNotReady("Higher SNR stages must start from the previous stage checkpoint")
    import numpy as np
    import torch
    import k2
    initial_checkpoint = local_path(args.initial_checkpoint) if args.initial_checkpoint else CHECKPOINT
    if args.stage != "baseline_clean":
        previous_stage = STAGES[STAGES.index(args.stage)-1]
        previous = torch.load(initial_checkpoint,map_location="cpu",weights_only=True)
        if previous.get("training_metadata",{}).get("stage") != previous_stage:
            raise DataNotReady(f"Expected the checkpoint from previous stage {previous_stage}")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model, trainer, params, symbols = load_model("cuda", initial_checkpoint)
    for row in rows+dev:
        row["phone_ids"] = phone_ids(row["transcript"],symbols)
    # Select one reproducible, fixed development subset for objective diagnostics.
    # This is not recall/FAR measurement or a product validation replacement.
    dev_subset = select_development(dev,args.dev_limit,args.seed)
    weights = torch.tensor([r["sampling_weight"] for r in rows],dtype=torch.float64)
    generator = torch.Generator().manual_seed(args.seed)
    selections = torch.multinomial(weights,args.steps*args.gradient_accumulation,replacement=True,generator=generator).tolist()
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=1e-3)
    output = HERE / "runtime/experiments" / (args.stage+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    output.mkdir(parents=True,exist_ok=False)
    metadata = {"stage":args.stage,"mode":"synthetic_development_only","initial_checkpoint":str(args.initial_checkpoint or CHECKPOINT),
                "initial_checkpoint_sha256":digest(initial_checkpoint),
                "source_manifest_sha256":digest(CURATED/(args.stage+".jsonl")),"synthetic_dev_manifest_sha256":digest(CURATED/"synthetic_dev.jsonl"),
                "training_started":True,"product_acceptance":False,"real_validation_available":False,
                "seed":args.seed,"steps_requested":args.steps,"learning_rate":args.learning_rate,
                "augmentation_spot_check_user_confirmed":args.confirm_augmentation_spot_check,
                "augmentation_use_bulk_source_approval":args.use_bulk_source_approval,
                "augmentation_individual_listening_verified":False,
                "dev_subset_ids":[r["id"] for r in dev_subset]}
    (output/"run.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    def objective(row):
        features = cached_features(row)
        x = torch.from_numpy(features).unsqueeze(0).to("cuda")
        lengths = torch.tensor([features.shape[0]],dtype=torch.int64,device="cuda")
        labels = row["phone_ids"]
        losses = rnnt_losses(model,x,lengths,[labels])
        loss = (0.5*losses[0]+losses[1])/features.shape[0]
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite RNN-T loss")
        return loss
    def validate():
        model.eval()
        with torch.inference_mode():
            by_label = {label:[] for label in PRIORS}
            for row in dev_subset:
                by_label[row["label"]].append(float(objective(row)))
            value = sum(PRIORS[label]*float(np.mean(values)) for label,values in by_label.items())
        model.train()
        return value
    best = validate()
    history = [{"step":0,"fixed_synthetic_dev_loss":best}]
    (output/"history.jsonl").write_text(json.dumps(history[0])+"\n",encoding="utf-8")
    # Initial weights remain available if no update improves the diagnostic objective.
    torch.save({"model":model.state_dict(),"training_metadata":{**metadata,"selected_step":0}},output/"best.pt")
    for step in range(1,args.steps+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        for j in range(args.gradient_accumulation):
            row = rows[selections[(step-1)*args.gradient_accumulation+j]]
            loss = objective(row)/args.gradient_accumulation
            loss.backward()
            train_loss += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        record = {"step":step,"train_frame_normalized_loss":train_loss,"gradient_norm_before_clipping":float(norm)}
        if step % args.validate_every == 0 or step == args.steps:
            record["fixed_synthetic_dev_loss"] = validate()
            if record["fixed_synthetic_dev_loss"] < best:
                best = record["fixed_synthetic_dev_loss"]
                torch.save({"model":model.state_dict(),"training_metadata":{**metadata,"selected_step":step}},output/"best.pt")
        history.append(record)
        with (output/"history.jsonl").open("a",encoding="utf-8") as handle:
            handle.write(json.dumps(record)+"\n")
        if step % 10 == 0 or step == args.steps:
            print(json.dumps(record),flush=True)
    torch.save({"model":model.state_dict(),"training_metadata":{**metadata,"selected_step":args.steps}},output/"last.pt")
    metadata.update(steps_completed=args.steps,best_fixed_synthetic_dev_loss=best)
    (output/"run.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(output),"development_training_completed":True,"recall_or_far_measured":False,"product_acceptance":False}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",choices=STAGES,default="baseline_clean")
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--synthetic-development",action="store_true")
    parser.add_argument("--confirm-augmentation-spot-check",action="store_true")
    parser.add_argument("--use-bulk-source-approval",action="store_true")
    parser.add_argument("--initial-checkpoint",type=str)
    parser.add_argument("--steps",type=int,default=100)
    parser.add_argument("--gradient-accumulation",type=int,default=4)
    parser.add_argument("--learning-rate",type=float,default=3e-5)
    parser.add_argument("--dev-limit",type=int,default=60)
    parser.add_argument("--validate-every",type=int,default=25)
    parser.add_argument("--seed",type=int,default=20261209)
    args = parser.parse_args()
    if min(args.steps,args.gradient_accumulation,args.dev_limit,args.validate_every) < 1 or args.learning_rate <= 0:
        parser.error("Steps, accumulation, development limit, validation interval and learning rate must be positive")
    if args.dev_limit < 3:
        parser.error("Development limit must cover at least three labels")
    try:
        main(args)
    except DataNotReady as error:
        print(json.dumps({"training_started":False,"status":"waiting_for_reviewed_data_or_experiment_conditions","reason":str(error)},ensure_ascii=False),flush=True)
        raise SystemExit(2)
