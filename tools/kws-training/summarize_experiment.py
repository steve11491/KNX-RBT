"""Build an auditable first-round development report and model archive."""
import json
from pathlib import Path
import sys
import zipfile

from workflow import HERE,RUNTIME,CURATED,statistics,atomic_json,read_jsonl,sha

PHASES=["pretrained","baseline_clean","stage_24db","stage_18db","stage_12db"]
NAMES={"pretrained":"原始预训练模型","baseline_clean":"干净数据微调","stage_24db":"加入24dB","stage_18db":"加入18dB","stage_12db":"加入12dB"}
RESULTS=HERE/"results/20261209_first_round"


def main():
    entries=[]
    runs={}
    for path in (RUNTIME/"experiments").glob("*/run.json"):
        data=json.loads(path.read_text(encoding="utf-8"))
        if data.get("steps_completed")==100:
            if data["source_manifest_sha256"]!=sha(CURATED/(data["stage"]+".jsonl")) or data["synthetic_dev_manifest_sha256"]!=sha(CURATED/"synthetic_dev.jsonl"):
                raise RuntimeError("Training manifest changed after this experiment")
            runs[data["stage"]]=(path.parent,data)
    subsets=[]
    for phase in PHASES:
        metrics={name:json.loads((RUNTIME/"comparisons"/f"{phase}_{name}-summary.json").read_text(encoding="utf-8"))[0] for name in ["balanced60","core76","full2776"]}
        if any(m["threshold"]!=0.25 or not m["source_group_held_out"] for m in metrics.values()):
            raise RuntimeError("Incomparable evaluation settings")
        entry={"stage":phase,"name":NAMES[phase],"metrics":metrics,"training_steps":0}
        if phase!="pretrained":
            folder,run=runs[phase]
            info=json.loads((RUNTIME/"exports"/phase/"export-info.json").read_text(encoding="utf-8"))
            if info["onnx_format_check"]!="passed" or info["pytorch_onnx_cpu_comparison"]!="passed":
                raise RuntimeError("Unverified model export")
            history=[json.loads(s) for s in (folder/"history.jsonl").read_text(encoding="utf-8").splitlines()]
            entry.update(training_steps=run["steps_completed"],run_directory=str(folder),checkpoint=str(folder/"best.pt"),
                         initial_dev_loss=history[0]["fixed_synthetic_dev_loss"],best_dev_loss=run["best_fixed_synthetic_dev_loss"],
                         export_directory=str(RUNTIME/"exports"/phase),export_checks=info)
            subsets.append(run["dev_subset_ids"])
        entries.append(entry)
    if not all(ids==subsets[0] for ids in subsets):
        raise RuntimeError("The development subset changed between training stages")
    reference=json.loads((RUNTIME/"exports/pretrained_control/export-info.json").read_text(encoding="utf-8"))
    if reference["published_reference_equivalence"]["status"]!="passed":
        raise RuntimeError("Published-model reference equivalence is missing")
    # Favor fewer false activations, then worst distance/SNR slice recall.
    # Prefer the earlier stage when tied to limit changes.
    def rank(entry):
        full=entry["metrics"]["full2776"]
        sliced=[v["recall"] for field in ["by_distance_m_simulated","by_snr_db"] for key,v in full[field].items() if key!="None"]
        return (full["false_activation_events"],-min(sliced),-full["recall_on_reviewed_synthetic"],PHASES.index(entry["stage"]))
    selected=min(entries,key=rank)
    RESULTS.mkdir(parents=True,exist_ok=True)
    dev={r["id"]:r for r in read_jsonl(CURATED/"synthetic_dev.jsonl")}
    events=read_jsonl(RUNTIME/"comparisons"/f"{selected['stage']}_full2776-events.jsonl")
    failures=[]
    parents={}
    joint={}
    for row in events:
        if row["kind"]!="positive":continue
        source=dev[row["id"]]
        hit=row["expected"] in row["events"]
        parent=parents.setdefault(source["parent_id"],{"parent_id":source["parent_id"],"label":source["label"],"split_group":source["split_group"],"examples":0,"misses":0})
        parent["examples"]+=1
        parent["misses"]+=not hit
        if source.get("snr_db") is not None:
            key=(source["distance_m_simulated"],source["snr_db"])
            cell=joint.setdefault(key,{"examples":0,"hits":0})
            cell["examples"]+=1
            cell["hits"]+=hit
        if not hit:
            failures.append({**source,"events":row["events"]})
    atomic_json(RESULTS/"候选漏唤醒样本.json",failures)
    parent_stats=sorted(parents.values(),key=lambda row:(-row["misses"],row["parent_id"]))
    atomic_json(RESULTS/"按基础音频统计.json",parent_stats)
    report={"date":"2026-12-09","experiment":"first_round_synthetic_development",
            "training_steps_total":sum(e["training_steps"] for e in entries),"threshold":0.25,
            "approval":statistics(),"approval_method":"explicit_user_chat_bulk_not_individual_listening",
            "stages":entries,"development_candidate":selected["stage"],"production_accepted":False,
            "real_validation_available":False,"background_assets_may_overlap_training_and_development":True,
            "candidate_misses":len(failures),"candidate_parents_with_misses":sum(r["misses"]>0 for r in parent_stats),
            "selection_rule":"lowest observed false activations, highest worst distance/SNR recall, highest overall recall, earliest stage on ties",
            "limits":["Synthetic development data, not an independent real-speaker test", "Development subset participates in checkpoint selection", "2736 positive variants derive from only 36 held-out base utterances", "The evaluation suites overlap; do not add denominators", "Negative duration is too short to establish production false-activation rate", "Each stage is a 100-step pilot; not exhaustive training over all augmented files"]}
    atomic_json(RESULTS/"comparison.json",report)
    table=["| 阶段 | 全量开发正样本命中 | 干净开发正样本命中 | 含噪开发子集命中 | 全量负样本误触发 | 最佳开发损失 |",
           "|---|---:|---:|---:|---:|---:|"]
    for e in entries:
        a,b=e["metrics"]["core76"],e["metrics"]["balanced60"]
        full=e["metrics"]["full2776"]
        loss=f"{e['best_dev_loss']:.6f}" if "best_dev_loss" in e else "—"
        table.append(f"| {e['name']} | {full['positive_hits']}/{full['positive_examples']}（{100*full['recall_on_reviewed_synthetic']:.2f}%） | {a['positive_hits']}/{a['positive_examples']} | {b['positive_hits']}/{b['positive_examples']} | {full['false_activation_events']} | {loss} |")
    clean_neg=entries[0]["metrics"]["core76"]["negative_hours"]*3600
    noise_neg=entries[0]["metrics"]["balanced60"]["negative_hours"]*3600
    condition_table=["| 条件 | 原模型命中 / 样本数 | 开发候选命中 / 样本数 |","|---|---:|---:|"]
    base_full=entries[0]["metrics"]["full2776"]
    chosen_full=selected["metrics"]["full2776"]
    for field,prefix in [("by_distance_m_simulated","模拟距离 "),("by_snr_db","有效语音 SNR "),("by_scene","背景 ")]:
        for key,value in chosen_full[field].items():
            if key=="None":continue
            old=base_full[field][key]
            unit="m" if field=="by_distance_m_simulated" else "dB" if field=="by_snr_db" else ""
            condition_table.append(f"| {prefix}{key}{unit} | {old['hits']}/{old['positive_examples']} | {value['hits']}/{value['positive_examples']} |")
    parent_table=["| 基础音频 | 词语 | 漏唤醒 / 变体总数 |","|---|---|---:|"]
    for row in parent_stats[:8]:
        if row["misses"]:
            parent_table.append(f"| {row['parent_id']} | {row['label']} | {row['misses']}/{row['examples']} |")
    joint_table=["| 模拟距离 | SNR | 候选命中 / 正样本 | 命中率 |","|---|---|---:|---:|"]
    for (distance,snr),cell in sorted(joint.items()):
        joint_table.append(f"| {distance}m | {snr}dB | {cell['hits']}/{cell['examples']} | {100*cell['hits']/cell['examples']:.2f}% |")
    text=f"""# KWS 合成数据首轮分阶段微调 · 2026-12-09

已执行干净数据、24dB、18dB、12dB 四个阶段，各 100 个优化步骤，共 400 步。这是小规模开发实验，未遍历训练集中的每条增强样本。原始预训练权重保留。

用户在聊天中要求“都通过了，别让我一个个点”，据此批量确认 160 条基础正样本和 180 条负样本。审计保留 `user_chat_bulk` 来源，未虚构逐条试听或增强抽听记录。训练和开发按参考音色/生成描述分组隔离；这些组不是经真人身份认证的说话人。

## 固定阈值 0.25 的流式 KWS 结果

{chr(10).join(table)}

全量开发集有 2,736 条正样本和 40 条负样本；正样本来自 36 条未参与训练的基础音频及其增强版本，并不是 2,736 个独立说话人。干净子集有 36 条正样本、40 条负样本；含噪开发子集有 30 条正样本、30 条负样本。各套件存在重叠，不能将分母相加。负音频分别仅 {clean_neg:.2f} 秒、{noise_neg:.2f} 秒；零误触发是短样本观测，不能据此保证长期为零。

按“误触发更少、距离/SNR 切片中最低命中率更高、全量命中率更高、并列时优先较早阶段”的开发选择规则，当前候选为 **{NAMES[selected['stage']]}**。这不是最终产品模型验收结论。

## 全量开发集条件切片

{chr(10).join(condition_table)}

距离与 SNR 交叉条件（仅含噪增强，不含原音和安静模拟）：

{chr(10).join(joint_table)}

## 候选模型剩余漏唤醒

全量正样本中仍有 {len(failures)} 条漏唤醒，分布于 {sum(r['misses']>0 for r in parent_stats)} 条基础音频的增强版本。优先检查以下父样本及其变体，避免将同一基础音频的多次失败当成独立说话人：

{chr(10).join(parent_table)}

`候选漏唤醒样本.json` 保留每个失败文件的原工程路径、标签、背景、模拟距离、SNR 和实际触发结果；`按基础音频统计.json` 保存全部 36 条基础音频的聚合结果。发现合成发音或标签问题时先修正数据；真人缺陷应收集新的训练人群样本，保留独立测试人群，不能直接反复训练最终测试集。

## 训练与导出验证

模型为官方 Zipformer 3M 对应检查点，前向/反向链路已在 RTX 4060 Laptop GPU 验证。训练使用类别与父样本均衡抽样、按帧归一化 RNN-T 目标、学习率 3e-5、梯度累积 4 和梯度裁剪。每 25 步用相同的 60 条、按类别加权的合成开发子集选最佳检查点。

各阶段均导出 encoder、decoder、joiner ONNX，经过 ONNX 格式检查及 PyTorch/ONNX 数值对比。未训练的同源检查点也与官方发布 ONNX 做了数值一致性对照，避免把导出差异误认为训练收益。

## 结论的范围

开发子集参与了检查点选择，全量开发集参与阶段选择；数据全部来自合成及受控增强，训练和开发可能共享背景素材，基础音频数量仍较小。1m/3m/5m 是未校准模拟。当前结果不能证明真人唤醒率达到 97%，也不能证明对所有说话人或真实远场都有效。

下一步需用独立真人、产品实际麦克风、实测 1m/3m/5m 及更长连续负录音验证，并结合甲方尚待确定的误唤醒上限选定阈值。

完整数值、检查点和导出目录见 `comparison.json`；逐条触发结果保留在工程 `tools/kws-training/runtime/comparisons`。各阶段的 `best.pt`、`last.pt` 和训练历史保留在 `runtime/experiments`。
"""
    (RESULTS/"训练评测报告.md").write_text(text,encoding="utf-8")
    candidate={"stage":selected["stage"],"threshold":0.25,"production_accepted":False,"selection":"synthetic_development_only",
               "archive_model_directory":"models/"+selected["stage"],
               "model_directory":str(RUNTIME/"exports"/(selected["stage"] if selected["stage"]!="pretrained" else "pretrained_control"))}
    atomic_json(RESULTS/"开发候选模型.json",candidate)
    instructions=f"""# 首轮开发模型使用说明

当前开发候选：`models/{selected['stage']}`，固定评测阈值 0.25、关键词分数 1.0。目录中包含浮点 encoder / decoder / joiner、tokens、两个唤醒词和导出校验信息。未量化，也未替换产品现有模型。

在本工程 Windows 环境运行（输入必须是 16kHz、单声道 WAV）：

```powershell
& .\\tools\\kws-training\\.venv\\Scripts\\python.exe .\\tools\\kws-training\\run_wav.py --model-dir .\\tools\\kws-training\\runtime\\exports\\{selected['stage']} 'D:\\path\\sample.wav'
```

解压后独立使用：推荐解压到英文路径，使用 Python 3.10 环境安装 `sherpa-onnx==1.12.40 numpy==1.26.4 soundfile==0.13.1`，然后运行 `python run_wav.py --model-dir models/{selected['stage']} sample.wav`。推理不依赖 PyTorch、k2 或训练环境。脚本输出逐条关键词事件，片段末尾补 0.66 秒静音，与开发评测一致。生产实时采集需持续维护流状态，并另行验证延迟和误唤醒。

`checkpoints` 保留各阶段 best/last 权重和训练历史；`metrics` 保存三个有重叠的固定开发套件汇总。`comparison.json` 和导出信息中的绝对路径是原工程溯源信息，解压后使用上述相对模型路径。

`reproduction` 是本次主要脚本与依赖版本快照；再次训练还需要原工程音频、确认状态、匹配预训练权重和 Icefall 源码，脚本快照不能独立替代整个工程。`manifests` 保存本次训练清单与开发划分，包含原工程绝对路径。

全部结果属于合成开发实验。真实距离、不同真人、连续负录音及产品 97% 指标仍待独立实测。基础模型来源为 `pkufool/icefall-kws-zipformer-zh-en-3M-2025-12-20`。
"""
    (RESULTS/"模型使用说明.md").write_text(instructions,encoding="utf-8")
    archive=RESULTS/"KWS首轮四阶段模型_20261209.zip"
    temporary=archive.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as handle:
        for name in ["comparison.json","训练评测报告.md","开发候选模型.json","模型使用说明.md","候选漏唤醒样本.json","按基础音频统计.json"]:
            handle.write(RESULTS/name,name)
        handle.write(HERE/"run_wav.py","run_wav.py")
        for name in ["requirements-eval.txt","requirements-eval-lock.txt","requirements-linux-lock.txt","linux_env.sh","model_adapter.py","rnnt_objective.py","finetune_stage.py","development_subset.py","training_data.py","evaluate_baseline.py","export_checkpoint.py","workflow.py","approval_policy.py","summarize_experiment.py","prepare_baseline.py","setup_linux.sh"]:
            handle.write(HERE/name,f"reproduction/{name}")
        for name in ["baseline_clean","stage_24db","stage_18db","stage_12db","synthetic_dev"]:
            handle.write(CURATED/(name+".jsonl"),f"manifests/{name}.jsonl")
        for phase in PHASES:
            for suite in ["balanced60","core76","full2776"]:
                path=RUNTIME/"comparisons"/f"{phase}_{suite}-summary.json"
                handle.write(path,f"metrics/{path.name}")
        if selected["stage"]=="pretrained":
            for path in (RUNTIME/"exports/pretrained_control").iterdir():
                if path.is_file():handle.write(path,f"models/pretrained/{path.name}")
        for phase in PHASES[1:]:
            for path in (RUNTIME/"exports"/phase).iterdir():
                if path.is_file():handle.write(path,f"models/{phase}/{path.name}")
            for name in ["best.pt","last.pt","run.json","history.jsonl"]:
                handle.write(runs[phase][0]/name,f"checkpoints/{phase}/{name}")
    with zipfile.ZipFile(temporary) as handle:
        if handle.testzip() is not None:raise RuntimeError("Model archive CRC failure")
    temporary.replace(archive)
    (RESULTS/(archive.name+".sha256")).write_text(sha(archive)+"  "+archive.name+"\n",encoding="utf-8")
    print(json.dumps({"report":str(RESULTS/"训练评测报告.md"),"archive":str(archive),"archive_bytes":archive.stat().st_size,
                      "development_candidate":selected["stage"],"training_steps_total":report["training_steps_total"]},ensure_ascii=False,indent=2))


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
