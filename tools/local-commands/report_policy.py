"""Report the current no-0dB, designed-voice-primary experiment without rewriting history."""
from common import *


def generate_report(folder):
    summary=json.loads((folder/'dataset-summary.json').read_text(encoding='utf-8'))
    evaluation=json.loads((folder/'model/evaluation.json').read_text(encoding='utf-8'))
    predictions=json.loads((folder/'model/原始MP3分类.json').read_text(encoding='utf-8'))
    correct=0
    rows=[]
    for r in predictions:
        expected=classify_text(re.sub(r'\d+$','',Path(r['file']).stem))
        ok=expected==r['class_id']
        correct+=ok
        rows.append(f"| {Path(r['file']).name} | {CLASSES[expected][1]} | {CLASSES[r['class_id']][1]} | {'正确' if ok else '错误/拒识'} |")
    snr_rows=[]
    for key,metrics in sorted(evaluation['by_snr'].items(),key=lambda item:float(item[0]) if item[0]!='None' else 100):
        if key=='None':
            continue
        snr_rows.append(f"| {key}dB | {sum(metrics['class_support'][:6])} | {metrics['command_accuracy_with_rejection']:.2%} |")
    text=f'''# 修订版六功能分类训练 · 合成年龄为主、无0dB

当前训练集共 **{summary['total']:,}条**、{summary['hours']:.2f}小时。
已删除两批全部 **{summary['removed_zero_db']:,}条0dB**，并隔离 **{summary['quarantined_clones']:,}条非0dB真人参考克隆派生项**。
保留的是按声音描述直接生成的青年、壮年、老年音色，以及三份真实采集原录音的派生样本。
没有把真人参考克隆当作新的独立说话人。三种年龄、男女声、声音描述和父语音均有明确分组。

## 训练分布与隔离

- 功能指令的实际采样概率为合成年龄音色80%、真人20%，每个功能概率相同。
- 合成部分青年、壮年、老年各占1/3；每个年龄内均衡男女声、声音描述和父语音。
- 两个真人训练组均衡采样，真人3及其全部扩增仅用于固定测试。
- 非指令按合成语句80%、纯背景20%，背景按场景均衡。
- 不按扩增文件数量决定某个父语音的权重，各训练阶段分别重新归一采样权重。

训练/验证/测试数量：{summary['split']['train']:,} / {summary['split']['val']:,} / {summary['split']['test']:,}。
采样层次、概率和保留说话组见 `policy.json`，逐条训练概率见 `train-balanced.jsonl`。
同一声音描述或同一真人组不跨划分，原始录音未被删除或改写。

## 训练与测试结果

保留原多语言Whisper冻结编码器，从头重新训练七输出分类头。
依据验证集宏平均召回选择第{evaluation['selected_epoch']}轮，拒识阈值{evaluation['threshold']:.2f}仅由验证集选择。
固定真人MP3原录音识别 **{correct}/{len(predictions)}**；全部保留场景下的功能指令正确率 **{evaluation['test']['command_accuracy_with_rejection']:.2%}**。
干净语音的三个变速版本正确率 **{evaluation['test_clean']['command_accuracy_with_rejection']:.2%}**。
纯噪声误触率 **{evaluation['test']['non_command_false_trigger_rate']:.2%}**。

| SNR | 功能指令测试数 | 含拒识正确率 |
|---|---:|---:|
{chr(10).join(snr_rows)}

这是沿用的固定开发测试组，之前已查看过其结果，不能当作新一轮盲测。
测试真人仍只有一位、12段原录音，扩增条目相互相关。合成的年龄和性别为请求听感，尚未人工核听。
分组及采样均衡降低对少数声音的依赖，不能保证没有过拟合；正式验收还需新增未参与开发的真人与场地。

## 固定MP3逐条输出

| 文件 | 预期功能 | 输出功能 | 结果 |
|---|---|---|---|
{chr(10).join(rows)}

模型为 `model/classifier.pt`，推理还需要现有Whisper `base.pt` 和本目录代码。
`tools/local-commands/active-dataset.json` 指向当前训练集，默认训练、推理和报告会读取本批。
例如在项目根目录执行：
`& .\\tools\\qwen3-local\\.venv\\Scripts\\python.exe tools/local-commands/predict.py '音频/本地功能/人声/本地语音3'`。
'''
    if summary.get('removed_minus6_db'):
        text=text.replace('合成年龄为主、无0dB','合成年龄为主、SNR仅保留6至30dB')
        marker='保留的是按声音描述直接生成的青年、壮年、老年音色，以及三份真实采集原录音的派生样本。'
        text=text.replace(marker,f"另已移除 **{summary['removed_minus6_db']:,}条-6dB**，并合入最新批次保留的 **{summary['latest_synthetic_variants_added']:,}条合成人声噪声/距离变体**。\n当前仅保留6/12/18/24/30dB及干净语音、纯背景。\n\n"+marker)
        text=text.replace('这是沿用的固定开发测试组，之前已查看过其结果，不能当作新一轮盲测。','这是沿用的固定开发测试组，之前已查看过其结果，不能当作新一轮盲测。已排除低信噪比测试条件，不能与含-6dB的旧版总体正确率直接比较。')
    (folder/'训练报告.md').write_text(text,encoding='utf-8')
    write_json(folder/'model/summary.json',dict(dataset_total=summary['total'],removed_zero_db=summary['removed_zero_db'],
        excluded_clones=summary['quarantined_clones'],original_mp3_correct=correct,original_mp3_count=len(predictions),
        removed_minus6_db=summary.get('removed_minus6_db',0),latest_synthetic_variants_added=summary.get('latest_synthetic_variants_added',0),
        test_command_accuracy=evaluation['test']['command_accuracy_with_rejection'],model_path=str(folder/'model/classifier.pt')))
    write_json(folder/'model/checksums.json',{p.name:sha(p) for p in (folder/'model').iterdir() if p.is_file() and p.name!='checksums.json'})
    print(json.dumps(dict(report=str(folder/'训练报告.md'),original_mp3_correct=correct,original_mp3_count=len(predictions)),ensure_ascii=False),flush=True)
