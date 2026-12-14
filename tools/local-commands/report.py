"""Summarize the actual generated dataset, held-out results, and original file predictions."""
from collections import Counter
import argparse
from common import *


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset-root',type=Path,default=active_dataset_root())
    args=parser.parse_args()
    OUT=args.dataset_root.resolve()
    if (OUT/'policy.json').exists():
        from report_policy import generate_report
        generate_report(OUT)
        return
    data=json.loads((OUT/'dataset-summary.json').read_text(encoding='utf-8'))
    evaluation=json.loads((OUT/'model/evaluation.json').read_text(encoding='utf-8'))
    original_predictions=json.loads((OUT/'model/原始MP3分类.json').read_text(encoding='utf-8'))
    original_rows=[]
    correct=0
    for r in original_predictions:
        text=re.sub(r'\d+$','',Path(r['file']).stem)
        expected=classify_text(text)
        matched=expected==r['class_id']
        correct+=matched
        original_rows.append(f"| {Path(r['file']).name} | {CLASSES[expected][1]} | {CLASSES[r['class_id']][1]} | {r['confidence']:.3f} | {'正确' if matched else '错误/拒识'} |")
    counts={family:len(read_records(OUT/f'{family}.jsonl')) for family in ('design','clone')}
    checks={family:json.loads((OUT/f'{family}-verified.summary.json').read_text(encoding='utf-8')) for family in ('originals','design','clone')}
    dataset=read_records(OUT/'dataset.jsonl')
    class_rows=[]
    for cid,(key,action,_) in enumerate(CLASSES):
        c=Counter(r['split'] for r in dataset if r['class_id']==cid)
        class_rows.append(f"| {cid} | {action} | {c['train']:,} | {c['val']:,} | {c['test']:,} |")
    snr_rows=[]
    for snr in ('24','18','12','6','0'):
        m=evaluation['by_snr'][snr]
        snr_rows.append(f"| {snr} dB | {sum(m['class_support'][:6]):,} | {m['six_class_raw_accuracy']:.2%} | {m['command_accuracy_with_rejection']:.2%} |")
    clean=evaluation['test_clean']
    report=f'''# 六功能语音合成与分类训练 · 2026-12-11

已完成36条真人录音整理、{counts['design']}条目标音色合成、{counts['clone']}条真人参考克隆，
以及{data['total']:,}条按功能分类的训练/验证/测试样本。数据时长{data['hours']:.2f}小时。
独立保留的真人MP3原录音分类结果为 **{correct}/{len(original_predictions)}**。

## 类别与数据量

体脂/体脂率归为同一类；测量心电图、检测心率和原录音中的测量心率归为心电图类。
输入同类的不同说法输出同一个启动功能。另设非指令类别，推理返回该类时不输出启动操作。

| ID | 功能 | 训练 | 验证 | 测试 |
|---|---|---:|---:|---:|
{chr(10).join(class_rows)}

## 合成与质量核对

目标音色覆盖青年、中年、老年男女声，每个年龄×性别两种声音描述；发声方式含正常、慢速轻声、快速连读。
这些属性是生成请求的目标听感，尚未完成人工核听。
通过内容核对的父样本叠加0.8、1.0、1.2三档保音高变速。
每档保存干净语音和喧哗、市场、电视、白噪声、粉红噪声、风扇六场景的五档信噪比版本。
另含720条纯背景噪声。全部输出为16kHz单声道PCM16 WAV。

SenseVoice独立内容复核：原始录音{checks['originals']['passed']}/{checks['originals']['total']}、
目标音色{checks['design']['passed']}/{checks['design']['total']}、参考克隆{checks['clone']['passed']}/{checks['clone']['total']}自动通过。
有歧义的合成项未用于训练，原始真人录音保留用户文件名标签与转写歧义标记。
ASR核对使用文字或无调拼音及类别匹配，不能代替人工确认发音和音色。
所有含噪样本以保存后PCM核对SNR，最大误差 **{data['max_snr_error_db']:.4f} dB**。
场景素材来源、许可、文件哈希与裁剪位置可在清单中追溯；风扇、白噪声和粉红噪声为程序生成。
市场、喧哗和电视为工程已有的外国场景预览录音，不能当作中文本地场景验收集。

## 模型与独立测试

使用冻结的多语言Whisper base编码器，训练七输出分类头。
按干净、高SNR、全SNR三阶段训练，依据验证集宏平均召回选择第{evaluation['selected_epoch']}轮模型，
拒识阈值为{evaluation['threshold']:.2f}，仅用验证集确定。
训练真人为本地语音1、2；验证使用四组独立声音描述；本地语音3的12条MP3及其衍生音频只用于测试。
同一真人、同一声音描述的衍生项不跨划分；同一背景文件的训练、验证和测试时间区域不重叠。

真人测试组干净语音的三个变速版本共{clean['n']}条：普通分类正确率{clean['six_class_raw_accuracy']:.2%}，
加入拒识后的正确率{clean['command_accuracy_with_rejection']:.2%}。
下表每档含六种噪声场景、三档语速，均来自同一位留出真人的12条原录音。

| 信噪比 | 功能指令数 | 普通分类正确率 | 含拒识正确率 |
|---|---:|---:|---:|
{chr(10).join(snr_rows)}

纯噪声测试的误触率：{evaluation['test']['non_command_false_trigger_rate']:.2%}。
此数值仅针对本次留出的120条背景片段，未测长时间麦克风误触，也未独立测试真人闲聊拒识。
扩增条目相互相关，测试规模仍是一个真人和12段原录音；不代表不同年龄真人或实机产品验收结果。

## 原始MP3逐条分类

| 文件 | 预期功能 | 输出功能 | 模型分数 | 结果 |
|---|---|---|---:|---|
{chr(10).join(original_rows)}

## 交付与使用

- `试听索引.html`：筛选功能、年龄听感、性别听感、场景、SNR、语速和划分试听。
- `dataset/`：按训练/验证/测试、功能类别存放WAV。
- `labels.json`：标签、主要说法和兼容说法。
- `model/classifier.pt`：已训练分类头、归一化统计、阈值、类别和编码器哈希。
- `model/evaluation.json`、`test-predictions.csv`：完整分组指标、混淆矩阵和测试预测。
- `model/原始MP3分类.json`：上述12条MP3原文件的CPU推理结果。
- `model/真人36条分类.json`：三组原始录音的逐条推理结果；其中前两组已参与训练。
- `tools/local-commands/README.md`：环境、复现及推理命令。

推理还需要工程已有的Whisper `base.pt`，分类头不能独立运行。
这是最长8秒的离线短指令分类器；尚未接入实时VAD、安卓App或实际测量设备。
'''
    (OUT/'训练报告.md').write_text(report,encoding='utf-8')
    public=HERE/'results/20261211'
    public.mkdir(parents=True,exist_ok=True)
    (public/'训练报告.md').write_text(report,encoding='utf-8')
    write_json(OUT/'model/summary.json',dict(dataset_total=data['total'],hours=data['hours'],
        original_mp3_correct=correct,original_mp3_count=len(original_predictions),
        clean_augmented_accuracy=clean['command_accuracy_with_rejection'],
        test_command_accuracy=evaluation['test']['command_accuracy_with_rejection'],
        model_path=str(OUT/'model/classifier.pt')))
    write_json(OUT/'model/checksums.json',{p.name:sha(p) for p in (OUT/'model').iterdir() if p.is_file() and p.name!='checksums.json'})
    print(json.dumps(dict(original_mp3_correct=correct,original_mp3_count=len(original_predictions),report=str(OUT/'训练报告.md')),ensure_ascii=False))


if __name__=='__main__':
    main()
