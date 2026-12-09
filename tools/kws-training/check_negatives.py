"""Audio QA and ASR triage, without assigning human-approved negative labels."""
from collections import Counter
import html
import json
from pathlib import Path
import sys
from urllib.parse import quote
import zipfile

from workflow import NEGATIVE, candidates, read_jsonl, sha, atomic_json


def main():
    import numpy as np
    import soundfile as sf
    from pypinyin import lazy_pinyin, Style
    records = read_jsonl(NEGATIVE / "manifest.jsonl")
    if len(records) != 180 or len({r["id"] for r in records}) != 180:
        raise RuntimeError("Negative generation is incomplete")
    asr = json.loads((NEGATIVE / "asr-review.json").read_text(encoding="utf-8"))
    by_name = {Path(r["reference"]).name: r for r in asr}
    if len(by_name) != 160:
        raise RuntimeError("Expected unprompted ASR for all 160 speech candidates")
    positives = {r["sha256"] for r in candidates() if r["kind"] == "positive"}
    hashes = set()
    targets = [lazy_pinyin(text, style=Style.NORMAL) for text in ["小诺小诺", "康伴康伴"]]
    def clean(text):
        return "".join(c for c in text if "\u4e00" <= c <= "\u9fff")
    for r in records:
        path = NEGATIVE / r["wav16k"]
        wave, sr = sf.read(path, dtype="float32")
        info = sf.info(path)
        digest = sha(path)
        if (sr != 16000 or info.channels != 1 or info.subtype != "PCM_16" or not np.isfinite(wave).all()
                or not 0.5 <= info.duration <= 14 or np.sqrt(np.mean(wave**2)) < 1e-5 or abs(wave).max() >= 0.999
                or digest != r["sha256_16k"] or digest in hashes or digest in positives):
            raise RuntimeError(f"Negative audio check failed: {r['id']}")
        hashes.add(digest)
        r["audio_format_check"] = "passed"
        result = by_name.get(path.name)
        if result:
            if result["prompted"] or result["source_sha256"] != digest:
                raise RuntimeError("ASR cache does not match the saved audio")
            transcript = clean(result["transcript"])
            syllables = lazy_pinyin(transcript, style=Style.NORMAL)
            detected = any(syllables[i:i+len(target)] == target for target in targets for i in range(len(syllables)))
            same = lazy_pinyin(transcript, style=Style.TONE3) == lazy_pinyin(r["text"], style=Style.TONE3)
            r.update(asr_transcript=result["transcript"], automatic_target_detected=detected,
                     automatic_content_review="转写疑似包含完整唤醒词，优先核听" if detected else "转写与拟定文本近音一致，待核听" if same else "转写有歧义，待核听")
        else:
            r["automatic_content_review"] = "背景未做自动语音判定，待核听确认无目标词"
    (NEGATIVE / "manifest.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records), encoding="utf-8")
    summary = {"generated": 180, "speech_candidates": 160, "background_candidates": 20,
               "negative_types": dict(Counter(r["negative_type"] for r in records)),
               "automatic_content_review": dict(Counter(r["automatic_content_review"] for r in records)),
               "asr_suspected_full_target": sum(r.get("automatic_target_detected",False) for r in records),
               "total_seconds": round(sum(r["duration_seconds"] for r in records),2),
               "unique_waveform_hashes": len(hashes), "audio_format_checks": "passed", "human_review_completed": False}
    atomic_json(NEGATIVE / "summary.json", summary)
    rows = []
    for r in records:
        rows.append(f"<tr><td>{r['id']}</td><td>{html.escape(r.get('text','纯背景'))}</td><td>{r['negative_type']}</td><td><audio controls preload='none' src='{quote(r['wav16k'],safe='/')}'></audio></td><td>{html.escape(r['automatic_content_review'])}</td></tr>")
    page = "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>负样本候选180条</title><style>body{font:15px system-ui;margin:25px}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}audio{width:260px}</style><h1>负样本候选 · 180 条</h1><p>全部待核听。正式通过/剔除请使用 <a href='http://127.0.0.1:7864'>人工核听页面</a>；这里仅提供试听。</p><table><tr><th>编号</th><th>拟定文本</th><th>类型</th><th>试听</th><th>自动复核</th></tr>" + "".join(rows) + "</table></html>"
    (NEGATIVE / "试听索引.html").write_text(page, encoding="utf-8")
    readme = """# 初批负样本候选：180 条

160 条 Qwen3-TTS VoiceDesign 语音：20 个音色描述各 8 条，单次呼叫 40 条、近音词 40 条、普通句子 80 条。另外 12 段现场背景素材摘录和 8 段高斯白噪声，每段 10 秒。全部统一 16kHz 单声道 PCM16。

目前所有文件都只是拟定的非唤醒候选，未人工通过。需要检查实际声音是否符合文本、是否意外出现完整目标词。近音词若与产品允许的口音变体难以区分，不应直接标为负样本；应搁置并明确发音接受规则。完整同音的品牌词不作为负样本。

当前规则只接受重复两次的完整“小诺小诺”“康伴康伴”。如果将来产品支持只叫一次，必须移除或重新标注单次呼叫的负样本。

无关键词提示的 Whisper base 自动转写只用于辅助核听，不能证明不存在目标词。自动转写疑似含完整目标词时已标记。背景摘录来自前一批六个 CC0 素材，来源与许可在 generation-plan / manifest 中关联，需人工排查语音内容；不是独立真实场景测试集。

打开 http://127.0.0.1:7864 实际试听，并勾选人工确认后通过或剔除。决定保存在 tools/kws-training/runtime/human-review.json；不会由自动脚本生成。

160 个基础正样本仍是独立的一批；这 180 条为新增负样本候选。训练时需要结合人工通过的父样本，使用清单中的 sampling_weight 做类别和父样本均衡，不能按 12,160 条正样本和 180 条负样本的原始数量直接随机采样。纯噪声片段只有 200 秒，不能用于证明长期误唤醒指标。
"""
    (NEGATIVE / "README.md").write_text(readme, encoding="utf-8")
    archive = NEGATIVE.parent / f"{NEGATIVE.name}_16k.zip"
    temporary = archive.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as handle:
        for r in records:
            handle.write(NEGATIVE/r["wav16k"], r["wav16k"])
        for name in ["README.md","试听索引.html","manifest.jsonl","summary.json","generation-plan.json","asr-review.json"]:
            handle.write(NEGATIVE/name, name)
    with zipfile.ZipFile(temporary) as handle:
        if handle.testzip() is not None or sum(n.endswith('.wav') for n in handle.namelist()) != 180:
            raise RuntimeError("Negative archive validation failed")
    temporary.replace(archive)
    print(json.dumps({**summary,"archive":str(archive)},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
