"""Validate and package the reference-cloned candidates after unprompted ASR."""
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

from generate_reference_batch import OUTPUT, SOURCES, digest, records_from, summarize, write_index


def main():
    import numpy as np
    import soundfile as sf
    from pypinyin import lazy_pinyin, Style

    output = OUTPUT.resolve()
    records = records_from(output / "manifest.jsonl")
    audio = sorted((output / "wav16k").glob("*.wav"))
    if len(records) != 80 or len(audio) != 80 or len({r["id"] for r in records}) != 80:
        raise RuntimeError("Expected 80 unique records and WAVs")
    asr = json.loads((output / "asr-review.json").read_text(encoding="utf-8-sig"))
    by_name = {Path(r["reference"]).name: r for r in asr}
    hashes = set()
    for record in records:
        path = output / record["wav16k"]
        info = sf.info(path)
        samples, sr = sf.read(path, dtype="float32")
        sha = digest(path)
        if (sr != 16000 or info.channels != 1 or info.subtype != "PCM_16"
                or not np.isfinite(samples).all() or not 0.4 <= info.duration <= 9
                or float(np.sqrt(np.mean(samples ** 2))) < 1e-4
                or sha != record["sha256_16k"] or sha in hashes):
            raise RuntimeError(f"Audio validation failed: {path}")
        hashes.add(sha)
        result = by_name[path.name]
        if result["prompted"] or result["source_sha256"] != sha:
            raise RuntimeError(f"ASR does not match the unprompted saved audio: {path}")
        transcript = result["transcript"]
        clean = "".join(c for c in transcript if "\u4e00" <= c <= "\u9fff")
        target = record["text"]
        if clean == target:
            review = "自动转写文字一致，待核听"
        elif clean and lazy_pinyin(clean, style=Style.NORMAL) == lazy_pinyin(target, style=Style.NORMAL):
            review = "自动转写近音一致，待核听"
        else:
            review = "自动转写有歧义，优先核听"
        record.update(asr_transcript=transcript, content_review=review,
                      audio_format_check="passed", quality_status="待人工核听")
    (output / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    summary = summarize(output, records)
    summary.update(audio_format_checks="passed", unique_waveform_hashes=len(hashes),
                   automatic_content_review=dict(Counter(r["content_review"] for r in records)))
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_index(output, records)
    priority = sum("优先核听" in r["content_review"] for r in records)
    sources = "\n".join(f"- `{name}`：20 条。" for name in SOURCES)
    readme = f"""# 新增参考音轨合成候选 · 80 条

生成器：Fun-CosyVoice3-0.5B-2512。生成日期：2026-12-09。

{sources}

每段参考生成“小诺小诺”“康伴康伴”各 10 条，合计每个唤醒词 40 条。语速为 0.8、0.9、1.0、1.1、1.2，每档两次随机采样。四段参考轨不代表已核实的四个独立说话人，随机采样也不代表新增真人。

80 条 16kHz 单声道 PCM16 WAV，总时长 {summary['total_audio_seconds']} 秒。24kHz 原始合成备份位于工程输出目录的 `original24k`，不重复打包。输入 M4A 文件保持原样。

两段“康伴”参考采用 zero-shot；两段“小诺”参考的自动转写尾部有歧义，采用不要求参考原文的 instruct2 音色克隆。原始自动转写和实际使用的条件均记录在 `generation-plan.json`、`manifest.jsonl`。

打开 `试听索引.html` 可按参考录音、目标词及核听优先级筛选。音频格式、非静音和去重检查通过；无关键词提示的 Whisper base 自动转写有 {priority} 条存在歧义，已标记优先核听。品牌词可能被写成同音字，转写结果不能独立证明生成语音对错。全部样本仍待人工核听。

合成候选用于训练扩充和开发测试。正式唤醒率验收应另用未参与训练和调参的真人录音；同一参考音色衍生样本应放入同一个数据划分，避免训练和测试泄漏。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    archive = output.parent / f"{output.name}_16k.zip"
    temporary = archive.with_suffix(".zip.part")
    extras = ["README.md", "试听索引.html", "manifest.jsonl", "generation-plan.json", "summary.json", "asr-review.json"]
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as handle:
        for file in audio + [output / name for name in extras]:
            handle.write(file, file.relative_to(output).as_posix())
    with zipfile.ZipFile(temporary) as handle:
        if handle.testzip() is not None or sum(n.startswith("wav16k/") and n.endswith(".wav") for n in handle.namelist()) != 80:
            raise RuntimeError("Archive validation failed")
    temporary.replace(archive)
    print(json.dumps({**summary, "archive": str(archive), "archive_bytes": archive.stat().st_size}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    main()
