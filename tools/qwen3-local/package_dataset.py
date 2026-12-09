"""Package the 80 KWS WAVs and their review metadata, excluding native backups."""
import json
from pathlib import Path
import sys
import zipfile

from generate_dataset import OUTPUT

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    output = OUTPUT.resolve()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    audio = sorted((output / "wav16k").glob("*.wav"))
    if summary["generated"] != 80 or len(audio) != 80:
        raise RuntimeError("The candidate set is not complete")
    readme = """# 多特征唤醒词合成候选 · 80 条

生成器：Qwen3-TTS-12Hz-1.7B-VoiceDesign。生成日期：2026-12-09。

- 小诺小诺 / 康伴康伴：各 40 条。
- 男声感 / 女声感：各 40 条。
- 老年感 / 中年感 / 年轻成人感：40 / 24 / 16 条。
- 自然呼叫 / 轻声慢读：各 40 条。
- 80 条 16kHz、单声道、PCM16 WAV，总时长约 131 秒。

打开 `试听索引.html`，可以按性别风格、年龄风格和自动核听优先级筛选试听。

声音属性来自生成描述，尚未人工验证；同一描述分组不代表已确认的同一说话人。全部样本仍标记待人工核听。自动转写中 52 条文字或无调拼音近音一致，28 条存在歧义。品牌词可能被转写成同音字或英文，这不直接判定生成语音错误。

`manifest.jsonl` 保留每条目标词、生成描述、随机种子、模型版本、文件哈希和核对结果；`asr-review.json` 是无关键词提示的 Whisper base 自动转写。

此压缩包仅包含 `wav16k` 中的 80 条测试音频和辅助文件。对应的 `original24k` 原始备份保留在工程输出目录，没有重复打包。清单中的 native_wav 字段指向这些备份。

这些合成候选用于训练扩充、开发和排查。正式的多人唤醒率验收需使用未参与训练和调参的真人录音。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    archive = output.parent / f"{output.name}_16k.zip"
    temporary = archive.with_suffix(".zip.part")
    extra_names = ["README.md", "试听索引.html", "manifest.jsonl", "generation-plan.json", "summary.json", "asr-review.json"]
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as handle:
        for file in audio + [output / name for name in extra_names]:
            handle.write(file, file.relative_to(output).as_posix())
    with zipfile.ZipFile(temporary) as handle:
        if handle.testzip() is not None or sum(name.startswith("wav16k/") and name.endswith(".wav") for name in handle.namelist()) != 80:
            raise RuntimeError("Archive validation failed")
    temporary.replace(archive)
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size, "wav_count": 80}, ensure_ascii=False))
