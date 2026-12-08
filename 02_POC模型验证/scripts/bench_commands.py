# -*- coding: utf-8 -*-
"""短命令识别测试：用 TTS 合成产品命令词表 → 各 ASR 模型识别 → 精确匹配率。

用法:
  合成（较慢，只做一次，音频缓存于 results/tts_samples/commands/）:
    .venv/Scripts/python.exe -I -X utf8 scripts/bench_commands.py --synth
  识别:
    .venv/Scripts/python.exe -I -X utf8 scripts/bench_commands.py --models zipformer:fp32,pf_large_off:int8,sensevoice:int8
说明:
  TTS 合成语音干净、发音标准，**绝对数值偏乐观**；本测试用于比较各模型在 2–12 字短命令上的相对表现，
  并暴露"错在哪类词上"。真人（尤其老人）口令需自采后重测。
合成音色: sherpa 版 Kokoro 女声 sid45 / 男声 sid49（Apache-2.0）、MeloTTS 女声 sid0（MIT）。
可续跑: results/commands_<模型>_<量化>.jsonl
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import stt_models as M  # noqa: E402
from tts_norm import normalize_health  # noqa: E402

WAV_DIR = os.path.join(C.RESULTS, "tts_samples", "commands")
VOICES = ("k45", "k49", "m0")


def synthesize(threads):
    import soundfile as sf
    os.makedirs(WAV_DIR, exist_ok=True)
    phrases = [p for _, p in C.load_lines(os.path.join(C.CONFIGS, "command_phrases.txt"))]
    kokoro = C.make_sherpa_tts("kokoro-multi-lang-v1_0", "fp32", threads)
    melo = C.make_sherpa_tts("vits-melo-tts-zh_en", "fp32", threads)
    for i, text in enumerate(phrases):
        for v in VOICES:
            fn = os.path.join(WAV_DIR, f"{i:03d}_{v}.wav")
            if os.path.exists(fn):
                continue
            if v == "m0":
                audio, sr = C.sherpa_tts_speak(melo, text, 0, 1.0)
            else:
                audio, sr = C.sherpa_tts_speak(kokoro, text, int(v[1:]), 1.0)
            sf.write(fn, audio, sr)
        print(f"  已合成 {i + 1}/{len(phrases)}", flush=True)


def py(text):
    """无调拼音串：用于同音字容错的命令匹配（如 短剧/短句、停/听）"""
    from pypinyin import Style, pinyin
    return "".join(p[0] for p in pinyin(C.norm_text(text), style=Style.NORMAL))


def recognize(specs):
    phrases = [p for _, p in C.load_lines(os.path.join(C.CONFIGS, "command_phrases.txt"))]
    pyref = [py(p) for p in phrases]
    # 命令表里本来就同音的命令（如"测个血压/帮我量个血压"不同音，但可能有完全同音的两条）→ 拼音匹配无法区分
    dup = {i for i, r in enumerate(pyref) if pyref.count(r) > 1}
    if dup:
        print(f"注意：命令表中有 {len(dup)} 条与另一条完全同音，拼音级匹配对它们不公平: {[phrases[i] for i in dup]}")
    wavs = [(i, v, os.path.join(WAV_DIR, f"{i:03d}_{v}.wav")) for i in range(len(phrases)) for v in VOICES
            if os.path.exists(os.path.join(WAV_DIR, f"{i:03d}_{v}.wav"))]
    rows = []
    for spec in specs:
        model, _, quant = spec.partition(":")
        quant = quant or "fp32"
        part = os.path.join(C.RESULTS, f"commands_{model}_{quant}.jsonl")
        done = {(r["i"], r["voice"]) for r in C.read_jsonl(part)}
        todo = [w for w in wavs if (w[0], w[1]) not in done]
        if todo:
            rec = M.build(model, quant, 1)
            for i, v, path in todo:
                x, sr = C.read_wave(path)
                if sr != 16000:
                    x = C.resample_fft(x, sr, 16000)
                hyp = M.decode(model, rec, x, 16000)[0]
                C.append_jsonl(part, {"i": i, "voice": v, "phrase": phrases[i], "hyp": hyp,
                                      "ok": int(C.norm_text(phrases[i]) == C.norm_text(M.hyp_text(model, hyp)))})
        rs = C.read_jsonl(part)
        for r in rs:
            h = C.norm_text(r["hyp"])
            r["ok_py"] = int(h == C.norm_text(r["phrase"]) or py(h) == pyref[r["i"]])
        rows.append((model, quant, rs))

    def bucket(n):
        return "1–4字" if n <= 4 else "5–8字" if n <= 8 else "9字以上"

    kokoro = [r for r in rows[0][2] if r["voice"] in ("k45", "k49")] if rows else []
    print(f"\n== 短命令识别（{len(wavs) // len(VOICES)} 条命令 × {len(VOICES)} 个合成音色 = {len(wavs)} 条音频）==")
    print(f"{'模型':<16s}{'量化':<6s}{'逐字':>8s}{'拼音级':>9s}{'仅Kokoro音色·拼音级':>22s}{'MeloTTS音色·拼音级':>20s}")
    for model, quant, rs in rows:
        k = [r["ok_py"] for r in rs if r["voice"] in ("k45", "k49")]
        m = [r["ok_py"] for r in rs if r["voice"] == "m0"]
        print(f"{model:<16s}{quant:<6s}{sum(r['ok'] for r in rs) / len(rs):>8.1%}{sum(r['ok_py'] for r in rs) / len(rs):>9.1%}"
              f"{(sum(k) / len(k)) if k else 0:>22.1%}{(sum(m) / len(m)) if m else 0:>20.1%}")
    print(f"\n拼音级匹配率按命令长度:")
    print(f"{'模型':<16s}{'量化':<6s}" + "".join(f"{b:>10s}" for b in ("1–4字", "5–8字", "9字以上")))
    for model, quant, rs in rows:
        by = {}
        for r in rs:
            by.setdefault(bucket(len(r["phrase"])), []).append(r["ok_py"])
        print(f"{model:<16s}{quant:<6s}" + "".join(f"{sum(by[b]) / len(by[b]):>10.1%} (n={len(by[b])})" for b in ("1–4字", "5–8字", "9字以上") if by.get(b)))
    # 错误明细：拼音级仍不匹配的命令（真正的识别错误，而非同音字）
    fails = {}
    for model, quant, rs in rows:
        for r in rs:
            if not r["ok_py"]:
                fails.setdefault(r["phrase"], []).append((model, r["voice"], r["hyp"]))
    print(f"\n拼音级仍不匹配的命令（共 {len(fails)} 条）:")
    for ph, lst in sorted(fails.items(), key=lambda kv: -len(kv[1]))[:25]:
        models = sorted({m for m, _, _ in lst})
        ex = next((h for m, _, h in lst if m != "zipformer"), lst[0][2])
        print(f"  {ph:<14s} 错 {len(lst):2d} 次 | 出错模型: {','.join(models)} | 例: {ex!r}")


def main():
    C.utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--models", default="zipformer:fp32")
    ap.add_argument("--threads", type=int, default=4, help="合成线程数")
    a = ap.parse_args()
    if a.synth:
        synthesize(a.threads)
    recognize(a.models.split(","))


if __name__ == "__main__":
    main()
