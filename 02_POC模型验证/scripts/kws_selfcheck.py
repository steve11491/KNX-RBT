# -*- coding: utf-8 -*-
"""KWS 自检：用 Kokoro 的中文音色合成「小诺小诺」及易混词，验证文本定义的关键词能被检出。

用法: .venv/Scripts/python.exe -I -X utf8 scripts/kws_selfcheck.py

局限: 合成语音干净、发音标准，只能证明拼音 token 序列与检测链路正确、给出灵敏度的量级；
      真实唤醒率/误唤醒率以 MobvoiHotwords（bench_kws.py）和自采老年语料为准。
可续跑: 合成音频缓存于 results/kws_selfcheck_wavs/，检测结果逐条写入 results/kws_selfcheck_partial.jsonl，
        中断后重跑会跳过已完成部分。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

WAKE = "小诺小诺"
SPEEDS = (0.8, 1.1)
THRESHOLDS = (0.15, 0.25, 0.4)
TEXTS = [  # (文本, 是否应命中唤醒词, 说明)
    (WAKE, True, "唤醒词"),
    ("嘿，小诺小诺。", True, "唤醒词（带语气前缀）"),
    (WAKE + "，帮我量个血压。", True, "唤醒词 + 指令"),
    ("小诺", False, "易混：半截唤醒词"),
    ("小诺诺", False, "易混：叠字"),
    ("小罗小罗", False, "易混：近音 luo"),
    ("小欧小欧", False, "易混：近音 ou"),
    ("你好小诺", False, "易混：含唤醒词片段"),
    ("今天天气怎么样", False, "普通负样本"),
]


def main():
    C.utf8_stdout()
    import soundfile as sf
    part = os.path.join(C.RESULTS, "kws_selfcheck_partial.jsonl")
    done = {(r["text"], r["voice"], r["speed"], r["threshold"]) for r in C.read_jsonl(part)}
    todo = [(t, v, s) for t, _, _ in TEXTS for v in C.ZH_VOICES for s in SPEEDS
            if any((t, v, s, thr) not in done for thr in THRESHOLDS)]
    print(f"待处理 {len(todo)} 个合成样本（已完成 {len(done) // len(THRESHOLDS)} 个）", flush=True)

    wav_dir = os.path.join(C.RESULTS, "kws_selfcheck_wavs")
    os.makedirs(wav_dir, exist_ok=True)
    kokoro = None
    if todo:
        kokoro = C.make_kokoro(threads=4)
        kokoro.create("预热", voice="zf_xiaoxiao", speed=1.0, lang="cmn")
    kw = os.path.join(C.CONFIGS, "kws_keywords_product.txt")
    spotters = {thr: C.make_kws(quant="fp32", chunk=8, threads=2, threshold=thr, keywords_file=kw)
                for thr in THRESHOLDS}

    for n, (text, voice, speed) in enumerate(todo, 1):
        wav = os.path.join(wav_dir, f"{text[:6]}_{voice}_{speed}.wav")
        if os.path.exists(wav):
            x, _ = C.read_wave(wav)
        else:
            audio, sr = kokoro.create(text, voice=voice, speed=speed, lang="cmn")
            x = C.resample_fft(audio, sr, 16000)
            sf.write(wav, x, 16000)
        for thr, ks in spotters.items():
            if (text, voice, speed, thr) in done:
                continue
            C.append_jsonl(part, {"text": text, "voice": voice, "speed": speed, "threshold": thr,
                                  "hits": C.kws_decode(ks, x, 16000)})
        print(f"  [{n}/{len(todo)}] {text} | {voice} speed={speed}", flush=True)

    recs = C.read_jsonl(part)
    summ = {}
    for r in recs:
        hit_wake = WAKE in r["hits"]
        s = summ.setdefault((r["text"], r["threshold"]), [0, 0, []])
        s[1] += 1
        s[0] += hit_wake
        if r["hits"] and not hit_wake:
            s[2].append(f"{r['voice']}/{r['speed']}:{r['hits']}")
    print("\n== KWS 自检结果（命中'小诺小诺'的合成样本数 / 总数）==")
    print(f"{'文本':<18s}{'说明':<24s}" + "".join(f"thr={t:<8}" for t in THRESHOLDS) + "期望")
    for text, should, note in TEXTS:
        cells = []
        for thr in THRESHOLDS:
            hit, tot, _ = summ.get((text, thr), [0, 0, []])
            cells.append(f"{hit:>3d}/{tot:<3d}   ")
        print(f"{text:<18s}{note:<24s}" + "".join(cells) + ("应命中" if should else "不应命中"))
    others = [(k, o) for k, (_, _, os_) in summ.items() for o in os_]
    print(f"\n误检为其他关键词的次数: {len(others)}")
    for (text, thr), o in others[:12]:
        print(f"  {text} thr={thr}: {o}")
    print(f"\n逐条结果: {part}")


if __name__ == "__main__":
    main()
