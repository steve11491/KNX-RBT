# -*- coding: utf-8 -*-
"""公共工具（仅本项目脚本使用）。

运行约定：`.venv/Scripts/python.exe -I -X utf8 scripts/xxx.py`
  - -I 隔离模式不会把脚本目录加入 sys.path，所以这里手动加入（scripts/ 只放本项目自己的代码）；
  - 下载的模型/数据集属于不可信内容，一律只通过路径参数读取，不在其目录内执行解释器。
"""
import csv
import glob
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
CONFIGS = os.path.join(ROOT, "configs")
RESULTS = os.path.join(ROOT, "results")
DATASETS = os.path.join(ROOT, "datasets")

STT_DIR = os.path.join(MODELS, "stt", "sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16")
FUNASR = os.path.join(MODELS, "funasr")   # 阿里 FunASR 系列模型（Paraformer / SenseVoice），见 scripts/stt_models.py
KWS_DIRS = {
    "zh-en": os.path.join(MODELS, "kws", "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"),
    "wenet": os.path.join(MODELS, "kws", "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"),
}
KWS_TAIL_SEC = 0.66   # 官方示例要求：送完音频后补 0.66s 静音再 input_finished
STT_TAIL_SEC = 0.30   # 流式 Zipformer 需要尾垫才能把末尾几帧冲出来（否则文本尾部被截断）


def utf8_stdout():
    """Windows 控制台默认 GBK，打印 IPA/音素会抛 UnicodeEncodeError"""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def env_info():
    return {"cpu": platform.processor(), "logical_cores": os.cpu_count(),
            "python": platform.python_version(), "os": platform.platform()}


# ---------------- 音频 ----------------
def read_wave(path):
    """→ (float32 一维 [-1,1], 采样率)"""
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x[:, 0], sr


def resample_fft(x, sr_in, sr_out):
    """整段带限重采样（FFT 截断法，仅用于离线文件），返回 float32 一维数组"""
    if sr_in == sr_out:
        return x.astype(np.float32)
    n_in, n_out = len(x), int(round(len(x) * sr_out / sr_in))
    spec = np.fft.rfft(x.astype(np.float64))
    out = np.fft.irfft(spec[:n_out // 2 + 1], n=n_out) * (n_out / n_in)  # 保持幅度
    return out.astype(np.float32)


def rms_dbfs(x):
    r = float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0
    return 20 * np.log10(max(r, 1e-9))


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------- 文本 ----------------
_PUNCT = " \t\r\n,，。.、;；:：!！?？\"'“”‘’()（）[]【】<>《》-—…·"


def norm_text(s):
    """CER 用归一化：去空白与中英文标点，转小写"""
    t = "".join(c for c in s if c not in _PUNCT)
    return t.lower()


def edit_distance(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ---------------- KWS ----------------
_INITIALS = ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
             "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w")


def _split_initial_final(py):
    for i in _INITIALS:
        if py.startswith(i) and len(py) > len(i):
            return i, py[len(i):]
    return "", py


def pinyin_tokens(word, toks_set):
    """汉字词 → 模型 token 序列（带调声母+韵母，如 小诺 → x iǎo n uò）。无法对齐返回 None。"""
    from pypinyin import Style, pinyin
    for style in (Style.TONE, Style.TONE3, Style.NORMAL):
        seq = []
        for item in pinyin(word, style=style, heteronym=False):
            py = item[0]
            ini, fin = _split_initial_final(py)
            cands = [[py]] + [[ini, f] for f in (fin, fin.replace("ü", "u"), fin.replace("u", "ü"))]
            hit = next((c for c in cands if c[-1] and all(t in toks_set for t in c)), None)
            if hit is None:
                seq = None
                break
            seq += hit
        if seq:
            return seq
    return None


def write_keywords(path, words, tokens_file):
    """生成 sherpa-onnx 关键词文件（每行：'token 序列 @显示词'）。返回未能对齐的词表。"""
    toks = {l.split()[0] for l in open(tokens_file, encoding="utf-8") if l.strip()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines, bad = [], []
    for w in words:
        seq = pinyin_tokens(w, toks)
        (lines.append(" ".join(seq) + " @" + w) if seq else bad.append(w))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return bad


def make_kws(which="zh-en", quant="fp32", chunk=8, threads=1, threshold=0.25,
             keywords_file=None, score=1.0, epoch=None):
    """which: zh-en | wenet；quant: fp32 | int8（包内 decoder 无 int8 版，固定用 fp32）"""
    from sherpa_onnx import KeywordSpotter
    d = KWS_DIRS[which]
    ext = ".int8.onnx" if quant == "int8" else ".onnx"
    ep = f"*{epoch}" if epoch else "*"

    def pick(role):
        e = ext if role != "decoder" else ".onnx"
        m = sorted(glob.glob(os.path.join(d, f"{role}-{ep}-chunk-{chunk}-left-64{e}")))
        if not m:
            raise FileNotFoundError(f"KWS 模型文件缺失: {os.path.basename(d)} {role} chunk={chunk} quant={quant}")
        return m[0]

    return KeywordSpotter(
        encoder=pick("encoder"), decoder=pick("decoder"), joiner=pick("joiner"),
        tokens=os.path.join(d, "tokens.txt"), keywords_file=keywords_file,
        num_threads=threads, keywords_threshold=threshold, keywords_score=score)


def kws_decode(ks, samples, sr, tail_sec=KWS_TAIL_SEC, timing=None):
    """离线整段检测，返回去重后的命中关键词列表"""
    s = ks.create_stream()
    s.accept_waveform(sr, samples)
    s.accept_waveform(sr, np.zeros(int(tail_sec * sr), dtype=np.float32))
    s.input_finished()
    hits = []
    while ks.is_ready(s):
        t0 = time.perf_counter()
        ks.decode_stream(s)
        if timing is not None:
            timing.append(time.perf_counter() - t0)
        r = ks.get_result(s)
        if r and (not hits or hits[-1] != r):
            hits.append(r)
    return hits


# ---------------- STT ----------------
def make_stt(quant="int8", threads=2, variant=""):
    """流式 Zipformer small zh-en。variant: ''(默认 T=32) | '64' | '96'"""
    import sherpa_onnx
    d = os.path.join(STT_DIR, variant) if variant else STT_DIR
    ext = ".int8.onnx" if quant == "int8" else ".onnx"
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=os.path.join(d, "tokens.txt"),
        encoder=os.path.join(d, f"encoder-epoch-99-avg-1{ext}"),
        decoder=os.path.join(d, f"decoder-epoch-99-avg-1{ext}"),
        joiner=os.path.join(d, f"joiner-epoch-99-avg-1{ext}"),
        num_threads=threads)


def stt_decode(rec, samples, sr, chunk_sec=0.32, tail_sec=STT_TAIL_SEC, timing=None):
    """流式解码：按 chunk_sec 分块送入；timing 收集每次 decode 的耗时(秒)"""
    s = rec.create_stream()
    n = int(chunk_sec * sr)
    for i in range(0, len(samples), n):
        s.accept_waveform(sr, samples[i:i + n])
        while rec.is_ready(s):
            t0 = time.perf_counter()
            rec.decode_stream(s)
            if timing is not None:
                timing.append(time.perf_counter() - t0)
    s.accept_waveform(sr, np.zeros(int(tail_sec * sr), dtype=np.float32))
    s.input_finished()
    while rec.is_ready(s):
        t0 = time.perf_counter()
        rec.decode_stream(s)
        if timing is not None:
            timing.append(time.perf_counter() - t0)
    return rec.get_result(s)


# ---------------- TTS ----------------
def fix_espeak():
    """espeak-ng 的 C 库按本地代码页打开数据文件，venv 路径含中文时找不到 phontab 并直接崩溃
    （已对照验证：同路径 ASCII 化后正常）→ 把 espeak-ng-data 复制到纯 ASCII 临时目录。"""
    import espeakng_loader
    p = espeakng_loader.get_data_path()
    if all(ord(c) < 128 for c in p):
        return p
    dst = os.path.join(tempfile.gettempdir(), "espeak-ng-data")
    if not os.path.isdir(dst):
        shutil.copytree(p, dst)
    espeakng_loader.get_data_path = lambda: dst
    return dst


def make_kokoro(model="kokoro-v1.0.onnx", voices="voices-v1.0.bin", threads=1):
    """自建 ORT session 以控制线程数（kokoro-onnx 的 Kokoro() 不暴露该参数）"""
    fix_espeak()
    import onnxruntime as ort
    from kokoro_onnx import Kokoro
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(os.path.join(MODELS, "tts", model), sess_options=so,
                                providers=["CPUExecutionProvider"])
    return Kokoro.from_session(sess, os.path.join(MODELS, "tts", voices))


def _ascii_copy(src, tag):
    """espeak-ng 的 C 库处理不了含中文的路径 → 把目录复制到纯 ASCII 的临时目录"""
    dst = os.path.join(tempfile.gettempdir(), tag)
    if os.path.isdir(src) and not os.path.isdir(dst):
        shutil.copytree(src, dst)
    return dst if os.path.isdir(dst) else ""


def make_sherpa_tts(name, quant="fp32", threads=2):
    """sherpa-onnx OfflineTts（与 STT/KWS 同一运行时，可直接迁到 RK3588 的 C++/Android）。
    name: vits-melo-tts-zh_en | kokoro-multi-lang-v1_0
    中文前端为 jieba 分词 + 词典 + 拼音 token。
    注意：这里没有传入模型包自带的规则 fst（number-zh.fst / date.fst 等），默认配置下含数字的片段
    会被运行时当作词典外词跳过不读（日志为 "OOV word skipped"）；启用规则后的效果尚未验证。"""
    import sherpa_onnx
    d = os.path.join(MODELS, "tts", name)
    common_kw = dict(tokens=os.path.join(d, "tokens.txt"),
                     data_dir=_ascii_copy(os.path.join(d, "espeak-ng-data"), f"espeak-ng-data-{name}"),
                     dict_dir=os.path.join(d, "dict"))
    if name.startswith("vits-melo"):
        m = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=os.path.join(d, "model.int8.onnx" if quant == "int8" else "model.onnx"),
            lexicon=os.path.join(d, "lexicon.txt"), **common_kw)
    else:
        m = sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=os.path.join(d, "model.onnx"), voices=os.path.join(d, "voices.bin"),
            lexicon=os.path.join(d, "lexicon-zh.txt") + "," + os.path.join(d, "lexicon-us-en.txt"),
            lang="cmn", **common_kw)
    return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(vits=m if name.startswith("vits-melo") else sherpa_onnx.OfflineTtsVitsModelConfig(),
                                                kokoro=m if not name.startswith("vits-melo") else sherpa_onnx.OfflineTtsKokoroModelConfig(),
                                                num_threads=threads)))


def sherpa_tts_speak(tts, text, speaker_id=0, speed=1.0):
    """→ (float32 一维音频, 采样率)"""
    a = tts.generate(text, sid=speaker_id, speed=speed)
    return np.asarray(a.samples, dtype=np.float32), tts.sample_rate


ZH_VOICES = ["zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
             "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang"]


# ---------------- 结果落盘（增量、可断点续跑：后台任务可能被中断） ----------------
def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path):
    """逐行读 JSONL；被中断时最后一行可能不完整，自动跳过"""
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    out.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
    return out


def read_csv_rows(path, required=()):
    """读 CSV 为 list[dict]；跳过被中断造成的残缺行"""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r.get(k) for k in required)]


def hist_add(hist, value, width):
    """把一个样本计入直方图 dict{桶下标: 次数}"""
    b = str(int(value // width))
    hist[b] = hist.get(b, 0) + 1


def hist_pct(hist, q, width):
    """直方图分位数（桶内取中点，精度 = width）"""
    total = sum(hist.values())
    if not total:
        return float("nan")
    acc = 0
    for b in sorted(hist, key=int):
        acc += hist[b]
        if acc >= q * total:
            return (int(b) + 0.5) * width
    return float("nan")


def write_csv(path, rows, fields=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def load_lines(path):
    """读文本/词条配置：去空行与 # 注释；支持 'id\\t内容'，无 id 时以行内容为 id"""
    out = []
    for ln in open(path, encoding="utf-8"):
        ln = ln.rstrip("\n").rstrip("\r")
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        if "\t" in ln:
            i, t = ln.split("\t", 1)
            out.append((i.strip(), t.strip()))
        else:
            out.append((ln.strip(), ln.strip()))
    return out
