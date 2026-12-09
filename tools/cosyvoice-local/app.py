"""Local-only CosyVoice 3 interface and command-line smoke synthesis."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "tools/CosyVoice"
MODEL_DIR = Path(os.environ.get(
    "COSYVOICE_MODEL_DIR", str(CODE / "pretrained_models/Fun-CosyVoice3-0.5B")
)).expanduser().resolve()
RUNTIME = Path(__file__).resolve().parent / "runtime"
OUTPUT = ROOT / "raw音频/合成音频/CosyVoice3"
TEMP = RUNTIME / "temp"
TEMP.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TEMP)
os.environ["TMP"] = str(TEMP)
os.environ["GRADIO_TEMP_DIR"] = str(TEMP / "gradio")
os.environ["HF_HOME"] = str(RUNTIME / "huggingface")
os.environ["MPLCONFIGDIR"] = str(RUNTIME / "matplotlib")
os.environ["NUMBA_CACHE_DIR"] = str(RUNTIME / "numba")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path[:0] = [str(CODE), str(CODE / "third_party/Matcha-TTS")]

DIALECTS = {
    "普通话": None,
    "粤语": "广东话", "闽南话": "闽南话", "河南话": "河南话",
    "湖北话": "湖北话", "山东话": "山东话", "四川话": "四川话",
    "东北话": "东北话", "甘肃话": "甘肃话", "贵州话": "贵州话",
    "湖南话": "湖南话", "江西话": "江西话", "宁夏话": "宁夏话",
    "山西话": "山西话", "陕西话": "陕西话", "上海话": "上海话",
    "天津话": "天津话", "云南话": "云南话",
}
_model = None
_lock = threading.Lock()


def audio_sources():
    folder = ROOT / "raw音频/人声音频"
    return sorted(str(p) for p in folder.rglob("*")
                  if p.suffix.lower() in {".wav", ".m4a", ".mp3", ".flac"})


def prepare_reference(source):
    import imageio_ffmpeg
    import soundfile as sf
    source = Path(source).resolve()
    if not source.is_file():
        raise ValueError("请选择有效的参考录音文件。")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    ref = RUNTIME / "references" / f"{digest[:20]}_16k.wav"
    ref.parent.mkdir(parents=True, exist_ok=True)
    if not ref.exists():
        subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner",
            "-loglevel", "error", "-y", "-i", str(source),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(ref),
        ], check=True, capture_output=True)
    data, sr = sf.read(ref, dtype="float32")
    duration = len(data) / sr
    if not 0.5 <= duration <= 30:
        raise ValueError(f"参考录音为 {duration:.2f} 秒，请选择 0.5～30 秒的单人录音。")
    if float((data * data).mean()) < 1e-8:
        raise ValueError("参考录音接近静音，请更换录音。")
    return ref, digest, duration


def load_model():
    global _model
    import torch
    if _model is None:
        required = ["cosyvoice3.yaml", "llm.pt", "flow.pt", "hift.pt",
                    "campplus.onnx", "speech_tokenizer_v3.onnx",
                    "CosyVoice-BlankEN/model.safetensors"]
        missing = [name for name in required if not (MODEL_DIR / name).is_file()]
        if missing:
            raise RuntimeError(
                f"模型权重尚未就绪：{MODEL_DIR}。缺少：{', '.join(missing)}。"
                "请在外置硬盘准备好后下载权重，并设置 COSYVOICE_MODEL_DIR。"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("未检测到 CUDA，请检查独立环境中的 PyTorch 安装。")
        torch.set_num_threads(4)
        from cosyvoice.cli.cosyvoice import AutoModel
        print("Loading CosyVoice 3 on CUDA (FP16)...", flush=True)
        _model = AutoModel(model_dir=str(MODEL_DIR), fp16=True)
    return _model


def generate(reference, uploaded, texts, dialect, speed, seed, repeats, transcript=""):
    import numpy as np
    import soundfile as sf
    import torch
    from cosyvoice.utils.common import set_all_random_seed

    lines = [s.strip() for s in texts.splitlines() if s.strip()]
    if not lines or len(lines) > 20:
        raise ValueError("每行输入一条文本，一次生成 1～20 条。")
    if dialect not in DIALECTS:
        raise ValueError("请选择列表中的方言。")
    repeats = int(repeats)
    if not 1 <= repeats <= 10 or not 0.5 <= float(speed) <= 2:
        raise ValueError("重复次数应为 1～10，语速应为 0.5～2。")
    with _lock:
        ref, digest, duration = prepare_reference(uploaded or reference)
        model = load_model()
        folder = OUTPUT / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
        folder.mkdir(parents=True, exist_ok=False)
        manifest = folder / "manifest.jsonl"
        files, rows = [], []
        target_dialect = DIALECTS[dialect]
        instruction = "You are a helpful assistant. "
        if target_dialect:
            instruction += f"请用{target_dialect}表达。"
        instruction += "<|endofprompt|>"
        info_path = MODEL_DIR / "download-info.json"
        info = (json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists()
                else {"path": str(MODEL_DIR), "revision": "unrecorded"})
        for index, text in enumerate(lines):
            for repeat in range(repeats):
                sample_seed = int(seed) + index * repeats + repeat
                set_all_random_seed(sample_seed)
                start = time.perf_counter()
                if target_dialect is None and transcript.strip():
                    chunks = model.inference_zero_shot(
                        text, "You are a helpful assistant.<|endofprompt|>" + transcript.strip(),
                        str(ref), stream=False, speed=float(speed), text_frontend=False,
                    )
                    mode = "zero_shot"
                else:
                    chunks = model.inference_instruct2(
                        text, instruction, str(ref), stream=False,
                        speed=float(speed), text_frontend=False,
                    )
                    mode = "instruct2"
                with torch.inference_mode():
                    parts = [r["tts_speech"].detach().float().cpu() for r in chunks]
                if not parts:
                    raise RuntimeError(f"模型未输出音频：{text}")
                waveform = torch.cat(parts, dim=1)
                if not torch.isfinite(waveform).all() or waveform.square().mean() < 1e-10:
                    raise RuntimeError(f"模型输出异常或静音：{text}")
                stem = f"{index + 1:02d}_{repeat + 1:02d}_seed{sample_seed}"
                native = folder / f"{stem}_{model.sample_rate}hz.wav"
                kws = folder / f"{stem}_16000hz.wav"
                sf.write(native, waveform.squeeze(0).numpy(), model.sample_rate, subtype="PCM_16")
                from torchaudio.functional import resample
                speech16 = resample(waveform, model.sample_rate, 16000)
                sf.write(kws, speech16.squeeze(0).numpy(), 16000, subtype="PCM_16")
                record = {
                    "text": text, "dialect_requested": dialect, "quality_status": "待人工核听",
                    "synthetic": True, "mode": mode, "instruction": instruction,
                    "reference": str(Path(uploaded or reference).resolve()),
                    "reference_sha256": digest, "reference_duration": duration,
                    "reference_transcript": transcript.strip() if mode == "zero_shot" else None,
                    "seed": sample_seed, "speed": float(speed), "model": info,
                    "native_wav": str(native), "kws_wav": str(kws),
                    "duration": waveform.shape[1] / model.sample_rate,
                    "rms": float(np.sqrt(np.mean(speech16.numpy() ** 2))),
                    "elapsed_seconds": round(time.perf_counter() - start, 3),
                }
                with manifest.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                files.extend([str(native), str(kws)])
                rows.append(record)
                print(json.dumps(record, ensure_ascii=False), flush=True)
        files.append(str(manifest))
        return str(kws), files, f"已生成 {len(rows)} 条音频，保存在：{folder}\n方言和文字准确性待人工核听。"


def serve(port):
    import gradio as gr
    sources = audio_sources()
    default = next((p for p in sources if "普通话" in p), sources[0] if sources else None)
    with gr.Blocks(title="唤醒词语音合成", analytics_enabled=False) as demo:
        gr.Markdown("# 唤醒词语音合成\n选择参考录音，输入每行一条的唤醒词，生成可试听的 WAV。首次生成需要加载模型。")
        gr.Markdown(f"模型目录：`{MODEL_DIR}`。权重未准备好时可先选择录音、设置合成参数。")
        with gr.Row():
            reference = gr.Dropdown(sources, value=default, label="已有真人录音")
            uploaded = gr.Audio(type="filepath", sources=["upload"], label="或上传另一段参考录音")
        texts = gr.Textbox(value="小诺小诺。\n康伴康伴。", lines=4, label="合成文字（每行一条）")
        with gr.Row():
            dialect = gr.Dropdown(list(DIALECTS), value="普通话", label="发音类型")
            speed = gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="语速")
            repeats = gr.Slider(1, 10, value=1, step=1, label="每条生成次数")
            seed = gr.Number(value=42, precision=0, label="随机种子")
        transcript = gr.Textbox(label="参考录音原文（选填；普通话下填写准确原文可启用声音克隆）")
        reference_preview = gr.Audio(type="filepath", label="参考录音试听")
        reference.change(lambda path: str(prepare_reference(path)[0]) if path else None,
                         [reference], [reference_preview])
        button = gr.Button("生成音频", variant="primary")
        status = gr.Textbox(label="生成结果", interactive=False)
        preview = gr.Audio(type="filepath", label="试听最后一条（16kHz）")
        downloads = gr.File(file_count="multiple", label="音频和生成记录")
        button.click(generate, [reference, uploaded, texts, dialect, speed, seed, repeats, transcript],
                     [preview, downloads, status], concurrency_limit=1)
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=port, share=False,
        allowed_paths=[str(OUTPUT), str(RUNTIME / "references")], inbrowser=False,
    )


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reference")
    parser.add_argument("--dialect", choices=list(DIALECTS), default="普通话")
    parser.add_argument("--transcript", default="", help="参考录音的准确原文")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.smoke:
        source = args.reference or next((p for p in audio_sources() if "普通话" in p), None)
        if not source:
            raise SystemExit("未找到参考录音。")
        print(generate(source, None, "小诺小诺。\n康伴康伴。", args.dialect,
                       args.speed, args.seed, args.repeats, args.transcript)[2])
    else:
        serve(args.port)
