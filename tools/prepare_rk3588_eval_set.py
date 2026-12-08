import json
import os
import shutil
import sys

ROOT = r"D:\project_PLF\Robot\02_POC模型验证"
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import bench_stt as B
import common as C

OUT = r"D:\project_PLF\Robot\tools\rk3588_asr\eval150"
N = 150

root = os.path.join(ROOT, "datasets", "aishell1", "data_aishell")
full = B.load_manifest(root)
step1500 = len(full) / 1500
subset1500 = [full[int(i * step1500)] for i in range(1500)]
step150 = len(subset1500) / N
selected = [subset1500[int(i * step150)] for i in range(N)]

wav_dir = os.path.join(OUT, "wav")
os.makedirs(wav_dir, exist_ok=True)
manifest = []
durs = []
for uid, src, ref in selected:
    dst = os.path.join(wav_dir, os.path.basename(src))
    shutil.copy2(src, dst)
    x, sr = C.read_wave(src)
    d = len(x) / sr
    durs.append(d)
    manifest.append({
        "uid": uid,
        "ref": ref,
        "duration_s": round(d, 3),
        "device_path": "/sdcard/Download/rk3588_asr/eval150/wav/" + os.path.basename(src),
    })

with open(os.path.join(OUT, "manifest.jsonl"), "w", encoding="utf-8") as f:
    for r in manifest:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

sd = sorted(durs)
def pct(p):
    return sd[min(len(sd) - 1, int(p * len(sd)))]

print("n", len(manifest))
print("total_h", round(sum(durs) / 3600, 3))
print("min_s", round(sd[0], 2))
print("p50_s", round(pct(0.50), 2))
print("p95_s", round(pct(0.95), 2))
print("max_s", round(sd[-1], 2))
for L in (5, 10, 15, 20):
    hit = sum(1 for d in durs if d <= L)
    print(f"<= {L}s: {hit}/{len(durs)} = {hit / len(durs):.1%}")
print("out", OUT)
