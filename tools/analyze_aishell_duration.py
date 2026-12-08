import os
import sys
import statistics

ROOT = r"D:\project_PLF\Robot\02_POC模型验证"
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import bench_stt as B
import common as C

root = os.path.join(ROOT, "datasets", "aishell1", "data_aishell")
full = B.load_manifest(root)
n = 1500
if n < len(full):
    step = len(full) / n
    items = [full[int(i * step)] for i in range(n)]
else:
    items = full

durs = []
for uid, path, ref in items:
    x, sr = C.read_wave(path)
    durs.append(len(x) / sr)

durs_sorted = sorted(durs)
def pct(p):
    return durs_sorted[min(len(durs_sorted) - 1, int(p * len(durs_sorted)))]

print("n", len(durs))
print("total_h", round(sum(durs) / 3600, 3))
print("min_s", round(durs_sorted[0], 2))
print("p50_s", round(pct(0.50), 2))
print("p90_s", round(pct(0.90), 2))
print("p95_s", round(pct(0.95), 2))
print("p99_s", round(pct(0.99), 2))
print("max_s", round(durs_sorted[-1], 2))
for L in (5, 10, 15, 20, 25, 30):
    hit = sum(1 for d in durs if d <= L)
    print(f"<= {L}s: {hit}/{len(durs)} = {hit/len(durs):.1%}")
