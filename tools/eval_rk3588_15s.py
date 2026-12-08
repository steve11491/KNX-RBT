import csv
import os
import statistics
import sys

ROOT = r"D:\project_PLF\Robot\02_POC模型验证"
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import common as C

path = r"D:\project_PLF\Robot\tools\rk3588_asr\eval150\result_15s.tsv"
rows = []
with open(path, encoding="utf-8") as f:
    r = csv.DictReader(f, delimiter="\t")
    for x in r:
        rows.append(x)

errs = 0
refs = 0
total_ms = 0.0
total_audio = 0.0
dts = []
for x in rows:
    ref = C.norm_text(x["ref"])
    hyp = C.norm_text(x["hyp"])
    errs += C.edit_distance(ref, hyp)
    refs += len(ref)
    dt = float(x["decode_ms"])
    audio = float(x["audio_s"])
    total_ms += dt
    total_audio += audio
    if dt > 0:
        dts.append(dt)

sd = sorted(dts)
def pct(p):
    return sd[min(len(sd) - 1, int(p * len(sd)))]

print("n", len(rows))
print("ref_chars", refs)
print("errors", errs)
print("cer", round(errs / refs, 4) if refs else None)
print("accuracy", round(1 - errs / refs, 4) if refs else None)
print("total_audio_s", round(total_audio, 3))
print("total_decode_s", round(total_ms / 1000, 3))
print("rtf", round(total_ms / 1000 / total_audio, 4) if total_audio else None)
print("avg_decode_ms", round(statistics.mean(dts), 2) if dts else None)
print("p50_decode_ms", round(pct(0.50), 2) if dts else None)
print("p95_decode_ms", round(pct(0.95), 2) if dts else None)
print("min_decode_ms", round(sd[0], 2) if dts else None)
print("max_decode_ms", round(sd[-1], 2) if dts else None)
print("empty_hyp", sum(1 for x in rows if not C.norm_text(x["hyp"])))
print("error_rows", sum(1 for x in rows if x["hyp"] == "ERROR"))
