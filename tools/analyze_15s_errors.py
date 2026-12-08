import csv
import os
import sys

ROOT = r"D:\project_PLF\Robot\02_POC模型验证"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import common as C

path = r"D:\project_PLF\Robot\tools\rk3588_asr\eval150\result_15s.tsv"
rows = []
with open(path, encoding="utf-8") as f:
    for x in csv.DictReader(f, delimiter="\t"):
        rows.append(x)

bad = []
for x in rows:
    ref = C.norm_text(x["ref"])
    hyp = C.norm_text(x["hyp"])
    d = C.edit_distance(ref, hyp)
    if d:
        bad.append((d, len(ref), x["uid"], ref, hyp, float(x["audio_s"])))
bad.sort(reverse=True)
print("error_rows", len(bad), "of", len(rows))
print("=== worst 15 ===")
for d, n, uid, ref, hyp, audio in bad[:15]:
    print(f"{uid} d={d}/{n} audio={audio:.1f}s")
    print(f"  REF {ref}")
    print(f"  HYP {hyp}")
print("=== by audio length ===")
for lo, hi in [(0,3),(3,5),(5,7),(7,20)]:
    sel=[b for b in bad if lo<=b[5]<hi]
    tot=[x for x in rows if lo<=float(x["audio_s"])<hi]
    print(f"{lo}-{hi}s: {len(sel)}/{len(tot)} rows have errors")
