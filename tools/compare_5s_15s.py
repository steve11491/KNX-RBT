import csv
import os
import sys

ROOT = r"D:\project_PLF\Robot\02_POC模型验证"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import common as C


def load(path):
    with open(path, encoding="utf-8") as f:
        return {x["uid"]: x for x in csv.DictReader(f, delimiter="\t")}


def cer(rows):
    err = ref = 0
    for x in rows:
        r = C.norm_text(x["ref"])
        h = C.norm_text(x["hyp"])
        err += C.edit_distance(r, h)
        ref += len(r)
    return err, ref, err / ref if ref else 0


r15 = load(r"D:\project_PLF\Robot\tools\rk3588_asr\eval150\result_15s.tsv")
r5 = load(r"D:\project_PLF\Robot\tools\rk3588_asr\eval5s\result.tsv")
common_uids = sorted(set(r15) & set(r5))
print("5s subset uids", len(common_uids))
e, n, c = cer([r15[u] for u in common_uids])
print(f"15s model on 86-short subset: CER {c:.4f} ({e}/{n})")
e, n, c = cer([r5[u] for u in common_uids])
print(f" 5s model on 86-short subset: CER {c:.4f} ({e}/{n})")

long_uids = sorted(set(r15) - set(r5))
e, n, c = cer([r15[u] for u in long_uids])
print(f"15s model on remaining {len(long_uids)}: CER {c:.4f} ({e}/{n})")
