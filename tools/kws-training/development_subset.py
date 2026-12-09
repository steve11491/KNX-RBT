"""Fixed development subsets balanced by label and diversified by parent."""
from collections import defaultdict
import random

PRIORS = {"non_wake":0.5,"小诺小诺":0.25,"康伴康伴":0.25}


def select_development(rows,limit=60,seed=20261209):
    if limit < 3:
        raise ValueError("Development subset requires at least three examples")
    rng = random.Random(seed)
    buckets = defaultdict(lambda:defaultdict(list))
    for row in sorted(rows,key=lambda r:r["id"]):
        buckets[row["label"]][row["parent_id"]].append(row)
    if set(buckets) != set(PRIORS):
        raise ValueError("Development data requires both wake labels and negatives")
    targets = {label:max(1,int(limit*prior)) for label,prior in PRIORS.items()}
    while sum(targets.values()) > limit:
        label = max(targets,key=targets.get)
        targets[label] -= 1
    while sum(targets.values()) < limit:
        targets["non_wake"] += 1
    selected = []
    for label in PRIORS:
        parents = sorted(buckets[label])
        rng.shuffle(parents)
        for parent in parents:
            rng.shuffle(buckets[label][parent])
        pool = []
        while any(buckets[label][p] for p in parents):
            for parent in parents:
                if buckets[label][parent]:
                    pool.append(buckets[label][parent].pop())
                if len(pool) >= targets[label]:
                    break
            if len(pool) >= targets[label]:
                break
        selected.extend(pool)
    return sorted(selected,key=lambda r:r["id"])
