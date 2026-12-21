"""Stage 1 structure check: do sample IDs or ordering reveal which character a test sample is?

Read-only. Prints facts about the data; changes nothing.
Run from the repo root:
    uv run python scratch/structure_check.py --data "$DATA"
"""

import argparse
import re
from pathlib import Path

import numpy as np


def load(root, rel):
    return np.load(Path(root) / rel, allow_pickle=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder that holds catalog.json")
    args = ap.parse_args()
    root = args.data

    print("== train mice1/session1: ids and targets")
    tr = load(root, "train/mice1/session1.npz")
    ids, tgt = tr["sample_ids"], tr["target"]
    print("files:", tr.files)
    print("first ids:", list(ids[:8]))
    print("first targets:", tgt[:16].tolist())
    print("n samples:", len(ids), "unique targets:", len(np.unique(tgt)))
    counts = np.bincount(tgt)
    print("trials per target (value: how many targets):",
          dict(zip(*np.unique(counts[counts > 0], return_counts=True))))
    print("fraction of consecutive targets that do not decrease:",
          float((np.diff(tgt) >= 0).mean()))
    for name in ("mice1/session2", "mice2/session1"):
        other = load(root, f"train/{name}.npz")
        same_ids = len(other["sample_ids"]) == len(ids) and bool((other["sample_ids"] == ids).all())
        same_tgt = len(other["target"]) == len(tgt) and bool((other["target"] == tgt).all())
        print(f"train {name}: same ids as mice1/session1: {same_ids}; same target order: {same_tgt}")

    print("\n== test blocks: id format")
    for rel in ("test/task3/mice1/session1", "test/task3/mice1/session2", "test/task3/mice2/session1",
                "test/task2/mice1/session5", "test/task2/mice2/session5",
                "test/task1/mice1/session1"):
        d = load(root, rel + ".npz")
        sid = d["sample_ids"]
        print(f"{rel}: n={len(sid)} first={list(sid[:4])} last={list(sid[-2:])} files={d.files}")

    print("\n== do the numeric parts of the test ids line up across sessions and mice?")
    def nums(rel):
        sid = load(root, rel + ".npz")["sample_ids"]
        return [int(m.group(1)) if (m := re.search(r"(\d+)$", str(s))) else -1 for s in sid]

    base = nums("test/task3/mice1/session1")
    print("task3 mice1/session1 numeric parts: min", min(base), "max", max(base),
          "unique", len(set(base)))
    for rel in ("test/task3/mice1/session2", "test/task3/mice2/session1"):
        n = nums(rel)
        print(f"{rel}: same numeric parts as mice1/session1, in the same order: {n == base};"
              f" same set: {set(n) == set(base)}")
    n2a, n2b = nums("test/task2/mice1/session5"), nums("test/task2/mice2/session5")
    print("task2 mice1 vs mice2 numeric parts equal in order:", n2a == n2b)

    print("\n== trial counts per test sample (should be 20 / 4 / 1)")
    for rel in ("test/task1/mice1/session1", "test/task2/mice1/session5", "test/task3/mice1/session1"):
        d = load(root, rel + ".npz")
        per = np.diff(d["group_ptr"])
        print(f"{rel}: trials per sample {dict(zip(*np.unique(per, return_counts=True)))}")


if __name__ == "__main__":
    main()
