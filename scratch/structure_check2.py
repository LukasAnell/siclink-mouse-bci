"""Stage 2 structure check: can samples be matched across sessions from spikes alone?

Read-only. Three tests, all on one mouse (unit indices are consistent across its sessions):
  B. train (truth known): match 4-trial character means of session A to session B
     with cosine similarity and one-to-one assignment. Gives the accuracy to expect.
  A. test task 3 / task 2-like position check: is sample i of session A the same character
     as sample i of session B? (diagonal vs off-diagonal similarity)
  C. test task 1 (340 unseen characters x 20 trials): are the sessions' samples matchable,
     and in the same order? Compares matched similarity against the diagonal.
Run from the repo root:
    uv run python scratch/structure_check2.py --data "$DATA" [--mouse 1]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

BIN_MS = 50


def block_features(path, n_units, rate_hz, window_ms=250):
    """Mean spike count per (unit, bin) over the trials of each sample -> (n_samples, n_units*bins)."""
    with np.load(path, allow_pickle=False) as d:
        gp, tp = d["group_ptr"], d["trial_ptr"]
        spk, unit = d["spike_samples"], d["unit_index"]
        target = d["target"] if "target" in d.files else None
    n_samples, n_trials = len(gp) - 1, len(tp) - 1
    n_bins = window_ms // BIN_MS
    per_bin = rate_hz * BIN_MS / 1000
    trial_of_spike = np.repeat(np.arange(n_trials), np.diff(tp))
    sample_of_trial = np.repeat(np.arange(n_samples), np.diff(gp))
    b = np.minimum((spk / per_bin).astype(np.intp), n_bins - 1)
    feat = np.zeros((n_samples, n_units, n_bins), dtype=np.float64)
    np.add.at(feat, (sample_of_trial[trial_of_spike], unit, b), 1.0)
    feat /= np.maximum(np.diff(gp), 1)[:, None, None]
    return feat.reshape(n_samples, -1), target


def zscore(x):
    x = np.sqrt(x)
    x = x - x.mean(0)
    return x / (x.std(0) + 1e-6)


def sim(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a @ b.T


def report(name, S, truth=None):
    """S[i, j]: similarity of sample i (session A) to sample j (session B)."""
    n = len(S)
    diag = np.diag(S)
    off = (S.sum() - diag.sum()) / (n * n - n)
    sd = S[~np.eye(n, dtype=bool)].std()
    print(f"{name}: n={n}  mean diag sim {diag.mean():.4f}  mean off-diag {off:.4f}  "
          f"diag shift in off-diag sd units {(diag.mean() - off) / sd * np.sqrt(n):.1f} (z)")
    top1 = (S.argmax(1) == np.arange(n)).mean()
    r, c = linear_sum_assignment(-S)
    print(f"    positional top-1 {top1:.4f} (chance {1 / n:.4f}); "
          f"assignment keeps position for {(c == r).mean():.4f} of samples")
    if truth is not None:
        print(f"    assignment correct vs truth: {(truth[c] == truth[r]).mean():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mouse", type=int, default=1)
    args = ap.parse_args()
    root = Path(args.data)
    cat = json.loads((root / "catalog.json").read_text(encoding="utf-8"))
    rate = cat["sample_rate_hz"]
    nu = {e["mouse"]: e["n_units"] for e in cat["blocks"]}
    mouse = f"mice{args.mouse}"
    n_units = nu.get(mouse, nu.get(args.mouse))
    print("mouse", mouse, "units", n_units, "rate", rate)

    def feats(split, task, sess):
        rel = f"train/{mouse}/session{sess}.npz" if split == "train" else f"test/{task}/{mouse}/session{sess}.npz"
        return block_features(root / rel, n_units, rate)

    print("\n== B. train, truth known: match character means across sessions")
    fa, ta = feats("train", None, 1)
    for sb in (2, 3, 4):
        fb, tb = feats("train", None, sb)

        def per_char(f, t):
            order = np.argsort(t, kind="stable")
            f, t = f[order], t[order]
            chars = np.unique(t)
            m = np.stack([f[t == c].mean(0) for c in chars])
            return m, chars

        ma, ca = per_char(fa, ta)
        mb, cb = per_char(fb, tb)
        assert (ca == cb).all()
        S = sim(zscore(ma), zscore(mb))
        n = len(S)
        top1 = (S.argmax(1) == np.arange(n)).mean()
        r, c = linear_sum_assignment(-S)
        print(f"session1 vs session{sb}: 4-trial means, {n} characters: top-1 {top1:.4f}, "
              f"assignment accuracy {(c == r).mean():.4f} (chance {1 / n:.4f})")

    print("\n== A. test task 3 (1 trial, seen characters): is position i the same character across sessions?")
    f1, _ = feats("test", "task3", 1)
    for sb in (2, 3):
        fb, _ = feats("test", "task3", sb)
        report(f"task3 session1 vs session{sb}", sim(zscore(f1), zscore(fb)))

    print("\n== C. test task 1 (340 unseen characters x 20 trials)")
    g1, _ = feats("test", "task1", 1)
    for sb in (2, 3, 4):
        gb, _ = feats("test", "task1", sb)
        S = sim(zscore(g1), zscore(gb))
        report(f"task1 session1 vs session{sb} (position)", S)
        r, c = linear_sum_assignment(-S)
        print(f"    matched pairs: mean sim {S[r, c].mean():.4f}; row-max sim {S.max(1).mean():.4f}")

    print("\n== D. test task 2 (4 trials, seen characters), session5 vs train session 1 character means")
    h, _ = feats("test", "task2", 5)
    ma = np.stack([fa[ta == c].mean(0) for c in np.unique(ta)])
    S = sim(zscore(h), zscore(ma))
    r, c = linear_sum_assignment(-S)
    print(f"task2 session5 vs train session1: matched-pair mean sim {S[r, c].mean():.4f}; "
          f"row-max mean sim {S.max(1).mean():.4f}; mean sim {S.mean():.4f}")
    print("(compare with the train session1-vs-session2 matched-pair similarity: run B prints accuracy only,"
          " so read this line as a rough drift check)")


if __name__ == "__main__":
    main()
