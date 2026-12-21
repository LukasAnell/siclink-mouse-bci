"""Probe: regress spikes -> low-dimensional image code (PCA), then retrieve or reconstruct.

Ridge regression only (closed form, CPU); a neural model comes later if this shows signal.
One mouse at a time, training blocks only (sessions 1 to 4, 4 trials per character).
Features as in scratch/retrieval_probe.py: log1p 50 ms counts, standardised per session.

  E1 within  (task 3 proxy)  hold out 1 of 4 trials per character in session 4; train on
             everything else of the mouse. Rank the 2,748 bank images by distance to the
             predicted code: top-1, top-10, and top-1 after one-to-one matching.
             Earlier linear softmax probe: top-1 0.2 to 1.1%.
  E2 cross   (task 2 proxy)  train on sessions 1-3, test on session 4 (4-trial mean).
             Earlier softmax probe: top-1 up to 7.6% (mice1).
  E3 unseen  (task 1 proxy)  hold out 10% of characters entirely (seed 42 over characters,
             not the harness split), train on the rest, score the held-out characters from
             their session-4 4-trial mean with the official OCF:
               'recon'  = PCA reconstruction of the predicted code (grey)
               'nn'     = the nearest TRAINING character to the predicted code
             The harness diffusion model scored about 13.7 local OCF (different split, so only
             roughly comparable); a constant image scores about 10.

Run from the repo root:
    uv run python scratch/regress_probe.py --package "$PKG" --data "$DATA" --mouse mice1
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(data, mouse, count_spikes, load_blocks):
    out = {}
    for block in load_blocks(data, split="train"):
        if block.mouse != mouse:
            continue
        x = np.log1p(count_spikes(block, bin_ms=50))
        x = (x - x.mean(0)) / (x.std(0) + 1e-3)
        out[block.session] = (x.astype(np.float64), np.asarray(block.targets))
    return dict(sorted(out.items()))


def ridge_fit(x, y, alpha):
    xm, ym = x.mean(0), y.mean(0)
    xc = x - xm
    a = xc.T @ xc + alpha * np.eye(x.shape[1])
    w = np.linalg.solve(a, xc.T @ (y - ym))
    return w, xm, ym


def ridge_predict(model, x):
    w, xm, ym = model
    return (x - xm) @ w + ym


def retrieval_metrics(pred, bank_codes, truth, linear_sum_assignment):
    """Rank bank images by Euclidean distance in code space."""
    d = (pred ** 2).sum(1)[:, None] - 2 * pred @ bank_codes.T + (bank_codes ** 2).sum(1)[None]
    order = np.argsort(d, axis=1)
    top1 = float((order[:, 0] == truth).mean())
    top10 = float((order[:, :10] == truth[:, None]).any(1).mean())
    cols = np.unique(truth)
    r, c = linear_sum_assignment(d[:, cols])
    return top1, top10, float((cols[c] == truth[r]).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--mouse", default="mice1")
    ap.add_argument("--k", type=int, nargs="+", default=[64, 256], help="PCA components to try")
    ap.add_argument("--alpha", type=float, nargs="+", default=[1e2, 1e3, 1e4])
    ap.add_argument("--out", type=Path, default=Path("scratch/regress_probe.json"))
    args = ap.parse_args()

    sys.path.insert(0, str(args.package.resolve()))
    from scipy.optimize import linear_sum_assignment
    from src.dataloader import load_blocks, load_images
    from src.ocf.score import score
    from src.spike_counts import count_spikes

    try:
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    def ocf(pred, ref):
        pred = np.clip(pred, 0, 1).astype(np.float32)
        return float(score(pred, ref, device=device, batch_size=64).mean()
                     if device != "cpu" else score(pred, ref).mean())

    images = load_images(args.data).astype(np.float64) / 255
    flat = images.reshape(len(images), -1)
    n_chars = len(flat)
    sessions = load(args.data, args.mouse, count_spikes, load_blocks)
    print(f"{args.mouse}: sessions {list(sessions)}; units x bins = {next(iter(sessions.values()))[0].shape[1]}")
    results = {}

    def codes_for(train_chars, k):
        """PCA fitted on the given characters' images."""
        mean = flat[train_chars].mean(0)
        _, _, vt = np.linalg.svd(flat[train_chars] - mean, full_matrices=False)
        return mean, vt[:k]

    def mean_per_char(x, y, chars):
        out = np.zeros((len(chars), x.shape[1]))
        for i, c in enumerate(chars):
            out[i] = x[y == c].mean(0)
        return out

    # ---- E1 within session 4 (single trial)
    names = list(sessions)
    x4, y4 = sessions[names[-1]]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y4))
    _, first = np.unique(y4[perm], return_index=True)
    held = np.zeros(len(y4), bool)
    held[perm[first]] = True
    xtr = np.concatenate([sessions[n][0] for n in names[:-1]] + [x4[~held]])
    ytr = np.concatenate([sessions[n][1] for n in names[:-1]] + [y4[~held]])
    print(f"\n== E1 within session {names[-1]}, single trial: train {len(xtr)}, test {held.sum()}")
    for k in args.k:
        mean, comps = codes_for(np.arange(n_chars), k)
        bank = (flat - mean) @ comps.T
        for a in args.alpha:
            model = ridge_fit(xtr, bank[ytr], a)
            t1, t10, tm = retrieval_metrics(ridge_predict(model, x4[held]), bank, y4[held], linear_sum_assignment)
            print(f"  k={k:4d} alpha={a:8g}  top1 {t1:.3f}  top10 {t10:.3f}  matched {tm:.3f}")
            results[f"E1_k{k}_a{a:g}"] = [t1, t10, tm]

    # ---- E2 cross session (4-trial mean)
    xtr = np.concatenate([sessions[n][0] for n in names[:-1]])
    ytr = np.concatenate([sessions[n][1] for n in names[:-1]])
    chars = np.arange(n_chars)
    xte = mean_per_char(x4, y4, chars)
    print(f"\n== E2 cross: train sessions {names[:-1]} -> {names[-1]} (4-trial mean), test {len(chars)}")
    for k in args.k:
        mean, comps = codes_for(chars, k)
        bank = (flat - mean) @ comps.T
        for a in args.alpha:
            model = ridge_fit(xtr, bank[ytr], a)
            t1, t10, tm = retrieval_metrics(ridge_predict(model, xte), bank, chars, linear_sum_assignment)
            print(f"  k={k:4d} alpha={a:8g}  top1 {t1:.3f}  top10 {t10:.3f}  matched {tm:.3f}")
            results[f"E2_k{k}_a{a:g}"] = [t1, t10, tm]

    # ---- E3 unseen characters
    rng = np.random.default_rng(42)
    order = rng.permutation(n_chars)
    test_chars, train_chars = np.sort(order[: n_chars // 10]), order[n_chars // 10:]
    is_train = np.zeros(n_chars, bool)
    is_train[train_chars] = True
    xtr = np.concatenate([sessions[n][0][is_train[sessions[n][1]]] for n in names])
    ytr = np.concatenate([sessions[n][1][is_train[sessions[n][1]]] for n in names])
    xte = mean_per_char(x4, y4, test_chars)
    ref = (images[test_chars] >= 128 / 255).astype(np.float32)
    print(f"\n== E3 unseen: train {len(xtr)} trials of {len(train_chars)} characters; "
          f"test {len(test_chars)} unseen characters (session-4 4-trial mean)")
    for k in args.k:
        mean, comps = codes_for(train_chars, k)
        bank = (flat - mean) @ comps.T
        for a in args.alpha:
            model = ridge_fit(xtr, bank[ytr], a)
            pred = ridge_predict(model, xte)
            recon = (pred @ comps + mean).reshape(-1, 64, 64)
            d = (pred ** 2).sum(1)[:, None] - 2 * pred @ bank[train_chars].T + (bank[train_chars] ** 2).sum(1)[None]
            nn = images[train_chars[d.argmin(1)]]
            s_recon, s_nn = ocf(recon, ref), ocf(nn, ref)
            print(f"  k={k:4d} alpha={a:8g}  OCF recon {s_recon:6.2f}  OCF nearest training character {s_nn:6.2f}")
            results[f"E3_k{k}_a{a:g}"] = [s_recon, s_nn]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
