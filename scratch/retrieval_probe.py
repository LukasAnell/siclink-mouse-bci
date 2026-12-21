"""Feasibility probe: can a seen character be identified from its spikes?

Uses only the training blocks (sessions 1 to 4, 4 trials per character), so it
needs no checkpoints and no diffusion. Two proxies:

  within  task 3 proxy. Per session, hold out 1 of each character's 4 trials
          (single trial), train on the other 3, identify the held-out trial.
  cross   task 2 proxy. Train on sessions 1-3 of a mouse, test on session 4
          using the average of its 4 trials per character (a new day).
          Milder than the real task 2 (session 5), but it does include drift.

Each is scored three ways: top-1, top-10, and top-1 after one-to-one matching
(Hungarian), which assumes each character appears exactly once in the test set
(true here by construction; assumed, not checked, for the real test sets).

Features: log1p of 50 ms spike counts (the baseline's `count_spikes`),
standardised per session using that session's own mean and std.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(data, mouse, count_spikes, load_blocks):
    """Return {session: (features, picture index)} for one mouse."""
    out = {}
    for block in load_blocks(data, split="train"):
        if block.mouse != mouse:
            continue
        x = np.log1p(count_spikes(block, bin_ms=50))
        x = (x - x.mean(0)) / (x.std(0) + 1e-3)
        out[block.session] = (x.astype(np.float32), np.asarray(block.targets))
    return dict(sorted(out.items()))


def centroid_scores(xtr, ytr, xte, n_classes):
    """Cosine similarity to each class mean."""
    means = np.zeros((n_classes, xtr.shape[1]), np.float32)
    np.add.at(means, ytr, xtr)
    means /= np.maximum(np.bincount(ytr, minlength=n_classes), 1)[:, None]
    means /= np.linalg.norm(means, axis=1, keepdims=True) + 1e-6
    xn = xte / (np.linalg.norm(xte, axis=1, keepdims=True) + 1e-6)
    return xn @ means.T


def softmax_scores(xtr, ytr, xte, n_classes, l2, steps, device, torch):
    """Linear softmax classifier (log-probabilities), full-batch Adam."""
    x = torch.from_numpy(xtr).to(device)
    y = torch.from_numpy(ytr).long().to(device)
    w = torch.zeros(x.shape[1], n_classes, device=device, requires_grad=True)
    b = torch.zeros(n_classes, device=device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(x @ w + b, y) + l2 * w.square().sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits = torch.from_numpy(xte).to(device) @ w + b
        return torch.log_softmax(logits, dim=1).cpu().numpy()


def metrics(scores, yte, linear_sum_assignment):
    order = np.argsort(-scores, axis=1)
    top1 = float((order[:, 0] == yte).mean())
    top10 = float((order[:, :10] == yte[:, None]).any(1).mean())
    # One-to-one matching over the characters present in the test set.
    cols = np.unique(yte)
    rows, picked = linear_sum_assignment(-scores[:, cols])
    matched = float((cols[picked] == yte[rows]).mean())
    return {"top1": top1, "top10": top10, "top1_matched": matched}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("scratch/retrieval_probe.json"))
    p.add_argument("--l2", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device")
    args = p.parse_args()

    sys.path.insert(0, str(args.package.resolve()))
    import torch
    from scipy.optimize import linear_sum_assignment
    from src.dataloader import load_blocks
    from src.spike_counts import count_spikes

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    results = {}

    def evaluate(tag, xtr, ytr, xte, yte, n_classes):
        res = {"centroid": metrics(centroid_scores(xtr, ytr, xte, n_classes), yte, linear_sum_assignment)}
        for l2 in args.l2:
            s = softmax_scores(xtr, ytr, xte, n_classes, l2, args.steps, device, torch)
            res[f"softmax_l2={l2:g}"] = metrics(s, yte, linear_sum_assignment)
        results[tag] = res
        print(f"\n{tag}  (train {len(xtr)}, test {len(xte)})", flush=True)
        for name, m in res.items():
            print(f"  {name:20s} top1 {m['top1']:.3f}  top10 {m['top10']:.3f}  matched {m['top1_matched']:.3f}", flush=True)

    for mouse in ("mice1", "mice2"):
        sessions = load(args.data, mouse, count_spikes, load_blocks)
        n_classes = int(max(y.max() for _, y in sessions.values())) + 1
        for name, (x, y) in sessions.items():
            counts = np.bincount(y, minlength=n_classes)
            if counts.min() != 4 or counts.max() != 4:
                print(f"{mouse}/{name}: trials per character are not all 4 ({counts.min()}..{counts.max()})")
            # One random trial per character is held out.
            perm = rng.permutation(len(y))
            _, first = np.unique(y[perm], return_index=True)
            test = np.zeros(len(y), bool)
            test[perm[first]] = True
            evaluate(f"within {mouse}/{name}", x[~test], y[~test], x[test], y[test], n_classes)

        names = list(sessions)
        train = names[:-1]
        xtr = np.concatenate([sessions[n][0] for n in train])
        ytr = np.concatenate([sessions[n][1] for n in train])
        x4, y4 = sessions[names[-1]]
        order = np.argsort(y4, kind="stable")
        x4, y4 = x4[order], y4[order]
        ids = np.unique(y4)
        avg = x4.reshape(len(ids), -1, x4.shape[1]).mean(1)  # 4 trials per character
        evaluate(f"cross {mouse} train {'+'.join(train)} -> {names[-1]} (4-trial mean)",
                 xtr, ytr, avg.astype(np.float32), ids, n_classes)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
