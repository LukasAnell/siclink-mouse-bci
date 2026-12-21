"""Calibrate OCF: score input-free predictions (constant images) with the official scorer.

Also prints what is in pictures.npz. Read-only. Run from the repo root:
    uv run python scratch/constant_baselines.py --package "$PKG" --data "$DATA"
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True, help="folder containing the package's src/")
    ap.add_argument("--data", type=Path, required=True, help="folder that holds catalog.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(args.package))
    from src.ocf.score import score

    try:
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    print("scoring device:", device)

    with np.load(args.data / "train" / "pictures.npz", allow_pickle=False) as d:
        print("pictures.npz arrays:", {k: (d[k].shape, str(d[k].dtype)) for k in d.files})
        images = d["images"]
    n = len(images)
    print(f"{n} images; mean brightness {images.mean() / 255:.4f}; "
          f"fraction of pixels >= 128: {(images >= 128).mean():.4f}; "
          f"distinct grey levels: {len(np.unique(images))}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    test_idx, fit_idx = perm[: n // 10], perm[n // 10:]
    ref = (images[test_idx] >= 128).astype(np.float32)
    fit = images[fit_idx].astype(np.float32) / 255
    mean_img = fit.mean(0)
    m = len(ref)
    print(f"mean image fitted on {len(fit_idx)} characters, scored on {m} other ones\n")

    def run(name, pred):
        p = np.broadcast_to(pred.astype(np.float32), ref.shape).copy()
        s = score(p, ref, device=device, batch_size=64) if device != "cpu" else score(p, ref)
        print(f"{name:46s} mean OCF {s.mean():6.2f}")
        return s.mean()

    print("== constant predictions (no spikes used)")
    run("all black", np.zeros((64, 64)))
    run("mean image", mean_img)
    run("mean image / its max", mean_img / mean_img.max())
    for g in (0.5, 2.0, 3.0):
        run(f"mean image ^ {g} (rescaled to max 1)", (mean_img / mean_img.max()) ** g)
    for q in (50, 70, 80, 90):
        thr = np.percentile(mean_img, q)
        run(f"binary: mean image above its {q}th percentile", (mean_img > thr).astype(np.float32))
    run("all white", np.ones((64, 64)))

    print("\n== other characters as the prediction")
    shuffled = images[fit_idx[: m]].astype(np.float32) / 255
    s = score(shuffled, ref, device=device, batch_size=64) if device != "cpu" else score(shuffled, ref)
    print(f"{'a random different character':46s} mean OCF {s.mean():6.2f}  (min {s.min():.1f}, max {s.max():.1f})")

    print("\n== nearest wrong character (ceiling for 'right shape, wrong character') on 40 targets")
    pool = images[fit_idx[:600]].astype(np.float32) / 255
    best = []
    for t in ref[:40]:
        t_rep = np.broadcast_to(t, pool.shape).copy()
        sc = score(pool, t_rep, device=device, batch_size=64) if device != "cpu" else score(pool, t_rep)
        best.append(sc.max())
    print(f"best of 600 candidate characters, averaged over 40 targets: {np.mean(best):.2f}")


if __name__ == "__main__":
    main()
