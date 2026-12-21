"""Sanity-check the official OCF scorer and time CPU against CUDA scoring.

Run from the repo root (see the command in the chat). The scorer comes from the
downloaded participant package, so pass the folder that contains its `src/`.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="folder containing the package's src/")
    parser.add_argument("--pictures", type=Path, required=True, help="official train/pictures.npz")
    parser.add_argument("--n", type=int, default=128, help="number of characters to score")
    args = parser.parse_args()

    sys.path.insert(0, str(args.package))
    from src.ocf.score import score

    with np.load(args.pictures, allow_pickle=False) as data:
        images = data["images"][: args.n]
    target = (images >= 128).astype(np.float32)  # binary reference, as the organizers do
    n = len(target)
    print(f"{n} characters from {args.pictures.name}, shape {images.shape}, dtype {images.dtype}")

    cases = {
        "identical (expect 100)": target,
        "all black (expect 0)": np.zeros_like(target),
        "shifted 1 px": np.roll(target, 1, axis=2),
        "shifted 3 px": np.roll(target, 3, axis=2),
        "blurred grey, sigma=1": np.stack([gaussian_filter(t, 1.0) for t in target]).clip(0, 1),
        "half-grey 0.5 * target": 0.5 * target,
        "WRONG character (neighbour's)": np.roll(target, 1, axis=0),
    }
    print(f"\n{'prediction':32s} {'mean OCF':>9s} {'min':>7s} {'max':>7s}")
    for name, prediction in cases.items():
        s = score(prediction.astype(np.float32), target)
        print(f"{name:32s} {s.mean():9.2f} {s.min():7.2f} {s.max():7.2f}")

    # Identical pairs return 100 immediately (ocf_native.py:score_image), so time a real case.
    timing_case = cases["blurred grey, sigma=1"].astype(np.float32)
    print("\nTiming (blurred grey vs target, no identical-input shortcut):")
    _, cpu_time = timed(lambda: score(timing_case, target))
    print(f"  cpu          : {cpu_time:7.2f} s for {n} images ({1000 * cpu_time / n:.1f} ms/image)")
    try:
        import torch

        have_cuda = torch.cuda.is_available()
    except ImportError:
        have_cuda = False
    if have_cuda:
        score(timing_case[:8], target[:8], device="cuda:0", batch_size=8)  # warm-up
        for batch_size in (16, 64):
            gpu_scores, cuda_time = timed(
                lambda: score(timing_case, target, device="cuda:0", batch_size=batch_size)
            )
            print(f"  cuda batch {batch_size:3d}: {cuda_time:7.2f} s ({1000 * cuda_time / n:.1f} ms/image)")
        cpu_scores = score(timing_case, target)
        print(f"  max |cpu - cuda| on the blurred case: {np.abs(cpu_scores - gpu_scores).max():.4f}")
    else:
        print("  cuda not available, skipped")


if __name__ == "__main__":
    main()
