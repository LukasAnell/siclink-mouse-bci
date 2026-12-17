"""Local validation harness: score trained checkpoints with the official OCF.

Each checkpoint is scored on the characters its model never trained on (the
10% split by `example/train.py:make_loaders`, seed 42). The split is rebuilt by
importing the package's own `make_loaders`, so it matches training exactly.

The unlicensed participant package is not part of this repo: pass the folder
that contains its `src/` and `example/` with --package.

Modes:
  check  recompute the EMA validation loss and compare it with train.log
         (confirms the split and the checkpoint are reproduced)
  score  sample images for the held-out characters and report the mean OCF
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


def group_name(mouse, session):
    return f"{mouse}/{session or 'across_sessions'}"


def last_logged_losses(log_path):
    """Return {group name: final validation loss} parsed from a train.log."""
    losses, current = {}, None
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        started = re.match(r"Training (\S+): ", line)
        if started:
            current = started.group(1)
        loss = re.search(r"validation loss=([0-9.]+)", line)
        if loss and current:
            losses[current] = float(loss.group(1))
    return losses


def apply_post(images, spec):
    """Apply one post-processing step to float images in [0, 1], shape (n, 64, 64).

    spec is `none`, `thr:T` (binarize at T), `blur:S` (Gaussian, sigma S pixels)
    or `stretch:K` (contrast around 0.5, clipped). Steps chain with `+`, in order,
    e.g. `blur:1+thr:0.5`.
    """
    from scipy.ndimage import gaussian_filter

    out = images
    for step in spec.split("+"):
        name, _, value = step.partition(":")
        if name == "none":
            continue
        if name == "thr":
            out = (out >= float(value)).astype(np.float32)
        elif name == "blur":
            out = gaussian_filter(out, sigma=(0, float(value), float(value)))
        elif name == "stretch":
            out = np.clip((out - 0.5) * float(value) + 0.5, 0, 1)
        else:
            raise ValueError(f"unknown post-processing step: {step!r}")
    return out.astype(np.float32)


def build_groups(args):
    """Rebuild the training groups exactly as `example/train.py:train_models` does."""
    from src.dataloader import load_blocks
    from src.spike_counts import count_spikes

    groups = defaultdict(list)
    for block in load_blocks(args.data, split="train"):
        counts = count_spikes(block, bin_ms=50)
        groups[block.mouse, block.session].append((counts, block.targets))
        groups[block.mouse, None].append((counts, block.targets))
    return groups


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=("check", "score"))
    parser.add_argument(
        "--package",
        type=Path,
        required=True,
        help="folder containing the package's src/ and example/",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="full dataset folder (holds catalog.json)",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        required=True,
        help="run folder, e.g. data/runs/baseline_v0",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        metavar="MOUSE/SESSION",
        help="only these groups; use MOUSE/across_sessions for the task 2 models",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="score only the first N held-out samples per group (quick test)",
    )
    parser.add_argument(
        "--seed", type=int, default=1234, help="sampling seed (score mode)"
    )
    parser.add_argument(
        "--post",
        nargs="+",
        default=["none"],
        metavar="SPEC",
        help="post-processing variants to score on the same samples (score mode): "
        "none, thr:T, blur:S, stretch:K, chained with + (e.g. blur:1+thr:0.5)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", help="override device selection, e.g. cpu")
    parser.add_argument(
        "--out", type=Path, help="write the results as JSON here (score mode)"
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.package.resolve()))
    import torch
    from example import checkpoint_path, select_device
    from example.model import diffusion_scheduler, sample_images
    from example.predict import load_model
    from example.train import load_training_images, make_loaders, validate
    from src.ocf.score import score
    from src.spike_counts import SpikeCountDataset

    device = select_device(args.device)
    print(f"Device: {device}", flush=True)
    # Same single picture bank on the device that training used.
    images = load_training_images(args.data).to(device)
    pictures = (
        images[:, 0].cpu().numpy()
    )  # (n_pictures, 64, 64) uint8, for the binary targets
    scheduler = diffusion_scheduler()
    groups = build_groups(args)

    wanted = None
    if args.groups:
        wanted = set()
        for name in args.groups:
            mouse, _, session = name.partition("/")
            wanted.add((mouse, None if session == "across_sessions" else session))
        unknown = wanted - groups.keys()
        if unknown:
            parser.error(f"unknown groups: {sorted(map(str, unknown))}")

    logged = {}
    if args.mode == "check":
        log_path = args.checkpoints / "train.log"
        if log_path.exists():
            logged = last_logged_losses(log_path)
        else:
            print(f"No train.log in {args.checkpoints}; printing losses only.")

    results = {}
    for (mouse, session), rows in sorted(
        groups.items(), key=lambda item: group_name(*item[0])
    ):
        if wanted is not None and (mouse, session) not in wanted:
            continue
        name = group_name(mouse, session)
        counts, labels = zip(*rows)
        dataset = SpikeCountDataset(
            np.concatenate(counts), np.concatenate(labels), images
        )
        _, validation_loader = make_loaders(dataset, args.batch_size)
        model, inputs = load_model(
            checkpoint_path(args.checkpoints, mouse, session), device
        )
        if inputs != dataset.n_features:
            raise ValueError(
                f"{name}: checkpoint expects {inputs} inputs, data has {dataset.n_features}."
            )
        indices = np.asarray(validation_loader.dataset.indices)

        if args.mode == "check":
            loss = validate(model, scheduler, validation_loader, device, images)
            line = f"{name:24s} n_val={len(indices):5d}  recomputed={loss:.6f}"
            if name in logged:
                line += f"  logged={logged[name]:.6f}  diff={loss - logged[name]:+.2e}"
            print(line, flush=True)
            continue

        if args.limit:
            indices = indices[: args.limit]
        spikes = dataset.counts[indices]
        target = (pictures[dataset.targets[indices].numpy()] >= 128).astype(
            np.float32
        )  # binary, as the organizers do
        generator = torch.Generator(device=device).manual_seed(args.seed)
        started = time.perf_counter()
        predictions = []
        for start in range(0, len(indices), args.batch_size):
            batch = sample_images(
                model,
                scheduler,
                spikes[start : start + args.batch_size].to(device),
                generator,
            )
            # Round to 8 bits like `src/submission.py:save_images`, so the score matches a real submission.
            predictions.append(
                batch[:, 0].float().clamp(0, 1).mul(255).round().div(255).cpu().numpy()
            )
        sample_time = time.perf_counter() - started
        predictions = np.concatenate(predictions)
        # Every variant scores the same sampled images, so differences are due
        # to the post-processing alone. The first spec is the headline result.
        per_spec = {}
        for spec in args.post:
            processed = apply_post(predictions, spec)
            # Re-round to 8 bits: a real submission is saved as uint8 PNG.
            processed = np.round(np.clip(processed, 0, 1) * 255) / 255
            scores = score(
                processed.astype(np.float32),
                target,
                device=str(device),
                batch_size=args.batch_size,
            )
            per_spec[spec] = {
                "n": int(len(scores)),
                "mean": float(scores.mean()),
                "std": float(scores.std()),
            }
            print(
                f"{name:24s} n={len(scores):5d}  OCF mean={scores.mean():7.3f}  std={scores.std():6.3f}"
                f"  post={spec}  (sampling {sample_time:5.1f} s)",
                flush=True,
            )
        results[name] = dict(per_spec[args.post[0]])
        if len(args.post) > 1:
            results[name]["post"] = per_spec

    if args.mode == "score" and results:
        per_session = [
            r for k, r in results.items() if not k.endswith("across_sessions")
        ]
        if per_session:
            print(f"\nMean over {len(per_session)} per-session groups:")
            for spec in args.post:
                values = [
                    r["post"][spec]["mean"] if "post" in r else r["mean"]
                    for r in per_session
                ]
                print(f"  post={spec:24s} {np.mean(values):.3f}")
        if args.out:
            payload = {
                "checkpoints": str(args.checkpoints),
                "seed": args.seed,
                "limit": args.limit,
                "groups": results,
            }
            args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
