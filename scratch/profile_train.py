"""Time training steps of the official DDPM with and without speed-ups.

Uses mice1/session1 (9,892 training samples) and the package's own model and
loss. Each variant runs a few warm-up steps, then times a fixed number of steps
and reports ms/step and the implied seconds per epoch. It trains a throw-away
model, saves nothing, and does not change any code in the package.

Variants:
  A  as shipped: DataLoader, per-parameter EMA loop, batch 64
  B  A + foreach EMA
  C  B + data kept on the GPU (no DataLoader)
  D  C + torch.compile (may fail on this host; the error is printed)
  E  C with batch 256
  F  D with batch 256 (if D worked)
  G  C without channels_last (GroupNorm can be slow in that layout)
Changes B to D do not change the maths, so OCF should be unchanged; E and F
change the recipe (fewer, larger steps) and need an OCF check.
"""

import argparse
import sys
import time
from copy import deepcopy
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--variants", nargs="+", default=list("ABCDEFG"))
    args = p.parse_args()

    sys.path.insert(0, str(args.package.resolve()))
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from example.model import build_model, diffusion_scheduler, training_loss
    from example.train import EMA_DECAY, batch_images, load_training_images, make_loaders
    from src.dataloader import load_blocks
    from src.spike_counts import SpikeCountDataset, count_spikes

    dev = torch.device("cuda")
    images = load_training_images(args.data).to(dev)
    block = next(b for b in load_blocks(args.data, split="train") if (b.mouse, b.session) == ("mice1", "session1"))
    dataset = SpikeCountDataset(count_spikes(block, bin_ms=50), block.targets, images)
    n_train = len(make_loaders(dataset, 64)[0].dataset)
    print(f"GPU {torch.cuda.get_device_name()}, torch {torch.__version__}, {n_train} train samples", flush=True)

    def bench(name, batch_size, gpu_data, foreach, compile_model, channels_last=True):
        torch.manual_seed(0)
        model = build_model(dataset.n_features).to(
            dev, memory_format=torch.channels_last if channels_last else torch.contiguous_format)
        ema = deepcopy(model).eval().requires_grad_(False)
        sched = diffusion_scheduler()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01, fused=True)
        run_model = torch.compile(model) if compile_model else model
        mp, ep = list(model.parameters()), list(ema.parameters())
        train_loader, _ = make_loaders(dataset, batch_size)
        train_idx = torch.tensor(train_loader.dataset.indices)
        counts_gpu = dataset.counts[train_idx].to(dev)
        targets_gpu = dataset.targets[train_idx].to(dev)

        def batches():
            while True:
                if gpu_data:
                    perm = torch.randperm(len(train_idx), device=dev)
                    for i in range(0, len(perm) - batch_size + 1, batch_size):
                        j = perm[i:i + batch_size]
                        yield counts_gpu[j], targets_gpu[j]
                else:
                    for spikes, idx in train_loader:
                        yield spikes.to(dev), idx

        it = batches()
        model.train()
        for step in range(args.warmup + args.steps):
            if step == args.warmup:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            spikes, idx = next(it)
            imgs = batch_images(images, idx)
            opt.zero_grad(set_to_none=True)
            loss = training_loss(run_model, sched, imgs, spikes)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                if foreach:
                    torch._foreach_lerp_(ep, mp, 1 - EMA_DECAY)
                else:
                    for a, q in zip(ema.parameters(), model.parameters()):
                        a.lerp_(q, 1 - EMA_DECAY)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / args.steps * 1000
        epoch_s = ms / 1000 * (n_train / batch_size)
        print(f"{name}: batch {batch_size:3d}  {ms:6.1f} ms/step  ~{epoch_s:5.2f} s/epoch  "
              f"(400 epochs ~ {epoch_s * 400 / 60:4.1f} min)  final loss {loss.item():.4f}", flush=True)

    table = {
        "A": ("A  as shipped", 64, False, False, False),
        "B": ("B  + foreach EMA", 64, False, True, False),
        "C": ("C  + data on GPU", 64, True, True, False),
        "D": ("D  + torch.compile", 64, True, True, True),
        "E": ("E  C, batch 256", 256, True, True, False),
        "F": ("F  D, batch 256", 256, True, True, True),
        "G": ("G  C, no channels_last", 64, True, True, False, False),
    }
    for key in args.variants:
        try:
            bench(*table[key])
        except Exception as exc:  # compile can fail on a host without a C compiler
            print(f"{table[key][0]}: FAILED: {type(exc).__name__}: {str(exc)[:300]}", flush=True)


if __name__ == "__main__":
    main()
