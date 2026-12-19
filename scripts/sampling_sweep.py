"""Tune sampling on existing checkpoints (no retraining).

On one group's held-out characters (the same ones `scripts/validate_local.py`
uses), score the official OCF for:

  1. a sweep over guidance scale and number of reverse steps (one sample per
     input; the shipped setting is guidance 1.5, 64 steps);
  2. consensus selection (minimum Bayes risk): at the best sweep setting, draw K
     samples per input, score each against the real character, and compare with
     keeping the K samples' consensus pick, i.e. the sample with the highest
     mean OCF against the other K-1 samples (each used as a stand-in target
     after thresholding at 0.5). The pick never sees the real character.

Prints paired differences against the shipped setting (same inputs), with a
standard error, so small gains can be judged. Only mean over inputs matters.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--group", default="mice1/session1")
    p.add_argument("--limit", type=int, default=550, help="held-out samples to use")
    p.add_argument("--guidance", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
    p.add_argument("--steps", type=int, nargs="+", default=[64, 32])
    p.add_argument("--mbr-k", type=int, default=6, help="samples per input for consensus (0 = skip)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out", type=Path, default=Path("scratch/sampling_sweep.json"))
    args = p.parse_args()

    sys.path.insert(0, str(args.package.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import torch
    import validate_local as vl
    from example import checkpoint_path, select_device
    from example.model import diffusion_scheduler
    from example.predict import load_model
    from example.train import load_training_images, make_loaders
    from src.ocf.score import score
    from src.spike_counts import SpikeCountDataset

    device = select_device(None)
    images = load_training_images(args.data).to(device)
    pictures = images[:, 0].cpu().numpy()
    scheduler = diffusion_scheduler()
    groups = vl.build_groups(SimpleNamespace(data=args.data))
    mouse, _, session = args.group.partition("/")
    key = (mouse, None if session == "across_sessions" else session)
    counts, labels = zip(*groups[key])
    dataset = SpikeCountDataset(np.concatenate(counts), np.concatenate(labels), images)
    _, val_loader = make_loaders(dataset, args.batch_size)
    indices = np.asarray(val_loader.dataset.indices)[: args.limit]
    model, _ = load_model(checkpoint_path(args.checkpoints, *key), device)
    spikes = dataset.counts[indices]
    target = (pictures[dataset.targets[indices].numpy()] >= 128).astype(np.float32)
    print(f"{args.group}: {len(indices)} held-out samples, checkpoints {args.checkpoints}", flush=True)

    @torch.inference_mode()
    def sample(generator, guidance, steps):
        """Same as `example/model.py:sample_images` with guidance and steps as options."""
        out = []
        for start in range(0, len(spikes), args.batch_size):
            c = spikes[start:start + args.batch_size].to(device)
            n = len(c)
            image = torch.randn((n, 1, 64, 64), device=device, generator=generator)
            scheduler.set_timesteps(steps)
            both = torch.cat((c, c))
            drop = torch.arange(2 * n, device=device) >= n
            for t in scheduler.timesteps.tolist():
                ts = torch.full((2 * n,), t, device=device, dtype=torch.long)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    v = model(torch.cat((image, image)), ts, both, drop)
                cond, uncond = v.float().chunk(2)
                image = scheduler.step(uncond + guidance * (cond - uncond), t, image, generator=generator).prev_sample
            img = (image + 1).mul(0.5).clamp(0, 1)[:, 0]
            out.append(img.mul(255).round().div(255).cpu().numpy())  # 8-bit like a real submission
        return np.concatenate(out)

    def ocf(pred, tgt):
        return score(pred.astype(np.float32), tgt, device=str(device), batch_size=args.batch_size)

    results, per_image = {}, {}
    base_key = None
    for steps in args.steps:
        for guidance in args.guidance:
            t0 = time.perf_counter()
            gen = torch.Generator(device=device).manual_seed(args.seed)
            s = ocf(sample(gen, guidance, steps), target)
            name = f"w={guidance:g},steps={steps}"
            per_image[name] = s
            results[name] = {"mean": float(s.mean())}
            if base_key is None and guidance == 1.5 and steps == 64:
                base_key = name
            print(f"{name:20s} OCF {s.mean():7.3f}  ({time.perf_counter() - t0:5.1f} s)", flush=True)
    if base_key:
        for name, s in per_image.items():
            d = s - per_image[base_key]
            results[name]["diff_vs_shipped"] = float(d.mean())
            results[name]["diff_se"] = float(d.std() / np.sqrt(len(d)))
        print(f"\nPaired difference against {base_key} (mean +- standard error):")
        for name, r in results.items():
            print(f"  {name:20s} {r['diff_vs_shipped']:+.3f} +- {r['diff_se']:.3f}")

    if args.mbr_k > 1:
        best = max(results, key=lambda k: results[k]["mean"])
        w, st = best.split(",")
        w, st = float(w[2:]), int(st[6:])
        print(f"\nConsensus selection at {best}, K={args.mbr_k}", flush=True)
        gen = torch.Generator(device=device).manual_seed(args.seed + 1)
        k = args.mbr_k
        draws = np.stack([sample(gen, w, st) for _ in range(k)])  # (k, n, 64, 64)
        real = np.stack([ocf(draws[i], target) for i in range(k)])  # (k, n)
        t0 = time.perf_counter()
        util = np.zeros((k, k, draws.shape[1]))
        for i in range(k):
            for j in range(k):
                if i != j:
                    util[i, j] = ocf(draws[i], (draws[j] >= 0.5).astype(np.float32))
        print(f"  pairwise scoring {time.perf_counter() - t0:.1f} s", flush=True)
        pick = util.sum(1).argmax(0)  # highest total OCF against the other samples
        chosen = real[pick, np.arange(real.shape[1])]
        single = real.mean(0)  # expected score of one random draw
        d = chosen - single
        results["consensus"] = {
            "setting": best, "k": k,
            "single_draw_mean": float(single.mean()), "consensus_mean": float(chosen.mean()),
            "diff": float(d.mean()), "diff_se": float(d.std() / np.sqrt(len(d))),
            "oracle_best_of_k": float(real.max(0).mean()),
        }
        c = results["consensus"]
        print(f"  one draw {c['single_draw_mean']:.3f}  consensus pick {c['consensus_mean']:.3f}  "
              f"(+{c['diff']:.3f} +- {c['diff_se']:.3f})  best-of-{k} oracle {c['oracle_best_of_k']:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"group": args.group, "limit": args.limit, "results": results}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
