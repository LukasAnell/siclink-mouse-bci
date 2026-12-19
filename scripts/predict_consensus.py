"""Predict with consensus selection: K samples per input, keep the consensus pick.

Wraps the package's own `example/predict.py` (same blocks, seeds, PNG writing,
ZIP packing and refusal to overwrite) and swaps only the sampler: for every
spike input it draws K images with classifier-free guidance --guidance, then
keeps the one with the highest total OCF against the other K-1 images (each
thresholded at 0.5 as a stand-in target). It never sees the real character.

Run from the package folder, like the other package commands:

  cd "$PKG"
  uv run --project "$REPO" python "$REPO/scratch/predict_consensus.py" \
    --data "$DATA" --checkpoints "$REPO/data/runs/v2_long" \
    --output "$REPO/data/submissions/v3_consensus" --guidance 3 --k 8

All other options of `example.predict` work too (--task, --mouse, --batch-size).
Cost is about K times the shipped sampling plus K*(K-1) OCF passes.
"""

import argparse
import os
import sys

# The package is imported from the current folder, as for `python -m example.predict`.
sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

import example.predict as package_predict  # noqa: E402
from src.ocf.score import score  # noqa: E402


def make_sampler(guidance, k, model_module):
    @torch.inference_mode()
    def sample_one(model, scheduler, counts, generator):
        """`example/model.py:sample_images` with a configurable guidance scale."""
        device = counts.device
        n = len(counts)
        image = torch.randn((n, 1, *model_module.MODEL_IMAGE_SIZE), device=device, generator=generator)
        scheduler.set_timesteps(scheduler.config.num_train_timesteps)
        both = torch.cat((counts, counts))
        drop = torch.arange(2 * n, device=device) >= n
        for t in scheduler.timesteps.tolist():
            ts = torch.full((2 * n,), t, device=device, dtype=torch.long)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=counts.is_cuda):
                v = model(torch.cat((image, image)), ts, both, drop)
            cond, uncond = v.float().chunk(2)
            image = scheduler.step(uncond + guidance * (cond - uncond), t, image, generator=generator).prev_sample
        # 8-bit rounding, as in a saved PNG, so selection sees what is submitted.
        return (image + 1).mul(0.5).clamp(0, 1).mul(255).round().div(255)

    @torch.inference_mode()
    def sample_consensus(model, scheduler, counts, generator):
        device = counts.device
        draws = torch.stack([sample_one(model, scheduler, counts, generator) for _ in range(k)])  # (k, n, 1, 64, 64)
        n = draws.shape[1]
        flat = draws[:, :, 0].cpu().numpy()  # (k, n, 64, 64)
        utility = torch.zeros(k, n)
        pairs = [(i, j) for i in range(k) for j in range(k) if i != j]
        preds = flat[[i for i, _ in pairs]].reshape(-1, 64, 64)
        targets = (flat[[j for _, j in pairs]] >= 0.5).astype("float32").reshape(-1, 64, 64)
        scores = torch.from_numpy(score(preds, targets, device=str(device), batch_size=512)).float()
        scores = scores.reshape(len(pairs), n)
        for (i, _), row in zip(pairs, scores):
            utility[i] += row
        pick = utility.argmax(0).to(device)
        return draws[pick, torch.arange(n, device=device)]

    return sample_consensus


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--k", type=int, default=8)
    own, rest = parser.parse_known_args()
    if own.k < 2:
        sys.exit("--k must be at least 2")
    if "-h" in rest or "--help" in rest:
        print(__doc__)
        print("Own options: --guidance (default 3.0), --k (default 8)")
    import example.model as model_module

    package_predict.sample_images = make_sampler(own.guidance, own.k, model_module)
    print(f"Consensus sampling: guidance {own.guidance}, K={own.k}", flush=True)
    sys.argv = [sys.argv[0], *rest]
    package_predict.main()


if __name__ == "__main__":
    main()
