"""Extract the 340 task 1 candidate glyphs embedded in a public Kaggle notebook and sanity-check them.

Source: mufasasimon, "SiClink | Identify, don't generate" (Kaggle, Apache 2.0 by default), which found
that the training pictures are the first 3,088 characters of the level-1 Table of General Standard
Chinese Characters (MIT) drawn in Noto Sans CJK SC (SIL OFL), and that the 340 of them missing from
the training set are the task 1 characters. This script only reads the notebook as text (a regex on
the JSON, no notebook code is run) and caps the decompressed size.

    uv run python scripts/extract_task1_candidates.py \
        --notebook data/external_notebooks/siclink-identify-don-t-generate-lb-35-717.ipynb \
        --data "$DATA" --out data/task1_candidates.npz
"""

import argparse
import base64
import json
import re
import zlib
from pathlib import Path

import numpy as np

N_CAND = 340
PACKED_BYTES = N_CAND * 64 * 64 // 8  # 1 bit per pixel


def extract_literal(source, name):
    match = re.search(rf'^{name}\s*=\s*"([^"]+)"', source, flags=re.MULTILINE)
    if not match:
        raise SystemExit(f"no string literal {name} found in the notebook")
    return match.group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--notebook", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="folder that holds catalog.json")
    ap.add_argument("--out", type=Path, default=Path("data/task1_candidates.npz"))
    args = ap.parse_args()

    nb = json.loads(args.notebook.read_text(encoding="utf-8"))
    source = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    chars = extract_literal(source, "CAND_CHARS")
    blob = base64.b64decode(extract_literal(source, "CAND_BITS"), validate=True)

    # Decompress with a hard cap, so a malformed blob cannot expand without limit.
    d = zlib.decompressobj()
    raw = d.decompress(blob, PACKED_BYTES + 1)
    if len(raw) != PACKED_BYTES or d.unconsumed_tail:
        raise SystemExit(f"unexpected decompressed size {len(raw)} (expected {PACKED_BYTES})")
    imgs = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(N_CAND, 64, 64).astype(bool)

    print(f"characters: {len(chars)} (unique {len(set(chars))}); first 20: {chars[:20]}")
    if len(chars) != N_CAND or len(set(chars)) != N_CAND:
        raise SystemExit("expected 340 unique characters")

    with np.load(args.data / "train" / "pictures.npz", allow_pickle=False) as z:
        train = z["images"] >= 128
    print(f"ink fraction: candidates {imgs.mean():.4f}, training pictures {train.mean():.4f}")

    # Pixel correlation of every candidate with its closest training glyph. Distinct characters
    # should not be near-identical; a training glyph against itself would be 1.0.
    def unit(a):
        a = a.reshape(len(a), -1).astype(np.float32)
        a = a - a.mean(1, keepdims=True)
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)

    c = unit(imgs) @ unit(train).T
    best = c.max(1)
    print(f"max correlation with any training glyph: median {np.median(best):.3f}, "
          f"max {best.max():.3f}, share above 0.9: {(best > 0.9).mean():.3f}")
    tt = unit(train) @ unit(train).T
    np.fill_diagonal(tt, -1)
    print(f"for comparison, training glyph vs its nearest other training glyph: median {np.median(tt.max(1)):.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, chars=np.array(list(chars)), images_bin=imgs)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
