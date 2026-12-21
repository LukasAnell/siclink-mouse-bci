# siclink-mouse-bci

Entry for the SiClink Kaggle competition (reconstruct 64x64 character images
from mouse visual-cortex spiking activity). Best submission: `v4_identify`,
public score 39.14920.

## Method (`v4_identify`)

Instead of generating images, each sample is assigned one whole glyph:
glyph features -> kernel ridge encoder to spike counts -> gain-invariant
Poisson likelihood -> Hungarian assignment per block. See
`scripts/identify.py`. The method follows public Kaggle notebooks (below); the
code is our own implementation.

## Third-party components

Licences are as the sources state them; we have not independently verified
them.

- **Kaggle notebook "Identify, don't generate"** by mufasasimon (LB 35.717).
  Used for the method and as the source of the 340 Task 1 candidate glyphs.
  Apache 2.0 (Kaggle default). Version downloaded: not recorded.
  <https://www.kaggle.com/code/mufasasimon/siclink-identify-don-t-generate-lb-35-717>
- **Kaggle notebook "Gain-invariant likelihood + richer glyph features"** by
  mufasasimon (LB 39.449). Used for the method. Apache 2.0 (Kaggle default).
  Version downloaded: not recorded.
  <https://www.kaggle.com/code/mufasasimon/siclink-gain-invariant-likelihood-lb-39-449>
- **table-of-general-standard-chinese-characters** (jaywcjlove, GitHub:
  `jaywcjlove/table-of-general-standard-chinese-characters`). The character
  list behind the training pictures. MIT.
- **Noto Sans CJK SC Regular** (Noto CJK project, Google / Adobe). The font
  the glyphs are drawn in; reached only through the notebook's bitmaps.
  SIL OFL 1.1.

Other public notebooks were read for ideas only, and nothing from them is used
in the submission:

- <https://www.kaggle.com/code/moranzavdi/siclink-identify-self-train-lb-48-144>
- <https://www.kaggle.com/code/itzzomkar/siclink-dualnet-anscombe-mbr-lb-45-23693>
- <https://www.kaggle.com/code/zaouiyassine/siclink-ridge-templates-font-library-baseline>
- <https://www.kaggle.com/code/sedatkamac/siclink-hw2-identify-mlp-akdenizdl26-1045002>

No predictions or files made by others are submitted.

## Reproducing `v4_identify`

Python 3.12, `uv sync` (see `pyproject.toml`, `uv.lock`). The official
competition package and data go under the gitignored `data/raw/`.

```bash
uv run python scripts/extract_task1_candidates.py \
  --notebook <downloaded notebook .ipynb> \
  --data "$DATA" --out data/task1_candidates.npz
uv run python scripts/identify.py predict \
  --data "$DATA" --out data/submissions/v4_identify
```

Local validation:

```bash
uv run python scripts/identify.py validate --data "$DATA" --package "$PKG"
```

The extraction step reads the notebook as text (nothing in it is run).
