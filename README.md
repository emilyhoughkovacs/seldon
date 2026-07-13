# Seldon — Customer Segmentation Take-Home

A customer segmentation of the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail)
(a UK gift retailer, Dec 2010 – Dec 2011). The analysis cleans the raw transaction
data, engineers customer-level RFM + diversity features, and clusters customers with
K-Means. It also includes an LLM prompt (Part 4) for turning the clusters into
plain-English personas, and a small pure-Python scoring function (Part 5).

## Repo structure

| File | What it is |
|------|------------|
| `customer_segmentation.py` | The deliverable — the full analysis, top to bottom. |
| `seldon_workbook.ipynb` | Exploratory notebook I used to poke at the data before writing the script. |
| `elbow_silhouette.png` | Elbow + silhouette plots used to choose `k`. |
| `clusters_vs_smears.png` | 2-D PCA view showing the data is a continuum, not distinct blobs. |
| `assignment.pdf` | The original prompt. |
| `pyproject.toml` / `uv.lock` | Dependencies, pinned for reproducibility. |

## Requirements

This project uses [**uv**](https://docs.astral.sh/uv/) to manage the environment and
dependencies. It's the only thing you need to install — uv handles the right Python
version (3.12) and all libraries automatically from the lockfile.

Install uv (macOS/Linux):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# or, with Homebrew:
brew install uv
```

## Running the analysis

```bash
uv run python customer_segmentation.py
```

`uv run` builds the environment from `uv.lock` on first use, then runs the script —
no manual venv activation or `pip install` needed. The dataset is fetched
programmatically via `ucimlrepo`, so there's nothing to download by hand.

The script prints two things: 
1. the per-cluster summary statistics passed to the LLM in part 4
2. Part 5 demo — the dict of feature values and cluster label that `assign_segment()` returns for the sample transactions

Seeing both means the full pipeline (clean → features → cluster → score) ran as expected.

## Running the exploratory notebook

```bash
uv run jupyter lab seldon_workbook.ipynb
# or: uv run jupyter notebook
```

If prompted for a kernel, pick the project's `.venv` (the environment already includes
`ipykernel`).

## Design choices & notes

- **The script is the deliverable; the notebook is scratch work.** I explored
  interactively in `seldon_workbook.ipynb`, then ported only the finished logic into
  `customer_segmentation.py`. The notebook is included for transparency, not as a
  polished artifact.

- **Comment authorship.** The instructions say *"you may reference documentation and AI
  assistants, but please write the code yourself."* I read that as applying to the
  **code**, which is my own. For the **comments**, I used AI assistance in places to help
  articulate reasoning, and I've mixed AI-assisted and hand-written text — with the
  emphasis on hand-written. Flagging this openly so the split is clear.

- **Cleaning decisions are documented inline.** Choices like dropping cancellations,
  filtering non-product stock codes, and removing two bogus >10k-quantity rows are
  explained where they happen in the script, along with the trade-offs I considered.

- **Why log-transform + scale before K-Means, and why `k=3`.** Both are justified in
  comments at the relevant steps (skew/outliers for the transform; elbow + silhouette
  for `k`).

- **Part 5's sample input adds `StockCode`.** My extra feature (diversity) counts
  distinct `StockCode`s, so `assign_segment` raises a `KeyError` on the assignment's
  verbatim example input, which lacks that field. The `user_transactions` sample in
  the script adds a `StockCode` to each transaction; nothing else changes.
