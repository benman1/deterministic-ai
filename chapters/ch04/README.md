# Chapter 4: Fine-tuning encoders with classification and scoring heads

Code for this chapter of *Deterministic by Design*. `ch04_listings.ipynb` holds every numbered listing of the chapter with the output of the last run saved beside it; `ch04_listings.py` is the same code as a script. The listings read the Meridian data over HTTPS from this repository, so the notebook runs on its own in Colab or Kaggle.

| Notebook | What it covers | Colab | Kaggle |
|---|---|---|---|
| [ch04_listings.ipynb](ch04_listings.ipynb) | All listings of chapter 4, in book order | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch04/ch04_listings.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |

## Listings by section

- *Attaching classification, multi-label and scoring heads to encoders*: Listings 4.1 to 4.3, 4.9
- *Fine-tuning reproducibly on a laptop CPU*: Listings 4.4 to 4.8
- *Reporting run-to-run variance across random seeds*: Listings 4.10 to 4.12
- *Handling class imbalance, long documents and data leakage*: Listings 4.13 to 4.18
- *Gating a release on acceptance tests*: Listings 4.19 to 4.25

## Running the code

**Locally**, from the repository root after the setup in the [main README](../../README.md): `python tools/run_listings.py chapters/ch04/ch04_listings.py chapters/ch04/ch04_listings.ipynb` reruns every listing and saves the outputs, or open the notebook in Jupyter and run all cells.

**In Colab**, click the badge. Add a first cell with `!pip install -q peft`, since Colab does not ship these packages. Colab's library versions are newer than the ones pinned in `requirements.txt` (torch 2.2.2 has no wheel for Colab's Python), so timings and the last digits of some numbers can differ from the saved outputs. We have not run the notebooks on Colab ourselves.

**In Kaggle**, click the badge, then choose **File**, **Import Notebook**, **GitHub**, and paste the notebook's GitHub address:

- `https://github.com/benman1/deterministic-ai/blob/main/chapters/ch04/ch04_listings.ipynb`

## Runs

Chapter 4 last run: 26 December 2026 (25 listings; added 4.21 to 4.23, a contrast set of 35 test messages with swapped main requests from `data/meridian_contrast.jsonl`, scored for the frozen baseline, the seed-0 model and five seeds trained with and without 94 swapped training pairs, about 35 minutes; the old 4.21 and 4.22 are now 4.24 and 4.25). Previous run: 25 December 2026 (22 listings: heads, a seeded fine-tuning loop with warmup and best-epoch selection on calibration macro-F1, five seeds of full fine-tuning and of LoRA, class-balanced weights on a skewed training set, a long-thread test, near-duplicates across a random split, a pass/fail contract, negative flips between two models, the training-set hash and CPU time per message), Apple M2 CPU, Python 3.11.18, environment from `requirements.lock` with peft 0.22.0 added; about 45 minutes in all. Full fine-tuning gave 0.975 for seed 0 in two runs and 0.970 in one earlier run with the same seed, so a rerun can move by one test message; timings vary with load.
