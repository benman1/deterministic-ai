# Chapter 8: Targeted synthetic data for training and testing

Code for this chapter of *Deterministic by Design*. `ch08_listings.ipynb` holds every numbered listing of the chapter with the output of the last run saved beside it; `ch08_listings.py` is the same code as a script. The listings read the generated messages and the Meridian data over HTTPS from this repository and the real Banking77 messages from the Hugging Face Hub, so the notebook runs on its own in Colab or Kaggle.

| Notebook | What it covers | Colab | Kaggle |
|---|---|---|---|
| [ch08_listings.ipynb](ch08_listings.ipynb) | All listings of chapter 8, in book order | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch08/ch08_listings.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |
| [04_statistics_and_hard_negatives.ipynb](../../workshops/deterministic-ai-on-cpus/notebooks/04_statistics_and_hard_negatives.ipynb) | Workshop notebook with the first hard-negative test on Meridian | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/04_statistics_and_hard_negatives.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |

## Listings by topic

The grouping follows the chapter draft of 28 December 2026.

- *Testing whether generated data helps a classifier*: Listings 8.1 to 8.9 (real and generated Banking77 messages, scoring one classifier on generated and real messages, few real examples with and without generated ones, one rare intent, a paired bootstrap interval on the rare-intent gain)
- *Planning the variation in generated examples*: Listings 8.10 to 8.13 (attribute grid, variety of each set, a contrast-set check)
- *Mining hard negatives and controlling the label mix*: Listings 8.14 to 8.18 (Meridian's worst confusion, doubtful hard negatives, the keep-or-drop test, prior correction before and after calibration)
- *Keeping evaluations honest when data is generated*: Listings 8.19 to 8.21 (design effect of clustered wordings, a cluster bootstrap interval by scenario, near-copy search)
- *Recording the provenance of every example*: Listings 8.22 and 8.23 (a record per example, a dataset fingerprint)

## Running the code

**Locally**, from the repository root after the setup in the [main README](../../README.md): `python tools/run_listings.py chapters/ch08/ch08_listings.py chapters/ch08/ch08_listings.ipynb` reruns every listing and saves the outputs, or open the notebook in Jupyter and run all cells.

**In Colab**, click the badge. Colab already has the packages this notebook needs. Colab's library versions are newer than the ones pinned in `requirements.txt` (torch 2.2.2 has no wheel for Colab's Python), so the last digits of some numbers can differ from the saved outputs. We have not run the notebooks on Colab ourselves.

**In Kaggle**, click the badge, then choose **File**, **Import Notebook**, **GitHub**, and paste the notebook's GitHub address:

- `https://github.com/benman1/deterministic-ai/blob/main/chapters/ch08/ch08_listings.ipynb`
- `https://github.com/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/04_statistics_and_hard_negatives.ipynb`

## Runs

Chapter 8 last run: 28 December 2026, 23 listings (two interval listings added, 8.9 and 8.20; the 21 earlier outputs reproduced exactly), Apple M2 laptop CPU, Python 3.11, environment from `requirements.lock` (torch 2.2.2, sentence-transformers 3.4.1, scikit-learn 1.8.0, scipy 1.17.1, numpy 1.26.4, pandas 2.3.3), bge-small-en-v1.5 on CPU. The run read the generated sets from the local checkout before they were pushed; the code cells carry the published addresses. The generated messages in `data/synthetic/` were written the same day by Claude Haiku and Claude Sonnet through Claude Code subagents (see `data/README.md`).
