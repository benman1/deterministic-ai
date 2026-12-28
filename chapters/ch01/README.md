# Chapter 1: Reliable AI by design: deterministic scaffolding and the complexity pyramid

Code for this chapter of *Deterministic by Design*. `ch01_listings.ipynb` holds every numbered listing of the chapter with the output of the last run saved beside it; `ch01_listings.py` is the same code as a script. The listings read the Meridian data over HTTPS from this repository, so the notebook runs on its own in Colab or Kaggle.

| Notebook | What it covers | Colab | Kaggle |
|---|---|---|---|
| [ch01_listings.ipynb](ch01_listings.ipynb) | All listings of chapter 1, in book order | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch01/ch01_listings.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |

## Listings by section

- *Understanding the risks of overreliance on LLMs*: Listings 1.1 to 1.2
- *Preparing a decision task and its environment*: Listings 1.3
- *Building a first two-tier cascade*: Listings 1.4 to 1.9

## Running the code

**Locally**, from the repository root after the setup in the [main README](../../README.md): `python tools/run_listings.py chapters/ch01/ch01_listings.py chapters/ch01/ch01_listings.ipynb` reruns every listing and saves the outputs, or open the notebook in Jupyter and run all cells.

**In Colab**, click the badge. Colab already has the packages this notebook needs. Colab's library versions are newer than the ones pinned in `requirements.txt` (torch 2.2.2 has no wheel for Colab's Python), so timings and the last digits of some numbers can differ from the saved outputs. We have not run the notebooks on Colab ourselves.

**In Kaggle**, click the badge, then choose **File**, **Import Notebook**, **GitHub**, and paste the notebook's GitHub address:

- `https://github.com/benman1/deterministic-ai/blob/main/chapters/ch01/ch01_listings.ipynb`

## Runs

Chapter 1 last run: 23 December 2026 (listing 1.3 now asserts that no scenario appears in two splits and prints scenarios per split; listing 1.4 pins the encoder to commit 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), Apple M2, Python 3.11.18, run once from `requirements.txt` and once from `requirements.lock` with identical counts, matching the 12 December run; the median in listing 1.5 printed 11 and 12 ms.

Earlier run: 12 December 2026 (listing 1.9 preview shortened to 60 characters), CPU only (Intel Core i7-7567U, four logical cores), Python 3.11.13, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.8.0, sentence-transformers 3.4.1, nbformat 5.11.1. Each listing has 15 lines or fewer and lines of 75 characters or fewer. Timings and the simulations in listings 2.7 and 2.15 move slightly between runs (chapter 2 numbering of 25 December 2026).
