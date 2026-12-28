# Chapter 2: Evaluation first: measuring AI systems with honest uncertainty

Code for this chapter of *Deterministic by Design*. `ch02_listings.ipynb` holds every numbered listing of the chapter with the output of the last run saved beside it; `ch02_listings.py` is the same code as a script. The listings read the Meridian data over HTTPS from this repository, so the notebook runs on its own in Colab or Kaggle.

| Notebook | What it covers | Colab | Kaggle |
|---|---|---|---|
| [ch02_listings.ipynb](ch02_listings.ipynb) | All listings of chapter 2, in book order | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch02/ch02_listings.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |
| [17_grounding_checkers.ipynb](../../workshops/deterministic-ai-on-cpus/notebooks/17_grounding_checkers.ipynb) | Workshop notebook the chapter cites: 17 Is the claim still true? Small checkers that tell a stale rule from a current one | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/17_grounding_checkers.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |

## Listings by section

- *Building a leak-free test set and per-department metrics*: Listings 2.1 to 2.3, 2.5
- *Quantifying sampling error on small, clustered test sets*: Listings 2.4, 2.6 to 2.7, 2.14
- *Measuring the error of benchmarks, labelers and judges*: Listings 2.8 to 2.9
- *Regression-testing model updates against a frozen baseline*: Listings 2.10 to 2.13
- *Testing two model versions offline and online*: Listings 2.15 to 2.16

## Running the code

**Locally**, from the repository root after the setup in the [main README](../../README.md): `python tools/run_listings.py chapters/ch02/ch02_listings.py chapters/ch02/ch02_listings.ipynb` reruns every listing and saves the outputs, or open the notebook in Jupyter and run all cells.

**In Colab**, click the badge. Colab already has the packages this notebook needs. Colab's library versions are newer than the ones pinned in `requirements.txt` (torch 2.2.2 has no wheel for Colab's Python), so timings and the last digits of some numbers can differ from the saved outputs. We have not run the notebooks on Colab ourselves.

The workshop notebooks import the repository's `meridian` package and read `data/`, so in Colab start them with `!git clone https://github.com/benman1/deterministic-ai`, `%cd deterministic-ai` and `!pip install -q .`, then `!pip install -q z3-solver` if the notebook uses the solver.

**In Kaggle**, click the badge, then choose **File**, **Import Notebook**, **GitHub**, and paste the notebook's GitHub address:

- `https://github.com/benman1/deterministic-ai/blob/main/chapters/ch02/ch02_listings.ipynb`
- `https://github.com/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/17_grounding_checkers.ipynb`

## Runs

Chapter 2 last run: 25 December 2026 (16 listings, after cutting old listings 2.5 to 2.7 on interval coverage and the percentile bootstrap, and old 2.18 to 2.20 on two independent rates, the z-test and a p95 permutation test, to shorten the chapter; the rest are renumbered and listing 2.13 now imports `binom` itself), Apple M2, Python 3.11.18, environment installed from `requirements.lock`; the p95 timing in listing 2.12 printed 13 ms. The cut code is in the git history before this date.
