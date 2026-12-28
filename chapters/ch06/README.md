# Chapter 6: Calibration, conformal prediction and knowing when not to answer

Code for this chapter of *Deterministic by Design*. `ch06_listings.ipynb` holds every numbered listing of the chapter with the output of the last run saved beside it; `ch06_listings.py` is the same code as a script. The listings read the Meridian data over HTTPS from this repository, so the notebook runs on its own in Colab or Kaggle.

| Notebook | What it covers | Colab | Kaggle |
|---|---|---|---|
| [ch06_listings.ipynb](ch06_listings.ipynb) | All listings of chapter 6, in book order | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch06/ch06_listings.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |
| [14_perplexity_gate.ipynb](../../workshops/deterministic-ai-on-cpus/notebooks/14_perplexity_gate.ipynb) | Workshop notebook the chapter cites: 14 Perplexity as a gate: what a small language model's surprise can and cannot flag | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/14_perplexity_gate.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |
| [15_similarity_vs_relevance.ipynb](../../workshops/deterministic-ai-on-cpus/notebooks/15_similarity_vs_relevance.ipynb) | Workshop notebook the chapter cites: 15 Similar is not relevant: what a sentence transformer ranks and what a cross-encoder decides | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/15_similarity_vs_relevance.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |

## Listings by section

- *Measuring the gap between confidence and accuracy*: Listings 6.1 to 6.5
- *Rescaling scores with temperature and isotonic regression*: Listings 6.6 to 6.9
- *Building a conformal gate and testing where coverage fails*: Listings 6.10 to 6.13
- *Setting an abstention threshold from an error budget*: Listings 6.14 to 6.15
- *Putting conformal intervals on predicted scores*: Listings 6.16 to 6.18

## Running the code

**Locally**, from the repository root after the setup in the [main README](../../README.md): `python tools/run_listings.py chapters/ch06/ch06_listings.py chapters/ch06/ch06_listings.ipynb` reruns every listing and saves the outputs, or open the notebook in Jupyter and run all cells.

**In Colab**, click the badge. Colab already has the packages this notebook needs. Colab's library versions are newer than the ones pinned in `requirements.txt` (torch 2.2.2 has no wheel for Colab's Python), so timings and the last digits of some numbers can differ from the saved outputs. We have not run the notebooks on Colab ourselves.

The workshop notebooks import the repository's `meridian` package and read `data/`, so in Colab start them with `!git clone https://github.com/benman1/deterministic-ai`, `%cd deterministic-ai` and `!pip install -q .`, then `!pip install -q z3-solver` if the notebook uses the solver.

**In Kaggle**, click the badge, then choose **File**, **Import Notebook**, **GitHub**, and paste the notebook's GitHub address:

- `https://github.com/benman1/deterministic-ai/blob/main/chapters/ch06/ch06_listings.ipynb`
- `https://github.com/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/14_perplexity_gate.ipynb`
- `https://github.com/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/15_similarity_vs_relevance.ipynb`

## Runs

Chapter 6 last run: 27 December 2026 (18 listings: ECE and Brier for the logistic head, ECE at four bin counts and equal-mass bins, the ECE a calibrated model scores by chance on 200 messages (1,000 redraws at three bin counts), temperature scaling, isotonic scaling on 100 and 20 messages, split conformal sets at three error targets, coverage per route and for boundary messages, the same gate over 500 random calibration halves, label shift toward refund claims, adaptive conformal inference on a stream with the boundary messages last (infinite and empty sets at the ends, as the guarantee requires), an abstention threshold from conformal risk control, precision at 95% recall and AUROC for refund claims, and three intervals for a ridge scoring head on 2,000 Civil Comments rows (`google/civil_comments`, CC0 1.0): constant width, residuals scaled by an out-of-fold spread model, and conformalized quantile regression), Apple M2 CPU, Python 3.11.18, environment from `requirements.lock`; about one minute. The calibration halves use the repository seed 20261030, as notebook 03 does, and reproduce its numbers (T 0.28, cutoff 0.849, coverage 0.985). Listing 6.11 keeps the temperature from listing 6.7 fixed while it redraws the conformal half, so the temperature half and a redrawn conformal half can share messages.
