# Chapter 5: Zero-shot routing, selection and contrastive adaptation

Code for this chapter of *Deterministic by Design*. `ch05_listings.ipynb` holds every numbered listing of the chapter with the output of the last run saved beside it; `ch05_listings.py` is the same code as a script. The listings read the Meridian data over HTTPS from this repository, so the notebook runs on its own in Colab or Kaggle.

| Notebook | What it covers | Colab | Kaggle |
|---|---|---|---|
| [ch05_listings.ipynb](ch05_listings.ipynb) | All listings of chapter 5, in book order | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch05/ch05_listings.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |
| [15_similarity_vs_relevance.ipynb](../../workshops/deterministic-ai-on-cpus/notebooks/15_similarity_vs_relevance.ipynb) | Workshop notebook the chapter cites: 15 Similar is not relevant: what a sentence transformer ranks and what a cross-encoder decides | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/15_similarity_vs_relevance.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |

## Listings by section

- *Building zero-shot routers from route names and descriptions*: Listings 5.1 to 5.5
- *Catching lost negations with a cross-encoder*: Listings 5.6 to 5.8
- *Selecting from a closed list with a reject threshold*: Listings 5.9
- *Beating the class average with eight labels per route*: Listings 5.10 to 5.14
- *Deciding when zero-shot is enough*: Listings 5.15 to 5.16

## Running the code

**Locally**, from the repository root after the setup in the [main README](../../README.md): `python tools/run_listings.py chapters/ch05/ch05_listings.py chapters/ch05/ch05_listings.ipynb` reruns every listing and saves the outputs, or open the notebook in Jupyter and run all cells.

**In Colab**, click the badge. Add a first cell with `!pip install -q setfit`, since Colab does not ship these packages. Colab's library versions are newer than the ones pinned in `requirements.txt` (torch 2.2.2 has no wheel for Colab's Python), so timings and the last digits of some numbers can differ from the saved outputs. We have not run the notebooks on Colab ourselves.

The workshop notebooks import the repository's `meridian` package and read `data/`, so in Colab start them with `!git clone https://github.com/benman1/deterministic-ai`, `%cd deterministic-ai` and `!pip install -q .`, then `!pip install -q z3-solver` if the notebook uses the solver.

**In Kaggle**, click the badge, then choose **File**, **Import Notebook**, **GitHub**, and paste the notebook's GitHub address:

- `https://github.com/benman1/deterministic-ai/blob/main/chapters/ch05/ch05_listings.ipynb`
- `https://github.com/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/15_similarity_vs_relevance.ipynb`

## Runs

Chapter 5 last run: 26 December 2026 (16 listings: route names against descriptions with a bi-encoder, an entailment router and its cost per label, negation pairs scored by a bi-encoder and a cross-encoder, a none-of-the-above threshold, prototype, projection head, logistic head and SetFit on the same five draws of eight messages per route, and zero-shot against trained heads on amazon_polarity sentiment), Apple M2 CPU, Python 3.11.18, environment from `requirements.lock`; about 25 minutes. The entailment model loads with `dtype="float32"` because its checkpoint is stored in half precision. Listing 5.6 copies the cross-encoder weights and asserts a finite score: with torch 2.2.2 on Apple silicon the weights as loaded returned NaN scores and the cross-encoder scored 0 of 12 pairs without an error. Listing 5.6 reads `data/negation_pairs.json`; timings vary with load.
