# Chapter 3: The small-model landscape: encoders, embeddings and compact LLMs

Code for this chapter of *Deterministic by Design*. `ch03_listings.ipynb` holds every numbered listing of the chapter with the output of the last run saved beside it; `ch03_listings.py` is the same code as a script. The listings read the Meridian data over HTTPS from this repository, so the notebook runs on its own in Colab or Kaggle.

| Notebook | What it covers | Colab | Kaggle |
|---|---|---|---|
| [ch03_listings.ipynb](ch03_listings.ipynb) | All listings of chapter 3, in book order | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch03/ch03_listings.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |
| [00_setup_and_data.ipynb](../../workshops/deterministic-ai-on-cpus/notebooks/00_setup_and_data.ipynb) | Workshop notebook the chapter cites: 00 Setup and data: meet Meridian | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/00_setup_and_data.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |
| [11_decision_heads_compared.ipynb](../../workshops/deterministic-ai-on-cpus/notebooks/11_decision_heads_compared.ipynb) | Workshop notebook the chapter cites: 11 Decision heads compared: why logistic regression? | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/11_decision_heads_compared.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |
| [16_same_question_different_answer.ipynb](../../workshops/deterministic-ai-on-cpus/notebooks/16_same_question_different_answer.ipynb) | Workshop notebook the chapter cites: Notebook 16: the same question, a different answer at temperature 0 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/16_same_question_different_answer.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |

## Listings by section

- *Choosing encoder, decoder or embedding models*: Listings 3.1 to 3.5
- *Training a linear probe on frozen sentence embeddings*: Listings 3.6 to 3.9
- *Shortlisting models from their model cards*: Listings 3.10
- *Benchmarking latency, memory and cost on CPU*: Listings 3.11 to 3.17

## Running the code

**Locally**, from the repository root after the setup in the [main README](../../README.md): `python tools/run_listings.py chapters/ch03/ch03_listings.py chapters/ch03/ch03_listings.ipynb` reruns every listing and saves the outputs, or open the notebook in Jupyter and run all cells.

**In Colab**, click the badge. Colab already has the packages this notebook needs. Colab's library versions are newer than the ones pinned in `requirements.txt` (torch 2.2.2 has no wheel for Colab's Python), so timings and the last digits of some numbers can differ from the saved outputs. We have not run the notebooks on Colab ourselves.

The workshop notebooks import the repository's `meridian` package and read `data/`, so in Colab start them with `!git clone https://github.com/benman1/deterministic-ai`, `%cd deterministic-ai` and `!pip install -q .`, then `!pip install -q z3-solver` if the notebook uses the solver.

**In Kaggle**, click the badge, then choose **File**, **Import Notebook**, **GitHub**, and paste the notebook's GitHub address:

- `https://github.com/benman1/deterministic-ai/blob/main/chapters/ch03/ch03_listings.ipynb`
- `https://github.com/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/00_setup_and_data.ipynb`
- `https://github.com/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/11_decision_heads_compared.ipynb`
- `https://github.com/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/16_same_question_different_answer.ipynb`

## Runs

Chapter 3 last run: 24 December 2026 (17 listings on an Apple M2, Python 3.11, torch 2.2.2, transformers 4.57.6, qnnpack). Added on 24 December: 3.8 and 3.9 (calibration error against regularization strength), 3.11 (time per message in batches of 32), 3.17 (int8 against fp32 timing); 3.16 now calls torch.ao.quantization.
