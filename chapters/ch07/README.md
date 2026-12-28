# Chapter 7: Controllable and explainable decisions

Code for this chapter of *Deterministic by Design*. `ch07_listings.ipynb` holds every numbered listing of the chapter with the output of the last run saved beside it; `ch07_listings.py` is the same code as a script. The listings read the Meridian data over HTTPS from this repository, so the notebook runs on its own in Colab or Kaggle.

| Notebook | What it covers | Colab | Kaggle |
|---|---|---|---|
| [ch07_listings.ipynb](ch07_listings.ipynb) | All listings of chapter 7, in book order | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/chapters/ch07/ch07_listings.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |
| [07_policy_check.ipynb](../../workshops/deterministic-ai-on-cpus/notebooks/07_policy_check.ipynb) | Workshop notebook the chapter cites: 07 A policy check after the gate: rules as data, a solver that names the rule | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/07_policy_check.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/new) |

## Listings by section

- *Separating calibrated scores from business actions*: Listings 7.1 to 7.10
- *Finding the words and training messages behind a decision*: Listings 7.11 to 7.15
- *Checking explanations against the model and testing minimal edits*: Listings 7.16 to 7.19
- *Writing the policy as code and extracting the fields it checks*: Listings 7.20 to 7.27
- *Logging decisions for replay and safe retries*: Listings 7.28 to 7.30

Other files in this folder: [`ch07_concept_probe.py`](ch07_concept_probe.py), [`ch07_token_head.py`](ch07_token_head.py) (run from the repository root; each file's docstring gives the command).

## Running the code

**Locally**, from the repository root after the setup in the [main README](../../README.md): `python tools/run_listings.py chapters/ch07/ch07_listings.py chapters/ch07/ch07_listings.ipynb` reruns every listing and saves the outputs, or open the notebook in Jupyter and run all cells.

**In Colab**, click the badge. Add a first cell with `!pip install -q z3-solver captum shap gliner geonamescache "langextract[openai]"`, since Colab does not ship these packages. Colab's library versions are newer than the ones pinned in `requirements.txt` (torch 2.2.2 has no wheel for Colab's Python), so timings and the last digits of some numbers can differ from the saved outputs. We have not run the notebooks on Colab ourselves.

The workshop notebooks import the repository's `meridian` package and read `data/`, so in Colab start them with `!git clone https://github.com/benman1/deterministic-ai`, `%cd deterministic-ai` and `!pip install -q .`, then `!pip install -q z3-solver` if the notebook uses the solver.

**In Kaggle**, click the badge, then choose **File**, **Import Notebook**, **GitHub**, and paste the notebook's GitHub address:

- `https://github.com/benman1/deterministic-ai/blob/main/chapters/ch07/ch07_listings.ipynb`
- `https://github.com/benman1/deterministic-ai/blob/main/workshops/deterministic-ai-on-cpus/notebooks/07_policy_check.ipynb`

## Notes

Listing 7.25 and the companion cell before it call a language model through an OpenAI-compatible server at `http://127.0.0.1:8091/v1` (llama.cpp serving Qwen3-4B Q4_K_M with `--reasoning-budget 0`). Colab and Kaggle have no such server: on those platforms either point `base_url` at an OpenAI-compatible server you run, or skip that companion cell and Listings 7.25 and 7.26 (7.26 uses the LLM tier's output); the linking cells and Listings 7.27 to 7.30 run without them.

`ch07_concept_probe.py` needs a transformers release that includes `EmbeddingGemma2TextModel` (5.27 was used), so run it in its own environment.

## Runs

Chapter 7 last run: 27 December 2026 (30 listings and 7 companion cells: the router as one torch module with a fitted temperature, a four-row decision table, the refund policy as named Z3 rules with conflict search, integrated gradients and SHAP with the randomization and deletion checks, a 35-pair contrast set and a head-only refit, the prompted Qwen3 policy runs read from `data/results/26_policy_llm/m2_2026-12-27/`, field extraction in four tiers (patterns with a GeoNames city list, GLiNER, agreement between the two, Qwen3-4B through LangExtract with checks in code) with scenario-cluster bootstrap intervals, a marked-reference link head, and a decision record with an HMAC of the input, replay and an idempotency key on message id and action). The LLM tier needs llama.cpp serving Qwen3-4B Q4_K_M on port 8091 with `--reasoning-budget 0`; it takes about 15 minutes on an M2 and is not exactly repeatable (136 of 200 in this run, 137 in an earlier one). Reruns the same day: `07_policy_check.ipynb`, `ch07_concept_probe.py` (151 of 200, log in `data/results/ch07_concept_probe/`; needs a transformers release with `EmbeddingGemma2TextModel`, 5.27 used) and the Qwen3 policy scripts (all answers identical to the saved run).
