# Listings for Chapter 7, Controllable and explainable decisions

`ch07_listings.py` holds the chapter's numbered listings as cells that start with `# %% Listing 7.M: title`; `ch07_listings.ipynb` is the same code with the output of the last run saved beside each cell. Run from the repository root:

```
python run_listings.py ch07/ch07_listings.py ch07/ch07_listings.ipynb
```

The listings read the data over HTTPS from this repository, so they run from any folder.

Other files: `ch07_concept_probe.py`, `ch07_token_head.py` (see each file's docstring).

Workshop notebooks this chapter cites (at the repository root): [`07_policy_check`](../07_policy_check.ipynb).

## Runs

Chapter 7 last run: 27 December 2026 (30 listings and 7 companion cells: the router as one torch module with a fitted temperature, a four-row decision table, the refund policy as named Z3 rules with conflict search, integrated gradients and SHAP with the randomization and deletion checks, a 35-pair contrast set and a head-only refit, the prompted Qwen3 policy runs read from `data/results/26_policy_llm/m2_2026-12-27/`, field extraction in four tiers (patterns with a GeoNames city list, GLiNER, agreement between the two, Qwen3-4B through LangExtract with checks in code) with scenario-cluster bootstrap intervals, a marked-reference link head, and a decision record with an HMAC of the input, replay and an idempotency key on message id and action). The LLM tier needs llama.cpp serving Qwen3-4B Q4_K_M on port 8091 with `--reasoning-budget 0`; it takes about 15 minutes on an M2 and is not exactly repeatable (136 of 200 in this run, 137 in an earlier one). Reruns the same day: `07_policy_check.ipynb`, `ch07_concept_probe.py` (151 of 200, log in `data/results/ch07_concept_probe/`; needs a transformers release with `EmbeddingGemma2TextModel`, 5.27 used) and the Qwen3 policy scripts (all answers identical to the saved run).
