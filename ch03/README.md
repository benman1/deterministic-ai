# Listings for Chapter 3, The small-model landscape: encoders, embeddings and compact LLMs

`ch03_listings.py` holds the chapter's numbered listings as cells that start with `# %% Listing 3.M: title`; `ch03_listings.ipynb` is the same code with the output of the last run saved beside each cell. Run from the repository root:

```
python run_listings.py ch03/ch03_listings.py ch03/ch03_listings.ipynb
```

The listings read the data over HTTPS from this repository, so they run from any folder.

Workshop notebooks this chapter cites (at the repository root): [`00_setup_and_data`](../00_setup_and_data.ipynb), [`11_decision_heads_compared`](../11_decision_heads_compared.ipynb), [`16_same_question_different_answer`](../16_same_question_different_answer.ipynb).

## Runs

Chapter 3 last run: 24 December 2026 (17 listings on an Apple M2, Python 3.11, torch 2.2.2, transformers 4.57.6, qnnpack). Added on 24 December: 3.8 and 3.9 (calibration error against regularization strength), 3.11 (time per message in batches of 32), 3.17 (int8 against fp32 timing); 3.16 now calls torch.ao.quantization.
