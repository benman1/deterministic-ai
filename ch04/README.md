# Listings for Chapter 4, Fine-tuning encoders with classification and scoring heads

`ch04_listings.py` holds the chapter's numbered listings as cells that start with `# %% Listing 4.M: title`; `ch04_listings.ipynb` is the same code with the output of the last run saved beside each cell. Run from the repository root:

```
python run_listings.py ch04/ch04_listings.py ch04/ch04_listings.ipynb
```

The listings read the data over HTTPS from this repository, so they run from any folder.

## Runs

Chapter 4 last run: 26 December 2026 (25 listings; added 4.21 to 4.23, a contrast set of 35 test messages with swapped main requests from `data/meridian_contrast.jsonl`, scored for the frozen baseline, the seed-0 model and five seeds trained with and without 94 swapped training pairs, about 35 minutes; the old 4.21 and 4.22 are now 4.24 and 4.25). Previous run: 25 December 2026 (22 listings: heads, a seeded fine-tuning loop with warmup and best-epoch selection on calibration macro-F1, five seeds of full fine-tuning and of LoRA, class-balanced weights on a skewed training set, a long-thread test, near-duplicates across a random split, a pass/fail contract, negative flips between two models, the training-set hash and CPU time per message), Apple M2 CPU, Python 3.11.18, environment from `requirements.lock` with peft 0.22.0 added; about 45 minutes in all. Full fine-tuning gave 0.975 for seed 0 in two runs and 0.970 in one earlier run with the same seed, so a rerun can move by one test message; timings vary with load.
