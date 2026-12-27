# Listings for Chapter 6, Calibration, conformal prediction and knowing when not to answer

`ch06_listings.py` holds the chapter's numbered listings as cells that start with `# %% Listing 6.M: title`; `ch06_listings.ipynb` is the same code with the output of the last run saved beside each cell. Run from the repository root:

```
python run_listings.py ch06/ch06_listings.py ch06/ch06_listings.ipynb
```

The listings read the data over HTTPS from this repository, so they run from any folder.

Workshop notebooks this chapter cites (at the repository root): [`14_perplexity_gate`](../14_perplexity_gate.ipynb), [`15_similarity_vs_relevance`](../15_similarity_vs_relevance.ipynb).

## Runs

Chapter 6 last run: 27 December 2026 (18 listings: ECE and Brier for the logistic head, ECE at four bin counts and equal-mass bins, the ECE a calibrated model scores by chance on 200 messages (1,000 redraws at three bin counts), temperature scaling, isotonic scaling on 100 and 20 messages, split conformal sets at three error targets, coverage per route and for boundary messages, the same gate over 500 random calibration halves, label shift toward refund claims, adaptive conformal inference on a stream with the boundary messages last (infinite and empty sets at the ends, as the guarantee requires), an abstention threshold from conformal risk control, precision at 95% recall and AUROC for refund claims, and three intervals for a ridge scoring head on 2,000 Civil Comments rows (`google/civil_comments`, CC0 1.0): constant width, residuals scaled by an out-of-fold spread model, and conformalized quantile regression), Apple M2 CPU, Python 3.11.18, environment from `requirements.lock`; about one minute. The calibration halves use the repository seed 20261030, as notebook 03 does, and reproduce its numbers (T 0.28, cutoff 0.849, coverage 0.985). Listing 6.11 keeps the temperature from listing 6.7 fixed while it redraws the conformal half, so the temperature half and a redrawn conformal half can share messages.
