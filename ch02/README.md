# Listings for Chapter 2, Evaluation first: measuring AI systems with honest uncertainty

`ch02_listings.py` holds the chapter's numbered listings as cells that start with `# %% Listing 2.M: title`; `ch02_listings.ipynb` is the same code with the output of the last run saved beside each cell. Run from the repository root:

```
python run_listings.py ch02/ch02_listings.py ch02/ch02_listings.ipynb
```

The listings read the data over HTTPS from this repository, so they run from any folder.

Workshop notebooks this chapter cites (at the repository root): [`17_grounding_checkers`](../17_grounding_checkers.ipynb).

## Runs

Chapter 2 last run: 25 December 2026 (16 listings, after cutting old listings 2.5 to 2.7 on interval coverage and the percentile bootstrap, and old 2.18 to 2.20 on two independent rates, the z-test and a p95 permutation test, to shorten the chapter; the rest are renumbered and listing 2.13 now imports `binom` itself), Apple M2, Python 3.11.18, environment installed from `requirements.lock`; the p95 timing in listing 2.12 printed 13 ms. The cut code is in the git history before this date.
