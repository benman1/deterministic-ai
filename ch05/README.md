# Listings for Chapter 5, Zero-shot routing, selection and contrastive adaptation

`ch05_listings.py` holds the chapter's numbered listings as cells that start with `# %% Listing 5.M: title`; `ch05_listings.ipynb` is the same code with the output of the last run saved beside each cell. Run from the repository root:

```
python run_listings.py ch05/ch05_listings.py ch05/ch05_listings.ipynb
```

The listings read the data over HTTPS from this repository, so they run from any folder.

Workshop notebooks this chapter cites (at the repository root): [`15_similarity_vs_relevance`](../15_similarity_vs_relevance.ipynb).

## Runs

Chapter 5 last run: 26 December 2026 (16 listings: route names against descriptions with a bi-encoder, an entailment router and its cost per label, negation pairs scored by a bi-encoder and a cross-encoder, a none-of-the-above threshold, prototype, projection head, logistic head and SetFit on the same five draws of eight messages per route, and zero-shot against trained heads on amazon_polarity sentiment), Apple M2 CPU, Python 3.11.18, environment from `requirements.lock`; about 25 minutes. The entailment model loads with `dtype="float32"` because its checkpoint is stored in half precision. Listing 5.6 copies the cross-encoder weights and asserts a finite score: with torch 2.2.2 on Apple silicon the weights as loaded returned NaN scores and the cross-encoder scored 0 of 12 pairs without an error. Listing 5.6 reads `data/negation_pairs.json`; timings vary with load.
