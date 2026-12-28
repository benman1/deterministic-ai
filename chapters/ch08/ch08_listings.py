# %% Listing 8.1: Real Banking77 messages for ten intents
import io, json, urllib.request
import numpy as np, pandas as pd

HF = ("https://huggingface.co/api/datasets/PolyAI/banking77/"
      "parquet/default/{}/0.parquet")
IDS = {11: "card_arrival", 12: "card_delivery_estimate",
       41: "lost_or_stolen_card", 22: "compromised_card",
       25: "declined_card_payment", 15: "card_payment_fee_charged",
       52: "request_refund", 51: "Refund_not_showing_up",
       32: "exchange_rate", 63: "transaction_charged_twice"}
real = {}
for s in ("train", "test"):
    raw = urllib.request.urlopen(HF.format(s)).read()
    df = pd.read_parquet(io.BytesIO(raw))
    real[s] = df[df.label.isin(IDS)].assign(intent=df.label.map(IDS))
print({s: len(d) for s, d in real.items()}, len(IDS), "intents")

# %% Listing 8.2: Three generated sets with their provenance
BASE = ("https://raw.githubusercontent.com/benman1/"
        "deterministic-ai/main/data/")
def load(name):
    url = BASE + "synthetic/" + name + ".jsonl"
    return [json.loads(l) for l in urllib.request.urlopen(url)]

gen = {n: load(n) for n in ("haiku_plain", "haiku_attr", "sonnet_attr")}
for n, rows in gen.items():
    r = rows[0]
    print(f"{n:12} {len(rows)} rows  model={r['model']}  "
          f"prompt={r['prompt']}")
print(gen["haiku_attr"][0]["attrs"])

# %% Listing 8.3: Embeddings, a head and an interval
from scipy.stats import norm
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
embed = lambda t: enc.encode(list(t), normalize_embeddings=True)
fit = lambda X, y: LogisticRegression(C=10, max_iter=3000).fit(X, y)

def wilson(k, n, z=norm.ppf(0.975)):
    p, d = k / n, 1 + z * z / n
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    c = (p + z * z / (2 * n)) / d
    return f"{k}/{n} = {k/n:.3f} [{c - h:.3f}, {c + h:.3f}]"

# %% Listing 8.4: Training on one generator's messages
X = {n: embed(r["text"] for r in rows) for n, rows in gen.items()}
y = {n: np.array([r["intent"] for r in rows]) for n, rows in gen.items()}
i = np.array([r["i"] for r in gen["haiku_attr"]])
tr, held = i < 20, i >= 20
Xreal = embed(real["test"].text)
yreal = real["test"].intent.to_numpy()
head = fit(X["haiku_attr"][tr], y["haiku_attr"][tr])
print(len(y["haiku_attr"][tr]), "training messages, all from Haiku")

# %% Listing 8.5: The three-way test
tests = {"Haiku, held out": (X["haiku_attr"][held],
                             y["haiku_attr"][held]),
         "Sonnet": (X["sonnet_attr"], y["sonnet_attr"]),
         "real Banking77": (Xreal, yreal)}
for name, (Xt, yt) in tests.items():
    ok = head.predict(Xt) == yt
    print(f"{name:16} {wilson(int(ok.sum()), len(ok))}")

# %% Listing 8.6: The same head trained on real messages
Xtr_real = embed(real["train"].text)
ytr_real = real["train"].intent.to_numpy()
ok = fit(Xtr_real, ytr_real).predict(Xreal) == yreal
print(len(ytr_real), "real training messages")
print(f"{'real Banking77':16} {wilson(int(ok.sum()), len(ok))}")

# %% Listing 8.7: Few real messages, with and without synthetic ones
rng = np.random.default_rng(0)
def few(k):
    idx = [rng.choice(np.flatnonzero(ytr_real == c), k, replace=False)
           for c in IDS.values()]
    return np.concatenate(idx)

for k in (5, 20):
    s = few(k)
    for extra in (False, True):
        Xa, ya = Xtr_real[s], ytr_real[s]
        if extra:
            Xa = np.vstack([Xa, X["haiku_attr"][tr]])
            ya = np.concatenate([ya, y["haiku_attr"][tr]])
        ok = fit(Xa, ya).predict(Xreal) == yreal
        print(f"{k:2} real per intent, synthetic={extra!s:5} "
              f"{wilson(int(ok.sum()), len(ok))}")

# %% Listing 8.8: One rare intent filled with synthetic messages
rare = "compromised_card"
keep = (ytr_real != rare) | np.isin(np.arange(len(ytr_real)), few(5))
syn = (y["haiku_attr"] == rare) & tr
for extra in (False, True):
    Xa, ya = Xtr_real[keep], ytr_real[keep]
    if extra:
        Xa = np.vstack([Xa, X["haiku_attr"][syn]])
        ya = np.concatenate([ya, y["haiku_attr"][syn]])
    pred = fit(Xa, ya).predict(Xreal)
    hit = pred[yreal == rare] == rare
    print(f"synthetic={extra!s:5} recall on {rare}: "
          f"{wilson(int(hit.sum()), len(hit))}")

# %% Listing 8.9: An interval on the gain
base = fit(Xtr_real[keep], ytr_real[keep])
more = fit(np.vstack([Xtr_real[keep], X["haiku_attr"][syn]]),
           np.concatenate([ytr_real[keep], y["haiku_attr"][syn]]))
r = yreal == rare
h0 = base.predict(Xreal[r]) == rare
h1 = more.predict(Xreal[r]) == rare
idx = np.random.default_rng(0).integers(0, r.sum(), (10000, r.sum()))
d = h1[idx].mean(1) - h0[idx].mean(1)
lo, hi = np.percentile(d, [2.5, 97.5])
print(f"recall gain {h1.mean() - h0.mean():+.3f}, "
      f"95% interval [{lo:+.3f}, {hi:+.3f}]")
print("right only with synthetic", int((h1 & ~h0).sum()),
      "| right only without", int((h0 & ~h1).sum()))

# %% Listing 8.10: An attribute grid for conditioned generation
import itertools, random

ATTRS = {"tone": ["polite", "curt", "annoyed", "worried"],
         "length": ["one short sentence", "two or three sentences"],
         "detail": ["mentions an amount, date or shop",
                    "no specific details"],
         "style": ["casual, lowercase, a typo", "standard spelling"]}
grid = list(itertools.product(*ATTRS.values()))
rng_grid = random.Random(8)
jobs = [{"intent": c, "attrs": dict(zip(ATTRS, a))}
        for c in IDS.values() for a in rng_grid.sample(grid, 30)]
print(len(grid), "combinations,", len(jobs), "jobs")
print(jobs[0])

# %% Listing 8.11: How varied is each generated set?
from sklearn.feature_extraction.text import CountVectorizer

def variety(name):
    sims = [(X[name][y[name] == c] @ X[name][y[name] == c].T)
            [np.triu_indices(30, 1)].mean() for c in IDS.values()]
    texts = [r["text"] for r in gen[name]]
    grams = CountVectorizer(ngram_range=(2, 2)).fit(texts)
    words = sum(len(t.split()) for t in texts)
    return np.mean(sims), len(grams.vocabulary_) / words

for name in gen:
    sim, distinct = variety(name)
    print(f"{name:12} mean cosine {sim:.3f}, "
          f"distinct 2-grams {distinct:.3f}")

# %% Listing 8.12: Does variety reach the real test set?
for name in ("haiku_plain", "haiku_attr"):
    ok = fit(X[name], y[name]).predict(Xreal) == yreal
    print(f"{name:12} all 300 -> real {wilson(int(ok.sum()), len(ok))}")

# %% Listing 8.13: Checking a contrast set before it counts
URL = BASE + "meridian_contrast.jsonl"
pairs = [json.loads(l) for l in urllib.request.urlopen(URL)]
same = sum(p["label"] == p["swapped_label"] for p in pairs)
def changed(a, b):
    a, b = a.split(), b.split()
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))

edits = np.array([changed(p["text"], p["swapped_text"]) for p in pairs])
print(len(pairs), "pairs; label unchanged in", same)
print("words changed: median", int(np.median(edits)),
      "max", int(edits.max()))

# %% Listing 8.14: The Meridian router and its worst confusion
from collections import Counter

rows = [json.loads(l) for l in
        urllib.request.urlopen(BASE + "meridian_triage.jsonl")]
M = {s: [r for r in rows if r["split"] == s]
     for s in ("train", "calibration", "test")}
XM = {s: embed(r["text"] for r in v) for s, v in M.items()}
yM = {s: np.array([r["label"] for r in v]) for s, v in M.items()}
router = fit(XM["train"], yM["train"])
pred = router.predict(XM["calibration"])
pairs_wrong = Counter(zip(yM["calibration"][pred != yM["calibration"]],
                          pred[pred != yM["calibration"]]))
print(pairs_wrong.most_common(3))

# %% Listing 8.15: Hard negatives that may be mislabeled
hn = [json.loads(l) for l in urllib.request.urlopen(
    BASE + "llm/hard_negatives.jsonl")]
Xhn = embed(h["text"] for h in hn)
yhn = np.array([h["label"] for h in hn])
P = router.predict_proba(Xhn)
other = router.classes_[P.argmax(1)]
doubt = (other != yhn) & (P.max(1) > 0.5)
print(len(hn), "hard negatives;", int((other != yhn).sum()),
      "routed to another label,", int(doubt.sum()), "of them above 0.5")
for h, o in list(zip(np.array(hn)[doubt], other[doubt]))[:2]:
    print(f"  {h['label']} -> {o}: {h['text'][:60]}")

# %% Listing 8.16: Keeping hard negatives only if the real test improves
from scipy.stats import binomtest

aug = fit(np.vstack([XM["train"], Xhn[~doubt]]),
          np.concatenate([yM["train"], yhn[~doubt]]))
pb = router.predict(XM["test"]) == yM["test"]
pa = aug.predict(XM["test"]) == yM["test"]
b, c = int((pa & ~pb).sum()), int((pb & ~pa).sum())
p = binomtest(b, b + c).pvalue if b + c else 1.0
print("without", wilson(int(pb.sum()), 200))
print("with   ", wilson(int(pa.sum()), 200))
print(f"only with right {b}, only without right {c}, McNemar p = {p:.2f}")

# %% Listing 8.17: A skewed live mix and a calibrated router
from scipy.optimize import minimize_scalar
from scipy.special import softmax

yt0 = yM["test"]
w = np.where(yt0 == "out_of_scope", 0.5 / (yt0 == "out_of_scope").sum(),
             0.5 / (yt0 != "out_of_scope").sum())
idx = np.random.default_rng(0).choice(200, 400, p=w)
yt, cls = yt0[idx], router.classes_
prior = pd.Series(yM["train"]).value_counts(normalize=True)[cls].values
live = pd.Series(yt).value_counts(normalize=True).reindex(cls).fillna(0)
Zc = router.decision_function(XM["calibration"])
yc = np.searchsorted(cls, yM["calibration"])
nll = lambda T: -np.log(softmax(Zc / T, 1)[np.arange(200), yc]).mean()
T = minimize_scalar(nll, bounds=(0.05, 5), method="bounded").x
print(f"out_of_scope share {prior[2]:.3f} -> {live.iloc[2]:.3f}",
      f"temperature {T:.2f}")

# %% Listing 8.18: Prior correction before and after calibration
def em_prior(P, prior, steps=100):
    q = prior.copy()
    for _ in range(steps):
        R = P * q / prior
        q = (R / R.sum(1, keepdims=True)).mean(0)
    return q

Z = router.decision_function(XM["test"][idx])
for temp in (1.0, T):
    P = softmax(Z / temp, 1)
    for name, q in (("none", prior), ("known", live.values),
                    ("estimated", em_prior(P, prior))):
        R = P * q / prior
        acc = (cls[R.argmax(1)] == yt).mean()
        print(f"T={temp:.2f} {name:9} accuracy {acc:.3f}")

# %% Listing 8.19: How much the wordings of one scenario overlap
ok = (router.predict(XM["test"]) == yM["test"]).astype(float)
groups = np.array([r["label"] + r["id"].rsplit("-", 1)[0]
                   for r in M["test"]])
naive = ok.std(ddof=1) / np.sqrt(len(ok))
dev = pd.Series(ok - ok.mean()).groupby(groups).sum()
cl = np.sqrt((dev ** 2).sum()) / len(ok)
print(f"{len(dev)} scenarios, {len(ok)} messages")
print(f"naive SE {naive:.4f}, clustered SE {cl:.4f}, "
      f"design effect {(cl / naive) ** 2:.2f}")

# %% Listing 8.20: A cluster bootstrap interval for accuracy
by = {g: ok[groups == g] for g in np.unique(groups)}
names = list(by)
rb = np.random.default_rng(0)
pick = lambda: [by[g] for g in rb.choice(names, len(names))]
accs = [np.concatenate(pick()).mean() for _ in range(5000)]
lo, hi = np.percentile(accs, [2.5, 97.5])
print(f"accuracy {ok.mean():.3f}, cluster bootstrap [{lo:.3f}, {hi:.3f}]")
print("Wilson, treating messages as independent:",
      wilson(int(ok.sum()), len(ok)))

# %% Listing 8.21: Searching for near copies between sets
from sklearn.feature_extraction.text import CountVectorizer as CV

def near(A, B, t=0.9):
    return int(((A @ B.T).max(1) >= t).sum())

def shared_10grams(a, b):
    v = CV(ngram_range=(10, 10), analyzer="word").fit(a)
    return int((v.transform(b).sum(1) > 0).sum())

H, S = X["haiku_attr"], X["sonnet_attr"]
src = [r["text"] for r in gen["haiku_attr"]]
tgt = [r["text"] for r in gen["sonnet_attr"]]
print("Sonnet messages with a near copy in Haiku's set:", near(S, H))
print("Sonnet messages sharing a 10-word run:", shared_10grams(src, tgt))
print("real test messages with a near copy:", near(Xreal, H))

# %% Listing 8.22: A provenance record for every generated example
import hashlib

def record(row, template, parent=None):
    text = template.format(**row.get("attrs") or {}, intent=row["intent"])
    return {"id": f"{row['model']}:{row['intent']}:{row['i']}",
            "text": row["text"], "label": row["intent"],
            "model": row["model"], "created": row["created"],
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "attrs": row.get("attrs"), "parent": parent}

T = "Write one {tone} message about {intent}: {length}, {detail}, {style}."
rec = [record(r, T) for r in gen["haiku_attr"]]
print(json.dumps(rec[0], indent=1))

# %% Listing 8.23: A dataset fingerprint that shows any edit
def fingerprint(records):
    lines = sorted(json.dumps(r, sort_keys=True) for r in records)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]

print("stored  ", fingerprint(rec))
edited = [dict(r) for r in rec]
edited[7]["label"] = "request_refund"
print("one edit", fingerprint(edited))
