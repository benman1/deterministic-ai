# %% Listing 5.1: Test messages, route descriptions and a Wilson interval
import json, math, time, urllib.request
import numpy as np

BASE = ("https://raw.githubusercontent.com/benman1/"
        "deterministic-ai-workshop/main/data/")
get = lambda name: urllib.request.urlopen(BASE + name)
rows = [json.loads(l) for l in get("meridian_triage.jsonl")]
split = {s: [r for r in rows if r["split"] == s]
         for s in ("train", "calibration", "test")}
desc = json.load(get("route_descriptions.json"))
labels = sorted(desc)
y = {s: np.array([labels.index(r["label"]) for r in v])
     for s, v in split.items()}
print(len(split["test"]), "test messages,", len(labels), "routes")

# %% Listing 5.2: A Wilson interval for k right out of n
def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round((c - h) / d, 3), round((c + h) / d, 3)

def show(name, pred, truth):
    k = int((np.asarray(pred) == truth).sum())
    print(f"{name}: {k} of {len(truth)}, Wilson {wilson(k, len(truth))}")

# %% Listing 5.3: Route names against route descriptions
from sentence_transformers import SentenceTransformer

enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
emb = lambda t: enc.encode(t, normalize_embeddings=True)
X = {s: emb([r["text"] for r in v]) for s, v in split.items()}
names = [l.replace("_", " ") for l in labels]
texts = [desc[l] for l in labels]
for name, label_text in (("route names", names), ("descriptions", texts)):
    pred = (X["test"] @ emb(label_text).T).argmax(1)
    show(f"bi-encoder, {name}", pred, y["test"])

# %% Listing 5.4: An entailment router
from transformers import pipeline

nli = pipeline("zero-shot-classification", device=-1,
               model="MoritzLaurer/ModernBERT-base-zeroshot-v2.0",
               dtype="float32")
msgs = [r["text"] for r in split["test"]]
t0 = time.time()
out = nli(msgs, candidate_labels=names,
          hypothesis_template="The customer's request is a {}.")
ms = (time.time() - t0) / len(msgs) * 1000
pred = [names.index(o["labels"][0]) for o in out]
show("entailment, route names", pred, y["test"])
print(f"{ms:.0f} ms per message for {len(names)} labels")

# %% Listing 5.5: Cost grows with the number of labels
sample = msgs[:20]
for n in (2, 4, 8):
    t0 = time.time()
    nli(sample, candidate_labels=names[:n],
        hypothesis_template="The customer's request is a {}.")
    ms = (time.time() - t0) / len(sample) * 1000
    print(f"{n} labels: {ms:.0f} ms per message")
t0 = time.time()
emb(sample) @ emb(names).T
print(f"bi-encoder, 8 labels: "
      f"{(time.time() - t0) / len(sample) * 1000:.0f} ms per message")

# %% Listing 5.6: Negation pairs, scored by similarity and by relevance
from sentence_transformers import CrossEncoder

neg = json.load(get("negation_pairs.json"))
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")
for p in ce.model.parameters():
    p.data = p.data.clone()
assert np.isfinite(ce.predict([("a query", "a document")])).all()
qp = "Represent this sentence for searching relevant passages: "
scorers = {"bi-encoder": lambda q, d: (emb([qp + q]) @ emb(d).T)[0],
           "cross-encoder": lambda q, d: ce.predict([(q, x) for x in d])}
frame = lambda d: f"{neg['before']} {d} {neg['after']}"

# %% Listing 5.7: Counting pairs where both queries rank the right document
def paired(score, wrap):
    right = 0
    for p in neg["pairs"]:
        docs = [wrap(p["doc"]), wrap(p["negated_doc"])]
        a, b = score(p["query"], docs), score(p["negated_query"], docs)
        right += int(a[0] > a[1] and b[1] > b[0])
    return right

# %% Listing 5.8: Paired accuracy, one sentence and inside a paragraph
for name, score in scorers.items():
    for where, wrap in (("sentence", lambda d: d), ("paragraph", frame)):
        k = paired(score, wrap)
        n = len(neg["pairs"])
        print(f"{name}, {where}: {k} of {n} pairs, "
              f"Wilson {wilson(k, n)}")

# %% Listing 5.9: None of the above, from independent entailment scores
scope = [n for n in names if n != "out of scope"]
res = nli(msgs, candidate_labels=scope, multi_label=True,
          hypothesis_template="The customer's request is a {}.")
top = np.array([o["scores"][0] for o in res])
best = [labels.index(o["labels"][0].replace(" ", "_")) for o in res]
oos = y["test"] == labels.index("out_of_scope")
for t in (0.5, 0.7, 0.9):
    none = top < t
    ok = (~none & ~oos & (np.array(best) == y["test"])).sum()
    print(f"threshold {t}: {int((none & oos).sum())} of {oos.sum()} "
          f"out-of-scope caught, {ok} of {(~oos).sum()} others routed")

# %% Listing 5.10: Eight labeled messages per route, distinct scenarios
def draw(k, seed):
    rng, picked = np.random.default_rng(seed), []
    for c in range(len(labels)):
        scen = {}
        for i in np.flatnonzero(y["train"] == c):
            scen.setdefault(split["train"][i]["scenario"], []).append(i)
        for s in rng.choice(sorted(scen), k, replace=False):
            picked.append(int(rng.choice(scen[s])))
    return np.array(picked)

hit = lambda p: (np.asarray(p) == y["test"]).mean()

def prototypes(V, lab):
    P = np.stack([V[lab == c].mean(0) for c in range(len(labels))])
    return P / np.linalg.norm(P, axis=1, keepdims=True)

# %% Listing 5.11: Triplets of anchor, same-route and other-route messages
def triplets(ya, n=64):
    a = np.random.randint(len(ya), size=n)
    pos = [np.random.choice(np.flatnonzero(ya == ya[i])) for i in a]
    neg = [np.random.choice(np.flatnonzero(ya != ya[i])) for i in a]
    return a, np.array(pos), np.array(neg)

# %% Listing 5.12: A projection head trained with a margin loss
import torch

def project(Xa, ya, seed, dim=128, steps=300):
    torch.manual_seed(seed), np.random.seed(seed)
    W = torch.nn.Linear(Xa.shape[1], dim)
    opt = torch.optim.Adam(W.parameters(), lr=1e-2)
    x, loss_fn = torch.tensor(Xa), torch.nn.TripletMarginLoss(margin=0.5)
    for _ in range(steps):
        a, p, n = triplets(ya)
        loss_fn(W(x[a]), W(x[p]), W(x[n])).backward()
        opt.step(), opt.zero_grad()
    unit = torch.nn.functional.normalize
    return lambda v: unit(W(torch.tensor(v)), dim=1).detach().numpy()

# %% Listing 5.13: Prototype, projection head and logistic head, five draws
from sklearn.linear_model import LogisticRegression

acc = {"prototype": [], "projection": [], "logistic": []}
for seed in range(5):
    i = draw(8, seed)
    Xa, ya = X["train"][i], y["train"][i]
    P = prototypes(Xa, ya)
    acc["prototype"].append(hit((X["test"] @ P.T).argmax(1)))
    f = project(Xa, ya, seed)
    Q = prototypes(f(Xa), ya)
    acc["projection"].append(hit((f(X["test"]) @ Q.T).argmax(1)))
    clf = LogisticRegression(C=100, max_iter=2000).fit(Xa, ya)
    acc["logistic"].append(hit(clf.predict(X["test"])))
for k, v in acc.items():
    print(f"{k}: mean {np.mean(v):.3f}, "
          f"range {min(v):.3f} to {max(v):.3f}")

# %% Listing 5.14: SetFit on the same five draws
from datasets import Dataset
from setfit import SetFitModel, Trainer, TrainingArguments

setfit, t0 = [], time.time()
for seed in range(5):
    i = draw(8, seed)
    ds = Dataset.from_dict({"text": [split["train"][j]["text"] for j in i],
                            "label": y["train"][i].tolist()})
    model = SetFitModel.from_pretrained("BAAI/bge-small-en-v1.5")
    args = TrainingArguments(batch_size=16, num_iterations=5,
                             num_epochs=1, seed=seed)
    Trainer(model=model, args=args, train_dataset=ds).train()
    setfit.append(hit(model.predict(msgs)))
print("SetFit:", np.round(setfit, 3), f"{time.time() - t0:.0f} s in all")

# %% Listing 5.15: Product reviews for a sentiment comparison
from datasets import load_dataset

stream = load_dataset("fancyzhx/amazon_polarity", split="test",
                      streaming=True).shuffle(seed=0, buffer_size=10_000)
rev = [(r["content"], r["label"]) for r in stream.take(1200)]
rx = emb([t for t, _ in rev])
ry = np.array([l for _, l in rev])
tr, te = slice(0, 800), slice(800, 1200)
print(f"{len(rev)} reviews, {ry.mean():.0%} positive")

# %% Listing 5.16: Zero-shot against trained heads on sentiment
res = nli([t for t, _ in rev[800:]], ["negative", "positive"],
          hypothesis_template="The sentiment of this review is {}.")
show("entailment, no labels",
     [["negative", "positive"].index(o["labels"][0]) for o in res],
     ry[te])
for n in (64, 800):
    clf = LogisticRegression(max_iter=2000).fit(rx[tr][:n], ry[tr][:n])
    show(f"logistic head, {n} labels", clf.predict(rx[te]), ry[te])
