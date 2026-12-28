"""Chapter 7 companion: route Meridian messages with Universal Concept Encoder features.

Encodes all 1,200 messages with klpeng/uce-gemma (Apache-2.0) as binary concept vectors,
fits logistic regression on the training split, picks C on the calibration split, scores the
test split once, and prints the four concepts with the largest weight per route.
Run: python chapters/ch07/ch07_concept_probe.py  (about four minutes on an M2 CPU; downloads the model once).
"""
import sys, json, time, urllib.request
import numpy as np
from huggingface_hub import snapshot_download
from sklearn.linear_model import LogisticRegression

d = snapshot_download("klpeng/uce-gemma")
sys.path.insert(0, d)
from uce_gemma import UCEGemma

URL = ("https://raw.githubusercontent.com/benman1/"
       "deterministic-ai/main/data/meridian_triage.jsonl")
rows = [json.loads(l) for l in urllib.request.urlopen(URL)]
labels = sorted({r["label"] for r in rows})
m = UCEGemma.from_pretrained(d, device="cpu")
t = time.time()
X = m.encode([r["text"] for r in rows], binary=True, batch_size=16)
X = X.tocsr() if hasattr(X, "tocsr") else X
sec = time.time() - t
print(f"{len(rows)} messages in {sec:.0f} s ({1000 * sec / len(rows):.0f} ms each),",
      f"{X.shape[1]} concepts, {X.sum(1).mean():.1f} active per message", flush=True)
idx = {s: [i for i, r in enumerate(rows) if r["split"] == s]
       for s in ("train", "calibration", "test")}
y = np.array([labels.index(r["label"]) for r in rows])
fit = lambda C: LogisticRegression(C=C, max_iter=3000).fit(X[idx["train"]], y[idx["train"]])
score = lambda clf, s: int((clf.predict(X[idx[s]]) == y[idx[s]]).sum())
cal = {C: score(fit(C), "calibration") for C in (0.1, 1, 10)}
best = max(cal, key=cal.get)
clf = fit(best)
print("calibration right of 200 by C:", cal, "| chosen C:", best, flush=True)
print(f"test: {score(clf, 'test')} of 200", flush=True)
cd = m.concept_dict
for k, lab in enumerate(labels):
    top = np.argsort(clf.coef_[k])[-4:][::-1]
    names = [str(cd.get(int(j), cd.get(str(int(j)), {})).get("label", j)) for j in top]
    print(lab, "|", "; ".join(names), flush=True)
