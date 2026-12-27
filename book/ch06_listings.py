# %% Listing 6.1: Meridian messages and their embeddings
import json, math, urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer

URL = ("https://raw.githubusercontent.com/benman1/"
       "deterministic-ai-workshop/main/data/meridian_triage.jsonl")
rows = [json.loads(l) for l in urllib.request.urlopen(URL)]
split = {s: [r for r in rows if r["split"] == s]
         for s in ("train", "calibration", "test")}
labels = sorted({r["label"] for r in rows})
y = {s: np.array([labels.index(r["label"]) for r in v])
     for s, v in split.items()}
enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
X = {s: enc.encode([r["text"] for r in v], normalize_embeddings=True)
     for s, v in split.items()}

# %% Listing 6.2: Expected calibration error and the Brier score
def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round((p + z * z / (2 * n) - h) / d, 3), round(
        (p + z * z / (2 * n) + h) / d, 3)

def ece(P, y, bins=15, equal_mass=False):
    conf, ok = P.max(1), P.argmax(1) == y
    edges = (np.quantile(conf, np.linspace(0, 1, bins + 1)) if equal_mass
             else np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, bins - 1)
    gaps = [abs(ok[b == i].mean() - conf[b == i].mean()) * (b == i).mean()
            for i in range(bins) if (b == i).any()]
    return sum(gaps)

brier = lambda P, y: ((P - np.eye(P.shape[1])[y]) ** 2).sum(1).mean()

# %% Listing 6.3: How calibrated is the logistic head?
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

head = LogisticRegression(C=1, max_iter=3000).fit(X["train"], y["train"])
Z = {s: head.decision_function(X[s]) for s in X}
P = softmax(Z["test"], 1)
print(f"accuracy {np.mean(P.argmax(1) == y['test']):.3f}, "
      f"mean confidence {P.max(1).mean():.3f}")
print(f"ECE (15 bins) {ece(P, y['test']):.3f}, "
      f"Brier {brier(P, y['test']):.3f}")

# %% Listing 6.4: The same model, five ECE values
loose = LogisticRegression(C=1000, max_iter=5000).fit(X["train"],
                                                      y["train"])
P_loose = softmax(loose.decision_function(X["test"]), 1)
print(f"C=1000 head: accuracy "
      f"{(P_loose.argmax(1) == y['test']).mean():.3f}, "
      f"mean confidence {P_loose.max(1).mean():.3f}")
for bins in (5, 10, 15, 30):
    print(f"equal-width, {bins:2d} bins: "
          f"{ece(P_loose, y['test'], bins):.3f}")
print(f"equal-mass, 15 bins:  "
      f"{ece(P_loose, y['test'], 15, equal_mass=True):.3f}")
print(f"Brier {brier(P_loose, y['test']):.3f}")

# %% Listing 6.5: ECE of a calibrated model on 200 messages
rng = np.random.default_rng(0)
conf, top = P_loose.max(1), P_loose.argmax(1)
for bins in (5, 15, 30):
    sim = []
    for _ in range(1000):
        right = rng.random(len(conf)) < conf
        sim.append(ece(P_loose, np.where(right, top, (top + 1) % 8), bins))
    print(f"{bins:2d} bins: observed {ece(P_loose, y['test'], bins):.3f}, "
          f"calibrated median {np.median(sim):.3f}, "
          f"95th pct {np.percentile(sim, 95):.3f}")

# %% Listing 6.6: Two calibration halves, split by scenario
cal = split["calibration"]
scen = np.array([f"{r['label']}:{r['scenario']}" for r in cal])
uniq = sorted(set(scen))
np.random.default_rng(20261030).shuffle(uniq)
half_T = np.isin(scen, uniq[: len(uniq) // 2])
half_C = ~half_T
yc = y["calibration"]
print(f"temperature half {half_T.sum()}, conformal half {half_C.sum()}")

# %% Listing 6.7: Temperature scaling with one number
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

def nll(t, Zs, ys):
    return -log_softmax(Zs / t, 1)[np.arange(len(ys)), ys].mean()

T = minimize_scalar(nll, bounds=(0.05, 20), method="bounded",
                    args=(Z["calibration"][half_T], yc[half_T])).x
P_T = softmax(Z["test"] / T, 1)
print(f"T = {T:.2f}")
print(f"ECE {ece(P, y['test']):.3f} -> {ece(P_T, y['test']):.3f}, "
      f"Brier {brier(P, y['test']):.3f} -> {brier(P_T, y['test']):.3f}")
print(f"accuracy {np.mean(P_T.argmax(1) == y['test']):.3f}")

# %% Listing 6.8: Isotonic scaling and how it overfits
from sklearn.isotonic import IsotonicRegression

P_cal = softmax(Z["calibration"], 1)
conf_cal = P_cal.max(1)
ok_cal = (P_cal.argmax(1) == yc).astype(float)
for name, mask in (("100 messages", half_T),
                   ("20 messages", np.flatnonzero(half_T)[:20])):
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        conf_cal[mask], ok_cal[mask])
    c = iso.predict(P.max(1))
    print(f"isotonic on {name}: {len(np.unique(c))} distinct values, "
          f"{np.mean(c == 1):.0%} set to 1.0, "
          f"lowest {c.min():.2f}")

# %% Listing 6.9: Split conformal prediction sets
def conformal_q(Pc, yc, alpha):
    s = np.sort(1 - Pc[np.arange(len(yc)), yc])
    k = math.ceil((len(s) + 1) * (1 - alpha))
    return np.inf if k > len(s) else s[k - 1]

P_TC = softmax(Z["calibration"][half_C] / T, 1)
yt = y["test"]
for alpha in (0.02, 0.05, 0.10):
    q = conformal_q(P_TC, yc[half_C], alpha)
    S = P_T >= 1 - q
    size = S.sum(1)
    print(f"alpha {alpha:.2f}: q {q:.3f}, coverage "
          f"{S[np.arange(len(yt)), yt].mean():.3f}, single "
          f"{np.mean(size == 1):.1%}, multi {np.mean(size > 1):.1%}, "
          f"empty {np.mean(size == 0):.1%}")

# %% Listing 6.10: Coverage per route and for boundary messages
q = conformal_q(P_TC, yc[half_C], 0.02)
S = P_T >= 1 - q
cov = S[np.arange(len(yt)), yt]
print(f"all 200: {cov.mean():.3f}, Wilson {wilson(cov.sum(), 200)}")
for i, lab in enumerate(labels):
    if cov[yt == i].mean() < 1:
        print(f"{lab}: {cov[yt == i].sum()} of 25")
bnd = np.array([r["boundary"] for r in split["test"]])
for name, m in (("boundary", bnd), ("other", ~bnd)):
    print(f"{name} messages: {cov[m].sum()} of {m.sum()}, "
          f"Wilson {wilson(cov[m].sum(), m.sum())}")

# %% Listing 6.11: The same gate over 500 calibration draws
refund = labels.index("refund_claim")
rng, cov_all, cov_ref = np.random.default_rng(1), [], []
for _ in range(500):
    hc = ~np.isin(scen, rng.permutation(uniq)[: len(uniq) // 2])
    Pc = softmax(Z["calibration"][hc] / T, 1)
    St = P_T >= 1 - conformal_q(Pc, yc[hc], 0.02)
    c = St[np.arange(len(yt)), yt]
    cov_all.append(c.mean())
    cov_ref.append(c[yt == refund].mean())
for name, v in (("all routes", cov_all), ("refund claims", cov_ref)):
    lo, mid, hi = np.percentile(v, [5, 50, 95])
    print(f"{name}: median {mid:.3f}, 90% of draws {lo:.3f} to "
          f"{hi:.3f}, below 0.98 in {np.mean(np.array(v) < 0.98):.0%}")

# %% Listing 6.12: Coverage when one route floods the traffic
for share in (1 / 8, 0.25, 0.5, 0.75):
    w = np.where(yt == refund, share / 25, (1 - share) / 175)
    print(f"refund claims {share:4.0%} of traffic: "
          f"coverage {np.sum(w * cov):.3f} (target 0.980)")

# %% Listing 6.13: Adaptive conformal inference on a drifting stream
s_cal = np.sort(1 - P_TC[np.arange(half_C.sum()), yc[half_C]])
order = np.argsort(bnd, kind="stable")
def run(gamma, alpha=0.02):
    a, hits = alpha, []
    for i in order:
        q_t = (np.inf if a <= 0 else -np.inf if a >= 1 else
               np.quantile(s_cal, 1 - a, method="higher"))
        hit = 1 - P_T[i, yt[i]] <= q_t
        hits.append(hit)
        a += gamma * (alpha - (not hit))
    return np.array(hits)
for gamma in (0.0, 0.05):
    h = run(gamma)
    print(f"gamma {gamma}: first 160 {h[:160].mean():.3f}, "
          f"last 40 (boundary) {h[160:].mean():.3f}")

# %% Listing 6.14: An abstention threshold from an error budget
conf_c, ok_c = P_TC.max(1), P_TC.argmax(1) == yc[half_C]
conf_t, ok_t = P_T.max(1), P_T.argmax(1) == yt
def crc(budget, n=len(conf_c)):
    for lam in np.sort(np.unique(conf_c)):
        risk = np.mean((conf_c >= lam) & ~ok_c)
        if n / (n + 1) * risk + 1 / (n + 1) <= budget:
            return lam
    return np.inf
for budget in (0.02, 0.05):
    lam = crc(budget)
    act = conf_t >= lam
    print(f"budget {budget:.0%}: threshold {lam:.3f}, automated "
          f"{act.mean():.1%}, wrong and automated "
          f"{np.mean(act & ~ok_t):.1%}")

# %% Listing 6.15: Precision at a fixed recall, and AUROC
from sklearn.metrics import precision_recall_curve, roc_auc_score

truth, score = yt == refund, P_T[:, refund]
prec, rec, thr = precision_recall_curve(truth, score)
i = np.flatnonzero(rec[:-1] >= 0.95)[-1]
print(f"threshold {thr[i]:.3f}: recall {rec[i]:.2f}, "
      f"precision {prec[i]:.2f}, flagged {np.sum(score >= thr[i])}")
print(f"AUROC {roc_auc_score(truth, score):.3f}")

# %% Listing 6.16: A scoring head with a conformal interval
from datasets import load_dataset
from sklearn.linear_model import Ridge

cc = load_dataset("google/civil_comments", split="train",
                  streaming=True).take(3000)
cc = [r for r in cc if 20 < len(r["text"]) < 600][:2000]
cc = [cc[i] for i in np.random.default_rng(0).permutation(len(cc))]
E = enc.encode([r["text"] for r in cc], normalize_embeddings=True)
t = np.array([r["toxicity"] for r in cc])
reg = Ridge(alpha=1.0).fit(E[:1000], t[:1000])
res = np.abs(t[1000:1500] - reg.predict(E[1000:1500]))
width = np.quantile(res, math.ceil(501 * 0.9) / 500, method="higher")
inside = np.abs(t[1500:] - reg.predict(E[1500:])) <= width
print(f"half-width {width:.3f}, coverage {inside.mean():.3f}")
for name, m in ((">= 0.5", t[1500:] >= 0.5), ("< 0.5", t[1500:] < 0.5)):
    print(f"toxicity {name}: {inside[m].sum()} of {m.sum()} inside")

# %% Listing 6.17: Residuals scaled by a difficulty estimate
from sklearn.model_selection import cross_val_predict

oof = cross_val_predict(Ridge(alpha=1.0), E[:1000], t[:1000], cv=5)
sig = Ridge(alpha=1.0).fit(E[:1000], np.abs(t[:1000] - oof))
spread = lambda E_: np.maximum(sig.predict(E_), 0.02)
k = np.quantile(res / spread(E[1000:1500]), math.ceil(501 * 0.9) / 500,
                method="higher")
half = k * spread(E[1500:])
inside = np.abs(t[1500:] - reg.predict(E[1500:])) <= half
toxic = t[1500:] >= 0.5
print(f"coverage {inside.mean():.3f}, median half-width "
      f"{np.median(half):.3f}, toxic {np.median(half[toxic]):.3f}")
print(f"toxicity >= 0.5: {inside[toxic].sum()} of {toxic.sum()} inside")

# %% Listing 6.18: Conformalized quantile regression
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

lo, hi = (HGB(loss="quantile", quantile=a, random_state=0)
          .fit(E[:1000], t[:1000]) for a in (0.05, 0.95))
tc, Ec = t[1000:1500], E[1000:1500]
s = np.maximum(lo.predict(Ec) - tc, tc - hi.predict(Ec))
q = np.quantile(s, math.ceil(501 * 0.9) / 500, method="higher")
L, H = lo.predict(E[1500:]) - q, hi.predict(E[1500:]) + q
inside = (t[1500:] >= L) & (t[1500:] <= H)
print(f"q {q:.3f}, coverage {inside.mean():.3f}, median width "
      f"{np.median(H - L):.3f}, toxic {np.median((H - L)[toxic]):.3f}")
print(f"toxicity >= 0.5: {inside[toxic].sum()} of {toxic.sum()} inside")
