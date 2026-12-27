# %% Listing 7.1: Meridian messages and the pinned encoder
import json, urllib.request
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer, logging

logging.set_verbosity_error(); torch.manual_seed(0)
torch.set_num_threads(4)
URL = ("https://raw.githubusercontent.com/benman1/"
       "deterministic-ai-workshop/main/data/meridian_triage.jsonl")
rows = [json.loads(l) for l in urllib.request.urlopen(URL)]
split = {s: [r for r in rows if r["split"] == s]
         for s in ("train", "calibration", "test")}
labels = sorted({r["label"] for r in rows})
NAME = "BAAI/bge-small-en-v1.5"
REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
tok = AutoTokenizer.from_pretrained(NAME, revision=REV)
enc = AutoModel.from_pretrained(NAME, revision=REV).eval()

# %% Listing 7.2: Encoder and logistic head as one torch module
from sklearn.linear_model import LogisticRegression
F, f32 = torch.nn.functional, torch.float32

class Router(torch.nn.Module):
    def __init__(self, enc, head):
        super().__init__()
        self.enc, self.lin = enc, torch.nn.Linear(384, len(labels))
        self.lin.weight.data = torch.tensor(head.coef_, dtype=f32)
        self.lin.bias.data = torch.tensor(head.intercept_, dtype=f32)
        self.T = 1.0

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.lin(F.normalize(h[:, 0], dim=-1)) / self.T

# %% Listing 7.3: Training the head on frozen embeddings
def embed(texts):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            e = tok(texts[i:i + 32], return_tensors="pt", padding=True,
                    truncation=True)
            h = enc(**e).last_hidden_state[:, 0]
            out.append(F.normalize(h, dim=-1))
    return torch.cat(out).numpy()

X = {s: embed([r["text"] for r in v]) for s, v in split.items()}
y = {s: np.array([labels.index(r["label"]) for r in v])
     for s, v in split.items()}
head = LogisticRegression(max_iter=1000).fit(X["train"], y["train"])
router = Router(enc, head).eval()
test = split["test"]

# %% Listing 7.4: Calibrated route probabilities
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

def logits(texts, model=router):
    e = tok(list(texts), return_tensors="pt", padding=True,
            truncation=True)
    with torch.no_grad():
        return model(e["input_ids"], e["attention_mask"]).numpy()

L, yc = logits([r["text"] for r in split["calibration"]]), y["calibration"]
nll = lambda T: -log_softmax(L / T, 1)[np.arange(len(yc)), yc].mean()
router.T = minimize_scalar(nll, bounds=(0.05, 5), method="bounded").x
probs = lambda texts, model=router: softmax(logits(texts, model), 1)
P = probs([r["text"] for r in test]); pred = P.argmax(1)
print(f"T {router.T:.2f}, right on {(pred == y['test']).sum()} of 200")

# %% Listing 7.5: A decision table that turns a score into an action
TABLE = [
    ("D1", "refund_claim", 0.90, True, "open_refund_case"),
    ("D2", "out_of_scope", 0.80, None, "send_scope_reply"),
    ("D3", "*", 0.80, True, "send_to_team"),
    ("D4", "*", 0.00, None, "send_to_person"),
]

def decide(route, p, has_ref, table=TABLE):
    for rid, r, floor, ref, action in table:
        if r in ("*", route) and p >= floor and ref in (None, has_ref):
            return rid, action

# %% Listing 7.6: Applying the table to the test messages
import re, collections
REF = re.compile(r"\bMER-\d{5}\b")
refs = collections.Counter(len(REF.findall(r["text"])) for r in rows)
print("booking references per message:", dict(refs))
fired = collections.Counter()
for r, p in zip(test, P):
    k = int(p.argmax())
    has_ref = bool(REF.search(r["text"]))
    fired[decide(labels[k], p[k], has_ref)] += 1
for (rid, action), n in sorted(fired.items()):
    print(rid, action, n)

# %% Listing 7.7: The refund policy as named rules
from z3 import And, Bool, Implies, Int, Not, Solver, sat
days, flex, airline = Int("days"), Bool("flex"), Bool("airline")
OUT = ["full", "partial", "deny"]
out = {o: Bool("out_" + o) for o in OUT}
std = And(Not(airline), Not(flex))
POLICY = [
    ("R1 airline cancelled: full", airline, "full"),
    ("R2 flexible, 2+ days: full",
     And(Not(airline), flex, days >= 2), "full"),
    ("R3 standard, 14+ days: full", And(std, days >= 14), "full"),
    ("R4 standard, 2 to 13 days: half",
     And(std, days >= 2, days < 14), "partial"),
    ("R5 under 2 days: none", And(Not(airline), days < 2), "deny"),
]
is_out = lambda o: And(*[out[x] == (x == o) for x in OUT])

# %% Listing 7.8: Checking a proposed outcome against the rules
def check(facts, proposed, policy=POLICY):
    s = Solver()
    for name, cond, o in policy:
        s.assert_and_track(Implies(cond, is_out(o)), name)
    s.add(days == facts["days"], flex == facts["flex"],
          airline == facts["airline"], is_out(proposed))
    if s.check() == sat:
        return "allowed", []
    return "blocked", sorted(str(c) for c in s.unsat_core())

case = dict(days=5, flex=False, airline=False)
print(check(case, "full"))
print(check(case, "partial"))

# %% Listing 7.9: Searching every case for conflicts and gaps
def conflicts(policy):
    found = []
    for i, (ni, ci, oi) in enumerate(policy):
        for nj, cj, oj in policy[i + 1:]:
            s = Solver(); s.add(ci, cj, days >= 0, days <= 365)
            if oi != oj and s.check() == sat:
                found.append((ni, nj, str(s.model())))
    return found

def gap(policy):
    s = Solver()
    s.add(days >= 0, days <= 365, *[Not(c) for _, c, _ in policy])
    return str(s.model()) if s.check() == sat else None

print("conflicts:", conflicts(POLICY), "gap:", gap(POLICY))

# %% Listing 7.10: A hurried edit, and the solver against plain code
import random, time
R2 = ("R2 flexible: full", And(Not(airline), flex), "full")
print("after the edit:", conflicts(POLICY[:1] + [R2] + POLICY[2:]))

def plain(f):
    if f["airline"]: return "full"
    if f["days"] < 2: return "deny"
    return "full" if f["flex"] or f["days"] >= 14 else "partial"

random.seed(0)
cases = [dict(days=random.randint(0, 60), flex=random.random() < 0.3,
              airline=random.random() < 0.15) for _ in range(1000)]
t = time.perf_counter()
ok = sum(check(c, plain(c))[0] == "allowed" for c in cases)
ms = (time.perf_counter() - t) * 1000 / len(cases)
print(f"solver allows plain()'s answer on {ok} of 1000, {ms:.1f} ms each")

# %% Listing 7.11: Integrated gradients for one routing decision
from captum.attr import LayerIntegratedGradients

def ig(text, target, model=router, steps=50):
    e = tok(text, return_tensors="pt")
    ids, mask = e["input_ids"], e["attention_mask"]
    base = torch.full_like(ids, tok.pad_token_id)
    base[0, [0, -1]] = ids[0, [0, -1]]
    lig = LayerIntegratedGradients(model, model.enc.embeddings)
    a, delta = lig.attribute(ids, base, int(target), n_steps=steps,
                             additional_forward_args=(mask,),
                             internal_batch_size=steps,
                             return_convergence_delta=True)
    toks = tok.convert_ids_to_tokens(ids[0])
    return toks, a.sum(-1)[0].detach().numpy(), float(delta)

# %% Listing 7.12: Word scores for the first test message
def words(toks, vals):
    out = []
    for t, v in zip(toks, vals):
        if t in ("[CLS]", "[SEP]"):
            continue
        if t.startswith("##") and out:
            out[-1] = (out[-1][0] + t[2:], out[-1][1] + v)
        else:
            out.append((t, v))
    return out

top = lambda ws, k=5: [(w, round(float(v), 2)) for w, v in
                       sorted(ws, key=lambda x: -abs(x[1]))[:k]]
t = time.perf_counter(); toks, v, delta = ig(test[0]["text"], pred[0])
secs = time.perf_counter() - t
print(f"{secs:.2f} s, delta {delta:.3f}", top(words(toks, v)))

# %% Listing 7.13: SHAP on the same message
import shap
sh = shap.Explainer(lambda t: probs(t), shap.maskers.Text(tok))

def shap_words(text, target):
    s = sh([text], max_evals=500, silent=True)
    return [(w.strip(), x) for w, x in
            zip(s.data[0], s.values[0][:, target]) if w.strip()]

t = time.perf_counter()
sw = shap_words(test[0]["text"], pred[0])
print(f"{time.perf_counter() - t:.2f} s", top(sw))

# %% Listing 7.14: What the router read in its six errors
wrong = np.flatnonzero(pred != y["test"])
for i in wrong:
    toks, v, _ = ig(test[i]["text"], pred[i])
    print(f"{labels[y['test'][i]]} -> {labels[pred[i]]}"
          f" (p {P[i, pred[i]]:.2f})", top(words(toks, v), 3))

# %% Listing 7.15: The nearest training messages to an error
def nearest(i, k=3):
    sims = X["train"] @ X["test"][i]
    for j in np.argsort(-sims)[:k]:
        r = split["train"][j]
        print(f"  {sims[j]:.2f} {r['label']:<16} {r['text'][:50]}")

for i in wrong[:2]:
    print(labels[pred[i]], "|", test[i]["text"][:60])
    nearest(i)

# %% Listing 7.16: The model-randomization check
import copy
from scipy.stats import spearmanr
scrambled = copy.deepcopy(router)
for w in scrambled.enc.parameters():
    torch.nn.init.normal_(w, 0, 0.02)
rho = []
for i in range(30):
    _, a, _ = ig(test[i]["text"], pred[i])
    _, b, _ = ig(test[i]["text"], pred[i], model=scrambled)
    rho.append(spearmanr(np.abs(a[1:-1]), np.abs(b[1:-1]))[0])
print("median rank correlation:", round(float(np.median(rho)), 2))

# %% Listing 7.17: The deletion test
rng = np.random.default_rng(0)
drop_top, drop_rand = [], []
for i in range(30):
    ids = tok(test[i]["text"])["input_ids"]
    _, a, _ = ig(test[i]["text"], pred[i])
    inner = np.arange(1, len(ids) - 1); k = max(1, len(inner) // 10)
    def drop(cut):
        kept = [t for j, t in enumerate(ids) if j not in set(cut)]
        text = tok.decode(kept, skip_special_tokens=True)
        return P[i, pred[i]] - probs([text])[0, pred[i]]
    drop_top.append(drop(inner[np.argsort(-a[1:-1])[:k]]))
    drop_rand.append(drop(rng.choice(inner, k, replace=False)))
print(f"top 10% by IG: {np.mean(drop_top):.2f}, "
      f"random 10%: {np.mean(drop_rand):.2f}")

# %% Listing 7.18: Do integrated gradients and SHAP agree?
same_top, ref_shap, ref_ig = 0, 0, 0
is_ref = lambda w: w.lower().strip("#") in ("mer", "-") or w.isdigit()
for i in range(30):
    toks, a, _ = ig(test[i]["text"], pred[i])
    t_ig = [w for w, _ in top(words(toks, a), 5)]
    t_sh = [w for w, _ in top(shap_words(test[i]["text"], pred[i]), 5)]
    same_top += t_ig[0].lower() == t_sh[0].lower()
    ref_ig += any(is_ref(w) for w in t_ig)
    ref_shap += any(is_ref(w) for w in t_sh)
print(f"same top word in {same_top} of 30 messages")
print(f"booking reference in top 5: IG {ref_ig}, SHAP {ref_shap} of 30")

# %% Listing 7.19: A contrast set built from the explanation
CURL = URL.replace("meridian_triage", "meridian_contrast")
pairs = [json.loads(l) for l in urllib.request.urlopen(CURL)]
pairs = [p for p in pairs if p["split"] == "test"]
a = probs([p["text"] for p in pairs]).argmax(1)
b = probs([p["swapped_text"] for p in pairs]).argmax(1)
ya = np.array([labels.index(p["label"]) for p in pairs])
yb = np.array([labels.index(p["swapped_label"]) for p in pairs])
print(len(pairs), "pairs; originals right:", int((a == ya).sum()),
      "| swaps routed to the new main request:", int((b == yb).sum()),
      "| route unchanged:", int((a == b).sum()))

# %% Listing 7.20: A decision record
import hashlib, datetime
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]
HEAD_V = sha(np.round(head.coef_, 6).tobytes().hex())
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()

def record(msg, table=TABLE):
    p = probs([msg["text"]])[0]; k = int(p.argmax())
    has_ref = bool(REF.search(msg["text"]))
    rid, action = decide(labels[k], p[k], has_ref, table)
    return dict(id=msg["id"], input=sha(msg["text"]), route=labels[k],
                p=round(float(p[k]), 4), rule=rid, action=action,
                encoder=REV[:12], head=HEAD_V,
                table=sha(json.dumps(table)), at=now())

print(json.dumps(record(test[0]), indent=1))

# %% Listing 7.21: Replaying the log
log = [record(m) for m in test]
by_id = {m["id"]: m for m in test}

def replay(log, table=TABLE):
    changed = []
    for old in log:
        new = record(by_id[old["id"]], table)
        if (new["rule"], new["action"]) != (old["rule"], old["action"]):
            changed.append((old["id"], old["action"], new["action"]))
    return changed

print("same versions, decisions changed:", len(replay(log)))
LOWER = [(r[0], r[1], 0.80 if r[0] == "D1" else r[2], *r[3:])
         for r in TABLE]
print("D1 floor 0.90 -> 0.80:", replay(log, LOWER))

# %% Listing 7.22: Executing an action once per idempotency key
done = {}

def execute(rec, refunds):
    key = sha(rec["id"] + rec["action"] + rec["table"])
    if key in done:
        return done[key], "replayed"
    if rec["action"] == "open_refund_case":
        refunds.append(rec["id"])
    done[key] = f"case-{len(done) + 1}"
    return done[key], "executed"

rec = next(r for r in log if r["action"] == "open_refund_case")
refunds = []
print(execute(rec, refunds), execute(rec, refunds), "refunds:", refunds)
