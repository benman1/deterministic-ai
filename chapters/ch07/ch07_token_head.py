"""Chapter 7 companion script: a token-classification head on bge-small.

Trains on the 200 labeled training messages in data/meridian_fields.jsonl
and scores the 200 test messages with the same strict span F1 as
Listing 7.11. Run from the repository root:

    python chapters/ch07/ch07_token_head.py

About a minute of training on a laptop CPU (four threads).
"""
import collections, json, random, time
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

torch.set_num_threads(4); torch.manual_seed(0); random.seed(0)
ROOT = Path(__file__).resolve().parents[2] / "data"
TEXT = {r["id"]: r["text"] for r in map(json.loads,
        open(ROOT / "meridian_triage.jsonl"))}
fields = [json.loads(l) for l in open(ROOT / "meridian_fields.jsonl")]
gold = {s: {f["id"]: [tuple(x) for x in f["spans"]] for f in fields
            if f["split"] == s} for s in ("train", "test")}
TYPES = ["BOOKING_REF", "DATE", "CITY", "AMOUNT"]
TAGS = ["O"] + [f"{p}-{t}" for t in TYPES for p in "BI"]
NAME = "BAAI/bge-small-en-v1.5"
REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
tok = AutoTokenizer.from_pretrained(NAME, revision=REV)


def char_spans(text, spans):
    out, used = [], set()
    for kind, s in spans:
        k = text.find(s)
        while k in used:
            k = text.find(s, k + 1)
        used.add(k)
        out.append((k, k + len(s), kind))
    return out


def encode(text, spans):
    e = tok(text, return_offsets_mapping=True)
    tags = []
    for a, b in e.pop("offset_mapping"):
        if a == b:
            tags.append(-100)
            continue
        tag = "O"
        for s, f, kind in char_spans(text, spans):
            if a >= s and b <= f:
                tag = ("B-" if a == s else "I-") + kind
        tags.append(TAGS.index(tag))
    e["labels"] = tags
    return e


def decode(model, text):
    e = tok(text, return_offsets_mapping=True, return_tensors="pt")
    offsets = e.pop("offset_mapping")[0].tolist()
    with torch.no_grad():
        best = model(**e).logits[0].argmax(-1).tolist()
    out, cur = [], None
    for (a, b), y in zip(offsets, best):
        if a == b:
            continue
        tag = TAGS[y]
        if tag.startswith("I-") and cur and cur[2] == tag[2:]:
            cur[1] = b
        elif tag == "O":
            if cur:
                out.append(cur)
            cur = None
        else:
            if cur:
                out.append(cur)
            cur = [a, b, tag[2:]]
    if cur:
        out.append(cur)
    return [(kind, text[a:b]) for a, b, kind in out]


def span_f1(pred, part="test"):
    hit, size, whole = collections.Counter(), collections.Counter(), 0
    for i, g in gold[part].items():
        G, Q = collections.Counter(g), collections.Counter(pred[i])
        for (k, _), n in (G & Q).items():
            hit[k] += 2 * n
        for (k, _), n in (G + Q).items():
            size[k] += n
        whole += G == Q
    return {k: round(hit[k] / max(1, size[k]), 2) for k in TYPES}, whole


X = [encode(TEXT[i], s) for i, s in gold["train"].items()]
model = AutoModelForTokenClassification.from_pretrained(
    NAME, revision=REV, num_labels=len(TAGS))
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
t0 = time.time()
for epoch in range(15):
    random.shuffle(X)
    model.train()
    for k in range(0, len(X), 16):
        batch = X[k:k + 16]
        n = max(len(x["input_ids"]) for x in batch)
        b = tok.pad([{k2: v for k2, v in x.items() if k2 != "labels"}
                     for x in batch], return_tensors="pt")
        b["labels"] = torch.tensor([x["labels"] + [-100] * (n - len(x["labels"]))
                                    for x in batch])
        model(**b).loss.backward()
        opt.step()
        opt.zero_grad()
    print(f"epoch {epoch} done, {time.time() - t0:.0f} s", flush=True)
model.eval()
t0 = time.time()
pred = {i: decode(model, TEXT[i]) for i in gold["test"]}
print(f"{(time.time() - t0) / len(pred) * 1e3:.0f} ms per message")
print("token head", *span_f1(pred))
