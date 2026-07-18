"""creative-ranker engine — ad-copy conversion ranking from interpretable text
features + a transparent logistic head.

Lineage: multi-task conditional-attention conversion prediction from ad text
(1905.09931) — predicts conversions, not just clicks. Free-stack version:
named text features (numbers, benefit verbs, urgency, shouting, reader focus,
length bands) into a pure-python logistic. Every ranking decomposes into
drivers. Math ranks; a model may only phrase copy suggestions (full tier).
"""
from __future__ import annotations

import math
import random
import re

FEATURES = [
    "has_number", "has_money_or_pct", "benefit_verbs", "urgency_words",
    "spam_words", "shouting_caps", "exclamations", "questions",
    "reader_focus", "len_sweet_spot", "too_long", "word_count",
]

_BENEFIT = ["save", "cut", "grow", "boost", "unlock", "double", "get", "win",
            "free", "learn", "ship", "faster", "easier"]
_URGENCY = ["now", "today", "limited", "hurry", "last chance", "ends", "only"]
_SPAM = ["buy now", "click here", "act now", "100% free", "guaranteed",
         "best deal ever", "$$$", "winner"]


def featurize(text: str) -> list[float]:
    t = text.strip()
    low = t.lower()
    words = low.split()
    caps = [w for w in re.findall(r"\b[A-Z]{3,}\b", t)
            if w not in {"AI", "API", "CRM", "ROI", "USA"}]
    n = len(t)
    return [
        1.0 if re.search(r"\d", t) else 0.0,
        1.0 if re.search(r"(%|\$[\d,]+|\d+x)", low) else 0.0,
        float(sum(1 for b in _BENEFIT if re.search(rf"\b{b}\b", low))),
        float(sum(1 for u in _URGENCY if u in low)),
        float(sum(1 for s in _SPAM if s in low)),
        float(len(caps)),
        float(t.count("!")),
        float(t.count("?")),
        1.0 if re.search(r"\byou(r)?\b", low) else 0.0,
        1.0 if 25 <= n <= 90 else 0.0,
        1.0 if n > 140 else 0.0,
        float(len(words)),
    ]


# ---------------------------------------------------- logistic (pure python)
class Model:
    def __init__(self, w, b, mean, std):
        self.w, self.b, self.mean, self.std = w, b, mean, std

    def _z(self, x):
        return [(v - m) / s for v, m, s in zip(x, self.mean, self.std)]

    def proba(self, x):
        z = self.b + sum(wi * zi for wi, zi in zip(self.w, self._z(x)))
        return 1 / (1 + math.exp(-max(-30, min(30, z))))

    def explain(self, x, k=3):
        contribs = [(f, wi * zi) for f, wi, zi in zip(FEATURES, self.w, self._z(x))]
        return sorted(contribs, key=lambda t: -abs(t[1]))[:k]


def fit(X, y, epochs=300, lr=0.5, seed=7) -> Model:
    n, d = len(X), len(X[0])
    mean = [sum(r[j] for r in X) / n for j in range(d)]
    std = [max(1e-6, math.sqrt(sum((r[j] - mean[j]) ** 2 for r in X) / n)) for j in range(d)]
    Z = [[(r[j] - mean[j]) / std[j] for j in range(d)] for r in X]
    rng = random.Random(seed)
    w = [rng.uniform(-0.01, 0.01) for _ in range(d)]
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for zr, yi in zip(Z, y):
            p = 1 / (1 + math.exp(-max(-30, min(30, b + sum(wi * zi for wi, zi in zip(w, zr))))))
            e = p - yi
            for j in range(d):
                gw[j] += e * zr[j]
            gb += e
        for j in range(d):
            w[j] -= lr * gw[j] / n
        b -= lr * gb / n
    return Model(w, b, mean, std)


def auc(scores, y):
    import bisect
    pos = sorted(s for s, yi in zip(scores, y) if yi == 1)
    neg = sorted(s for s, yi in zip(scores, y) if yi == 0)
    if not pos or not neg:
        return 0.5
    wins = ties = 0
    for p in pos:
        wins += bisect.bisect_left(neg, p)
        ties += bisect.bisect_right(neg, p) - bisect.bisect_left(neg, p)
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


# --------------------------------------------------- synthetic ad history
_GOOD_BITS = ["Save {n}% on {thing}", "Cut {thing} costs {n}% this quarter",
              "Your team ships {n}x faster with {thing}",
              "Get {n} weeks of {thing} free", "How you cut {thing} waste {n}%"]
_BAD_BITS = ["BUY NOW!!! BEST DEAL EVER on {thing}", "ACT NOW {thing} $$$",
             "Click here for GUARANTEED {thing}!!!",
             "The ultimate premium world-class {thing} solution for the discerning "
             "enterprise buyer seeking excellence and synergy in their journey",
             "{thing}."]
_THINGS = ["cloud spend", "ad budget", "support queue", "AI bill", "CRM chaos",
           "invoices", "onboarding", "payroll ops"]


def make_synthetic(n=400, seed=13):
    rng = random.Random(seed)
    X, y, texts = [], [], []
    for _ in range(n):
        good = rng.random() < 0.5
        tmpl = rng.choice(_GOOD_BITS if good else _BAD_BITS)
        text = tmpl.format(n=rng.choice([15, 20, 30, 45, 2, 3]), thing=rng.choice(_THINGS))
        x = featurize(text)
        base = 0.78 if good else 0.18
        noise = (rng.random() - 0.5) * 0.24
        y.append(1 if rng.random() < base + noise else 0)
        X.append(x)
        texts.append(text)
    return X, y, texts


def load_history_csv(f):
    import csv
    text = f.read() if hasattr(f, "read") else open(f, encoding="utf-8").read()
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    X, y, texts = [], [], []
    for r in csv.DictReader(text.splitlines()):
        t = (r.get("text") or r.get("creative") or "").strip()
        lab = (r.get("converted") or r.get("label") or "").strip().lower()
        if not t:
            continue
        texts.append(t)
        X.append(featurize(t))
        y.append(1 if lab in ("1", "true", "yes", "won") else 0)
    return X, y, texts
