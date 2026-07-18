#!/usr/bin/env python3
"""creative-ranker verification — planted ground truth, benchmark that can fail.

  1. Holdout AUC >= 0.75 on synthetic history with known good/bad patterns.
  2. Planted known-winner outranks planted known-loser.
  3. Explanation for the winner names a genuine positive driver.
  4. Determinism: same seed, identical AUC twice.
  5. Feature extractor sanity: spam text lights spam features, clean doesn't.
"""
import sys

sys.path.insert(0, "src")
from creativerank.engine import (FEATURES, auc, featurize, fit,  # noqa: E402
                                 make_synthetic)

FAILURES = []


def g(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {msg}" if msg else ""))
    if not ok:
        FAILURES.append(name)


X, y, _ = make_synthetic(600, seed=13)
split = 420
m = fit(X[:split], y[:split])
scores = [m.proba(x) for x in X[split:]]
a = auc(scores, y[split:])
g("holdout AUC >= 0.75", a >= 0.75, f"AUC={a:.3f}")

winner = "Save 30% on your ad budget this quarter"
loser = "BUY NOW!!! BEST DEAL EVER $$$ CLICK HERE!!!"
pw, pl = m.proba(featurize(winner)), m.proba(featurize(loser))
g("planted winner outranks planted loser", pw > pl,
  f"winner={pw:.3f} loser={pl:.3f}")

drivers = [f for f, c in m.explain(featurize(winner)) if c > 0]
g("winner explanation names a positive driver",
  any(f in ("has_number", "has_money_or_pct", "benefit_verbs", "reader_focus",
            "len_sweet_spot") for f in drivers), f"{drivers}")

X2, y2, _ = make_synthetic(600, seed=13)
m2 = fit(X2[:420], y2[:420])
a2 = auc([m2.proba(x) for x in X2[420:]], y2[420:])
g("deterministic (same seed, same AUC)", abs(a - a2) < 1e-9, f"{a:.6f}")

fspam = dict(zip(FEATURES, featurize(loser)))
fclean = dict(zip(FEATURES, featurize(winner)))
g("extractor sanity (spam lights spam features only)",
  fspam["spam_words"] >= 2 and fspam["shouting_caps"] >= 1
  and fclean["spam_words"] == 0 and fclean["has_number"] == 1,
  f"spam={fspam['spam_words']}/{fspam['shouting_caps']} clean={fclean['spam_words']}")

print()
if FAILURES:
    print(f"VERIFY FAILED — {len(FAILURES)} gate(s): {FAILURES}")
    sys.exit(1)
print(f"VERIFY PASSED — AUC {a:.3f}; winner {pw:.2f} vs loser {pl:.2f}.")
