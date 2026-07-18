"""creative-ranker — rank ad copy BEFORE you spend. Public demo + full tier."""
import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ab_brand import apply_brand, footer, hero  # noqa: E402
from creativerank.engine import (auc, featurize, fit, load_history_csv,  # noqa: E402
                                 make_synthetic)
from gatekit import call_llm, signup_and_key_gate  # noqa: E402

TOOL = "creative-ranker"

apply_brand("creative-ranker — Rank Ads Before You Spend", "📈")
hero(
    "creative-ranker — five variants written, budget for one",
    "Train a transparent conversion ranker on your creative history and score "
    "new variants before a dollar moves. Every prediction decomposes into "
    "named drivers. Math ranks; the model may only suggest rewrites.",
    chips=["Conversion (not just CTR) prediction — 1905.09931",
           "Interpretable text features + logistic", "Named drivers per variant"],
)

cfg = signup_and_key_gate(
    TOOL,
    "The free demo trains on bundled synthetic history. Unlock to train on "
    "YOUR creative history and rank unlimited variants with export.",
)
full = cfg is not None

st.markdown("---")
src = st.sidebar.radio("Training history",
                       ["Synthetic demo history"] + (["Upload my history"] if full else []))

X = y = None
if src == "Upload my history":
    up = st.file_uploader("History CSV (text, converted[1/0])", type=["csv"])
    if up:
        X, y, _ = load_history_csv(io.StringIO(up.getvalue().decode("utf-8", "replace")))
if X is None:
    X, y, _ = make_synthetic(400, seed=13)
    if src == "Upload my history":
        st.info("Waiting for upload — training on synthetic history meanwhile.")

if len(X) < 30 or len(set(y)) < 2:
    st.error("Need ≥30 rows with both outcomes.")
    st.stop()

split = int(len(X) * 0.75)
model = fit(X[:split], y[:split])
a = auc([model.proba(x) for x in X[split:]], y[split:])

st.metric("Holdout AUC on this history", f"{a:.3f}",
          help="Train/test split 75/25. Synthetic demo history ≈ .77; "
               "your history is the number that matters.")

st.markdown("#### Score new variants")
default = ("Save 30% on your ad budget this quarter\n"
           "Your team ships 2x faster with our platform\n"
           "The ultimate premium world-class solution for discerning buyers\n"
           "BUY NOW!!! BEST DEAL EVER $$$")
raw = st.text_area("One variant per line", default, height=120)
variants = [v for v in raw.splitlines() if v.strip()]
limit = 1000 if full else 5
variants = variants[:limit]

rows = []
for v in variants:
    x = featurize(v)
    rows.append({"variant": v, "p(convert)": round(model.proba(x), 3),
                 "drivers": " · ".join(f"{f} {'+' if c >= 0 else ''}{c:.2f}"
                                       for f, c in model.explain(x))})
df = pd.DataFrame(sorted(rows, key=lambda r: -r["p(convert)"]))
st.dataframe(df, use_container_width=True)

if full:
    st.download_button("⬇️ Download ranking (CSV)", df.to_csv(index=False).encode(),
                       "creative_ranking.csv", "text/csv")
    if cfg.get("provider") != "owner" and cfg.get("key") and len(df):
        if st.button("🪄 Suggest a stronger rewrite of the last-place variant"):
            worst = df.iloc[-1]
            try:
                out = call_llm(
                    cfg, "You rewrite ad copy. Keep the offer identical; add one "
                    "specific number, address the reader, remove hype words. "
                    "Return 3 rewrites, one per line.",
                    f"Variant: {worst['variant']}\nWeaknesses: {worst['drivers']}")
                st.success(out)
                st.caption("Paste them back into the ranker — the rules stay the judge.")
            except Exception as e:  # noqa: BLE001
                st.error(f"Provider call failed: {e}")

with st.expander("Methodology & honest limits"):
    st.markdown(
        "- Interpretable text features (numbers, benefit verbs, urgency, spam "
        "bait, shouting, reader focus, length bands) → transparent logistic. "
        "No embeddings, no black box — every score itemized.\n"
        "- `verify.py` gates: holdout AUC ≥ 0.75 on history with known "
        "patterns, planted winner must beat planted loser, explanations must "
        "name a true driver, same seed → same AUC.\n"
        "- The demo history is synthetic (patterns we planted). Your history "
        "is the only honest training set — and a real holdout or live A/B is "
        "the only honest proof. 1905.09931 is the conversion-prediction "
        "lineage; the trained-attention version is the paid upgrade path."
    )

footer("creative-ranker")
