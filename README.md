# creative-ranker — rank ad copy before you spend 📈

**Falsifiable claim, first line:** run `python verify.py` — holdout **AUC ≥
0.75** on history with known planted patterns, a planted known-winner must
outrank a planted known-loser, the winner's explanation must name a genuine
positive driver, and two same-seed runs must match exactly — or the build fails.

**What it is:** five ad variants written, budget for one. creative-ranker
trains a transparent conversion ranker (interpretable text features → pure-
python logistic) on your creative history and scores new variants before a
dollar moves — every prediction decomposed into named drivers. Lineage:
conversion (not just CTR) prediction from ad text, 1905.09931; the trained
conditional-attention version is the documented paid upgrade path.

## Run it
```bash
pip install -r requirements.txt
python verify.py                      # 5 planted-ground-truth gates
streamlit run demo/streamlit_app.py
```
History CSV: `text, converted` (1/0). Sample bundled (synthetic, labeled as such).

## Two tiers
- **Public** — synthetic demo history, rank up to 5 variants with drivers.
- **Full (free, bring your own key)** — sign up, add a key: train on YOUR
  history, unlimited variants, CSV export, model-suggested rewrites (rules
  stay the judge). Keys stay in-session.

Owner secrets: `AHMAD_FULL`, `LEADS_WEBHOOK_URL` / `SUPABASE_*`.

## Honest limits
Demo history is synthetic and says so. Feature-based ranking removes known
losers; only your holdout or a live A/B crowns winners.

---
Built by [Ahmad Bukhari](https://ahmadbukhari.com) · [Book a call](https://calendly.com/ahmadbukhari4245)
