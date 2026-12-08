"""Stage 4 - Claim severity GLM with large-loss treatment.

1. Cap each claim at EUR 50,000. The few claims above are too rare and random to model by factor.
2. Fit a Gamma GLM (log link) to the capped amounts, one row per claim.
3. Add the cost above the cap back as a flat LARGE-LOSS LOADING = total cost / capped cost.
4. Keep only factors that really explain claim size (backward selection with F-tests).

Outputs: outputs/sev_relativities.csv and outputs/sev_model.json
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pricing_utils import (DATA, OUT, FACTORS, GAMMA, BLUE, MUTED, base_levels, backward_select,
                           relativities, lookup, apply_table, show_tests, panel_grid,
                           plot_relativities, save)

CAP = 50_000
claims = pd.read_parquet(DATA / "claims.parquet")
train, test = claims[claims.Set == "train"].copy(), claims[claims.Set == "test"].copy()
amount = train.ClaimAmount

# ---------- 1. Choose the cap ----------
print("Cap (EUR)  | claims above | share of claims | share of cost above the cap")
for cap in (10_000, 20_000, 50_000, 100_000, 200_000):
    above = amount > cap
    print(f"{cap:>10,} | {above.sum():>12} | {above.mean():>15.2%} | "
          f"{(amount - cap).clip(lower=0).sum() / amount.sum():.1%}")

train["Capped"] = amount.clip(upper=CAP)
test["Capped"] = test.ClaimAmount.clip(upper=CAP)
loading = amount.sum() / train.Capped.sum()
print(f"\nCap at EUR {CAP:,}: {(amount > CAP).sum()} claims capped | mean claim EUR {amount.mean():,.0f} "
      f"-> EUR {train.Capped.mean():,.0f} capped | large-loss loading {loading:.3f}")

# ---------- 2. Gamma GLM with backward selection ----------
train["n"] = 1                                               # each row is one claim
base = base_levels(train, FACTORS, "n")                      # base band = most claims
model, kept, tests = backward_select(train, train.Capped, FACTORS, base, GAMMA)
base_sev = np.exp(model.params.Intercept)
print(f"Kept: {kept} | base severity (capped) EUR {base_sev:,.0f} | dispersion {model.scale:.2f}")
print("Final F-tests:\n" + show_tests(tests))

rel = relativities(model, train, kept, base, "n")            # weight = number of claims
rel.to_csv(OUT / "sev_relativities.csv", index=False)
json.dump({"base_sev": base_sev, "base": {f: base[f] for f in kept}, "factors": kept,
           "cap": CAP, "loading": loading}, open(OUT / "sev_model.json", "w"), indent=1)
print("\nSeverity relativities:\n" + rel[["factor", "level", "rel", "lo", "hi"]].round(3).to_string(index=False))

# ---------- 3. Holdout check ----------
for name, d in (("train", train), ("test", test)):
    predicted = base_sev * apply_table(d, lookup(rel))
    print(f"{name}: average capped claim actual EUR {d.Capped.mean():,.0f} vs predicted EUR "
          f"{predicted.mean():,.0f} | uncapped actual EUR {d.ClaimAmount.mean():,.0f} vs predicted "
          f"x loading EUR {predicted.mean() * loading:,.0f}")

# ---------- 4. Charts: mean excess plot (to choose the cap) + relativities ----------
fig, pairs, (excess,) = panel_grid(len(kept), n_single=1, ncols=len(kept) + 1)
for factor, (top, bottom) in zip(kept, pairs):
    plot_relativities(top, bottom, rel[rel.factor == factor], f"Severity: {factor}")

# Mean excess: average amount above u, for claims bigger than u. A rising line = heavy tail.
u = np.quantile(amount, np.linspace(0.5, 0.999, 80))
mean_excess = [(amount[amount > v] - v).mean() for v in u]
excess.plot(u, mean_excess, color=BLUE, lw=2)
excess.set_xscale("log")
excess.axvline(CAP, color=MUTED, ls="--", lw=1)
excess.text(CAP * 0.9, max(mean_excess) * 0.95, f"cap EUR {CAP / 1e3:.0f}k", color=MUTED, ha="right")
excess.set_title("Mean excess: average amount above u", loc="left", fontsize=10, fontweight="bold")
excess.set_xlabel("Threshold u (EUR, log scale)")
excess.set_ylabel("Mean excess (EUR)")
save(fig, "s4_severity.png", f"Severity GLM (Gamma, claims capped at EUR {CAP:,}). "
     "Bars = number of claims ('000)")
