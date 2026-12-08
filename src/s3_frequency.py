"""Stage 3 - Claim frequency GLM.

Model: ClaimNb ~ Poisson,  log(expected claims) = log(Exposure) + b0 + b(band of each factor)
- log(Exposure) is an OFFSET (coefficient fixed at 1): expected claims grow with time on cover.
- exp(b) for each band is its RELATIVITY: the multiplier vs that factor's base band.
So: expected claims per year = base frequency x relativity(DrivAge) x relativity(VehAge) x ...

Outputs: outputs/freq_relativities.csv and outputs/freq_model.json (base frequency, base bands)
"""
import json
import numpy as np
import pandas as pd
from pricing_utils import (DATA, OUT, FACTORS, POISSON, base_levels, backward_select, relativities,
                           lookup, apply_table, one_way_table, show_tests, panel_grid, plot_relativities, save)

policies = pd.read_parquet(DATA / "policies.parquet")
train, test = policies[policies.Set == "train"], policies[policies.Set == "test"]

# ---------- 1. Fit ----------
# Policies with identical factors are added together (sum of claims, sum of exposure).
# The Poisson estimates are exactly the same, but 146k rows instead of 542k: faster, less memory.
grouped = train.groupby(FACTORS, observed=True)[["ClaimNb", "Exposure"]].sum().reset_index()
base = base_levels(train, FACTORS, "Exposure")               # base band = most exposure
model, kept, tests = backward_select(grouped, grouped.ClaimNb, FACTORS, base, POISSON,
                                     offset=np.log(grouped.Exposure), scale="X2")  # quasi-Poisson
base_freq = np.exp(model.params.Intercept)
print(f"Base bands: {base}")
print(f"Base frequency {base_freq:.4f} claims/yr | dispersion {model.scale:.2f} "
      "(above 1 = overdispersed, so quasi-Poisson standard errors)")
print("\nDrop-one tests (bigger deviance drop = more important factor):\n" + show_tests(tests))

# ---------- 2. Relativities, compared with the raw one-way relativities ----------
rel = relativities(model, train, kept, base, "Exposure")
one_way = []
for f in kept:
    observed = one_way_table(train, f).freq
    one_way.extend(observed / observed[base[f]])             # one-way relativity vs base band
rel["one_way"] = one_way
rel.to_csv(OUT / "freq_relativities.csv", index=False)
json.dump({"base_freq": base_freq, "base": base, "factors": kept, "dispersion": model.scale},
          open(OUT / "freq_model.json", "w"), indent=1)
print("\nGLM vs one-way relativities (selected):")
print(rel[rel.factor.isin(["DrivAge", "BonusMalus", "VehGas"])]
      [["factor", "level", "rel", "lo", "hi", "one_way"]].round(3).to_string(index=False))

# ---------- 3. Holdout check: does it predict the test set as well as the train set? ----------
average = train.ClaimNb.sum() / train.Exposure.sum()
for name, d in (("train", train), ("test", test)):
    predicted = d.Exposure * base_freq * apply_table(d, lookup(rel))
    deviance = POISSON.deviance(d.ClaimNb, predicted)
    null_deviance = POISSON.deviance(d.ClaimNb, d.Exposure * average)    # one rate for everyone
    print(f"{name}: predicted claims {predicted.sum():,.0f} vs actual {d.ClaimNb.sum():,} | "
          f"deviance explained {1 - deviance / null_deviance:.2%}")

# ---------- 4. Chart ----------
fig, pairs, _ = panel_grid(len(kept))
for factor, (top, bottom) in zip(kept, pairs):
    r = rel[rel.factor == factor]
    plot_relativities(top, bottom, r, factor, one_way=r.one_way)
pairs[0][0].legend(frameon=False, fontsize=8)
save(fig, "s3_freq_relativities.png", "Claim frequency GLM: relativity vs base band (* = base). "
     "Grey = one-way, blue = GLM; bars = exposure ('000 yrs)")
