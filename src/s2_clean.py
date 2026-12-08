"""Stage 2 - Clean the data, band the rating factors, split into train and test.

Outputs (data/):
  policies.parquet : one row per policy - banded factors, claims, total claim cost, train/test
  claims.parquet   : one row per claim  - amount + its policy's banded factors (for severity)
"""
import numpy as np
import pandas as pd
from scipy.stats.contingency import association
from pricing_utils import (DATA, FACTORS, load_french, band_french, one_way_table,
                           panel_grid, plot_one_way, save)

freq, sev = load_french()

# ---------- 1. Fix data errors ----------
freq["Exposure"] = freq.Exposure.clip(upper=1)               # a policy record can't exceed 1 year
freq["ClaimNb"] = freq.ClaimNb.clip(upper=4).astype(int)     # 5-16 claims a year = almost surely errors

# ---------- 2. Band the factors, add claim cost, split 80/20 ----------
policies = freq[["IDpol", "Exposure", "ClaimNb"]].join(band_french(freq))
cost = sev.groupby("IDpol").ClaimAmount.sum().rename("ClaimCost")
policies = policies.merge(cost, on="IDpol", how="left").fillna({"ClaimCost": 0})

rng = np.random.default_rng(42)                              # fixed seed: same split every run
policies["Set"] = np.where(rng.random(len(policies)) < 0.8, "train", "test")
claims = sev.merge(policies[["IDpol", "Set"] + FACTORS], on="IDpol")

policies.to_parquet(DATA / "policies.parquet")
claims.to_parquet(DATA / "claims.parquet")

# ---------- 3. Checks ----------
print(f"Policies {len(policies):,} | claims {policies.ClaimNb.sum():,} | claim records {len(claims):,}")
split = policies.groupby("Set")[["Exposure", "ClaimNb", "ClaimCost"]].sum()
split["freq"] = split.ClaimNb / split.Exposure
split["avg_claim"] = split.ClaimCost / split.ClaimNb
print("\nTrain vs test (should look alike):\n" + split.round(4).to_string())

train = policies[policies.Set == "train"]
print("\nExposure ('000 yrs) / claims per band, train - checking for thin bands:")
for factor in FACTORS:
    g = one_way_table(train, factor)
    print(f"  {factor:<10} " + " | ".join(f"{band}: {e / 1e3:.0f}k/{n}"
                                         for band, e, n in zip(g.index, g.Exposure, g.ClaimNb)))

# Cramer's V: how strongly two factors move together (0 = unrelated, 1 = the same information)
V = pd.DataFrame([[association(pd.crosstab(train[a], train[b]), method="cramer") for b in FACTORS]
                  for a in FACTORS], index=FACTORS, columns=FACTORS)
pairs = V.where(np.triu(np.ones(V.shape, bool), k=1)).stack().sort_values(ascending=False)
print("\nMost related factor pairs (Cramer's V):\n" + pairs.head(5).round(2).to_string())

# ---------- 4. Charts: banded one-ways + Cramer's V heatmap ----------
average = train.ClaimNb.sum() / train.Exposure.sum()
fig, pairs_ax, (heat,) = panel_grid(len(FACTORS), n_single=1)
for factor, (top, bottom) in zip(FACTORS, pairs_ax):
    g = one_way_table(train, factor)
    if factor in ("VehBrand", "Region"):
        g = g.sort_values("freq")
    plot_one_way(top, bottom, g, factor, average, ordered=factor not in ("VehBrand", "VehGas", "Region"))

heat.imshow(V, cmap="Blues", vmin=0, vmax=1)
heat.set_xticks(range(len(FACTORS)), FACTORS, rotation=90, fontsize=7)
heat.set_yticks(range(len(FACTORS)), FACTORS, fontsize=7)
heat.grid(False)
for i, a in enumerate(FACTORS):
    for j, b in enumerate(FACTORS):
        if a != b:
            heat.text(j, i, f"{V.loc[a, b]:.2f}", ha="center", va="center", fontsize=6)
heat.set_title("How related are the factors? (Cramer's V)", loc="left", fontsize=10, fontweight="bold")
save(fig, "s2_banded_one_way.png",
     f"Banded factors, training data: claim frequency (dashed = average {average:.3f}) and exposure")
