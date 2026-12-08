"""Stage 1 - Load and explore the French motor data (freMTPL2).

freq: one row per policy -> exposure (years on cover), number of claims, rating factors
sev : one row per claim  -> claim amount (EUR), linked to its policy by IDpol
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pricing_utils import load_french, one_way_table, panel_grid, plot_one_way, save, BLUE, FIGS

freq, sev = load_french()

# ---------- 1. Headline numbers ----------
exposure, claims, cost = freq.Exposure.sum(), freq.ClaimNb.sum(), sev.ClaimAmount
print(f"Policies {len(freq):,} | exposure {exposure:,.0f} yrs | claims {claims:,.0f} | "
      f"frequency {claims / exposure:.4f} claims per year")
print(f"Total cost EUR {cost.sum() / 1e6:.1f}m | mean claim EUR {cost.mean():,.0f} | median EUR {cost.median():,.0f}")

# ---------- 2. Data checks ----------
print("\nNumber of policies by claim count:\n" + freq.ClaimNb.value_counts().sort_index().to_string())
print(f"\nExposure from {freq.Exposure.min():.4f} to {freq.Exposure.max():.2f} yrs; "
      f"{(freq.Exposure > 1).sum():,} policies above 1 year")

# Do the two files agree? Claims counted per policy vs claim amounts recorded per policy
amounts_per_policy = sev.groupby("IDpol").size()
counts = freq.set_index("IDpol").ClaimNb
print(f"Policies whose claim count doesn't match their claim amounts: "
      f"{(counts != amounts_per_policy.reindex(counts.index, fill_value=0)).sum()}")
print(f"Claim amounts with no matching policy: {(~sev.IDpol.isin(freq.IDpol)).sum()}")

# ---------- 3. How heavy is the tail? ----------
print("\nClaim amount percentiles (EUR):")
print(cost.quantile([.1, .25, .5, .75, .9, .95, .99, .999]).round(0).to_string())
largest = cost.sort_values(ascending=False)
for share in (0.001, 0.01):
    k = int(len(largest) * share)
    print(f"Largest {share:.1%} of claims ({k}) = {largest[:k].sum() / cost.sum():.1%} of total cost")
print(f"Largest claim EUR {largest.iloc[0]:,.0f}")
print("\nMost common claim amounts:\n" + cost.round(2).value_counts().head(5).to_string())

# ---------- 4. One-way charts: observed frequency for each rating factor ----------
f = freq.copy()                                   # rough display bands (proper bands in Stage 2)
f["DrivAge"] = f.DrivAge.clip(18, 85) // 5 * 5
f["VehAge"] = f.VehAge.clip(upper=20)
f["VehPower"] = f.VehPower.clip(upper=13)
f["BonusMalus"] = pd.cut(f.BonusMalus, [49, 50, 60, 70, 80, 90, 100, 230],
                         labels=["50", "51-60", "61-70", "71-80", "81-90", "91-100", "100+"])
f["Density"] = np.floor(np.log10(f.Density)).astype(int)
charts = {"DrivAge": "Driver age (5-yr band)", "VehAge": "Vehicle age (20 = 20+)",
          "BonusMalus": "Bonus-malus level", "VehPower": "Vehicle power",
          "Area": "Area (A rural - F urban)", "Density": "Population density (log10)",
          "VehBrand": "Vehicle brand", "VehGas": "Fuel", "Region": "Region (sorted)"}
unordered = ["VehBrand", "VehGas", "Region"]

fig, pairs, _ = panel_grid(len(charts))
for (factor, title), (top, bottom) in zip(charts.items(), pairs):
    g = one_way_table(f, factor)
    if factor in ("VehBrand", "Region"):
        g = g.sort_values("freq")
    plot_one_way(top, bottom, g, title, claims / exposure, ordered=factor not in unordered)
save(fig, "s1_one_way.png", f"Observed claim frequency by rating factor (dashed = average "
                            f"{claims / exposure:.3f}); grey bars = exposure ('000 yrs)")

# ---------- 5. Severity charts ----------
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].hist(np.log10(cost), bins=80, color=BLUE)
ax[0].set_xticks(range(7), ["1", "10", "100", "1k", "10k", "100k", "1m"])
ax[0].set_title("Claim amounts (log scale): spike near EUR 1,200", loc="left", fontweight="bold")
ax[0].set_xlabel("Claim amount (EUR)")
ax[0].set_ylabel("Number of claims")
pct_of_claims = np.arange(1, len(largest) + 1) / len(largest) * 100
ax[1].plot(pct_of_claims, largest.cumsum() / cost.sum() * 100, color=BLUE, lw=2)
ax[1].set_xscale("log")
ax[1].set_xlim(0.004, 100)
ax[1].set_title("Share of total cost from the largest x% of claims", loc="left", fontweight="bold")
ax[1].set_xlabel("Largest x% of claims (log scale)")
ax[1].set_ylabel("% of total cost")
fig.savefig(FIGS / "s1_severity.png", dpi=110, bbox_inches="tight")
