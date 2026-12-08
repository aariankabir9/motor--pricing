"""Stage 5 - Pure premium and rating table.

Pure premium (expected claim cost per policy-year) = frequency x capped severity x large-loss loading.
Both GLMs use a log link, so everything multiplies:
    pure premium = base rate x relativity(DrivAge) x relativity(VehAge) x ... x relativity(Region)
and the two models collapse into ONE table: relativity per band = frequency rel x severity rel.

Outputs: outputs/rating_table.csv and outputs/rating_table.json (used by the quote calculator)
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pricing_utils import DATA, OUT, BLUE, GREY, MUTED, combine, lookup, apply_table, save

freq_model = json.load(open(OUT / "freq_model.json"))
sev_model = json.load(open(OUT / "sev_model.json"))
freq_rel = pd.read_csv(OUT / "freq_relativities.csv", dtype={"level": str})
sev_rel = pd.read_csv(OUT / "sev_relativities.csv", dtype={"level": str})
policies = pd.read_parquet(DATA / "policies.parquet")
train, test = policies[policies.Set == "train"].copy(), policies[policies.Set == "test"].copy()

# ---------- 1. Combine the two models into one table ----------
base = freq_model["base"]                       # one base band per factor, from the frequency model
table, sev_rebase = combine(freq_rel, sev_rel, base)
base_sev = sev_model["base_sev"] * sev_rebase   # severity at the frequency base bands
base_rate = freq_model["base_freq"] * base_sev * sev_model["loading"]
print(f"Base frequency {freq_model['base_freq']:.4f} x base severity EUR {base_sev:,.0f} "
      f"x large-loss loading {sev_model['loading']:.3f} = EUR {base_rate:,.2f}")

# ---------- 2. Calibrate: predicted total cost must equal actual total cost (train) ----------
rels = lookup(table)
predicted = base_rate * apply_table(train, rels) * train.Exposure
calibration = train.ClaimCost.sum() / predicted.sum()
base_rate *= calibration
print(f"Calibration factor {calibration:.4f} -> base rate EUR {base_rate:,.2f} per policy-year")

for name, d in (("train", train), ("test", test)):
    d["PP"] = base_rate * apply_table(d, rels)              # pure premium per policy-year
    print(f"{name}: predicted cost EUR {(d.PP * d.Exposure).sum() / 1e6:.2f}m vs actual "
          f"EUR {d.ClaimCost.sum() / 1e6:.2f}m | average pure premium "
          f"EUR {np.average(d.PP, weights=d.Exposure):,.0f}")

# ---------- 3. Save ----------
table.round(4).to_csv(OUT / "rating_table.csv", index=False)
detail = {}                                     # {factor: {band: [freq rel, sev rel]}} for the calculator
for r in table.itertuples():
    detail.setdefault(r.factor, {})[r.level] = [round(r.freq_rel, 4), round(r.sev_rel, 4)]
json.dump({"base_rate": round(base_rate, 4), "base_freq": round(freq_model["base_freq"], 5),
           "large_loss_loading": round(sev_model["loading"], 4), "calibration": round(calibration, 4),
           "base": base, "factors": list(rels), "table": lookup(table.round(4)), "detail": detail},
          open(OUT / "rating_table.json", "w"), indent=1)
print(f"\nRATING TABLE (base rate EUR {base_rate:,.2f}; base bands = 1.000)")
print(table.to_string(index=False, float_format="{:.3f}".format))

spread = table.groupby("factor").rel.agg(lambda r: r.max() / r.min()).sort_values()
print("\nSpread of each factor (highest / lowest relativity):\n" + spread.round(2).to_string())

young = dict(base, DrivAge="18-20", BonusMalus="91-100", Area="E", VehPower="9-10")
example = base_rate * apply_table(pd.DataFrame([young]), rels)[0]
print(f"\nExample: base policy EUR {base_rate:,.0f} | 18-20, BM 91-100, area E, power 9-10 EUR {example:,.0f}")

# ---------- 4. Charts ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
average = np.average(train.PP, weights=train.Exposure)
ax[0].hist(np.log10(train.PP), bins=80, weights=train.Exposure / 1e3, color=BLUE)
ax[0].axvline(np.log10(average), color=MUTED, ls="--", lw=1)
ax[0].text(np.log10(average) + 0.03, ax[0].get_ylim()[1] * 0.9, f"average EUR {average:,.0f}", color=MUTED)
ticks = [50, 100, 200, 500, 1000, 2000]
ax[0].set_xticks(np.log10(ticks), [f"{t:,}" for t in ticks])
ax[0].set_title("Pure premium per policy-year (train): most policies EUR 80-250",
                loc="left", fontweight="bold", fontsize=10)
ax[0].set_xlabel("Pure premium (EUR, log scale)")
ax[0].set_ylabel("Exposure ('000 yrs)")

colours = [GREY] * (len(spread) - 1) + [BLUE]                # highlight the biggest
ax[1].barh(spread.index, spread.values, color=colours, height=0.6)
for i, v in enumerate(spread.values):
    ax[1].text(v + 0.05, i, f"{v:.1f}x", va="center", fontsize=8, color=MUTED)
ax[1].set_title("Spread of each factor: highest / lowest relativity", loc="left", fontweight="bold", fontsize=10)
ax[1].set_xlabel("Highest band / lowest band")
ax[1].grid(axis="y", visible=False)
save(fig, "s5_pure_premium.png")
