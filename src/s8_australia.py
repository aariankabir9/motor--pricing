"""Stage 8 - Rerun the pipeline on Australian private motor data (dataCar / ausprivauto0405).

67,856 policies from 2004-05. Same steps and helper functions as the French project:
clean -> band -> 80/20 split -> frequency GLM -> severity GLM -> rating table -> GBM -> Gini.
Difference: claim costs are only given as a TOTAL per policy, so severity = average claim
per policy, weighted by the number of claims.
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from pricing_utils import (DATA, OUT, POISSON, GAMMA, BLUE, ORANGE, MUTED, base_levels, backward_select,
                           relativities, combine, lookup, apply_table, show_tests, lorenz, gini_boot,
                           panel_grid, plot_relativities, save)

CAP = 15_000                                         # cap on the average claim (AUD)
df = pd.read_parquet(DATA / "ausprivauto0405.parquet")

# ---------- 1. Clean and band ----------
ages = {"youngest people": "Youngest", "young people": "Young", "working people": "Working",
        "older work. people": "Older working", "old people": "Old", "oldest people": "Oldest"}
df["DrivAge"] = pd.Categorical(df.DrivAge.astype(str).map(ages), categories=list(ages.values()))
df["VehAge"] = pd.Categorical(df.VehAge.astype(str),
                              categories=["youngest cars", "young cars", "old cars", "oldest cars"])
df["VehValue_b"] = pd.cut(df.VehValue, [-1, 1, 1.5, 2, 2.5, 3.5, 99],   # in $10,000s; 0 = missing
                          labels=["<=10k", "10-15k", "15-20k", "20-25k", "25-35k", "35k+"])
rare_bodies = ["Bus", "Convertible", "Motorized caravan", "Roadster"]   # each < 100 exposure-years
df["VehBody"] = df.VehBody.astype(str).replace({b: "Other" for b in rare_bodies})
df["Gender"] = df.Gender.astype(str)
df["ClaimNb"] = df.ClaimNb.astype(int)
FACTORS = ["DrivAge", "VehAge", "VehValue_b", "VehBody", "Gender"]

df["Set"] = np.where(np.random.default_rng(42).random(len(df)) < 0.8, "train", "test")
train, test = df[df.Set == "train"].copy(), df[df.Set == "test"].copy()
print(f"Policies {len(df):,} | exposure {df.Exposure.sum():,.0f} | claims {df.ClaimNb.sum():,} | "
      f"frequency {df.ClaimNb.sum() / df.Exposure.sum():.3f} | average claim AUD "
      f"{df.ClaimAmount.sum() / df.ClaimNb.sum():,.0f}")

# ---------- 2. Frequency GLM (Poisson, log(exposure) offset, quasi-Poisson) ----------
base = base_levels(train, FACTORS, "Exposure")
freq_model, freq_factors, tests = backward_select(train, train.ClaimNb, FACTORS, base, POISSON,
                                                  offset=np.log(train.Exposure), scale="X2")
base_freq = np.exp(freq_model.params.Intercept)
print(f"\nFREQUENCY kept {freq_factors} | base {base_freq:.4f}/yr | dispersion {freq_model.scale:.2f}")
print(show_tests(tests))
freq_rel = relativities(freq_model, train, freq_factors, base, "Exposure")

# ---------- 3. Severity GLM (Gamma on capped average claim, weight = number of claims) ----------
with_claims = train[train.ClaimNb > 0].copy()
with_claims["AvgClaim"] = (with_claims.ClaimAmount / with_claims.ClaimNb).clip(upper=CAP)
loading = with_claims.ClaimAmount.sum() / (with_claims.AvgClaim * with_claims.ClaimNb).sum()
sev_base = base_levels(with_claims, FACTORS, "ClaimNb")
sev_model, sev_factors, tests = backward_select(with_claims, with_claims.AvgClaim, FACTORS, sev_base,
                                                GAMMA, weights=with_claims.ClaimNb)
print(f"\nSEVERITY kept {sev_factors} | cap AUD {CAP:,} | large-loss loading {loading:.3f}")
print(show_tests(tests))
sev_rel = relativities(sev_model, with_claims, sev_factors, sev_base, "ClaimNb")

# ---------- 4. Rating table, calibrated to total cost ----------
table, sev_rebase = combine(freq_rel, sev_rel, base)
rels = lookup(table)
base_rate = base_freq * np.exp(sev_model.params.Intercept) * sev_rebase * loading
calibration = train.ClaimAmount.sum() / (base_rate * apply_table(train, rels) * train.Exposure).sum()
base_rate *= calibration
table.round(4).to_csv(OUT / "aus_rating_table.csv", index=False)
print(f"\nRATING TABLE: base rate AUD {base_rate:,.2f} per year (calibration {calibration:.3f})")
print(table.to_string(index=False, float_format="{:.3f}".format))

# ---------- 5. GBM challenger (Tweedie on capped cost per year, raw variables) ----------
for d in (train, test):
    d["Capped"] = (d.ClaimAmount / d.ClaimNb.clip(lower=1)).clip(upper=CAP) * d.ClaimNb
    d["DrivAgeN"] = d.DrivAge.cat.codes                      # age group as 0-5 (keeps the order)
    d["VehAgeN"] = d.VehAge.cat.codes
    d["VehBodyC"] = d.VehBody.astype("category")
    d["GenderC"] = d.Gender.astype("category")
FEATURES = ["DrivAgeN", "VehAgeN", "VehValue", "VehBodyC", "GenderC"]
fit = np.random.default_rng(1).random(len(train)) < 0.9


def dataset(d):
    return lgb.Dataset(d[FEATURES], d.Capped / d.Exposure, weight=d.Exposure)


gbm = lgb.train({"objective": "tweedie", "tweedie_variance_power": 1.5, "learning_rate": 0.03,
                 "num_leaves": 15, "min_data_in_leaf": 300, "feature_fraction": 0.8,
                 "lambda_l2": 1.0, "verbose": -1, "seed": 1},
                dataset(train[fit]), 3000, valid_sets=[dataset(train[~fit])],
                callbacks=[lgb.early_stopping(100, verbose=False)])

# ---------- 6. Test set ----------
test["glm"] = base_rate * apply_table(test, rels) / loading           # capped basis, like the GBM
test["gbm"] = gbm.predict(test[FEATURES])
gini = {m: lorenz(test.Capped, test[m], test.Exposure)[2] for m in ("glm", "gbm")}
lo, hi = gini_boot(test.Capped, test.gbm, test.glm, test.Exposure)
predicted_claims = (base_freq * apply_table(test, lookup(freq_rel)) * test.Exposure).sum()
print(f"\nGBM: {gbm.best_iteration} trees")
print(f"TEST: Gini GLM {gini['glm']:.3f} | GBM {gini['gbm']:.3f} (difference 90% CI {lo:+.3f} to {hi:+.3f})")
print(f"TEST: predicted claims {predicted_claims:,.0f} vs actual {test.ClaimNb.sum():,} | predicted cost "
      f"AUD {(test.glm * loading * test.Exposure).sum() / 1e6:.2f}m vs actual AUD {test.ClaimAmount.sum() / 1e6:.2f}m")
json.dump({"base_rate": base_rate, "loading": loading, "cap": CAP, "freq_factors": freq_factors,
           "sev_factors": sev_factors, "gini": gini, "gini_diff_ci": [lo, hi]},
          open(OUT / "aus_summary.json", "w"), indent=1)

# ---------- 7. Chart: frequency row, severity row, Lorenz curve ----------
panels = [("Frequency", f, freq_rel) for f in freq_factors] + [("Severity", f, sev_rel) for f in sev_factors]
fig, pairs, (curve,) = panel_grid(len(panels), n_single=1)
for (kind, factor, rel), (top, bottom) in zip(panels, pairs):
    plot_relativities(top, bottom, rel[rel.factor == factor], f"{kind}: {factor}")
for m, colour in (("glm", BLUE), ("gbm", ORANGE)):
    x, y, g = lorenz(test.Capped, test[m], test.Exposure)
    curve.plot(x, y, color=colour, lw=2, label=f"{m.upper()} (Gini {g:.3f})")
curve.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1, label="Random")
curve.set_title("Test set Lorenz curve", loc="left", fontsize=10, fontweight="bold")
curve.set_xlabel("Share of exposure")
curve.set_ylabel("Share of claim cost")
curve.legend(frameon=False, fontsize=8)
save(fig, "s8_australia.png", "Australian private motor (dataCar 2004-05): GLM relativities (* = base) "
     "and model comparison")
