"""Stage 6 - GBM challenger and model comparison on the 20% test set.

GBM (gradient boosting): hundreds of small decision trees, each fixing the errors of the ones
before. It finds curves and interactions by itself, but gives no simple rating table.

  Frequency    : GLM vs GBM with a Poisson objective, target = claims per year
  Pure premium : GLM rating table vs GBM with a Tweedie objective, target = capped cost per year
The GBMs get the RAW (unbanded) variables and choose their own splits.
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from pricing_utils import (DATA, OUT, POISSON, BLUE, ORANGE, GREY, MUTED, load_french, lookup,
                           apply_table, lorenz, gini, gini_boot, deciles, lift_table, double_lift, save)

freq_model = json.load(open(OUT / "freq_model.json"))
sev_model = json.load(open(OUT / "sev_model.json"))
rating = json.load(open(OUT / "rating_table.json"))
freq_rel = pd.read_csv(OUT / "freq_relativities.csv", dtype={"level": str})

# ---------- 1. One table: banded factors (GLM), raw factors (GBM), capped claim cost ----------
RAW = ["DrivAge", "VehAge", "VehPower", "BonusMalus", "Density", "VehBrand", "VehGas", "Region"]
raw, _ = load_french()
raw = raw[["IDpol"] + RAW]
raw.columns = ["IDpol"] + [c + "_raw" for c in RAW]
claims = pd.read_parquet(DATA / "claims.parquet")
capped = claims.ClaimAmount.clip(upper=sev_model["cap"]).groupby(claims.IDpol).sum().rename("Capped")

df = pd.read_parquet(DATA / "policies.parquet").merge(capped, on="IDpol", how="left").merge(raw, on="IDpol")
df["Capped"] = df.Capped.fillna(0)
df["LogDensity"] = np.log(df.Density_raw)
for c in ("VehBrand_raw", "VehGas_raw", "Region_raw"):
    df[c] = df[c].astype(str).astype("category")
FEATURES = ["DrivAge_raw", "VehAge_raw", "VehPower_raw", "BonusMalus_raw", "LogDensity",
            "VehBrand_raw", "VehGas_raw", "Region_raw"]

rng = np.random.default_rng(1)
df["fit"] = (df.Set == "train") & (rng.random(len(df)) < 0.9)    # 90% of train grows the trees
df["val"] = (df.Set == "train") & ~df.fit                        # 10% of train decides when to stop
train, test = df[df.Set == "train"], df[df.Set == "test"].copy()

# ---------- 2. Train the GBMs ----------
PARAMS = {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 500, "feature_fraction": 0.8,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "seed": 1}


def train_gbm(objective, target, **extra):
    """Target = target / exposure (a rate per year), weighted by exposure: the GBM version of the
    GLM's offset. Trees are added until the validation slice stops improving (early stopping)."""
    def dataset(d):
        return lgb.Dataset(d[FEATURES], d[target] / d.Exposure, weight=d.Exposure)
    model = lgb.train({**PARAMS, "objective": objective, **extra}, dataset(df[df.fit]), 3000,
                      valid_sets=[dataset(df[df.val])], callbacks=[lgb.early_stopping(100, verbose=False)])
    print(f"{objective} GBM: {model.best_iteration} trees")
    return model


gbm_freq = train_gbm("poisson", "ClaimNb")
gbm_pp = train_gbm("tweedie", "Capped", tweedie_variance_power=1.5)

# ---------- 3. Test-set predictions (all per policy-year) ----------
test["glm_freq"] = freq_model["base_freq"] * apply_table(test, lookup(freq_rel))
test["glm_pp"] = rating["base_rate"] * apply_table(test, rating["table"]) / sev_model["loading"]  # capped basis
test["gbm_freq"] = gbm_freq.predict(test[FEATURES])
scale = train.Capped.sum() / (gbm_pp.predict(train[FEATURES]) * train.Exposure).sum()  # calibrate, like the GLM
test["gbm_pp"] = scale * gbm_pp.predict(test[FEATURES])

# ---------- 4. Scores ----------
exposure = test.Exposure
null = POISSON.deviance(test.ClaimNb, exposure * test.ClaimNb.sum() / exposure.sum())   # one rate for all
scores = pd.DataFrame({m.upper(): {
    "freq_deviance_explained": 1 - POISSON.deviance(test.ClaimNb, test[m + "_freq"] * exposure) / null,
    "freq_gini": gini(test.ClaimNb, test[m + "_freq"], exposure),
    "pp_gini": gini(test.Capped, test[m + "_pp"], exposure),
    "pp_gini_uncapped": gini(test.ClaimCost, test[m + "_pp"], exposure)} for m in ("glm", "gbm")})
scores.to_csv(OUT / "model_comparison.csv")
print(f"\nTEST SET\n{scores.round(4).to_string()}")
lo, hi = gini_boot(test.Capped, test.gbm_pp, test.glm_pp, exposure)
print(f"Pure premium Gini, GBM minus GLM: {scores.GBM.pp_gini - scores.GLM.pp_gini:+.3f} "
      f"(bootstrap 90% CI {lo:+.3f} to {hi:+.3f})")

importance = pd.Series(gbm_pp.feature_importance("gain"), FEATURES)
print("\nGBM pure premium, share of total gain:\n" + (importance / importance.sum()).sort_values(ascending=False).round(3).to_string())

lifts = {m: lift_table(test.Capped, test[m + "_pp"], exposure) for m in ("glm", "gbm")}
for m, t in lifts.items():
    print(f"{m.upper()} lift: top decile / bottom decile actual = {t.actual.iloc[-1] / t.actual.iloc[0]:.1f}x")
dl = double_lift(test.Capped, test.gbm_pp, test.glm_pp, exposure).rename(columns={"A": "GBM", "B": "GLM"})
print("\nDouble lift (sorted by GBM / GLM; rate / average):\n" + dl.round(3).to_string())

# ---------- 5. Where do the models disagree? Profile each double-lift group ----------
LADDER = [50, 51, 54, 57, 60, 64, 68, 72, 76, 80, 85, 90, 95, 100]    # claim-free bonus-malus path
d = deciles(test.assign(ratio=test.gbm_pp / test.glm_pp), "ratio")
d["bm50"] = d.BonusMalus_raw == 50
d["off_ladder"] = ~d.BonusMalus_raw.isin(LADDER)                       # had a recent claim
cols = {"DrivAge_raw": "avg_age", "BonusMalus_raw": "avg_bm", "bm50": "share_bm50",
        "off_ladder": "share_off_ladder", "LogDensity": "avg_log_density"}
weighted_sum = d[list(cols)].mul(d.Exposure, axis=0).groupby(d.group).sum()
profile = weighted_sum.div(d.groupby("group").Exposure.sum(), axis=0).rename(columns=cols)
print("\nProfile by group (1 = GBM much lower than GLM, 10 = much higher):\n" + profile.round(2).to_string())

# ---------- 6. Charts ----------
fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
for m, colour in (("glm", BLUE), ("gbm", ORANGE)):
    x, y, g = lorenz(test.Capped, test[m + "_pp"], exposure)
    ax[0].plot(x, y, color=colour, lw=2, label=f"{m.upper()} (Gini {g:.3f})")
ax[0].plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1, label="Random (Gini 0)")
ax[0].set_title("Lorenz curve: lowest to highest predicted risk", loc="left", fontweight="bold", fontsize=10)
ax[0].set_xlabel("Share of exposure")
ax[0].set_ylabel("Share of actual claim cost")

top = 1.08 * max(t.values.max() for t in lifts.values())               # same scale for both lift charts
for a, (m, colour) in zip(ax[1:3], (("glm", BLUE), ("gbm", ORANGE))):
    t = lifts[m]
    a.bar(t.index, t.actual, color=GREY, width=0.7, label="Actual")
    a.plot(t.index, t.predicted, color=colour, lw=2, marker="o", ms=5, label="Predicted")
    a.set_ylim(0, top)
    a.set_title(f"{m.upper()} lift chart: actual vs predicted", loc="left", fontweight="bold", fontsize=10)
    a.set_xlabel("Decile of predicted risk (equal exposure)")
    a.set_ylabel("Capped cost per policy-year (EUR)")

ax[3].bar(dl.index, dl.actual, color=GREY, width=0.7, label="Actual")
ax[3].plot(dl.index, dl.GLM, color=BLUE, lw=2, marker="o", ms=5, label="GLM")
ax[3].plot(dl.index, dl.GBM, color=ORANGE, lw=2, marker="o", ms=5, label="GBM")
ax[3].axhline(1, color=MUTED, ls="--", lw=1)
ax[3].set_title("Double lift: sorted by GBM / GLM", loc="left", fontweight="bold", fontsize=10)
ax[3].set_xlabel("Decile of GBM / GLM ratio")
ax[3].set_ylabel("Cost / average")
for a in ax:
    a.legend(frameon=False, fontsize=8, loc="upper left")
for a in ax[1:]:
    a.set_xticks(range(1, 11))
save(fig, "s6_model_comparison.png", "GLM vs GBM on the 20% test set (pure premium, claims capped at EUR 50k)")
