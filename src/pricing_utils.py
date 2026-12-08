"""Shared tools used by every stage (French project and Australian rerun).

Sections: 1 paths and chart style | 2 French data and bands | 3 GLM tools
          4 rating tables | 5 model comparison | 6 charts
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib
matplotlib.use("Agg")                      # save charts to files, no window
import matplotlib.pyplot as plt

# ============ 1. Paths and chart style ============
ROOT = Path(__file__).resolve().parents[1]
DATA, OUT, FIGS = ROOT / "data", ROOT / "outputs", ROOT / "outputs" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"        # GLM, GBM
GREY, MUTED = "#c9c8c2", "#52514e"         # bars, reference lines
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": GREY,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
    "axes.grid": True, "grid.color": "#ecebe7", "axes.spines.top": False, "axes.spines.right": False,
})

# ============ 2. French data and bands ============
FACTORS = ["DrivAge", "VehAge", "VehPower", "BonusMalus", "Area", "VehBrand", "VehGas", "Region"]

# Band edges (right-closed) and labels, chosen from the Stage 1 one-way charts
FR_BANDS = {
    "DrivAge": ([17, 20, 22, 25, 29, 39, 49, 59, 69, 120],
                ["18-20", "21-22", "23-25", "26-29", "30-39", "40-49", "50-59", "60-69", "70+"]),
    "VehAge": ([-1, 0, 5, 12, 17, 120], ["0", "1-5", "6-12", "13-17", "18+"]),
    "VehPower": ([3, 4, 5, 6, 7, 8, 10, 20], ["4", "5", "6", "7", "8", "9-10", "11+"]),
    "BonusMalus": ([49, 50, 55, 60, 70, 80, 90, 100, 250],
                   ["50", "51-55", "56-60", "61-70", "71-80", "81-90", "91-100", "101+"]),
}
SMALL_REGIONS = ["Franche-Comte", "Champagne-Ardenne", "Alsace", "Corse", "Auvergne",
                 "Limousin", "Haute-Normandie", "Picardie"]     # each < 5,000 exposure-years


def load_french():
    """The two raw French files. Policy IDs are stored as text (one as '1e+05'), so convert them."""
    freq = pd.read_parquet(DATA / "freMTPL2freq.parquet")
    sev = pd.read_parquet(DATA / "freMTPL2sev.parquet")
    for df in (freq, sev):
        df["IDpol"] = df.IDpol.astype(str).astype(float).astype(int)
    return freq, sev


def band_french(df):
    """Raw French rating factors -> the banded factors used in the models and rating table.
    Used by the cleaning step (Stage 2) and the quote calculator (Stage 7), so they always agree."""
    out = pd.DataFrame(index=df.index)
    for factor, (edges, labels) in FR_BANDS.items():
        out[factor] = pd.cut(df[factor], edges, labels=labels)
    out["Area"] = df.Area.astype(str)          # Area = population density in 6 bands
    out["VehBrand"] = df.VehBrand.astype(str)
    out["VehGas"] = df.VehGas.astype(str)
    out["Region"] = df.Region.astype(str).replace({r: "Other" for r in SMALL_REGIONS})
    return out[FACTORS]


def one_way_table(df, factor):
    """Observed claim frequency per band = claims / exposure."""
    g = df.groupby(factor, observed=True)[["ClaimNb", "Exposure"]].sum()
    g["freq"] = g.ClaimNb / g.Exposure
    return g


# ============ 3. GLM tools ============
POISSON = sm.families.Poisson()                              # log link by default
GAMMA = sm.families.Gamma(link=sm.families.links.Log())


def base_levels(df, factors, weight):
    """Base band of each factor = the band with the most weight (exposure or claims)."""
    return {f: str(df.groupby(f, observed=True)[weight].sum().idxmax()) for f in factors}


def dummies(df, factors, base):
    """0/1 column for every band except the base band (the base sits in the intercept).
    Column names look like 'DrivAge=18-20'."""
    cols = [pd.get_dummies(df[f].astype(str), prefix=f, prefix_sep="=", dtype=float)
              .drop(columns=f"{f}={base[f]}") for f in factors]
    X = pd.concat(cols, axis=1)
    X.insert(0, "Intercept", 1.0)
    return X


def fit_glm(X, y, family, offset=None, weights=None, scale=None):
    """Fit a GLM. scale="X2" estimates the dispersion from the data (quasi-Poisson),
    which widens standard errors when claims vary more than a pure Poisson allows."""
    return sm.GLM(y, X, family=family, offset=offset, var_weights=weights).fit(scale=scale)


def drop_one_tests(X, y, factors, family, model, offset=None, weights=None, scale=None):
    """Is each factor worth keeping? Refit without it and test how much worse the fit gets.
    Poisson: chi-square test. Gamma (dispersion estimated): F-test."""
    rows = []
    for f in factors:
        X_without = X.loc[:, ~X.columns.str.startswith(f + "=")]
        smaller = fit_glm(X_without, y, family, offset, weights, scale)
        dev_drop = smaller.deviance - model.deviance          # how much worse without f
        n_params = X.shape[1] - X_without.shape[1]
        if family is POISSON:
            p = stats.chi2.sf(dev_drop / model.scale, n_params)
        else:
            p = stats.f.sf(dev_drop / n_params / model.scale, n_params, model.df_resid)
        rows.append({"factor": f, "params": n_params, "deviance_drop": dev_drop, "p_value": p})
    return pd.DataFrame(rows).sort_values("deviance_drop", ascending=False)


def show_tests(tests):
    """Test table as readable text."""
    return tests.to_string(index=False, formatters={"deviance_drop": "{:,.1f}".format,
                                                    "p_value": "{:.1e}".format})


def backward_select(df, y, factors, base, family, offset=None, weights=None, scale=None):
    """Fit with all factors, then drop the weakest factor while its p-value is above 5%.
    Returns the final model, the factors kept and their test results."""
    keep = list(factors)
    while True:
        X = dummies(df, keep, base)
        model = fit_glm(X, y, family, offset, weights, scale)
        tests = drop_one_tests(X, y, keep, family, model, offset, weights, scale)
        worst = tests.loc[tests.p_value.idxmax()]
        if worst.p_value < 0.05:
            return model, keep, tests
        print(f"  drop {worst.factor} (p = {worst.p_value:.2f})")
        keep.remove(worst.factor)


def relativities(model, df, factors, base, weight):
    """GLM coefficients -> relativities: exp(beta) = multiplier vs the base band (base = 1).
    One row per band, with its 95% confidence interval and the weight behind it."""
    ci = model.conf_int()
    rows = []
    for f in factors:
        for band, w in df.groupby(f, observed=True)[weight].sum().items():
            band, name = str(band), f"{f}={band}"
            beta, lo, hi = (0, 0, 0) if band == base[f] else (model.params[name], *ci.loc[name])
            rows.append({"factor": f, "level": band, "weight": w, "rel": np.exp(beta),
                         "lo": np.exp(lo), "hi": np.exp(hi), "is_base": band == base[f]})
    return pd.DataFrame(rows)


# ============ 4. Rating tables ============
def combine(freq_rel, sev_rel, base):
    """Rating table: relativity per band = frequency relativity x severity relativity.
    Severity is re-based so that each factor's base band (from the frequency model) = 1.
    Returns the table and the re-basing factor, which moves into the base rate."""
    bands = pd.concat([freq_rel, sev_rel])[["factor", "level"]].drop_duplicates()  # every band, in order
    rt = (bands.merge(freq_rel[["factor", "level", "rel"]].rename(columns={"rel": "freq_rel"}), how="left")
               .merge(sev_rel[["factor", "level", "rel"]].rename(columns={"rel": "sev_rel"}), how="left")
               .fillna(1.0))                              # factor missing from a model -> 1
    sev_at_base = rt[rt.level == rt.factor.map(base)].set_index("factor").sev_rel
    rt["sev_rel"] = rt.sev_rel / rt.factor.map(sev_at_base)
    rt["rel"] = rt.freq_rel * rt.sev_rel
    return rt, sev_at_base.prod()


def lookup(table, col="rel"):
    """Rating table -> {factor: {band: relativity}}."""
    return {f: dict(zip(g.level, g[col])) for f, g in table.groupby("factor", sort=False)}


def apply_table(df, rels):
    """Each policy's product of relativities (one per factor in the lookup)."""
    product = np.ones(len(df))
    for factor, by_band in rels.items():
        product *= df[factor].astype(str).map(by_band).to_numpy(dtype=float)
    return product


# ============ 5. Model comparison ============
def lorenz(actual, pred, weight):
    """Ordered Lorenz curve and Gini. Sort policies from lowest to highest predicted rate;
    x = cumulative share of exposure, y = cumulative share of actual cost.
    Gini = 1 - 2 x area under the curve: 0 = random ranking, higher = better."""
    actual, pred, weight = map(np.asarray, (actual, pred, weight))
    order = np.argsort(pred, kind="stable")
    x = np.r_[0, np.cumsum(weight[order]) / weight.sum()]
    y = np.r_[0, np.cumsum(actual[order]) / actual.sum()]
    return x, y, 1 - 2 * np.trapezoid(y, x)


def gini(actual, pred, weight):
    return lorenz(actual, pred, weight)[2]


def gini_boot(actual, pred_a, pred_b, weight, n=200):
    """Bootstrap the Gini difference (A - B): resample policies n times, return the 5th and
    95th percentiles. If both are above 0, model A really ranks risk better."""
    actual, pred_a, pred_b, weight = map(np.asarray, (actual, pred_a, pred_b, weight))
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(weight), len(weight))
        diffs.append(gini(actual[i], pred_a[i], weight[i]) - gini(actual[i], pred_b[i], weight[i]))
    return np.percentile(diffs, [5, 95])


def deciles(df, sort_by, n=10):
    """Sort policies by a column, then cut into n groups of equal exposure (group 1 = lowest)."""
    df = df.sort_values(sort_by, kind="stable")
    share = df.Exposure.cumsum() / df.Exposure.sum()
    return df.assign(group=np.minimum((share * n).astype(int), n - 1) + 1)


def lift_table(actual, pred, exposure):
    """Lift chart: 10 equal-exposure groups by predicted rate; actual vs predicted rate per group."""
    d = deciles(pd.DataFrame({"actual": actual, "pred": pred * exposure, "Exposure": exposure,
                              "rate": pred}), "rate")
    g = d.groupby("group")[["actual", "pred", "Exposure"]].sum()
    return pd.DataFrame({"actual": g.actual / g.Exposure, "predicted": g.pred / g.Exposure})


def double_lift(actual, pred_a, pred_b, exposure):
    """Double lift: groups by the ratio A / B (where the models disagree most). Shows each
    model's predicted rate and the actual rate per group, all scaled so the average = 1."""
    d = deciles(pd.DataFrame({"actual": actual, "A": pred_a * exposure, "B": pred_b * exposure,
                              "Exposure": exposure, "ratio": pred_a / pred_b}), "ratio")
    g = d.groupby("group")[["actual", "A", "B", "Exposure"]].sum()
    rate = g[["actual", "A", "B"]].div(g.Exposure, axis=0)
    average = g[["actual", "A", "B"]].sum() / g.Exposure.sum()
    return rate / average


# ============ 6. Charts ============
def panel_grid(n_pairs, n_single=0, ncols=3):
    """Figure laid out in slots, left to right then down. The first n_pairs slots have a chart
    on top and weight bars underneath; the next n_single slots are one plain chart each."""
    n = n_pairs + n_single
    nrows = -(-n // ncols)                                   # rounds up
    fig = plt.figure(figsize=(5 * ncols, 5 * nrows))
    gs = fig.add_gridspec(3 * nrows, ncols, height_ratios=[3, 1, 0.9] * nrows, hspace=0.15, wspace=0.28)
    pairs, singles = [], []
    for i in range(n):
        row, col = 3 * (i // ncols), i % ncols
        if i < n_pairs:
            pairs.append((fig.add_subplot(gs[row, col]), fig.add_subplot(gs[row + 1, col])))
        else:
            singles.append(fig.add_subplot(gs[row:row + 2, col]))
    return fig, pairs, singles


def save(fig, name, title=None):
    """Add an overall title (optional) and save the chart to outputs/figs/."""
    if title:
        height = fig.get_figheight()                         # inches
        fig.subplots_adjust(top=1 - 0.7 / height)            # leave 0.7 inch above the panels
        fig.suptitle(title, x=0.05, y=1 - 0.1 / height, ha="left", va="top", fontsize=12)
    fig.savefig(FIGS / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def bars_below(ax, labels, weights):
    """Grey weight bars (exposure or claims, in thousands) under a chart."""
    ax.bar(range(len(weights)), np.asarray(weights) / 1e3, color=GREY, width=0.8)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)


def plot_one_way(top, bottom, g, title, average, ordered=True):
    """Observed frequency per band (dots, joined if the bands are in order) over exposure bars."""
    top.plot(range(len(g)), g.freq, color=BLUE, marker="o", ms=5, lw=2 if ordered else 0)
    top.axhline(average, color=MUTED, lw=1, ls="--")
    top.set_ylim(0, g.freq.max() * 1.12)
    top.set_title(title, loc="left", fontsize=10, fontweight="bold")
    top.set_ylabel("Claims / yr")
    top.tick_params(labelbottom=False)
    bars_below(bottom, [str(b) for b in g.index], g.Exposure)


def plot_relativities(top, bottom, r, title, one_way=None):
    """GLM relativity per band with 95% CI (blue), optional one-way (grey), weight bars below.
    The base band is marked with *."""
    x = range(len(r))
    if one_way is not None:
        top.plot(x, one_way, color=GREY, marker="o", ms=6, lw=0, label="One-way")
    top.errorbar(x, r.rel, yerr=[r.rel - r.lo, r.hi - r.rel], color=BLUE, marker="o", ms=5,
                 lw=0, elinewidth=1.5, capsize=3, label="GLM (95% CI)")
    top.axhline(1, color=MUTED, lw=1, ls="--")
    top.set_title(title, loc="left", fontsize=10, fontweight="bold")
    top.set_ylabel("Relativity")
    top.tick_params(labelbottom=False)
    labels = [band + "*" if is_base else band for band, is_base in zip(r.level, r.is_base)]
    bars_below(bottom, labels, r.weight)
