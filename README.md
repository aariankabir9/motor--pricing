# Motor insurance pricing: GLM vs GBM

In this project I price French motor third-party liability insurance. I fit GLMs for claim frequency and claim
severity, then combine them into a rating table and a quote calculator.

I also compare the GLM with a GBM to see what it misses, and repeat the steps on Australian data. Everything is
done in both Python and R.

- France: freMTPL2, 678k policies
- Australia: dataCar, 68k policies

[Try the live quote calculator](https://aariankabir9.github.io/motor--pricing/outputs/quote_calculator.html)

## What I found

| Test set results (20% of policies) | GLM | GBM (LightGBM) |
|---|---|---|
| Pure premium Gini | 0.324 | 0.361 |
| Frequency deviance explained | 5.0% | 6.6% |

- Bonus-malus is the strongest rating factor. The highest band costs 7.8 times as much as the lowest.
- On their own, the youngest drivers have 3.2 times the claim frequency of the base age band. Once bonus-malus is in
  the model, this falls to 1.2 times.
- The GBM ranks risk better than the GLM. Its Gini is 0.037 higher (90% bootstrap interval: 0.022 to 0.050).
- The double lift chart shows where the GLM goes wrong. It overcharges young drivers who are still working their way
  down the bonus-malus scale, and undercharges drivers with a recent claim.

My next step would be to add an age x bonus-malus interaction and a recent-claim flag to the GLM.

## Start with the reports

The full project is written up in two Quarto reports:

- `motor_pricing_python.qmd`
- `motor_pricing_R.qmd`

They follow the same steps and use the same train/test split, so the rating table, quotes and Gini scores match.
The bootstrap interval is slightly different in R (0.023 to 0.051) because the random samples are different.

You need [Quarto](https://quarto.org) and a few packages. For Python, run this in the terminal:

```
pip install -r requirements.txt jupyter
```

For R, run this in the R console:

```r
install.packages(c("tidyverse", "nanoparquet", "lightgbm", "jsonlite", "knitr", "rmarkdown"))
```

Then render either report from the terminal. Each takes about 1.5 minutes.

```
quarto render motor_pricing_python.qmd
quarto render motor_pricing_R.qmd
```

The finished report is saved in the same folder. If you get an HTML file and want a PDF, add `--to typst` to the end.
In VS Code you can also use the Preview button in the Quarto extension.

## Quote calculator

Open the [live version](https://aariankabir9.github.io/motor--pricing/outputs/quote_calculator.html), or download `outputs/quote_calculator.html` and open it in your browser.
You don't need Python or R for this.

Both reports rebuild the page from `src/quote_page_template.html`. YBM Insurance, the company on the page, is made up.

## The eight stages

The Python code is also split into one script per stage, all in `src/`.

| Stage | Script | What it does |
|---|---|---|
| 1 Explore | `s1_explore.py` | Checks the data, draws one-way charts and looks at the largest claims |
| 2 Clean and band | `s2_clean.py` | Caps exposure and claim counts, groups factors into bands, splits the data 80/20 |
| 3 Frequency GLM | `s3_frequency.py` | Poisson GLM with a log(exposure) offset, quasi-Poisson standard errors and drop-one tests |
| 4 Severity GLM | `s4_severity.py` | Gamma GLM on claims capped at EUR 50k, with backward selection and a large-loss loading of 1.299 |
| 5 Rating table | `s5_rating_table.py` | Combines both GLMs and calibrates the base rate to EUR 108.29 |
| 6 GBM challenger | `s6_gbm_compare.py` | LightGBM (Poisson and Tweedie), compared using Gini, lift, double lift and a bootstrap |
| 7 Quote calculator | `s7_quote.py` | Prices a driver with `quote()` and builds the web page |
| 8 Australia | `s8_australia.py` | Same steps on dataCar. The Gini is only 0.095, as there is no claims history or location |

How they fit together:

- Stages 3 and 4 each save a base value and a table of relativities in `outputs/`.
- Stage 5 multiplies them into the rating table, `outputs/rating_table.csv`.
- Stages 6 to 8 price policies using these tables.
- Shared functions are in `src/pricing_utils.py`, so France and Australia run on the same code.

## Run the scripts

For Python, run this in the terminal (about 2 minutes):

```
pip install -r requirements.txt
python src/run_all.py
```

Logs go to `outputs/` and charts go to `outputs/figs/`. To see just the example quotes after that, run
`python src/s7_quote.py`.

For R, open `motor-pricing.Rproj` in RStudio and run this (about 2 minutes):

```r
install.packages(c("dplyr", "tidyr", "ggplot2", "jsonlite", "scales", "lightgbm"))
source("R/run_all.R")
```

The R scripts are in `R/` and have the same names. Logs and charts go to `outputs_r/`.

Unlike the R report, the R scripts draw their own train/test split, so their results are a bit different:

- On the same split as Python, the R GLMs give exactly the same results.
- On R's own split, the GBM's Gini gain drops from 0.037 to 0.014 (90% interval: -0.002 to 0.031). So how much better
  the GBM looks depends on the split.

## Data

All three datasets (freMTPL2freq, freMTPL2sev and ausprivauto0405) come from the
[CASdatasets](https://github.com/dutangc/CASdatasets) R package. They are saved in `data/`:

- `.parquet` files, used by both reports and the Python scripts
- the original `.rda` files, used by the R scripts
- `split.rds`, the Python train/test split, used by the R report

## Limitations

- This is public research data, with nothing on expenses, competitors or retention. The 25% for expenses and 5% for
  profit in the quotes are my assumptions.
- Every policy gets the same large-loss loading.
- The relativities are not smoothed or constrained.
