"""Stage 7 - Quote calculator.

A driver's details -> bands -> relativities -> pure premium -> price.
    price = pure premium / (1 - expense ratio - profit margin)
Expenses and profit are a share of the PRICE, so we divide rather than multiply.

Run:  python s7_quote.py   (prints two example quotes and builds outputs/quote_calculator.html)
"""
import json
import numpy as np
import pandas as pd
from pricing_utils import DATA, OUT, ROOT, band_french, apply_table

RATING = json.load(open(OUT / "rating_table.json"))


def quote(policy, expense_ratio=0.25, profit_margin=0.05):
    """Price one policy, given as a dict of raw values. Prints a factor-by-factor breakdown."""
    bands = band_french(pd.DataFrame([policy])).iloc[0].astype(str)
    premium = RATING["base_rate"]
    print(f"Base rate EUR {premium:,.2f}")
    for factor in RATING["factors"]:
        band = bands[factor]
        rel = RATING["table"][factor][band]
        freq_rel, sev_rel = RATING["detail"][factor][band]
        change = premium * (rel - 1)                       # EUR effect of this step
        premium *= rel
        print(f"  {factor:<10} {band:<12} freq x{freq_rel:.3f}  sev x{sev_rel:.3f}  "
              f"= x{rel:.3f}  {change:+9.2f}  -> EUR {premium:,.2f}")
    price = premium / (1 - expense_ratio - profit_margin)
    print(f"Pure premium EUR {premium:,.2f} -> price EUR {price:,.2f} "
          f"(expenses {expense_ratio:.0%}, profit {profit_margin:.0%})\n")
    return premium, price


if __name__ == "__main__":
    print("=== Experienced driver, clean record ===")
    quote({"DrivAge": 45, "VehAge": 3, "VehPower": 6, "BonusMalus": 50, "Area": "C",
           "VehBrand": "B1", "VehGas": "Regular", "Region": "Centre"})
    print("=== 19-year-old, new licence (BM 100), powerful diesel, Rhone-Alpes ===")
    quote({"DrivAge": 19, "VehAge": 8, "VehPower": 10, "BonusMalus": 100, "Area": "E",
           "VehBrand": "B3", "VehGas": "Diesel", "Region": "Rhone-Alpes"})

    # Web version: put the rating table (and the portfolio average) into the HTML template
    train = pd.read_parquet(DATA / "policies.parquet").query("Set == 'train'")
    average = np.average(RATING["base_rate"] * apply_table(train, RATING["table"]), weights=train.Exposure)
    page = open(ROOT / "src" / "quote_page_template.html").read()
    page = page.replace("__RT__", json.dumps(RATING)).replace("__AVG__", f"{average:.2f}")
    open(OUT / "quote_calculator.html", "w").write(page)
    print(f"Wrote outputs/quote_calculator.html (average pure premium EUR {average:,.2f})")
