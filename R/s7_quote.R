# Stage 7 - Quote calculator.
# A driver's details -> bands -> relativities -> pure premium -> price.
#   price = pure premium / (1 - expense ratio - profit margin)
# Expenses and profit are a share of the PRICE, so we divide rather than multiply.
source("R/utils.R")

RATING <- read_json(file.path(OUT, "rating_table.json"))

quote <- function(policy, expense_ratio = 0.25, profit_margin = 0.05) {
  # Price one policy, given as a list of raw values. Prints a factor-by-factor breakdown.
  factors <- unlist(RATING$factors)
  bands <- sapply(band_french(as.data.frame(policy)), as.character)[factors]
  breakdown <- tibble(
    factor   = factors,
    band     = bands,
    freq_rel = as.numeric(mapply(function(f, b) RATING$detail[[f]][[b]][[1]], factors, bands)),
    sev_rel  = as.numeric(mapply(function(f, b) RATING$detail[[f]][[b]][[2]], factors, bands)),
    rel      = as.numeric(mapply(function(f, b) RATING$table[[f]][[b]], factors, bands)),
    premium  = RATING$base_rate * cumprod(rel),                  # running premium after each factor
    change   = premium - lag(premium, default = RATING$base_rate))  # EUR effect of each factor
  print(breakdown)
  pure_premium <- last(breakdown$premium)
  round(c(base_rate = RATING$base_rate, pure_premium = pure_premium,
          price = pure_premium / (1 - expense_ratio - profit_margin)), 2)
}

# Experienced driver, clean record
print(quote(list(DrivAge = 45, VehAge = 3, VehPower = 6, BonusMalus = 50, Area = "C",
                 VehBrand = "B1", VehGas = "Regular", Region = "Centre")))

# 19-year-old, new licence (BM 100), powerful diesel, Rhone-Alpes
print(quote(list(DrivAge = 19, VehAge = 8, VehPower = 10, BonusMalus = 100, Area = "E",
                 VehBrand = "B3", VehGas = "Diesel", Region = "Rhone-Alpes")))

# Web version: put the rating table (and the portfolio average) into the shared HTML template
train <- filter(readRDS("data/policies.rds"), Set == "train")
rating <- read.csv(file.path(OUT, "rating_table.csv"), colClasses = c(level = "character"))
average <- weighted.mean(RATING$base_rate * apply_table(train, lookup(rating)), train$Exposure)
page <- paste(readLines("src/quote_page_template.html", warn = FALSE), collapse = "\n")
page <- sub("__RT__", toJSON(RATING, auto_unbox = TRUE, digits = NA), page, fixed = TRUE)
page <- sub("__AVG__", sprintf("%.2f", average), page, fixed = TRUE)
writeLines(page, file.path(OUT, "quote_calculator.html"))
