# Shared tools used by every stage (French project and Australian rerun).
# Run all scripts from the project folder (open motor-pricing.Rproj in RStudio).
# Sections: 1 setup | 2 French data and bands | 3 GLM tools | 4 rating tables
#           5 model comparison | 6 charts

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(jsonlite)
})

# ============ 1. Setup ============
OUT  <- "outputs_r"
FIGS <- file.path(OUT, "figs")
dir.create(FIGS, recursive = TRUE, showWarnings = FALSE)

BLUE <- "#2a78d6"; ORANGE <- "#eb6834"; GREY <- "#a9a8a2"; MUTED <- "#52514e"
theme_set(theme_minimal(base_size = 9) +
            theme(plot.title = element_text(face = "bold", size = 11),
                  strip.text = element_text(face = "bold", hjust = 0),
                  panel.grid.minor = element_blank()))

# ============ 2. French data and bands ============
FACTORS <- c("DrivAge", "VehAge", "VehPower", "BonusMalus", "Area", "VehBrand", "VehGas", "Region")
SMALL_REGIONS <- c("Franche-Comte", "Champagne-Ardenne", "Alsace", "Corse", "Auvergne",
                   "Limousin", "Haute-Normandie", "Picardie")   # each < 5,000 exposure-years

load_french <- function() {
  # The two raw files. Policy IDs are stored as a factor (one as "1e+05"), so convert them.
  load("data/freMTPL2freq.rda")
  load("data/freMTPL2sev.rda")
  freMTPL2freq$IDpol <- as.numeric(as.character(freMTPL2freq$IDpol))
  freMTPL2sev$IDpol  <- as.numeric(as.character(freMTPL2sev$IDpol))
  list(freq = freMTPL2freq, sev = freMTPL2sev)
}

band_french <- function(df) {
  # Raw rating factors -> the bands used in the models. Used by Stage 2 and the quote (Stage 7).
  tibble(
    DrivAge    = cut(df$DrivAge, c(17, 20, 22, 25, 29, 39, 49, 59, 69, 120),
                     c("18-20", "21-22", "23-25", "26-29", "30-39", "40-49", "50-59", "60-69", "70+")),
    VehAge     = cut(df$VehAge, c(-1, 0, 5, 12, 17, 120), c("0", "1-5", "6-12", "13-17", "18+")),
    VehPower   = cut(df$VehPower, c(3, 4, 5, 6, 7, 8, 10, 20), c("4", "5", "6", "7", "8", "9-10", "11+")),
    BonusMalus = cut(df$BonusMalus, c(49, 50, 55, 60, 70, 80, 90, 100, 250),
                     c("50", "51-55", "56-60", "61-70", "71-80", "81-90", "91-100", "101+")),
    Area       = factor(df$Area),            # Area = population density in 6 bands
    VehBrand   = factor(df$VehBrand),
    VehGas     = factor(df$VehGas),
    Region     = factor(ifelse(df$Region %in% SMALL_REGIONS, "Other", as.character(df$Region)))
  )
}

one_way <- function(df, f) {
  # Observed claim frequency per band = claims / exposure
  df |>
    group_by(level = .data[[f]]) |>
    summarise(claims = sum(ClaimNb), exposure = sum(Exposure), .groups = "drop") |>
    mutate(factor = f, level = as.character(level), freq = claims / exposure)
}

# ============ 3. GLM tools ============
base_levels <- function(df, factors, w) {
  # Base band of each factor = the band with the most weight (exposure or claims)
  sapply(factors, function(f) names(which.max(tapply(df[[w]], df[[f]], sum))))
}

set_base <- function(df, base) {
  # Make each factor's base band the reference level, keeping the bands in their natural order
  for (f in names(base)) {
    df[[f]] <- droplevels(factor(df[[f]]))
    contrasts(df[[f]]) <- contr.treatment(levels(df[[f]]), base = match(base[[f]], levels(df[[f]])))
  }
  df
}

backward_select <- function(df, y, factors, family, offset = NULL, weights = NULL) {
  # Fit with all factors, then drop the weakest while its p-value is above 5%.
  # Test: drop in deviance, scaled by the Pearson dispersion, vs chi-square. (drop1's "F" option
  # uses a deviance-based dispersion, which is far too small for skewed claim amounts.)
  repeat {
    model <- glm(reformulate(c(factors, offset), y), family = family, data = df, weights = weights)
    tests <- drop1(model, test = "Chisq")[-1, ]             # row 1 is the full model
    p <- tests[[ncol(tests)]]                               # last column = p-value
    if (max(p) < 0.05) return(list(model = model, factors = factors, tests = tests))
    worst <- rownames(tests)[which.max(p)]
    message(sprintf("  drop %s (p = %.2f)", worst, max(p)))
    factors <- setdiff(factors, worst)
  }
}

relativities <- function(model, df, factors, w) {
  # GLM coefficients -> relativities: exp(beta) = multiplier vs the base band (base = 1),
  # with a 95% confidence interval and the weight (exposure or claims) behind each band
  b  <- exp(coef(model))
  ci <- exp(confint.default(model))
  bind_rows(lapply(factors, function(f) {
    weight <- tapply(df[[w]], df[[f]], sum)
    name <- paste0(f, names(weight))                        # coefficient names, e.g. "DrivAge18-20"
    i <- match(name, names(b))                              # NA = base band
    tibble(factor = f, level = names(weight), weight = as.numeric(weight),
           rel = ifelse(is.na(i), 1, b[i]), lo = ifelse(is.na(i), 1, ci[i, 1]),
           hi = ifelse(is.na(i), 1, ci[i, 2]), is_base = is.na(i))
  }))
}

poisson_deviance <- function(y, mu) 2 * sum(ifelse(y > 0, y * log(y / mu), 0) - (y - mu))

# ============ 4. Rating tables ============
combine <- function(freq_rel, sev_rel, base) {
  # Rating table: relativity per band = frequency relativity x severity relativity.
  # Severity is re-based so each factor's base band (from the frequency model) = 1;
  # the re-basing factor moves into the base rate.
  table <- bind_rows(freq_rel, sev_rel) |>
    distinct(factor, level) |>
    left_join(select(freq_rel, factor, level, freq_rel = rel), by = c("factor", "level")) |>
    left_join(select(sev_rel, factor, level, sev_rel = rel), by = c("factor", "level")) |>
    mutate(freq_rel = coalesce(freq_rel, 1), sev_rel = coalesce(sev_rel, 1))  # missing -> 1
  at_base <- filter(table, level == base[factor])
  rebase  <- setNames(at_base$sev_rel, at_base$factor)
  table <- mutate(table, sev_rel = sev_rel / rebase[factor], rel = freq_rel * sev_rel)
  list(table = table, rebase = prod(rebase))
}

lookup <- function(table, col = "rel") {
  # Rating table -> list(factor = c(band = relativity, ...))
  lapply(split(table, table$factor), function(t) setNames(t[[col]], t$level))
}

apply_table <- function(df, rels) {
  # Each policy's product of relativities (one per factor in the lookup)
  out <- rep(1, nrow(df))
  for (f in names(rels)) out <- out * rels[[f]][as.character(df[[f]])]
  unname(out)
}

# ============ 5. Model comparison ============
lorenz <- function(actual, pred, w) {
  # Sort from lowest to highest predicted rate: x = share of exposure, y = share of actual cost
  o <- order(pred)
  tibble(x = c(0, cumsum(w[o]) / sum(w)), y = c(0, cumsum(actual[o]) / sum(actual)))
}

gini <- function(actual, pred, w) {
  # Gini = 1 - 2 x area under the Lorenz curve (trapezium rule). 0 = random, higher = better
  l <- lorenz(actual, pred, w)
  1 - sum(diff(l$x) * (head(l$y, -1) + tail(l$y, -1)))
}

gini_boot <- function(actual, pred_a, pred_b, w, n = 200) {
  # Bootstrap the Gini difference (A - B); returns the 5th and 95th percentiles
  set.seed(0)
  diffs <- replicate(n, {
    i <- sample.int(length(w), replace = TRUE)
    gini(actual[i], pred_a[i], w[i]) - gini(actual[i], pred_b[i], w[i])
  })
  quantile(diffs, c(0.05, 0.95))
}

add_deciles <- function(df, sort_col, n = 10) {
  # Sort by a column, then cut into n groups of equal exposure (group 1 = lowest)
  df |>
    arrange(.data[[sort_col]]) |>
    mutate(group = pmin(floor(cumsum(Exposure) / sum(Exposure) * n), n - 1) + 1)
}

lift_table <- function(df, actual, pred) {
  # Lift chart: 10 equal-exposure groups by predicted rate; actual vs predicted rate per group
  add_deciles(df, pred) |>
    group_by(group) |>
    summarise(actual = sum(.data[[actual]]) / sum(Exposure),
              predicted = sum(.data[[pred]] * Exposure) / sum(Exposure))
}

double_lift <- function(df, actual, a, b) {
  # Groups by the ratio a / b (where the models disagree most). Rates scaled so the average = 1.
  df |>
    mutate(ratio = .data[[a]] / .data[[b]]) |>
    add_deciles("ratio") |>
    group_by(group) |>
    summarise(actual = sum(.data[[actual]]), A = sum(.data[[a]] * Exposure),
              B = sum(.data[[b]] * Exposure), Exposure = sum(Exposure)) |>
    mutate(across(c(actual, A, B), ~ (.x / Exposure) / (sum(.x) / sum(Exposure))))
}

# ============ 6. Charts ============
save_plot <- function(p, file, width = 12, height = 9) {
  # Save to outputs_r/figs/, and show it in the Plots pane when running interactively
  ggsave(file.path(FIGS, file), p, width = width, height = height, dpi = 110, bg = "white")
  if (interactive()) print(p)
}

band_axis <- function(d) {
  # One x-axis key per factor + band, so each facet keeps its bands in their own order
  mutate(d, key = factor(paste(factor, level, sep = "|"), levels = unique(paste(factor, level, sep = "|"))),
         factor = factor(factor, levels = unique(factor)))
}
strip_key <- function(x) sub(".*\\|", "", x)
rotate_x <- theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5))

plot_one_way <- function(d, average, file, title, ncol = 3) {
  # Observed frequency per band; dot size = exposure; lines join ordered bands only
  p <- ggplot(band_axis(d), aes(key, freq)) +
    geom_hline(yintercept = average, linetype = "dashed", colour = MUTED) +
    geom_line(aes(group = factor), data = ~ filter(.x, ordered), colour = BLUE) +
    geom_point(aes(size = exposure), colour = BLUE) +
    facet_wrap(~factor, scales = "free", ncol = ncol) +
    scale_x_discrete(labels = strip_key) +
    scale_size_area(max_size = 4, name = "Exposure (yrs)") +
    expand_limits(y = 0) +
    labs(x = NULL, y = "Claims per year", title = title) + rotate_x
  save_plot(p, file, 13, 4 * ceiling(n_distinct(d$factor) / ncol))
}

plot_relativities <- function(rel, file, title, ncol = 3) {
  # GLM relativity with 95% CI (blue), one-way relativity if present (grey); * = base band
  d <- band_axis(mutate(rel, level = ifelse(is_base, paste0(level, "*"), level)))
  p <- ggplot(d, aes(key, rel)) +
    geom_hline(yintercept = 1, linetype = "dashed", colour = MUTED) +
    (if ("one_way" %in% names(d)) geom_point(aes(y = one_way), colour = GREY, size = 2.5)) +
    geom_pointrange(aes(ymin = lo, ymax = hi), colour = BLUE, size = 0.3) +
    facet_wrap(~factor, scales = "free", ncol = ncol) +
    scale_x_discrete(labels = strip_key) +
    labs(x = NULL, y = "Relativity", title = title) + rotate_x
  save_plot(p, file, 13, 4 * ceiling(n_distinct(d$factor) / ncol))
}
