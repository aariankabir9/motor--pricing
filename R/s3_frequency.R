# Stage 3 - Claim frequency GLM.
# ClaimNb ~ Poisson, log(expected claims) = log(Exposure) + b0 + b(band of each factor)
# - log(Exposure) is an OFFSET (coefficient fixed at 1): expected claims grow with time on cover
# - exp(b) for each band is its RELATIVITY: the multiplier vs that factor's base band
# Outputs: outputs_r/freq_relativities.csv and outputs_r/freq_model.json
source("R/utils.R")

policies <- readRDS("data/policies.rds")
train <- filter(policies, Set == "train")
test  <- filter(policies, Set == "test")

# ---------- 1. Fit ----------
# Policies with identical factors are added together (sum of claims and exposure).
# The Poisson estimates are exactly the same, but ~146k rows instead of ~542k: much faster.
grouped <- train |>
  group_by(across(all_of(FACTORS))) |>
  summarise(ClaimNb = sum(ClaimNb), Exposure = sum(Exposure), .groups = "drop")
base <- base_levels(train, FACTORS, "Exposure")           # base band = most exposure
grouped <- set_base(grouped, base)

fit <- backward_select(grouped, "ClaimNb", FACTORS, quasipoisson(),
                       offset = "offset(log(Exposure))")   # quasi-Poisson: allows overdispersion
model <- fit$model
base_freq <- exp(coef(model)[["(Intercept)"]])
dispersion <- summary(model)$dispersion
print(base)                                               # base band of each factor
print(round(c(base_freq = base_freq, dispersion = dispersion), 4))  # dispersion above 1 = overdispersed
print(fit$tests)                                          # drop-one tests: bigger drop = more important

# ---------- 2. Relativities, compared with the raw one-way relativities ----------
rel <- relativities(model, train, fit$factors, "Exposure")
one_ways <- bind_rows(lapply(fit$factors, function(f) one_way(train, f))) |>
  group_by(factor) |>
  mutate(one_way = freq / freq[level == base[factor[1]]]) |>    # one-way relativity vs base band
  ungroup()
rel <- left_join(rel, select(one_ways, factor, level, one_way), by = c("factor", "level"))
write.csv(rel, file.path(OUT, "freq_relativities.csv"), row.names = FALSE)
write_json(list(base_freq = base_freq, base = as.list(base), factors = fit$factors, dispersion = dispersion),
           file.path(OUT, "freq_model.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
print(rel |> filter(factor %in% c("DrivAge", "BonusMalus", "VehGas")) |>
        select(factor, level, rel, lo, hi, one_way) |> mutate(across(where(is.numeric), ~ round(.x, 3))),
      n = Inf)

# ---------- 3. Holdout check: does it predict the test set as well as the train set? ----------
average <- sum(train$ClaimNb) / sum(train$Exposure)
holdout <- policies |>
  mutate(predicted = Exposure * base_freq * apply_table(policies, lookup(rel))) |>
  group_by(Set) |>
  summarise(predicted_claims = sum(predicted), actual_claims = sum(ClaimNb),
            deviance_explained = 1 - poisson_deviance(ClaimNb, predicted) /
                                     poisson_deviance(ClaimNb, Exposure * average))
print(holdout)

# ---------- 4. Chart ----------
plot_relativities(rel, "s3_freq_relativities.png",
                  "Claim frequency GLM: relativity vs base band (* = base). Blue = GLM with 95% CI, grey = one-way")
