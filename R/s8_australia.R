# Stage 8 - Rerun the pipeline on Australian private motor data (dataCar / ausprivauto0405).
# 67,856 policies from 2004-05. Same steps and helper functions as the French project.
# Difference: claim costs are only given as a TOTAL per policy, so severity = average claim
# per policy, weighted by the number of claims.
source("R/utils.R")
suppressPackageStartupMessages(library(lightgbm))

CAP <- 15000                                     # cap on the average claim (AUD)
load("data/ausprivauto0405.rda")

# ---------- 1. Clean and band ----------
ages <- c("youngest people" = "Youngest", "young people" = "Young", "working people" = "Working",
          "older work. people" = "Older working", "old people" = "Old", "oldest people" = "Oldest")
df <- ausprivauto0405 |>
  mutate(DrivAge    = factor(ages[as.character(DrivAge)], levels = ages),
         VehAge     = factor(VehAge, levels = c("youngest cars", "young cars", "old cars", "oldest cars")),
         VehValue_b = cut(VehValue, c(-1, 1, 1.5, 2, 2.5, 3.5, 99),        # in $10,000s; 0 = missing
                          c("<=10k", "10-15k", "15-20k", "20-25k", "25-35k", "35k+")),
         VehBody    = factor(ifelse(VehBody %in% c("Bus", "Convertible", "Motorized caravan", "Roadster"),
                                    "Other", as.character(VehBody))),     # each < 100 exposure-years
         Gender     = factor(Gender))
FACTORS <- c("DrivAge", "VehAge", "VehValue_b", "VehBody", "Gender")

set.seed(42)
df$Set <- ifelse(runif(nrow(df)) < 0.8, "train", "test")
train <- filter(df, Set == "train")
test  <- filter(df, Set == "test")
print(tibble(policies = nrow(df), exposure = sum(df$Exposure), claims = sum(df$ClaimNb),
             frequency = claims / exposure, avg_claim = sum(df$ClaimAmount) / claims))

# ---------- 2. Frequency GLM (quasi-Poisson, log(exposure) offset) ----------
base <- base_levels(train, FACTORS, "Exposure")
freq_fit <- backward_select(set_base(train, base), "ClaimNb", FACTORS, quasipoisson(),
                            offset = "offset(log(Exposure))")
base_freq <- exp(coef(freq_fit$model)[["(Intercept)"]])
print(freq_fit$factors)                                   # frequency factors kept
print(round(c(base_freq = base_freq, dispersion = summary(freq_fit$model)$dispersion), 4))
freq_rel <- relativities(freq_fit$model, train, freq_fit$factors, "Exposure")

# ---------- 3. Severity GLM (Gamma on capped average claim, weight = number of claims) ----------
with_claims <- train |>
  filter(ClaimNb > 0) |>
  mutate(AvgClaim = pmin(ClaimAmount / ClaimNb, CAP))
loading <- sum(with_claims$ClaimAmount) / sum(with_claims$AvgClaim * with_claims$ClaimNb)
sev_base <- base_levels(with_claims, FACTORS, "ClaimNb")
sev_fit <- backward_select(set_base(with_claims, sev_base), "AvgClaim", FACTORS, Gamma(link = "log"),
                           weights = with_claims$ClaimNb)
print(sev_fit$factors)                                    # severity factors kept
print(round(c(cap = CAP, loading = loading), 3))
sev_rel <- relativities(sev_fit$model, with_claims, sev_fit$factors, "ClaimNb")

# ---------- 4. Rating table, calibrated to total cost ----------
combined <- combine(freq_rel, sev_rel, base)
rating <- as_tibble(combined$table)
rels <- lookup(rating)
base_rate <- base_freq * exp(coef(sev_fit$model)[["(Intercept)"]]) * combined$rebase * loading
calibration <- sum(train$ClaimAmount) / sum(base_rate * apply_table(train, rels) * train$Exposure)
base_rate <- base_rate * calibration
write.csv(mutate(rating, across(where(is.numeric), ~ round(.x, 4))), file.path(OUT, "aus_rating_table.csv"), row.names = FALSE)
print(round(c(base_rate = base_rate, calibration = calibration), 3))
print(mutate(rating, across(where(is.numeric), ~ round(.x, 3))), n = Inf)

# ---------- 5. GBM challenger (Tweedie on capped cost per year, raw variables) ----------
add_features <- function(d) mutate(d,
  Capped   = pmin(ClaimAmount / pmax(ClaimNb, 1), CAP) * ClaimNb,
  DrivAgeN = as.integer(DrivAge) - 1,           # age group as 0-5 (keeps the order)
  VehAgeN  = as.integer(VehAge) - 1,
  VehBodyC = as.integer(VehBody) - 1,
  GenderC  = as.integer(Gender) - 1)
train <- add_features(train)
test  <- add_features(test)
FEATURES <- c("DrivAgeN", "VehAgeN", "VehValue", "VehBodyC", "GenderC")
dataset <- function(d) lgb.Dataset(as.matrix(d[FEATURES]), label = d$Capped / d$Exposure,
                                   weight = d$Exposure, categorical_feature = c("VehBodyC", "GenderC"))
set.seed(1)
fit <- runif(nrow(train)) < 0.9
gbm <- lgb.train(list(objective = "tweedie", tweedie_variance_power = 1.5, learning_rate = 0.03,
                      num_leaves = 15, min_data_in_leaf = 300, feature_fraction = 0.8,
                      lambda_l2 = 1, verbose = -1, seed = 1),
                 dataset(train[fit, ]), nrounds = 3000, valids = list(val = dataset(train[!fit, ])),
                 early_stopping_rounds = 100, verbose = -1)

# ---------- 6. Test set ----------
test <- mutate(test, glm = base_rate * apply_table(test, rels) / loading,   # capped basis, like the GBM
                     gbm = predict(gbm, as.matrix(test[FEATURES])))
g <- c(GLM = gini(test$Capped, test$glm, test$Exposure), GBM = gini(test$Capped, test$gbm, test$Exposure))
ci <- gini_boot(test$Capped, test$gbm, test$glm, test$Exposure)
predicted_claims <- sum(base_freq * apply_table(test, lookup(freq_rel)) * test$Exposure)
print(round(c(trees = gbm$best_iter, g, gini_gain = g[["GBM"]] - g[["GLM"]], ci), 3))   # test set, 90% CI
print(tibble(predicted_claims = predicted_claims, actual_claims = sum(test$ClaimNb),
             predicted_cost_m = sum(test$glm * loading * test$Exposure) / 1e6,
             actual_cost_m = sum(test$ClaimAmount) / 1e6))

# ---------- 7. Charts ----------
rel <- bind_rows(mutate(freq_rel, factor = paste("Frequency:", factor)),
                 mutate(sev_rel, factor = paste("Severity:", factor)))
plot_relativities(rel, "s8_aus_relativities.png",
                  "Australian private motor (dataCar 2004-05): GLM relativities (* = base)")
curves <- bind_rows(GLM = lorenz(test$Capped, test$glm, test$Exposure),
                    GBM = lorenz(test$Capped, test$gbm, test$Exposure), .id = "model")
p <- ggplot(curves, aes(x, y, colour = model)) +
  geom_line(linewidth = 1) +
  geom_abline(linetype = "dashed", colour = MUTED) +
  scale_colour_manual(values = c(GLM = BLUE, GBM = ORANGE)) +
  labs(x = "Share of exposure", y = "Share of claim cost", colour = NULL,
       title = sprintf("Australian test set: Gini GLM %.3f, GBM %.3f", g["GLM"], g["GBM"]))
save_plot(p, "s8_aus_lorenz.png", 6, 5)
