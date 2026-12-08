# Stage 6 - GBM challenger and model comparison on the 20% test set.
# GBM (gradient boosting): hundreds of small decision trees, each fixing the errors of the ones
# before. It finds curves and interactions by itself, but gives no simple rating table.
#   Frequency    : GLM vs GBM with a Poisson objective, target = claims per year
#   Pure premium : GLM rating table vs GBM with a Tweedie objective, target = capped cost per year
# The GBMs get the RAW (unbanded) variables and choose their own splits.
source("R/utils.R")
suppressPackageStartupMessages(library(lightgbm))

freq_model <- read_json(file.path(OUT, "freq_model.json"), simplifyVector = TRUE)
sev_model  <- read_json(file.path(OUT, "sev_model.json"), simplifyVector = TRUE)
base_rate  <- read_json(file.path(OUT, "rating_table.json"))$base_rate
freq_rel <- read.csv(file.path(OUT, "freq_relativities.csv"), colClasses = c(level = "character"))
rating   <- read.csv(file.path(OUT, "rating_table.csv"), colClasses = c(level = "character"))

# ---------- 1. One table: banded factors (GLM), raw factors (GBM), capped claim cost ----------
raw <- load_french()$freq |>
  transmute(IDpol, DrivAge_raw = DrivAge, VehAge_raw = VehAge, VehPower_raw = VehPower,
            BonusMalus_raw = BonusMalus, LogDensity = log(Density),
            VehBrand_raw = as.integer(VehBrand) - 1,               # categories as 0, 1, 2, ...
            VehGas_raw = as.integer(VehGas) - 1, Region_raw = as.integer(Region) - 1)
capped <- readRDS("data/claims.rds") |>
  group_by(IDpol) |>
  summarise(Capped = sum(pmin(ClaimAmount, sev_model$cap)))
df <- readRDS("data/policies.rds") |>
  left_join(capped, by = "IDpol") |>
  inner_join(raw, by = "IDpol") |>
  mutate(Capped = coalesce(Capped, 0))
FEATURES <- c("DrivAge_raw", "VehAge_raw", "VehPower_raw", "BonusMalus_raw", "LogDensity",
              "VehBrand_raw", "VehGas_raw", "Region_raw")
CATEGORICAL <- c("VehBrand_raw", "VehGas_raw", "Region_raw")

set.seed(1)
df <- mutate(df, fit = Set == "train" & runif(n()) < 0.9,       # 90% of train grows the trees
                 val = Set == "train" & !fit)                     # 10% of train decides when to stop
train <- filter(df, Set == "train")
test  <- filter(df, Set == "test")

# ---------- 2. Train the GBMs ----------
PARAMS <- list(learning_rate = 0.05, num_leaves = 31, min_data_in_leaf = 500, feature_fraction = 0.8,
               bagging_fraction = 0.8, bagging_freq = 1, lambda_l2 = 1, verbose = -1, seed = 1)

train_gbm <- function(objective, target, ...) {
  # Target = target / exposure (a rate per year), weighted by exposure: the GBM version of the
  # GLM's offset. Trees are added until the validation slice stops improving (early stopping).
  dataset <- function(d) lgb.Dataset(as.matrix(d[FEATURES]), label = d[[target]] / d$Exposure,
                                     weight = d$Exposure, categorical_feature = CATEGORICAL)
  model <- lgb.train(c(PARAMS, objective = objective, list(...)), dataset(filter(df, fit)),
                     nrounds = 3000, valids = list(val = dataset(filter(df, val))),
                     early_stopping_rounds = 100, verbose = -1)
  model
}
gbm_freq <- train_gbm("poisson", "ClaimNb")
gbm_pp   <- train_gbm("tweedie", "Capped", tweedie_variance_power = 1.5)
print(c(poisson_trees = gbm_freq$best_iter, tweedie_trees = gbm_pp$best_iter))

# ---------- 3. Test-set predictions (all per policy-year) ----------
gbm_predict <- function(model, d) predict(model, as.matrix(d[FEATURES]))
scale <- sum(train$Capped) / sum(gbm_predict(gbm_pp, train) * train$Exposure)   # calibrate, like the GLM
test <- test |>
  mutate(glm_freq = freq_model$base_freq * apply_table(test, lookup(freq_rel)),
         glm_pp   = base_rate * apply_table(test, lookup(rating)) / sev_model$loading,  # capped basis
         gbm_freq = gbm_predict(gbm_freq, test),
         gbm_pp   = scale * gbm_predict(gbm_pp, test))

# ---------- 4. Scores ----------
null <- poisson_deviance(test$ClaimNb, test$Exposure * sum(test$ClaimNb) / sum(test$Exposure))
scores <- sapply(c(GLM = "glm", GBM = "gbm"), function(m) c(
  freq_deviance_explained = 1 - poisson_deviance(test$ClaimNb, test[[paste0(m, "_freq")]] * test$Exposure) / null,
  freq_gini        = gini(test$ClaimNb, test[[paste0(m, "_freq")]], test$Exposure),
  pp_gini          = gini(test$Capped, test[[paste0(m, "_pp")]], test$Exposure),
  pp_gini_uncapped = gini(test$ClaimCost, test[[paste0(m, "_pp")]], test$Exposure)))
write.csv(scores, file.path(OUT, "model_comparison.csv"))
print(round(scores, 4))                                   # test set
ci <- gini_boot(test$Capped, test$gbm_pp, test$glm_pp, test$Exposure)
print(round(c(gini_gain = scores["pp_gini", "GBM"] - scores["pp_gini", "GLM"], ci), 3))  # GBM - GLM, 90% CI

print(lgb.importance(gbm_pp)[, c("Feature", "Gain")])

lifts <- bind_rows(GLM = lift_table(test, "Capped", "glm_pp"), GBM = lift_table(test, "Capped", "gbm_pp"), .id = "model") |>
  mutate(model = factor(model, levels = c("GLM", "GBM")))
dl <- double_lift(test, "Capped", "gbm_pp", "glm_pp") |> rename(GBM = A, GLM = B)
print(mutate(select(dl, group, actual, GBM, GLM), across(-group, ~ round(.x, 3))))

# ---------- 5. Where do the models disagree? Profile each double-lift group ----------
LADDER <- c(50, 51, 54, 57, 60, 64, 68, 72, 76, 80, 85, 90, 95, 100)   # claim-free bonus-malus path
profile <- test |>
  mutate(ratio = gbm_pp / glm_pp) |>
  add_deciles("ratio") |>
  group_by(group) |>
  summarise(avg_age = weighted.mean(DrivAge_raw, Exposure),
            avg_bm = weighted.mean(BonusMalus_raw, Exposure),
            share_bm50 = weighted.mean(BonusMalus_raw == 50, Exposure),
            share_off_ladder = weighted.mean(!BonusMalus_raw %in% LADDER, Exposure),   # recent claim
            avg_log_density = weighted.mean(LogDensity, Exposure))
print(profile)                                            # group 1 = GBM much lower than GLM

# ---------- 6. Charts ----------
curves <- bind_rows(GLM = lorenz(test$Capped, test$glm_pp, test$Exposure),
                    GBM = lorenz(test$Capped, test$gbm_pp, test$Exposure), .id = "model") |>
  filter(row_number() %% 50 == 1)                                       # thin points for plotting
p1 <- ggplot(curves, aes(x, y, colour = model)) +
  geom_line(linewidth = 1) +
  geom_abline(linetype = "dashed", colour = MUTED) +
  scale_colour_manual(values = c(GLM = BLUE, GBM = ORANGE),
                      labels = sprintf("%s (Gini %.3f)", c("GBM", "GLM"), scores["pp_gini", c("GBM", "GLM")])) +
  labs(x = "Share of exposure", y = "Share of actual claim cost", colour = NULL,
       title = "Lorenz curve: lowest to highest predicted risk")
save_plot(p1, "s6_lorenz.png", 6, 5)

p2 <- ggplot(lifts, aes(group)) +
  geom_col(aes(y = actual), fill = GREY, width = 0.7) +
  geom_line(aes(y = predicted, colour = model), linewidth = 1) +
  geom_point(aes(y = predicted, colour = model)) +
  facet_wrap(~model) +
  scale_colour_manual(values = c(GLM = BLUE, GBM = ORANGE), guide = "none") +
  scale_x_continuous(breaks = 1:10) +
  labs(x = "Decile of predicted risk (equal exposure)", y = "Capped cost per policy-year (EUR)",
       title = "Lift charts: actual (grey bars) vs predicted (line)")
save_plot(p2, "s6_lift.png", 10, 4.5)

p3 <- ggplot(dl, aes(group)) +
  geom_col(aes(y = actual), fill = GREY, width = 0.7) +
  geom_line(aes(y = GLM, colour = "GLM"), linewidth = 1) +
  geom_line(aes(y = GBM, colour = "GBM"), linewidth = 1) +
  geom_hline(yintercept = 1, linetype = "dashed", colour = MUTED) +
  scale_colour_manual(values = c(GLM = BLUE, GBM = ORANGE)) +
  scale_x_continuous(breaks = 1:10) +
  labs(x = "Decile of GBM / GLM ratio", y = "Cost / average", colour = NULL,
       title = "Double lift: actual (grey bars) vs each model, sorted by GBM / GLM")
save_plot(p3, "s6_double_lift.png", 7, 4.5)
