# Stage 4 - Claim severity GLM with large-loss treatment.
# 1. Cap each claim at EUR 50,000: the few claims above are too rare and random to model by factor
# 2. Gamma GLM (log link) on the capped amounts, one row per claim
# 3. Add the cost above the cap back as a flat LARGE-LOSS LOADING = total cost / capped cost
# 4. Keep only factors that really explain claim size (backward selection)
# Outputs: outputs_r/sev_relativities.csv and outputs_r/sev_model.json
source("R/utils.R")

CAP <- 50000
claims <- readRDS("data/claims.rds")
train <- filter(claims, Set == "train")
test  <- filter(claims, Set == "test")
amount <- train$ClaimAmount

# ---------- 1. Choose the cap ----------
caps <- tibble(cap = c(1e4, 2e4, 5e4, 1e5, 2e5)) |>
  mutate(claims_above = sapply(cap, function(x) sum(amount > x)),
         share_of_claims = claims_above / length(amount),
         share_of_cost_above = sapply(cap, function(x) sum(pmax(amount - x, 0))) / sum(amount))
print(caps)
train$Capped <- pmin(amount, CAP)
test$Capped  <- pmin(test$ClaimAmount, CAP)
loading <- sum(amount) / sum(train$Capped)
print(round(c(cap = CAP, claims_capped = sum(amount > CAP), loading = loading), 3))

# ---------- 2. Gamma GLM with backward selection ----------
train$n <- 1                                              # each row is one claim
base <- base_levels(train, FACTORS, "n")                  # base band = most claims
train <- set_base(train, base)
fit <- backward_select(train, "Capped", FACTORS, Gamma(link = "log"))
model <- fit$model
base_sev <- exp(coef(model)[["(Intercept)"]])
print(fit$factors)                                        # factors kept
print(round(c(base_sev = base_sev, dispersion = summary(model)$dispersion), 2))
print(fit$tests)

rel <- relativities(model, train, fit$factors, "n")      # weight = number of claims
write.csv(rel, file.path(OUT, "sev_relativities.csv"), row.names = FALSE)
write_json(list(base_sev = base_sev, base = as.list(base[fit$factors]), factors = fit$factors,
                cap = CAP, loading = loading),
           file.path(OUT, "sev_model.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
print(rel |> select(factor, level, rel, lo, hi) |> mutate(across(where(is.numeric), ~ round(.x, 3))), n = Inf)

# ---------- 3. Holdout check ----------
both <- bind_rows(train, test)
both$predicted <- base_sev * apply_table(both, lookup(rel))
holdout <- both |>
  group_by(Set) |>
  summarise(actual_avg_capped = mean(Capped), predicted_avg_capped = mean(predicted))
print(holdout)

# ---------- 4. Charts ----------
plot_relativities(rel, "s4_sev_relativities.png",
                  sprintf("Severity GLM (Gamma, claims capped at EUR %s)", format(CAP, big.mark = ",")))

# Mean excess: average amount above u, for claims bigger than u. A rising line = heavy tail.
u <- quantile(amount, seq(0.5, 0.999, length.out = 80))
excess <- data.frame(u, mean_excess = sapply(u, function(v) mean(amount[amount > v] - v)))
p <- ggplot(excess, aes(u, mean_excess)) +
  geom_line(colour = BLUE, linewidth = 1) +
  geom_vline(xintercept = CAP, linetype = "dashed", colour = MUTED) +
  annotate("text", x = CAP * 0.9, y = max(excess$mean_excess), label = "cap EUR 50k", hjust = 1, colour = MUTED) +
  scale_x_log10(labels = scales::label_comma()) +
  labs(x = "Threshold u (EUR, log scale)", y = "Mean excess (EUR)", title = "Mean excess: average amount above u")
save_plot(p, "s4_mean_excess.png", 7, 4)
