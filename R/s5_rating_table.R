# Stage 5 - Pure premium and rating table.
# Pure premium = frequency x capped severity x large-loss loading. Both GLMs use a log link, so:
#   pure premium = base rate x relativity(DrivAge) x relativity(VehAge) x ... x relativity(Region)
# and the two models collapse into ONE table: relativity per band = frequency rel x severity rel.
# Outputs: outputs_r/rating_table.csv and outputs_r/rating_table.json (used by the quote calculator)
source("R/utils.R")

freq_model <- read_json(file.path(OUT, "freq_model.json"), simplifyVector = TRUE)
sev_model  <- read_json(file.path(OUT, "sev_model.json"), simplifyVector = TRUE)
freq_rel <- read.csv(file.path(OUT, "freq_relativities.csv"), colClasses = c(level = "character"))
sev_rel  <- read.csv(file.path(OUT, "sev_relativities.csv"), colClasses = c(level = "character"))
policies <- readRDS("data/policies.rds")
train <- filter(policies, Set == "train")
test  <- filter(policies, Set == "test")

# ---------- 1. Combine the two models into one table ----------
base <- unlist(freq_model$base)                  # one base band per factor, from the frequency model
combined <- combine(freq_rel, sev_rel, base)
rating <- as_tibble(combined$table)
rels <- lookup(rating)
base_sev  <- sev_model$base_sev * combined$rebase     # severity at the frequency base bands
base_rate <- freq_model$base_freq * base_sev * sev_model$loading
print(round(c(base_freq = freq_model$base_freq, base_sev = base_sev, loading = sev_model$loading, base_rate = base_rate), 4))

# ---------- 2. Calibrate: predicted total cost must equal actual total cost (train) ----------
calibration <- sum(train$ClaimCost) / sum(base_rate * apply_table(train, rels) * train$Exposure)
base_rate <- base_rate * calibration
print(round(c(calibration = calibration, base_rate = base_rate), 4))

policies$PP <- base_rate * apply_table(policies, rels)    # pure premium per policy-year
train <- filter(policies, Set == "train")
check <- policies |>
  group_by(Set) |>
  summarise(predicted_cost_m = sum(PP * Exposure) / 1e6, actual_cost_m = sum(ClaimCost) / 1e6,
            average_pure_premium = weighted.mean(PP, Exposure))
print(check)

# ---------- 3. Save ----------
write.csv(mutate(rating, across(where(is.numeric), ~ round(.x, 4))), file.path(OUT, "rating_table.csv"), row.names = FALSE)
write_json(list(base_rate = round(base_rate, 4), base_freq = round(freq_model$base_freq, 5),
                large_loss_loading = round(sev_model$loading, 4), calibration = round(calibration, 4),
                base = as.list(base), factors = unique(rating$factor),
                table  = lapply(lookup(mutate(rating, rel = round(rel, 4))), as.list),
                detail = lapply(split(rating, rating$factor), function(t)
                  setNames(Map(c, round(t$freq_rel, 4), round(t$sev_rel, 4)), t$level))),
           file.path(OUT, "rating_table.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
print(mutate(rating, across(where(is.numeric), ~ round(.x, 3))), n = Inf)

spread <- rating |> group_by(factor) |> summarise(spread = max(rel) / min(rel)) |> arrange(spread)
print(spread)                                             # highest / lowest relativity

young <- as.data.frame(as.list(replace(base, c("DrivAge", "BonusMalus", "Area", "VehPower"),
                                       c("18-20", "91-100", "E", "9-10"))))
print(round(c(base_policy = base_rate, young_driver = base_rate * apply_table(young, rels)), 2))

# ---------- 4. Charts ----------
average <- weighted.mean(train$PP, train$Exposure)
p1 <- ggplot(train, aes(PP, weight = Exposure / 1e3)) +
  geom_histogram(bins = 80, fill = BLUE) +
  geom_vline(xintercept = average, linetype = "dashed", colour = MUTED) +
  scale_x_log10(breaks = c(50, 100, 200, 500, 1000, 2000)) +
  labs(x = "Pure premium (EUR, log scale)", y = "Exposure ('000 yrs)",
       title = sprintf("Pure premium per policy-year (train); average EUR %.0f", average))
save_plot(p1, "s5_pure_premium.png", 7, 4)

p2 <- ggplot(spread, aes(spread, reorder(factor, spread))) +
  geom_col(fill = BLUE, width = 0.6) +
  geom_text(aes(label = sprintf("%.1fx", spread)), hjust = -0.2, size = 3, colour = MUTED) +
  labs(x = "Highest band / lowest band", y = NULL, title = "Spread of each factor's relativities")
save_plot(p2, "s5_spread.png", 6, 4)
