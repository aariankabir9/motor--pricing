# Stage 1 - Load and explore the French motor data (freMTPL2).
# freq: one row per policy -> exposure (years on cover), number of claims, rating factors
# sev : one row per claim  -> claim amount (EUR), linked to its policy by IDpol
source("R/utils.R")

d <- load_french()
freq <- d$freq
sev <- d$sev
cost <- sev$ClaimAmount

# ---------- 1. Headline numbers ----------
headline <- tibble(policies = nrow(freq), exposure = sum(freq$Exposure), claims = sum(freq$ClaimNb),
                   frequency = claims / exposure, total_cost_m = sum(cost) / 1e6,
                   mean_claim = mean(cost), median_claim = median(cost), largest_claim = max(cost))
print(headline, width = Inf)

# ---------- 2. Data checks ----------
print(table(ClaimNb = freq$ClaimNb))                     # policies by number of claims
print(summary(freq$Exposure))                            # exposure should be at most 1 year

# Do the two files agree? Claims counted per policy vs claim amounts recorded per policy
amounts <- count(sev, IDpol, name = "n_amounts")
check <- freq |>
  select(IDpol, ClaimNb) |>
  left_join(amounts, by = "IDpol") |>
  mutate(n_amounts = coalesce(n_amounts, 0L))
checks <- tibble(exposure_over_1yr      = sum(freq$Exposure > 1),
                 count_mismatches       = sum(check$ClaimNb != check$n_amounts),
                 amounts_without_policy = sum(!sev$IDpol %in% freq$IDpol))
print(checks)

# ---------- 3. How heavy is the tail? ----------
print(round(quantile(cost, c(.1, .25, .5, .75, .9, .95, .99, .999))))
largest <- sort(cost, decreasing = TRUE)
tail_share <- tibble(largest_pct = c(0.1, 1),
                     n_claims = floor(length(largest) * largest_pct / 100),
                     share_of_cost = sapply(n_claims, function(k) sum(largest[1:k])) / sum(cost))
print(tail_share)
print(head(sort(table(round(cost, 2)), decreasing = TRUE), 5))   # most common claim amounts

# ---------- 4. One-way charts: observed frequency for each rating factor ----------
f <- freq |>
  mutate(DrivAge    = pmin(pmax(DrivAge, 18), 85) %/% 5 * 5,      # rough display bands
         VehAge     = pmin(VehAge, 20),
         VehPower   = pmin(VehPower, 13),
         BonusMalus = cut(BonusMalus, c(49, 50, 60, 70, 80, 90, 100, 230),
                          c("50", "51-60", "61-70", "71-80", "81-90", "91-100", "100+")),
         Density    = floor(log10(Density)))
vars <- c("DrivAge", "VehAge", "BonusMalus", "VehPower", "Area", "Density", "VehBrand", "VehGas", "Region")
ow <- bind_rows(lapply(vars, function(v) one_way(f, v))) |>
  mutate(ordered = !factor %in% c("VehBrand", "VehGas", "Region"))
plot_one_way(ow, headline$frequency, "s1_one_way.png",
             sprintf("Observed claim frequency by rating factor (dashed = average %.3f)", headline$frequency))

# ---------- 5. Severity charts ----------
p1 <- ggplot(data.frame(cost), aes(cost)) +
  geom_histogram(bins = 80, fill = BLUE) +
  scale_x_log10(labels = scales::label_comma()) +
  labs(x = "Claim amount (EUR, log scale)", y = "Number of claims",
       title = "Claim amounts: spike near EUR 1,200")
save_plot(p1, "s1_severity.png", 7, 4)

cumulative <- data.frame(pct = seq_along(largest) / length(largest) * 100,
                         share = cumsum(largest) / sum(cost) * 100)
p2 <- ggplot(cumulative, aes(pct, share)) +
  geom_line(colour = BLUE, linewidth = 1) +
  scale_x_log10() +
  labs(x = "Largest x% of claims (log scale)", y = "% of total cost",
       title = "Share of total cost from the largest x% of claims")
save_plot(p2, "s1_tail.png", 7, 4)
