# Stage 2 - Clean the data, band the rating factors, split into train and test.
# Outputs (data/): policies.rds (one row per policy) and claims.rds (one row per claim)
source("R/utils.R")

d <- load_french()
freq <- d$freq
sev <- d$sev

# ---------- 1. Fix data errors ----------
freq <- freq |>
  mutate(Exposure = pmin(Exposure, 1),            # a policy record can't exceed 1 year
         ClaimNb  = pmin(ClaimNb, 4))             # 5-16 claims a year = almost surely errors

# ---------- 2. Band the factors, add claim cost, split 80/20 ----------
cost <- sev |> group_by(IDpol) |> summarise(ClaimCost = sum(ClaimAmount))
set.seed(42)                                      # fixed seed: same split every run
policies <- freq |>
  select(IDpol, Exposure, ClaimNb) |>
  bind_cols(band_french(freq)) |>
  left_join(cost, by = "IDpol") |>
  mutate(ClaimCost = coalesce(ClaimCost, 0),
         Set = ifelse(runif(n()) < 0.8, "train", "test"))
claims <- sev |> inner_join(select(policies, IDpol, Set, all_of(FACTORS)), by = "IDpol")

saveRDS(policies, "data/policies.rds")
saveRDS(claims, "data/claims.rds")

# ---------- 3. Checks ----------
print(tibble(n_policies = nrow(policies), n_claims = sum(policies$ClaimNb), n_claim_records = nrow(claims)))

split_check <- policies |>                       # train and test should look alike
  group_by(Set) |>
  summarise(exposure = sum(Exposure), claims = sum(ClaimNb), cost = sum(ClaimCost)) |>
  mutate(freq = claims / exposure, avg_claim = cost / claims)
print(split_check)

train <- filter(policies, Set == "train")
band_sizes <- bind_rows(lapply(FACTORS, function(f) one_way(train, f)))   # look for thin bands
print(select(band_sizes, factor, level, exposure, claims), n = Inf)

# Cramer's V: how strongly two factors move together (0 = unrelated, 1 = the same information)
cramers_v <- function(a, b) {
  tab <- table(a, b)
  chi2 <- suppressWarnings(chisq.test(tab, correct = FALSE)$statistic)
  sqrt(chi2 / (sum(tab) * (min(dim(tab)) - 1)))
}
V <- expand_grid(a = FACTORS, b = FACTORS) |>
  mutate(v = mapply(function(x, y) cramers_v(train[[x]], train[[y]]), a, b))
print(V |> filter(match(a, FACTORS) < match(b, FACTORS)) |> arrange(desc(v)) |> head(5))   # most related pairs

# ---------- 4. Charts ----------
average <- sum(train$ClaimNb) / sum(train$Exposure)
ow <- band_sizes |>
  mutate(ordered = !factor %in% c("VehBrand", "VehGas", "Region"))
plot_one_way(ow, average, "s2_banded_one_way.png",
             sprintf("Banded factors, training data (dashed = average %.3f)", average))

heat <- ggplot(mutate(V, a = factor(a, FACTORS), b = factor(b, rev(FACTORS))), aes(a, b, fill = v)) +
  geom_tile() +
  geom_text(aes(label = ifelse(a == b, "", sprintf("%.2f", v))), size = 3) +
  scale_fill_gradient(low = "white", high = BLUE, limits = c(0, 1), name = "Cramer's V") +
  labs(x = NULL, y = NULL, title = "How related are the factors?") + rotate_x
save_plot(heat, "s2_cramers_v.png", 7, 6)
