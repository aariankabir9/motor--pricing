# Run every stage in order; each stage's printout goes to outputs_r/<stage>_log.txt (~2 minutes).
# Run from the project folder: source("R/run_all.R")
stages <- c("s1_explore", "s2_clean", "s3_frequency", "s4_severity", "s5_rating_table",
            "s6_gbm_compare", "s7_quote", "s8_australia")
dir.create("outputs_r", showWarnings = FALSE)
results <- data.frame(stage = stages, status = NA, seconds = NA)

for (i in seq_along(stages)) {
  log <- file.path("outputs_r", paste0(sub("_.*", "", stages[i]), "_log.txt"))
  time <- system.time(code <- system2("Rscript", file.path("R", paste0(stages[i], ".R")), stdout = log, stderr = log))
  results$status[i]  <- if (code == 0) "ok" else "FAILED - see log"
  results$seconds[i] <- round(time[["elapsed"]])
  if (code != 0) break
}
print(results)
