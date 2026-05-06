#!/usr/bin/env Rscript
# Companion base-R verification of Engle-Granger cointegration & OU half-life

args <- commandArgs(trailingOnly = TRUE)
csv_path <- if (length(args) >= 1) args[1] else "data/sample_pair.csv"

df <- read.csv(csv_path)
fit <- lm(y ~ x, data = df)
alpha <- unname(coef(fit)[1])
beta <- unname(coef(fit)[2])
resid <- residuals(fit)

# Augmented Dickey-Fuller regression with 1 lag
ds <- diff(resid)
n <- length(ds) - 1
y_adf <- ds[2:length(ds)]
s_lag1 <- resid[2:(n + 1)]
ds_lag1 <- ds[1:n]
adf_fit <- lm(y_adf ~ s_lag1 + ds_lag1)
adf_t <- summary(adf_fit)$coefficients["s_lag1", "t value"]

# Ornstein-Uhlenbeck half-life
ou_fit <- lm(diff(resid) ~ resid[1:(length(resid) - 1)])
lam <- unname(coef(ou_fit)[2])
half_life <- if (lam < 0) -log(2) / lam else Inf

cat(sprintf(
  "R Verification | OLS beta=%.5f | OLS alpha=%.5f | ADF t-stat=%.4f | Half-Life=%.2f days\n",
  beta, alpha, adf_t, half_life
))
