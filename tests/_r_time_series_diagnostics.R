#!/usr/bin/env Rscript
# ===========================================================================
# tests/_r_time_series_diagnostics.R -- the R 4.5.3 cross-check for the
# time-series residual diagnostics oracle.
#
# THE ORACLE (tests/time_series_diagnostics_oracle.py) computes every
# quantity with numpy and then asks THIS script for R's answers on the SAME
# data. The two sides therefore cannot see different data -- which is the
# whole point: a hand-transcribed number only transfers across an identical
# fixture, and this repo has already paid for that lesson once
# (tests/test_sinkhorn.cpp).
#
# USAGE (the sibling harnesses' convention -- TSV over stdin/stdout, so no
# JSON package is needed; R 4.5.3 on this host has NO jsonlite):
#
#     stdin : one line per fixture
#              <tag> <TAB> <v1>,<v2>,...,<vn>       (the series)
#     stdout: one line per quantity
#              ACF <tag> <TAB> <r0>,<r1>,...
#              PACF <tag> <TAB> <p1>,<p2>,...      (R's pacf has NO leading 1.0)
#              LJUNG <tag> <TAB> <stat> <TAB> <p>
#              BP <tag> <TAB> <stat> <TAB> <p>
#              LJUNGSF <tag> <TAB> <survival-function p-value>
#              ACFSHIFT <tag> <TAB> <acf of the series shifted by +1000>
#
# Every field is the reference answer for the convention named in the
# oracle's header. NA is printed as "nan" so the oracle can tell
# "undefined" from "a number".
# ===========================================================================

L <- 6

fmt <- function(v) {
  if (length(v) == 0) return("")
  if (is.na(v[1])) return("nan")
  sprintf("%.17g", as.numeric(v))
}

fmt_vec <- function(v) {
  paste(sapply(v, function(z) if (is.na(z)) "nan" else sprintf("%.17g", as.numeric(z))),
        collapse = ",")
}

lines <- readLines(file("stdin", "r"))

for (ln in lines) {
  if (!nzchar(trimws(ln))) next
  parts <- strsplit(ln, "\t", fixed = TRUE)[[1]]
  if (length(parts) < 2) next
  tag <- parts[1]
  vals <- strsplit(parts[2], ",", fixed = TRUE)[[1]]
  x <- as.numeric(vals)
  if (length(x) < 2) next

  # C1/C2/C3: the biased acf. R's acf() demeans by default and its
  # "correlation" type divides by the total sum of squares.
  a <- as.numeric(acf(x, lag.max = L, plot = FALSE)$acf)
  cat(sprintf("ACF %s\t%s\n", tag, fmt_vec(a)))

  # C2: the acf of the series shifted by a constant -- it must not move.
  ashift <- as.numeric(acf(x + 1000, lag.max = L, plot = FALSE)$acf)
  cat(sprintf("ACFSHIFT %s\t%s\n", tag, fmt_vec(ashift)))

  # C4: the pacf. R's pacf() returns lags 1..h with NO leading 1.0 -- the
  # oracle lines its own index k+1 against R's index k.
  p <- as.numeric(pacf(x, lag.max = L, plot = FALSE)$acf)
  cat(sprintf("PACF %s\t%s\n", tag, fmt_vec(p)))

  # C5/C6: the portmanteau statistics. R's Box.test consumes R's acf() --
  # the SAME biased one -- which is why this module uses it too.
  lb <- Box.test(x, lag = L, type = "Ljung-Box")
  bp <- Box.test(x, lag = L, type = "Box-Pierce")
  cat(sprintf("LJUNG %s\t%s\t%s\n", tag, fmt(lb$statistic), fmt(lb$p.value)))
  cat(sprintf("BP %s\t%s\t%s\n", tag, fmt(bp$statistic), fmt(bp$p.value)))

  # C7: the SURVIVAL-function p-value R COULD have reported, next to the
  # `1 - pchisq(...)` one it actually reports. On the trend fixture the two
  # differ by a factor of infinity: the naive form cancels to exactly 0.
  cat(sprintf("LJUNGSF %s\t%s\n", tag,
              fmt(pchisq(lb$statistic, L, lower.tail = FALSE))))
}

# C9: a constant series. R's acf of a constant series is all-NaN, and
# R's Box.test of one returns X-squared = NaN and p-value = NA. The oracle
# pins that the module agrees.
cx <- rep(1, 20)
ca <- as.numeric(acf(cx, lag.max = 3, plot = FALSE)$acf)
cb <- Box.test(cx, lag = 3, type = "Ljung-Box")
cpb <- Box.test(cx, lag = 3, type = "Box-Pierce")
cat(sprintf("ACF constant\t%s\n", fmt_vec(ca)))
cat(sprintf("PACF constant\t%s\n",
            fmt_vec(as.numeric(pacf(cx, lag.max = 3, plot = FALSE)$acf))))
cat(sprintf("LJUNG constant\t%s\t%s\n", fmt(cb$statistic), fmt(cb$p.value)))
cat(sprintf("BP constant\t%s\t%s\n", fmt(cpb$statistic), fmt(cpb$p.value)))
