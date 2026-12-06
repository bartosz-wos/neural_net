## The R 4.5.3 cross-check for the multiple-comparison oracle.
##
## R is the ONLY reference for method="hochberg" (statsmodels has no such
## method) and the reference for the family-size convention (n may exceed
## length(p)) and the NaN convention (a NaN p-value is dropped, and the
## default family size then counts only the SURVIVING p-values).
##
## It reads the fixtures from stdin as TSV and writes one line per
## (fixture, method) pair.

library(stats)

lines <- readLines(file("stdin", "r"))
if (length(lines) == 0) quit(status = 0)

for (ln in lines) {
  parts <- strsplit(ln, "\t", fixed = TRUE)[[1]]
  tag <- parts[1]
  pstr <- parts[2]
  nstr <- if (length(parts) >= 3) parts[3] else ""

  pnum <- if (nchar(pstr) == 0) numeric(0) else
          suppressWarnings(as.numeric(strsplit(pstr, ",")[[1]]))

  # The family size: an explicit one wins, and otherwise it is the count
  # of the SURVIVING p-values (R's lazy default, measured).
  if (nchar(nstr) > 0) {
    n <- as.integer(nstr)
  } else {
    n <- length(pnum[!is.na(pnum)])
  }

  for (m in c("bonferroni", "holm", "hochberg", "BH", "BY")) {
    vals <- tryCatch(
      paste(sprintf("%.17g", as.numeric(p.adjust(pnum, method = m, n = n))),
               collapse = ","),
      error = function(e) "ERR")
    cat(tag, m, vals, sep = "\t")
    cat("\n")
  }
}
