// ===========================================================================
// utils/time_series_diagnostics.h -- the autocorrelation / time-series
// residual diagnostic: the sample autocorrelation function, the partial
// autocorrelation function, the Ljung-Box portmanteau test and the
// Box-Pierce portmanteau test.
//
// THE GAP THIS FILLS, MEASURED NOT ASSUMED (2026-12-06)
// -----------------------------------------------------------------------
//
//   grep -rinE 'autocorrel|ljung|box.?pierce|\bpacf\b|partial.autocorr
//                |durbin|levinson|\bacf\b' include/ tests/
//   -> 0 hits
//
//   grep -rinE 'arima|exponential.smoothing|holt.winters|seasonal' include/
//   -> 0 hits
//
// **ZERO IMPLEMENTATION.** The repo's optimizers track a moving average of
// the GRADIENT (`optimizers/ademamix.h`, `adabelief.h`); nothing tracks a
// moving average of the RESIDUALS.
//
// IT IS NOT REDUNDANT WITH THE SHIPPED NEIGHBOURS
// ----------------------------------------------------
//
//   * `utils/survival.h` -- reasons about a TIME TO EVENT observed under
//     CENSORING. A hazard set is not a residual series.
//   * `utils/rank_correlation.h` -- an explicitly IID-ASSOCIATION tool.
//     Serial correlation is a different question.
//   * `utils/correlation_tests.h` -- the p-values for Pearson / Spearman /
//     Kendall: three ASSOCIATION coefficients on PAIRED samples. Nothing
//     about a series correlating WITH ITSELF AT A LAG.
//
// This module is the SERIAL counterpart, and it is the standard way to ask
// the question the expansion queue poses: "is there structure left in my
// residuals that my model is missing?"
//
// ===========================================================================
// THE CONVENTIONS, AND WHERE THE REFERENCES DISAGREE
// ===================================================
//
// Every convention below was MEASURED against R 4.5.3 and statsmodels
// 0.15.0 on this host, on IDENTICAL data, not recalled. The full argument
// for each one, with the numbers, is in the companion oracle
// (tests/time_series_diagnostics_oracle.py).
//
// **C1. THE ACF IS THE BIASED ESTIMATOR.** With the series demeaned (C2):
//
//     r_k = sum_{t=0}^{n-1-k} (x_t - xbar)(x_{t+k} - xbar)
//           / sum_{t=0}^{n-1} (x_t - xbar)^2
//
// MEASURED: R's `acf(x, lag.max=h, plot=FALSE)$acf` and statsmodels'
// `acf(x, nlags=h)` (its default, `adjusted=False`) both equal this to
// 1e-13. statsmodels' `adjusted=True` variant is the UNBIASED estimator
// (the denominator scaled by n/(n-k)) and is a DIFFERENT number.
//
// **C2. THE SERIES IS DEMEANED FIRST.** Both references centre by default
// (R `demean=TRUE`, statsmodels `demean=True`). MEASURED: `acf(x + 1000)`
// equals `acf(x)` to 5.97e-15.
//
// **C3. r_0 IS 1.** MEASURED: R's lag-0 acf is 1 to within ONE ULP, and
// NOT always exactly 1 -- over 200 random series R returned exactly 1.0
// for 146 of them and 1 +- 1 ULP for the other 54, because R computes the
// correlation-type acf through the covariance path and its lag-0 value is
// `sumxx/sumxx` accumulated by a DIFFERENT loop order than the numerator
// it divides by. The honest statement is therefore "1 to within one ULP
// against the references", not "exactly 1". **THIS MODULE'S OWN lag 0 IS
// exactly 1.0** -- it is `sum(c*c)/sum(c*c)`, and x/x is exactly 1.0 in
// IEEE-754 for every finite non-zero x -- so the module is strictly
// cleaner than the reference it is measured against.
//
// **C4. THE PACF IS DURBIN-LEVINSON ON THE *BIASED* ACF -- R's
// CONVENTION, NOT statsmodels'.** **THIS IS A REAL FORK BETWEEN THE TWO
// REFERENCES**, and it is the finding that shaped this module.
//
// R's `pacf()` is built from R's own `acf()` -- the BIASED one -- and
// then runs the Levinson-Durbin recursion. statsmodels' `pacf(method=
// 'yw')` runs the same recursion on the UNBIASED acf. They disagree at
// every lag >= 2:
//
//     fixture   lag   R's pacf                statsmodels' pacf('yw')
//     noise      2    0.0158463568682749       0.016594931102
//     noise      4   -0.351728833289986       -0.384676529181
//     ar1        3   -0.161720017313297       -0.183698845463
//     trend      2   -0.00377578605355624    -0.0009165325605843
//
// MEASURED: R's pacf equals DL(biased ACF) to 1e-12 on all three
// fixtures; statsmodels' equals DL(unbiased ACF) to 1e-12 on all three.
//
// **WE SHIP R's CONVENTION, FOR A STRUCTURAL REASON: it is the convention
// under which THIS MODULE'S OWN `autocorrelation()` OUTPUT FEEDS THIS
// MODULE'S OWN `partial_autocorrelation()` WITH NO HIDDEN RE-NORMALISA-
// TION.** R's `Box.test` also consumes the biased acf, so a module that
// used two different acfs would make its own acf and its own portmanteau
// test disagree about what "the autocorrelation" is. **ONE MODULE, ONE
// ACF, ONE SOURCE OF TRUTH.** The statsmodels divergence is documented
// here and the two answers are pinned apart in the suite.
//
// **C5. THE LJUNG-BOX STATISTIC.**
//
//     Q = n(n+2) * sum_{k=1..h} r_k^2 / (n-k)
//
// with `r_k` the BIASED acf. MEASURED: identical to R's
// `Box.test(type="Ljung-Box")` and to statsmodels' `acorr_ljungbox`
// `lb_stat`, to 1e-13 relative.
//
// **C6. THE BOX-PIERCE STATISTIC.**
//
//     Q = n * sum_{k=1..h} r_k^2
//
// MEASURED: identical to R's `Box.test(type="Box-Pierce")` and to
// statsmodels' `bp_stat`.
//
// **C7. THE p-VALUE IS A SURVIVAL FUNCTION, AND THIS IS WHERE THE MODULE
// DIVERGES FROM R -- DELIBERATELY. THIS IS THE FINDING THAT MATTERS MOST.**
//
// R's `Box.test` computes its p-value as `1 - pchisq(STATISTIC, df)`.
// **THAT FORM CANCELS, AND IN THE TAIL IT CANCELS TO A HARD ZERO:**
//
//     statistic              df     1 - cdf              true sf            rel err
//     199.40737183476264      6     0.0                 2.537131287318942e-40   -1.0
//      56.0212024650037       6     2.8823698983160284e-10
//                                                    2.8823694565422844e-10   1.9e-07
//      16.493132707445376     6     0.011338165067340977
//                                                    0.011338165067340969    7.7e-16
//
// **MEASURED IN R ITSELF**: `Box.test(trend, lag=6)` returns `p.value = 0`
// where the truth is `2.537131287318939e-40`. **A p-VALUE OF EXACTLY ZERO
// IS NOT A STRONGER RESULT; IT IS A LOST ONE.** A test that reports
// "p = 0" for every strongly autocorrelated residual is a test whose
// output cannot be compared against any other.
//
// **THIS MODULE COMPUTES THE SURVIVAL FUNCTION DIRECTLY**, by calling the
// repo's shipped `utils/contingency.h::chi_square_survival` -- so there is
// exactly ONE implementation of the chi-square survival function in the
// tree, and it is the one already MEASURED against `scipy.stats.chi2.sf`
// at 2.9e-14 worst relative error over df in 1..100.
//
// **THE DIVERGENCE FROM R IS STATED HERE, IN THE ORACLE, AND PINNED IN THE
// SUITE**: on a fixture whose statistic is large, this module's p-value is
// a small non-zero number where R's is exactly 0.
//
// **C8. `model_df` CHANGES ONLY THE DEGREES OF FREEDOM, NOT THE
// STATISTIC.** MEASURED: R's `fitdf` and statsmodels' `model_df` both
// leave the statistic BIT-IDENTICAL and change only the df, and hence the
// p-value. `df = lag - model_df`.
//
// MEASURED: when `lag - model_df <= 0` statsmodels returns NaN for the
// p-value. R returns `p = 0` at `df == 0` (which is nonsense -- a
// chi-square with zero degrees of freedom is not a distribution) and NaN
// at `df < 0`. **WE FOLLOW statsmodels**: NaN p-value for `df <= 0`, with
// the statistic still reported.
//
// **C9. A CONSTANT SERIES IS NaN, NOT A THROW.** The acf denominator
// vanishes, so every autocorrelation is 0/0. MEASURED: R's
// `acf(rep(1,20))` returns all-NaN and R's `Box.test(rep(1,20))` returns
// `X-squared = NaN, p-value = NA`. This matches the repo's own convention
// in `utils/correlation_tests.h` C5 (*"A CONSTANT SAMPLE IS NaN, NOT A
// THROW"*).
//
// **THE ACF AND THE PACF ARE ASYMMETRIC HERE, AND THAT IS CORRECT.** For a
// constant series the acf is ALL-NaN -- including its lag 0, which is an
// ESTIMATE (`sum(c*c)/sum(c*c)`) and is therefore 0/0. The pacf's lag 0,
// by contrast, is the Levinson-Durbin recursion's SEED: 1.0 by
// construction of the algorithm, independent of the data -- so it stays
// 1.0, and every pacf lag BEYOND it inherits the NaN.
//
// MEASURED: R's `pacf(rep(1,20))` returns NaN for lags 1..3 (R's `pacf`
// has no lag-0 entry at all), so this module's lags 1..3 are NaN too.
// **statsmodels gives a THIRD answer for the same degenerate input** --
// `[1, 0, 0, 0]` -- because its `yule_walker` path returns ZEROS instead
// of propagating the NaN. **THIS MODULE FOLLOWS R**, the reference for C4,
// and propagates the undefinedness: a module that returned zeros here
// would be reporting "no partial autocorrelation" for a series whose
// partial autocorrelation is UNDEFINED, and the caller could not tell the
// two apart.
//
// **C10. AN EMPTY OR TOO-SHORT SERIES THROWS, AND SO DOES A LAG THAT
// EXCEEDS THE DATA.** R and statsmodels SILENTLY TRUNCATE the lag (R:
// `lag.max <- min(lag.max, sampleT - 1)`; statsmodels: `nlags=12` on
// `n=10` returns 10 entries). **WE THROW INSTEAD**: a silent truncation
// returns a vector SHORTER than the caller asked for, and the caller's
// next `acf[max_lag]` is then an out-of-bounds read on a `std::vector`. A
// caller error should be an error, not a silently shorter answer.
//
// **C11. THE MODULE IS MODEL-FREE.** Free functions over a single-column
// `Tensor`, like `utils/survival.h`. No `Layer`, no `Model`, no
// randomness, no optimizer. Nothing here is stochastic, so nothing here
// has a seed.
//
// ===========================================================================

#ifndef NN_UTILS_TIME_SERIES_DIAGNOSTICS_H
#define NN_UTILS_TIME_SERIES_DIAGNOSTICS_H

#include <cstddef>
#include <limits>
#include <vector>

#include "../core/tensor.h"

namespace nn {
namespace utils {

// ---------------------------------------------------------------------------
// The result of a portmanteau test for serial correlation.
//
// `statistic` is the test statistic (C5 for Ljung-Box, C6 for Box-Pierce),
// `p_value` is the p-value under the null hypothesis of NO serial
// correlation, and `degrees_of_freedom` is `lag - model_df` (C8).
//
// `p_value` is NaN when the test is UNDEFINED -- a constant series, whose
// statistic is 0/0 (C9), or a non-positive number of degrees of freedom
// (C8). It is NOT an error: the statistic is NaN too in the first case,
// and the caller can see why.
//
// `degrees_of_freedom` is 0 when the test is undefined for a
// non-positive-df reason, and is the real df otherwise.
// ---------------------------------------------------------------------------
struct SerialCorrelationTestResult {
    double statistic = std::numeric_limits<double>::quiet_NaN();
    double p_value = std::numeric_limits<double>::quiet_NaN();
    size_t degrees_of_freedom = 0;
};

// ---------------------------------------------------------------------------
// autocorrelation -- the SAMPLE AUTOCORRELATION FUNCTION.
//
//   series  the residual series, as a SINGLE-COLUMN Tensor (n rows, 1
//            column). A one-column Tensor is the repo's own convention for
//            a vector of observations (see `utils/survival.h`).
//   max_lag  the highest lag to compute. The returned vector has
//            `max_lag + 1` entries, indexed BY LAG: entry 0 is the lag-0
//            autocorrelation, which is 1 (C3).
//
// The result is the BIASED estimator (C1) of the DEMEANED series (C2).
// Entry 0 is exactly 1.0 (C3).
//
// **A CONSTANT SERIES GIVES AN ALL-NaN VECTOR** (C9) -- the denominator
// vanishes and every autocorrelation is 0/0.
//
// Throws std::invalid_argument when:
//   - the series has no rows;
//   - the series is not a single column;
//   - the series has fewer than two observations;
//   - `max_lag` is not smaller than the number of observations (C10).
// ---------------------------------------------------------------------------
std::vector<double> autocorrelation(const Tensor& series, size_t max_lag);

// ---------------------------------------------------------------------------
// partial_autocorrelation -- the PARTIAL AUTOCORRELATION FUNCTION.
//
//   series   the residual series, as a single-column Tensor.
//   max_lag  the highest lag to compute. The returned vector has
//            `max_lag + 1` entries, indexed BY LAG, and entry 0 is 1.0 --
//            the SAME indexing and the SAME shape as
//            `autocorrelation`'s, so the two are directly comparable.
//
// The partial autocorrelation at lag k is the correlation between x_t and
// x_{t+k} AFTER the effects of lags 1..k-1 have been removed. It is the
// standard tool for asking "which AR ORDER does this residual series
// look like?", and it is computed here by the Levinson-Durbin recursion
// on the BIASED acf (C4) -- R's convention, and the one that keeps this
// module's own acf and its own pacf consistent with each other.
//
// **A CONSTANT SERIES GIVES AN ALL-NaN VECTOR** (C9).
//
// Throws std::invalid_argument on the same grounds as
// `autocorrelation`.
// ---------------------------------------------------------------------------
std::vector<double> partial_autocorrelation(const Tensor& series, size_t max_lag);

// ---------------------------------------------------------------------------
// ljung_box_test -- the LJUNG-BOX portmanteau test for serial correlation.
//
//   series    the residual series, as a single-column Tensor.
//   lag       the highest lag included in the test. The statistic uses
//             lags 1..lag.
//   model_df  the number of degrees of freedom CONSUMED BY THE MODEL that
//             produced the residuals -- p + q for an ARMA(p,q) fit. It
//             reduces the test's degrees of freedom to `lag - model_df`
//             and does NOT change the statistic (C8). Pass 0 when the
//             residuals are not from a fitted model.
//
// The statistic is (C5):
//
//     Q = n(n+2) * sum_{k=1..lag} r_k^2 / (n-k)
//
// with `r_k` the BIASED autocorrelations (C1).
//
// The p-value is the chi-square SURVIVAL function at `lag - model_df`
// degrees of freedom (C7, C8) -- NOT `1 - cdf`, which cancels to exactly
// zero in the tail where R's `Box.test` reports `p.value = 0`.
//
// **A CONSTANT SERIES GIVES A NaN STATISTIC AND A NaN p-VALUE** (C9), not
// a throw.
//
// Throws std::invalid_argument on the same grounds as
// `autocorrelation`.
// ---------------------------------------------------------------------------
SerialCorrelationTestResult ljung_box_test(const Tensor& series, size_t lag,
                                           size_t model_df = 0);

// ---------------------------------------------------------------------------
// box_pierce_test -- the BOX-PIERCE portmanteau test.
//
//   series    the residual series, as a single-column Tensor.
//   lag       the highest lag included in the test.
//   model_df  as in `ljung_box_test` (C8).
//
// The statistic is (C6):
//
//     Q = n * sum_{k=1..lag} r_k^2
//
// Box-Pierce is the SIMPLER sibling of the Ljung-Box test: the same null
// hypothesis, the same degrees of freedom, the same p-value convention --
// but without the (n+2)/(n-k) finite-sample correction, so it is
// ANTICONSERVATIVE in small samples. **The Ljung-Box test is the one to
// reach for**; this one is here because the references ship both and a
// diagnostic that can only produce one of them cannot be compared against
// a table of the other.
//
// The p-value is the chi-square SURVIVAL function (C7) -- the same
// convention as `ljung_box_test`, and the same deliberate divergence from
// R's `1 - pchisq`.
//
// Throws std::invalid_argument on the same grounds as
// `autocorrelation`.
// ---------------------------------------------------------------------------
SerialCorrelationTestResult box_pierce_test(const Tensor& series, size_t lag,
                                            size_t model_df = 0);

}  // namespace utils
}  // namespace nn

#endif  // NN_UTILS_TIME_SERIES_DIAGNOSTICS_H
