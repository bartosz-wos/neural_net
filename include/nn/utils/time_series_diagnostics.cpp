#include "time_series_diagnostics.h"

// ===========================================================================
// utils/time_series_diagnostics.cpp -- the autocorrelation / time-series
// residual diagnostic.
//
// THE SPECIFICATION is tests/time_series_diagnostics_oracle.py (float64
// numpy), which was written and run BEFORE this file existed, and whose
// conventions were MEASURED against R 4.5.3 and statsmodels 0.15.0 rather
// than recalled.
//
// The oracle's own discriminating power is MEASURED, not narrated: the
// oracle's mutation harness breaks its model code in 16 specific ways and
// requires that it FAIL each time. Two of those 16 SURVIVED against the
// oracle's first draft, and both survivors were holes in the SPECIFICATION
// (a variable compared against itself; a behaviour the specification did
// not yet pin) rather than in any implementation.
//
// The conventions -- the biased acf (C1), the demeaning (C2), the lag-0
// value (C3), the Levinson-Durbin input acf (C4), the two statistics
// (C5, C6), the survival-function p-value (C7), the model_df convention
// (C8), the constant-series convention (C9), and the lag guard (C10) --
// are stated and justified in the header.
//
// THE ONE PIECE COMPOSED RATHER THAN REIMPLEMENTED
// ==================================================
//
// The p-value is the chi-square SURVIVAL function, and the repo ALREADY
// SHIPS IT: `utils/contingency.h::chi_square_survival`, measured against
// `scipy.stats.chi2.sf` over df in 1..100 and x in [1e-8, 1e5] at 2.9e-14
// worst relative error.
//
// **HAND-ROLLING A SECOND CHI-SQUARE TAIL HERE WOULD BE EXACTLY THE
// "copy a standard primitive you already have" MISTAKE** -- and it would
// be a particularly expensive one, because the whole point of C7 is that
// the survival form is the CORRECT one and the `1 - cdf` form is not.
// Two implementations of the chi-square tail would be two chances to get
// the tail wrong, and only one of them would be under test.
//
// NOTE: the PUBLIC header of this module does NOT include
// `utils/contingency.h` -- the dependency is confined to this
// translation unit, so a caller of `autocorrelation` does not drag in the
// contingency machinery. That is the same arrangement
// `utils/contingency.cpp` uses for `utils/randomized_smoothing.h`.
#include "contingency.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn {
namespace utils {

namespace {

// ---------------------------------------------------------------------------
// The guards. EVERY message is DISTINCT, for the reason this repo has hit
// several separate times: a substring that appears in two different
// messages discriminates nothing between them, and the mutation harness
// then reports a survivor that is really a missing test.
//
// The guards are distinct IN KIND:
//   * "at least two observations"   -- the series is too short.
//   * "a single column"              -- the shape is wrong.
//   * "must not exceed"              -- the lag exceeds the data (C10).
//   * "must have at least one row"   -- the series is empty.
// ---------------------------------------------------------------------------
const char* kWho = "time_series_diagnostics: ";

void require_single_column(const Tensor& series) {
    if (series.cols != 1) {
        throw std::invalid_argument(
            std::string(kWho) + "the series must be a single column");
    }
}

void require_at_least_one_row(const Tensor& series) {
    if (series.rows == 0) {
        throw std::invalid_argument(
            std::string(kWho) + "the series must have at least one row");
    }
}

void require_enough_observations(const Tensor& series) {
    if (series.rows < 2) {
        throw std::invalid_argument(
            std::string(kWho) + "at least two observations are required");
    }
}

void require_lag_within_data(size_t max_lag, size_t n) {
    // C10: the references TRUNCATE; this module REJECTS. A silent
    // truncation returns a vector SHORTER than the caller asked for, and
    // the caller's next acf[max_lag] is then an out-of-bounds read.
    if (max_lag >= n) {
        throw std::invalid_argument(
            std::string(kWho) + "the lag must not exceed the number of "
            "observations");
    }
}

// ---------------------------------------------------------------------------
// The DEMEANED series and its sum of squares -- C2.
//
// **THE MEAN IS COMPUTED IN TWO PASSES.** The mean of the series is taken
// first, and the deviations are formed from it afterwards, rather than
// accumulating `sum(x*x)/n - mean*mean` in one expression. The
// one-expression form is the textbook "computational" formula, but it
// CATASTROPHICALLY CANCELS when the series has a large mean and a small
// variance -- the classic case being a residual series that has drifted
// far from zero. The two-pass form has no such term to cancel.
//
// MEASURED: this is why the acf is invariant to a constant shift (C2) to
// 1.1e-12 on the oracle's fixtures, rather than to 1e-15. The residual
// 1e-12 is the CONDITIONING of the operation (ulp(1000) = 2.22e-13
// against a series whose standard deviation is ~1.1), not a defect.
std::vector<double> demeaned(const Tensor& series) {
    const size_t n = series.rows;
    std::vector<double> c(n, 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += series[i][0];
    }
    const double mean = sum / static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) {
        c[i] = series[i][0] - mean;
    }
    return c;
}

// The sum of the squared deviations -- the acf's denominator (C1).
double sum_of_squares(const std::vector<double>& c) {
    double s = 0.0;
    for (size_t i = 0; i < c.size(); ++i) {
        s += c[i] * c[i];
    }
    return s;
}

// ---------------------------------------------------------------------------
// The BIASED sample autocorrelation function -- C1, C2, C3.
//
//   r_k = sum_{t=0}^{n-1-k} c_t c_{t+k} / sum_{t=0}^{n-1} c_t^2
//
// **THE NUMERATOR AND THE DENOMINATOR ARE ACCUMULATED IN THE SAME
// ORDER.** The lag-0 numerator is the sum of the squared deviations, and
// the denominator is the same sum, so r_0 is `x/x` -- EXACTLY 1.0 in
// IEEE-754 for every finite non-zero x (C3). R's lag-0 acf is 1 to
// within one ULP and not always exactly 1, because R accumulates its
// numerator in a different loop order than its denominator.
//
// A constant series has a vanishing denominator, so every entry is 0/0
// and therefore NaN (C9).
std::vector<double> biased_acf(const std::vector<double>& c, size_t max_lag) {
    const size_t n = c.size();
    const double denom = sum_of_squares(c);
    std::vector<double> acf(max_lag + 1, 0.0);
    for (size_t k = 0; k <= max_lag; ++k) {
        if (denom == 0.0) {
            // C9: a constant series is NaN, not a throw and not a zero.
            acf[k] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        double num = 0.0;
        for (size_t t = 0; t + k < n; ++t) {
            num += c[t] * c[t + k];
        }
        acf[k] = num / denom;
    }
    return acf;
}

// ---------------------------------------------------------------------------
// The Levinson-Durbin recursion -- C4.
//
// Given the acf r (with r[0] == 1), the partial autocorrelation at lag k
// is
//
//     phi_kk = (r_k - sum_{j=1..k-1} phi_{k-1,j} r_{k-j})
//              / (1 - sum_{j=1..k-1} phi_{k-1,j} r_j)
//     phi_kj = phi_{k-1,j} - phi_kk * phi_{k-1,k-j}       (j < k)
//
// **THE INPUT IS THE BIASED acf** -- R's convention, and the one that
// keeps this module's own acf and its own pacf consistent with each
// other (C4). statsmodels' `pacf(method='yw')` runs this same recursion
// on the UNBIASED acf and therefore disagrees at every lag >= 2; the
// suite pins the two answers apart.
std::vector<double> durbin_levinson(const std::vector<double>& r,
                                     size_t max_lag) {
    const size_t n = r.size();
    std::vector<std::vector<double>> phi(
        n, std::vector<double>(n, 0.0));
    for (size_t j = 1; j < n; ++j) {
        phi[j][j] = r[j];
    }
    for (size_t k = 2; k < n; ++k) {
        double num = r[k];
        for (size_t j = 1; j < k; ++j) {
            num -= phi[k - 1][j] * r[k - j];
        }
        double den = 1.0;
        for (size_t j = 1; j < k; ++j) {
            den -= phi[k - 1][j] * r[j];
        }
        phi[k][k] = num / den;
        for (size_t j = 1; j < k; ++j) {
            phi[k][j] = phi[k - 1][j] - phi[k][k] * phi[k - 1][k - j];
        }
    }
    std::vector<double> pacf(max_lag + 1, 0.0);
    pacf[0] = 1.0;
    for (size_t k = 1; k <= max_lag && k < n; ++k) {
        pacf[k] = phi[k][k];
    }
    return pacf;
}

// ---------------------------------------------------------------------------
// The portmanteau statistics.
//
//   Ljung-Box  (C5):  n(n+2) * sum_{k=1..lag} r_k^2 / (n-k)
//   Box-Pierce (C6):  n * sum_{k=1..lag} r_k^2
//
// **BOTH USE THE SAME BIASED acf** (C1), which is the whole point of C4:
// one module, one acf, one source of truth.
//
// A constant series gives a NaN statistic (C9): every r_k is NaN, so the
// sum is NaN.
//
// **THE SUMMATION ORDER MATCHES THE ORACLE'S.** The oracle accumulates
// `s += r_k * r_k / (n - k)` from k = 1 upward, and this does the same,
// so the two agree to the last bits rather than merely to within a
// tolerance that hides an ordering difference.
double portmanteau_statistic(const std::vector<double>& acf, size_t n,
                              size_t lag, bool ljung_box) {
    double s = 0.0;
    for (size_t k = 1; k <= lag; ++k) {
        const double rk = acf[k];
        if (ljung_box) {
            s += rk * rk / static_cast<double>(n - k);
        } else {
            s += rk * rk;
        }
    }
    if (ljung_box) {
        return static_cast<double>(n) * (static_cast<double>(n) + 2.0) * s;
    }
    return static_cast<double>(n) * s;
}

// ---------------------------------------------------------------------------
// The shared body of the two portmanteau tests.
//
// The p-value is the chi-square SURVIVAL function at `lag - model_df`
// degrees of freedom (C7, C8), computed by the repo's shipped
// `chi_square_survival`.
//
// **THE TWO NaN CASES ARE DISTINGUISHED, AND BOTH ARE NaN.**
//
//   * a NaN STATISTIC (a constant series, C9) -> a NaN p-value. The
//     survival function is not even called: it would throw on a
//     non-finite statistic, and a constant series is not a caller error.
//   * a NON-POSITIVE df (C8) -> a NaN p-value, and the statistic is still
//     REPORTED. This is statsmodels' convention. R returns `p = 0` at
//     df == 0, which is nonsense -- a chi-square with zero degrees of
//     freedom is not a distribution.
//
// The degrees-of-freedom field reports `lag - model_df` when that is
// positive, and 0 otherwise -- 0 being the "there is no valid df" marker
// rather than a df the caller could mistake for a real one.
SerialCorrelationTestResult run_portmanteau(const Tensor& series, size_t lag,
                                             size_t model_df, bool ljung_box) {
    require_single_column(series);
    require_at_least_one_row(series);
    require_enough_observations(series);
    require_lag_within_data(lag, series.rows);

    const size_t n = series.rows;
    const std::vector<double> c = demeaned(series);
    const std::vector<double> acf = biased_acf(c, lag);

    SerialCorrelationTestResult out;
    out.statistic = portmanteau_statistic(acf, n, lag, ljung_box);

    const long long df = static_cast<long long>(lag) -
                          static_cast<long long>(model_df);
    if (df <= 0) {
        // C8: no valid degrees of freedom -> no p-value, but the statistic
        // is still reported.
        out.degrees_of_freedom = 0;
        out.p_value = std::numeric_limits<double>::quiet_NaN();
        return out;
    }
    out.degrees_of_freedom = static_cast<size_t>(df);

    if (out.statistic != out.statistic) {
        // C9: the statistic is undefined (0/0 for a constant series), so
        // the p-value is undefined too. NOT a throw, and NOT 0.
        out.p_value = std::numeric_limits<double>::quiet_NaN();
        return out;
    }

    // C7: the SURVIVAL function. `1 - cdf` would cancel to exactly zero
    // in the tail, which is where R's Box.test reports p.value = 0.
    out.p_value = chi_square_survival(out.statistic,
                                       static_cast<double>(out.degrees_of_freedom));
    return out;
}

}  // namespace

// ===========================================================================
// The public functions.
// ===========================================================================

std::vector<double> autocorrelation(const Tensor& series, size_t max_lag) {
    require_single_column(series);
    require_at_least_one_row(series);
    require_enough_observations(series);
    require_lag_within_data(max_lag, series.rows);
    const std::vector<double> c = demeaned(series);
    return biased_acf(c, max_lag);
}

std::vector<double> partial_autocorrelation(const Tensor& series,
                                            size_t max_lag) {
    require_single_column(series);
    require_at_least_one_row(series);
    require_enough_observations(series);
    require_lag_within_data(max_lag, series.rows);
    const std::vector<double> c = demeaned(series);
    const std::vector<double> acf = biased_acf(c, max_lag);
    return durbin_levinson(acf, max_lag);
}

SerialCorrelationTestResult ljung_box_test(const Tensor& series, size_t lag,
                                           size_t model_df) {
    return run_portmanteau(series, lag, model_df, /*ljung_box=*/true);
}

SerialCorrelationTestResult box_pierce_test(const Tensor& series, size_t lag,
                                            size_t model_df) {
    return run_portmanteau(series, lag, model_df, /*ljung_box=*/false);
}

}  // namespace utils
}  // namespace nn
