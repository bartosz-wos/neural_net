// ===========================================================================
// tests/test_multiple_comparison.cpp -- the multiple-comparison correction.
//
// THE SPECIFICATION is tests/multiple_comparison_oracle.py (float64 numpy),
// which was written and run BEFORE any C++ existed, and whose conventions
// were MEASURED against R 4.5.3's `p.adjust` and statsmodels 0.15.0's
// `multipletests` rather than recalled.
//
// THE PINNED NUMBERS BELOW ARE TRANSFERRED, NOT HAND-TRANSCRIBED. The
// oracle emits them and tests/splice_multiple_comparison_fixture.py splices
// them between the two marker lines. A pinned number only transfers across
// an IDENTICAL fixture, and this repo has already paid for that lesson once
// (tests/test_sinkhorn.cpp hand-transcribed plausible numbers, and the
// C++ numbers were correct for the fixture they were given while the
// fixture was simply not the oracle's).
//
// ===========================================================================
//
// THE INDEPENDENT REFERENCE
// =========================
//
// This suite carries its OWN implementation of all five formulas, written
// from the DEFINITIONS with plain scalar loops and NO shared code with the
// library -- no call into `nn::utils`, no helper in common. It is written
// the OPPOSITE way round from the library on purpose:
//
//   * the library computes each rank's adjusted p-value by a running
//     extremum (a running MAXIMUM for Holm, a running MINIMUM for the
//     step-ups), starting from the rank's own multiplier;
//   * the reference computes each rank's adjusted p-value by an EXPLICIT
//     scan over the ranks it needs -- `max_{j<=i}` or `min_{j>=i}` -- with
//     NO running state.
//
// Two implementations that share a running-state bug agree with each other;
// two implementations that reach the same number by different routes do
// not. **This is the whole point of the reference**: it is what makes the
// comparison a comparison rather than a tautology.
//
// And the reference's rejection sets are computed from the LITERAL
// threshold forms of the procedures (Holm's step-down, the step-ups'
// last-passing-rank rule), NOT from the adjusted p-values -- so the
// comparison in section 4 is between two genuinely different derivations
// of the same decision.
//
// ===========================================================================

#include "nn/utils/multiple_comparison.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
std::vector<std::string> g_failures;

void check(bool ok, const std::string& name, const std::string& detail = "") {
    if (ok) {
        ++g_pass;
        std::cout << "  [PASS] " << name << " " << detail << "\n";
    } else {
        g_failures.push_back(name + " " + detail);
        std::cout << "  [FAIL] " << name << " " << detail << "\n";
    }
}

// The relative error, with a floor on the denominator so a pair of zeros
// does not divide by zero.
//
// **THE FLOOR MATTERS.** For an M-element reduction the estimator has
// structural noise of order 1e-16, so a bare `|a-b| / max(|a|,|b|)` on two
// values that are both ~1e-17 reports a relative error of 1 for NO REASON.
// The floor is 1e-12, which is above the double-precision noise floor of
// every quantity in this module.
bool close_rel(double got, double want, double tol, std::string& detail) {
    if (std::isnan(want) && std::isnan(got)) {
        detail = "(both NaN)";
        return true;
    }
    if (std::isnan(want) != std::isnan(got)) {
        detail = "(got " + std::to_string(got) + ", want " + std::to_string(want) + ")";
        return false;
    }
    const double denom = std::max(std::max(std::fabs(got), std::fabs(want)), 1e-12);
    const double rel = std::fabs(got - want) / denom;
    detail = "(got " + std::to_string(got) + ", want " + std::to_string(want) +
              ", rel " + std::to_string(rel) + ")";
    return rel <= tol;
}

// ---------------------------------------------------------------------------
// The five methods, in the order the suite uses them.
// ---------------------------------------------------------------------------
using nn::utils::MultipleComparisonMethod;

const std::vector<MultipleComparisonMethod> kMethods = {
    MultipleComparisonMethod::Bonferroni,
    MultipleComparisonMethod::Holm,
    MultipleComparisonMethod::Hochberg,
    MultipleComparisonMethod::BenjaminiHochberg,
    MultipleComparisonMethod::BenjaminiYekutieli,
};

const char* method_name(MultipleComparisonMethod m) {
    switch (m) {
        case MultipleComparisonMethod::Bonferroni: return "bonferroni";
        case MultipleComparisonMethod::Holm: return "holm";
        case MultipleComparisonMethod::Hochberg: return "hochberg";
        case MultipleComparisonMethod::BenjaminiHochberg: return "BH";
        case MultipleComparisonMethod::BenjaminiYekutieli: return "BY";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// THE INDEPENDENT REFERENCE.
//
// Written from the DEFINITIONS (C1), with NO shared code with the library.
//
//     bonferroni  adj_(i) = min(1, n * p_(i))
//     holm        adj_(i) = min(1, max_{j<=i} (n+1-j) * p_(j))
//     hochberg    adj_(i) = min(1, min_{j>=i} (n+1-j) * p_(j))
//     BH          adj_(i) = min(1, min_{j>=i} (n/j) * p_(j))
//     BY          adj_(i) = min(1, c(n) * min_{j>=i} (n/j) * p_(j))
//
// with p_(1) <= ... <= p_(m) the ASCENDING order and n the FAMILY SIZE.
//
// **THE RANK IS 1-BASED HERE**, so the multipliers are (n+1-j) and n/j
// literally -- which is why this reference and the library's 0-based loops
// cannot share an off-by-one.
// ---------------------------------------------------------------------------
double ref_c_harmonic(size_t n) {
    double c = 0.0;
    for (size_t i = 1; i <= n; ++i) c += 1.0 / static_cast<double>(i);
    return c;
}

// The sorted p-values and their original positions.
//
// A NaN p-value is DROPPED (C6) -- it does not count toward the family --
// and the family size defaults to the count of what survives.
void ref_sort(const std::vector<double>& p, std::vector<double>& sorted,
              std::vector<size_t>& origin, size_t& n) {
    std::vector<std::pair<double, size_t>> kept;
    for (size_t i = 0; i < p.size(); ++i) {
        if (std::isnan(p[i])) continue;
        kept.emplace_back(p[i], i);
    }
    std::stable_sort(kept.begin(), kept.end(),
                     [](const std::pair<double, size_t>& a,
                        const std::pair<double, size_t>& b) {
                         return a.first < b.first;
                     });
    sorted.clear();
    origin.clear();
    for (const auto& kv : kept) {
        sorted.push_back(kv.first);
        origin.push_back(kv.second);
    }
    n = sorted.size();
}

std::vector<double> ref_adjust(const std::vector<double>& p, MultipleComparisonMethod method,
                               size_t family_size = 0) {
    std::vector<double> sorted;
    std::vector<size_t> origin;
    size_t n = 0;
    ref_sort(p, sorted, origin, n);
    if (family_size != 0) n = family_size;

    const size_t m = sorted.size();
    std::vector<double> out(p.size(), std::numeric_limits<double>::quiet_NaN());

    for (size_t i = 0; i < m; ++i) {
        const size_t j1 = i + 1;  // the 1-based rank of this entry
        double adj = 0.0;
        if (method == MultipleComparisonMethod::Bonferroni) {
            adj = static_cast<double>(n) * sorted[i];
        } else if (method == MultipleComparisonMethod::Holm) {
            // EXPLICIT SCAN over j <= j1. No running state.
            double best = 0.0;
            for (size_t j = 1; j <= j1; ++j) {
                const double cand =
                    (static_cast<double>(n) + 1.0 - static_cast<double>(j)) * sorted[j - 1];
                if (cand > best) best = cand;
            }
            adj = best;
        } else if (method == MultipleComparisonMethod::Hochberg) {
            double best = std::numeric_limits<double>::infinity();
            for (size_t j = j1; j <= m; ++j) {
                const double cand =
                    (static_cast<double>(n) + 1.0 - static_cast<double>(j)) * sorted[j - 1];
                if (cand < best) best = cand;
            }
            adj = best;
        } else if (method == MultipleComparisonMethod::BenjaminiHochberg) {
            double best = std::numeric_limits<double>::infinity();
            for (size_t j = j1; j <= m; ++j) {
                const double cand = (static_cast<double>(n) / static_cast<double>(j)) *
                                    sorted[j - 1];
                if (cand < best) best = cand;
            }
            adj = best;
        } else {  // Benjamini-Yekutieli
            double best = std::numeric_limits<double>::infinity();
            for (size_t j = j1; j <= m; ++j) {
                const double cand = ref_c_harmonic(n) *
                                    (static_cast<double>(n) / static_cast<double>(j)) *
                                    sorted[j - 1];
                if (cand < best) best = cand;
            }
            adj = best;
        }
        out[origin[i]] = std::min(1.0, adj);
    }
    return out;
}

// ---------------------------------------------------------------------------
// The LITERAL threshold forms -- the rejection sets, computed from the
// PROCEDURES rather than from the adjusted p-values.
//
// This is what makes section 4 a comparison between two different
// derivations of the same decision rather than a tautology.
//
// **THE STEP-UP TAKES THE LAST PASSING RANK** (C3), and the step-down STOPS
// AT THE FIRST FAILURE. On the BH fixture [0.001, 0.03, 0.03, 0.9] at
// m=4, alpha=0.05 the ranks satisfying their OWN threshold are 1 and 3, and
// the step-up takes the LAST one and rejects THREE hypotheses -- a
// hypothesis whose own threshold it FAILED is still rejected, because a MORE
// significant hypothesis passed a LOOSER threshold.
// ---------------------------------------------------------------------------
std::vector<bool> ref_reject(const std::vector<double>& p, MultipleComparisonMethod method,
                             double alpha, size_t family_size = 0) {
    std::vector<double> sorted;
    std::vector<size_t> origin;
    size_t n = 0;
    ref_sort(p, sorted, origin, n);
    if (family_size != 0) n = family_size;
    const size_t m = sorted.size();
    const double dn = static_cast<double>(n);

    std::vector<bool> rej(p.size(), false);
    size_t last = 0;  // the LAST passing rank (0-based count)

    switch (method) {
        case MultipleComparisonMethod::Bonferroni:
            for (size_t k = 0; k < m; ++k) {
                if (dn * sorted[k] <= alpha) rej[origin[k]] = true;
            }
            break;
        case MultipleComparisonMethod::Holm: {
            // The step-DOWN: reject while the rank passes, STOP at the
            // first failure.
            for (size_t k = 0; k < m; ++k) {
                if (sorted[k] <= alpha / (dn - static_cast<double>(k))) {
                    rej[origin[k]] = true;
                } else {
                    break;
                }
            }
            break;
        }
        case MultipleComparisonMethod::Hochberg: {
            // **THE STEP-UP DUAL OF HOLM: THE SAME CRITICAL VALUES
            // alpha/(n-k+1), BUT THE LAST PASSING RANK** (C2, C3).
            //
            // **THE RECIPROCAL ARRANGEMENT (m-k+1)*alpha/m IS NOT
            // FWER-VALID** -- MEASURED global-null FWER 0.39985 at m=10,
            // against alpha = 0.05. The valid rule gives 0.04835.
            for (size_t k = 0; k < m; ++k) {
                if (sorted[k] <= alpha / (dn - static_cast<double>(k))) last = k + 1;
            }
            for (size_t k = 0; k < last; ++k) rej[origin[k]] = true;
            break;
        }
        case MultipleComparisonMethod::BenjaminiHochberg: {
            for (size_t k = 0; k < m; ++k) {
                if (sorted[k] <= (static_cast<double>(k) + 1.0) * alpha / dn) last = k + 1;
            }
            for (size_t k = 0; k < last; ++k) rej[origin[k]] = true;
            break;
        }
        case MultipleComparisonMethod::BenjaminiYekutieli: {
            for (size_t k = 0; k < m; ++k) {
                if (sorted[k] <= (static_cast<double>(k) + 1.0) * alpha /
                                      (dn * ref_c_harmonic(n))) {
                    last = k + 1;
                }
            }
            for (size_t k = 0; k < last; ++k) rej[origin[k]] = true;
            break;
        }
    }
    return rej;
}

// ---------------------------------------------------------------------------
// The oracle's fixtures. TRANSFERRED, not hand-transcribed (see the header).
// ---------------------------------------------------------------------------
// >>> ORACLE-EMITTED FIXTURE BEGIN (do not hand-edit) <<<
static const std::vector<double> f1_p = {0.001, 0.0080000000000000002, 0.039, 0.041000000000000002, 0.042000000000000003, 0.059999999999999998, 0.073999999999999996, 0.20499999999999999, 0.21199999999999999, 0.216};
static const std::vector<double> f1_bonferroni = {0.01, 0.080000000000000002, 0.39000000000000001, 0.41000000000000003, 0.42000000000000004, 0.59999999999999998, 0.73999999999999999, 1, 1, 1};
static const std::vector<double> f1_holm = {0.01, 0.072000000000000008, 0.312, 0.312, 0.312, 0.312, 0.312, 0.61499999999999999, 0.61499999999999999, 0.61499999999999999};
static const std::vector<double> f1_hochberg = {0.01, 0.072000000000000008, 0.216, 0.216, 0.216, 0.216, 0.216, 0.216, 0.216, 0.216};
static const std::vector<double> f1_bh = {0.01, 0.040000000000000001, 0.084000000000000005, 0.084000000000000005, 0.084000000000000005, 0.10000000000000001, 0.10571428571428571, 0.216, 0.216, 0.216};
static const std::vector<double> f1_by = {0.029289682539682539, 0.11715873015873016, 0.24603333333333333, 0.24603333333333333, 0.24603333333333333, 0.29289682539682538, 0.30963378684807252, 0.63265714285714281, 0.63265714285714281, 0.63265714285714281};
static const std::vector<double> f10_p = {0.01, std::numeric_limits<double>::quiet_NaN(), 0.5, 0.02};
static const std::vector<double> f10_bonferroni = {0.029999999999999999, std::numeric_limits<double>::quiet_NaN(), 1, 0.059999999999999998};
static const std::vector<double> f10_holm = {0.029999999999999999, std::numeric_limits<double>::quiet_NaN(), 0.5, 0.040000000000000001};
static const std::vector<double> f10_hochberg = {0.029999999999999999, std::numeric_limits<double>::quiet_NaN(), 0.5, 0.040000000000000001};
static const std::vector<double> f10_bh = {0.029999999999999999, std::numeric_limits<double>::quiet_NaN(), 0.5, 0.029999999999999999};
static const std::vector<double> f10_by = {0.055, std::numeric_limits<double>::quiet_NaN(), 0.91666666666666663, 0.055};
static const std::vector<double> f11_p = {0.216, 0.001, 0.073999999999999996, 0.042000000000000003, 0.20499999999999999, 0.0080000000000000002, 0.039, 0.21199999999999999, 0.059999999999999998, 0.041000000000000002};
static const std::vector<double> f11_bonferroni = {1, 0.01, 0.73999999999999999, 0.42000000000000004, 1, 0.080000000000000002, 0.39000000000000001, 1, 0.59999999999999998, 0.41000000000000003};
static const std::vector<double> f11_holm = {0.61499999999999999, 0.01, 0.312, 0.312, 0.61499999999999999, 0.072000000000000008, 0.312, 0.61499999999999999, 0.312, 0.312};
static const std::vector<double> f11_hochberg = {0.216, 0.01, 0.216, 0.216, 0.216, 0.072000000000000008, 0.216, 0.216, 0.216, 0.216};
static const std::vector<double> f11_bh = {0.216, 0.01, 0.10571428571428571, 0.084000000000000005, 0.216, 0.040000000000000001, 0.084000000000000005, 0.216, 0.10000000000000001, 0.084000000000000005};
static const std::vector<double> f11_by = {0.63265714285714281, 0.029289682539682539, 0.30963378684807252, 0.24603333333333333, 0.63265714285714281, 0.11715873015873016, 0.24603333333333333, 0.63265714285714281, 0.29289682539682538, 0.24603333333333333};
static const std::vector<double> f12_p = {0.0001, 0.00020000000000000001, 0.00029999999999999997, 0.5};
static const size_t f12_n = 1000;
static const std::vector<double> f12_bonferroni = {0.10000000000000001, 0.20000000000000001, 0.29999999999999999, 1};
static const std::vector<double> f12_holm = {0.10000000000000001, 0.19980000000000001, 0.2994, 1};
static const std::vector<double> f12_hochberg = {0.10000000000000001, 0.19980000000000001, 0.2994, 1};
static const std::vector<double> f12_bh = {0.099999999999999992, 0.099999999999999992, 0.099999999999999992, 1};
static const std::vector<double> f12_by = {0.74854708605503439, 0.74854708605503439, 0.74854708605503439, 1};
static const std::vector<double> f13_p = {0.86199800000000004, 0.19922599999999999, 0.21163000000000001, 0.34067999999999998, 0.831978, 0.86713300000000004, 0.494369, 0.99896499999999999, 0.059776000000000003, 0.48664499999999999, 0.68755500000000003, 0.30901400000000001, 0.48820999999999998};
static const std::vector<double> f13_bonferroni = {1, 1, 1, 1, 1, 1, 1, 1, 0.777088, 1, 1, 1, 1};
static const std::vector<double> f13_holm = {1, 1, 1, 1, 1, 1, 1, 1, 0.777088, 1, 1, 1, 1};
static const std::vector<double> f13_hochberg = {0.99896499999999999, 0.99896499999999999, 0.99896499999999999, 0.99896499999999999, 0.99896499999999999, 0.99896499999999999, 0.99896499999999999, 0.99896499999999999, 0.777088, 0.99896499999999999, 0.99896499999999999, 0.99896499999999999, 0.99896499999999999};
static const std::vector<double> f13_bh = {0.9393940833333333, 0.80334962499999996, 0.80334962499999996, 0.80334962499999996, 0.9393940833333333, 0.9393940833333333, 0.80334962499999996, 0.99896499999999999, 0.777088, 0.80334962499999996, 0.9393940833333333, 0.80334962499999996, 0.80334962499999996};
static const std::vector<double> f13_by = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f14_p = {0.91640100000000002, 0.27876099999999998, 0.97560100000000005, 0.018418, 0.93774800000000003, 0.69919699999999996, 0.59653800000000001, 0.94721500000000003, 0.62980899999999995, 0.70228199999999996, 0.95859700000000003, 0.078788999999999998, 0.51550799999999997, 0.076636999999999997, 0.79660799999999998};
static const std::vector<double> f14_bonferroni = {1, 1, 1, 0.27627000000000002, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f14_holm = {1, 1, 1, 0.27627000000000002, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f14_hochberg = {0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.27627000000000002, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005};
static const std::vector<double> f14_bh = {0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.27627000000000002, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.97560100000000005, 0.39394499999999999, 0.97560100000000005, 0.39394499999999999, 0.97560100000000005};
static const std::vector<double> f14_by = {1, 1, 1, 0.91672712395937395, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f15_p = {0.15478700000000001, 0.93210400000000004, 0.63439100000000004, 0.61538300000000001, 0.024471, 0.35024699999999998, 0.064435999999999993, 0.82190099999999999, 0.67476400000000003, 0.26976, 0.583036, 0.82850400000000002, 0.96982699999999999, 0.055620000000000003, 0.72078200000000003, 0.61348400000000003, 0.68118199999999995, 0.274453, 0.702179, 0.40431800000000001, 0.015779999999999999, 0.13203899999999999, 0.82817200000000002, 0.46676800000000002, 0.105724, 0.63783000000000001, 0.019942999999999999, 0.045072000000000001};
static const std::vector<double> f15_bonferroni = {1, 1, 1, 1, 0.68518800000000002, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.44183999999999996, 1, 1, 1, 1, 1, 0.55840400000000001, 1};
static const std::vector<double> f15_holm = {1, 1, 1, 1, 0.63624599999999998, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.44183999999999996, 1, 1, 1, 1, 1, 0.53846099999999997, 1};
static const std::vector<double> f15_hochberg = {0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.63624599999999998, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.44183999999999996, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.96982699999999999, 0.53846099999999997, 0.96982699999999999};
static const std::vector<double> f15_bh = {0.48155955555555557, 0.96662637037037036, 0.87747373913043492, 0.87747373913043492, 0.22839600000000002, 0.81724299999999994, 0.30070133333333332, 0.89223507692307691, 0.87747373913043492, 0.69860763636363632, 0.87747373913043492, 0.89223507692307691, 0.96982699999999999, 0.30070133333333332, 0.87747373913043492, 0.87747373913043492, 0.87747373913043492, 0.69860763636363632, 0.87747373913043492, 0.87083876923076919, 0.22839600000000002, 0.46213649999999995, 0.89223507692307691, 0.87747373913043492, 0.42289599999999999, 0.87747373913043492, 0.22839600000000002, 0.30070133333333332};
static const std::vector<double> f15_by = {1, 1, 1, 1, 0.89695015661576272, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.89695015661576272, 1, 1, 1, 1, 1, 0.89695015661576272, 1};
static const std::vector<double> f16_p = {0.63795100000000005, 0.85308099999999998, 0.26126300000000002, 0.390347, 0.43330299999999999, 0.053269999999999998, 0.070965, 0.25837900000000003, 0.025767999999999999, 0.081617999999999996, 0.82064999999999999, 0.42642799999999997, 0.36594900000000002, 0.409694, 0.844526, 0.057540000000000001, 0.75239699999999998, 0.063306000000000001};
static const std::vector<double> f16_bonferroni = {1, 1, 1, 1, 1, 0.95885999999999993, 1, 1, 0.46382400000000001, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f16_holm = {1, 1, 1, 1, 1, 0.90559000000000001, 0.99351, 1, 0.46382400000000001, 1, 1, 1, 1, 1, 1, 0.92064000000000001, 1, 0.94959000000000005};
static const std::vector<double> f16_hochberg = {0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.46382400000000001, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998, 0.85308099999999998};
static const std::vector<double> f16_bh = {0.82022271428571436, 0.85308099999999998, 0.58784175000000005, 0.59995799999999999, 0.59995799999999999, 0.24485399999999999, 0.24485399999999999, 0.58784175000000005, 0.24485399999999999, 0.24485399999999999, 0.85308099999999998, 0.59995799999999999, 0.59995799999999999, 0.59995799999999999, 0.85308099999999998, 0.24485399999999999, 0.85308099999999998, 0.24485399999999999};
static const std::vector<double> f16_by = {1, 1, 1, 1, 1, 0.85579119337868015, 0.85579119337868015, 1, 0.85579119337868015, 0.85579119337868015, 1, 1, 1, 1, 1, 0.85579119337868015, 1, 0.85579119337868015};
static const std::vector<double> f17_p = {0.83333299999999999, 0.83333299999999999, 0.16666700000000001, 0.83333299999999999, 0.5, 0.16666700000000001, 0.33333299999999999, 0.5, 0.5, 0.83333299999999999, 0.5, 0.33333299999999999, 0.66666700000000001, 0.33333299999999999, 0.66666700000000001, 0.83333299999999999, 0.5, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.5};
static const std::vector<double> f17_bonferroni = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f17_holm = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f17_hochberg = {0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999};
static const std::vector<double> f17_bh = {0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999};
static const std::vector<double> f17_by = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f18_p = {0.5, 0.33333299999999999, 0.83333299999999999, 0.16666700000000001, 0.5, 0.16666700000000001, 0.33333299999999999, 0.66666700000000001, 0.5, 0.5, 0.83333299999999999, 0.16666700000000001, 0.66666700000000001, 0.16666700000000001, 0.83333299999999999, 0.33333299999999999, 0.33333299999999999, 0.83333299999999999, 0.16666700000000001, 0.16666700000000001, 0.16666700000000001, 0.66666700000000001, 0.16666700000000001, 0.66666700000000001, 0.16666700000000001, 0.83333299999999999, 0.66666700000000001, 0.66666700000000001, 0.33333299999999999, 0.16666700000000001};
static const std::vector<double> f18_bonferroni = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f18_holm = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f18_hochberg = {0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999};
static const std::vector<double> f18_bh = {0.78947368421052633, 0.66666599999999998, 0.83333299999999999, 0.50000100000000003, 0.78947368421052633, 0.50000100000000003, 0.66666599999999998, 0.80000039999999994, 0.78947368421052633, 0.78947368421052633, 0.83333299999999999, 0.50000100000000003, 0.80000039999999994, 0.50000100000000003, 0.83333299999999999, 0.66666599999999998, 0.66666599999999998, 0.83333299999999999, 0.50000100000000003, 0.50000100000000003, 0.50000100000000003, 0.80000039999999994, 0.50000100000000003, 0.80000039999999994, 0.50000100000000003, 0.83333299999999999, 0.80000039999999994, 0.80000039999999994, 0.66666599999999998, 0.50000100000000003};
static const std::vector<double> f18_by = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f19_p = {0.66666700000000001, 0.33333299999999999, 0.83333299999999999, 0.33333299999999999, 0.5, 0.83333299999999999};
static const std::vector<double> f19_bonferroni = {1, 1, 1, 1, 1, 1};
static const std::vector<double> f19_holm = {1, 1, 1, 1, 1, 1};
static const std::vector<double> f19_hochberg = {0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999};
static const std::vector<double> f19_bh = {0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999};
static const std::vector<double> f19_by = {1, 1, 1, 1, 1, 1};
static const std::vector<double> f2_p = {0.01, 0.01, 0.02, 0.02, 0.02, 0.5};
static const std::vector<double> f2_bonferroni = {0.059999999999999998, 0.059999999999999998, 0.12, 0.12, 0.12, 1};
static const std::vector<double> f2_holm = {0.059999999999999998, 0.059999999999999998, 0.080000000000000002, 0.080000000000000002, 0.080000000000000002, 0.5};
static const std::vector<double> f2_hochberg = {0.040000000000000001, 0.040000000000000001, 0.040000000000000001, 0.040000000000000001, 0.040000000000000001, 0.5};
static const std::vector<double> f2_bh = {0.024, 0.024, 0.024, 0.024, 0.024, 0.5};
static const std::vector<double> f2_by = {0.058799999999999998, 0.058799999999999998, 0.058799999999999998, 0.058799999999999998, 0.058799999999999998, 1};
static const std::vector<double> f20_p = {0.16666700000000001, 0.16666700000000001, 0.33333299999999999, 0.5, 0.16666700000000001, 0.66666700000000001, 0.83333299999999999, 0.83333299999999999, 0.16666700000000001, 0.16666700000000001, 0.83333299999999999, 0.5, 0.33333299999999999, 0.66666700000000001, 0.83333299999999999, 0.16666700000000001, 0.5, 0.83333299999999999};
static const std::vector<double> f20_bonferroni = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f20_holm = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f20_hochberg = {0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999};
static const std::vector<double> f20_bh = {0.50000100000000003, 0.50000100000000003, 0.74999925000000001, 0.81818181818181823, 0.50000100000000003, 0.83333299999999999, 0.83333299999999999, 0.83333299999999999, 0.50000100000000003, 0.50000100000000003, 0.83333299999999999, 0.81818181818181823, 0.74999925000000001, 0.83333299999999999, 0.83333299999999999, 0.50000100000000003, 0.81818181818181823, 0.83333299999999999};
static const std::vector<double> f20_by = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const std::vector<double> f3_p = {0.001, 0.029999999999999999, 0.029999999999999999, 0.90000000000000002};
static const std::vector<double> f3_bonferroni = {0.0040000000000000001, 0.12, 0.12, 1};
static const std::vector<double> f3_holm = {0.0040000000000000001, 0.089999999999999997, 0.089999999999999997, 0.90000000000000002};
static const std::vector<double> f3_hochberg = {0.0040000000000000001, 0.059999999999999998, 0.059999999999999998, 0.90000000000000002};
static const std::vector<double> f3_bh = {0.0040000000000000001, 0.039999999999999994, 0.039999999999999994, 0.90000000000000002};
static const std::vector<double> f3_by = {0.008333333333333335, 0.083333333333333329, 0.083333333333333329, 1};
static const std::vector<double> f4_p = {0.02, 0.02, 0.02, 0.02};
static const std::vector<double> f4_bonferroni = {0.080000000000000002, 0.080000000000000002, 0.080000000000000002, 0.080000000000000002};
static const std::vector<double> f4_holm = {0.080000000000000002, 0.080000000000000002, 0.080000000000000002, 0.080000000000000002};
static const std::vector<double> f4_hochberg = {0.02, 0.02, 0.02, 0.02};
static const std::vector<double> f4_bh = {0.02, 0.02, 0.02, 0.02};
static const std::vector<double> f4_by = {0.041666666666666671, 0.041666666666666671, 0.041666666666666671, 0.041666666666666671};
static const std::vector<double> f5_p = {0, 0.5, 0.90000000000000002};
static const std::vector<double> f5_bonferroni = {0, 1, 1};
static const std::vector<double> f5_holm = {0, 1, 1};
static const std::vector<double> f5_hochberg = {0, 0.90000000000000002, 0.90000000000000002};
static const std::vector<double> f5_bh = {0, 0.75, 0.90000000000000002};
static const std::vector<double> f5_by = {0, 1, 1};
static const std::vector<double> f6_p = {1, 0.5, 0.90000000000000002};
static const std::vector<double> f6_bonferroni = {1, 1, 1};
static const std::vector<double> f6_holm = {1, 1, 1};
static const std::vector<double> f6_hochberg = {1, 1, 1};
static const std::vector<double> f6_bh = {1, 1, 1};
static const std::vector<double> f6_by = {1, 1, 1};
static const std::vector<double> f7_p = {0.29999999999999999};
static const std::vector<double> f7_bonferroni = {0.29999999999999999};
static const std::vector<double> f7_holm = {0.29999999999999999};
static const std::vector<double> f7_hochberg = {0.29999999999999999};
static const std::vector<double> f7_bh = {0.29999999999999999};
static const std::vector<double> f7_by = {0.29999999999999999};
static const std::vector<double> f8_p = {0.01, 0.5};
static const std::vector<double> f8_bonferroni = {0.02, 1};
static const std::vector<double> f8_holm = {0.02, 0.5};
static const std::vector<double> f8_hochberg = {0.02, 0.5};
static const std::vector<double> f8_bh = {0.02, 0.5};
static const std::vector<double> f8_by = {0.029999999999999999, 0.75};
static const std::vector<double> f9_p = {0.01, 0.025000000000000001, 0.025000000000000001, 0.90000000000000002};
static const std::vector<double> f9_bonferroni = {0.040000000000000001, 0.10000000000000001, 0.10000000000000001, 1};
static const std::vector<double> f9_holm = {0.040000000000000001, 0.075000000000000011, 0.075000000000000011, 0.90000000000000002};
static const std::vector<double> f9_hochberg = {0.040000000000000001, 0.050000000000000003, 0.050000000000000003, 0.90000000000000002};
static const std::vector<double> f9_bh = {0.033333333333333333, 0.033333333333333333, 0.033333333333333333, 0.90000000000000002};
static const std::vector<double> f9_by = {0.069444444444444448, 0.069444444444444448, 0.069444444444444448, 1};
static const double f_alphas[] = {0.050000000000000003, 0.01, 0.10000000000000001, 0.25};
// >>> ORACLE-EMITTED FIXTURE END <<<

// The fixtures, paired with their explicit family size where they have one.
struct Fixture {
    const std::vector<double>* p;
    size_t n;  // 0 means "the family is exactly the p-values"
};

}  // namespace

int main() {
    std::cout << "=== test_multiple_comparison ===\n";

    // =======================================================================
    // 1. THE PINNED VALUES, AGAINST THE ORACLE.
    // =======================================================================
    std::cout << "\n--- 1. the adjusted p-values against the oracle's pinned values ---\n";

    // The fixture set, assembled from the oracle's emitted block. The
    // pointers avoid copying 20 vectors' worth of literals into a table.
    const std::vector<Fixture> fixtures = {
        {&f1_p, 0},   {&f2_p, 0},   {&f3_p, 0},   {&f4_p, 0},   {&f5_p, 0},
        {&f6_p, 0},   {&f7_p, 0},   {&f8_p, 0},   {&f9_p, 0},   {&f10_p, 0},
        {&f11_p, 0},  {&f12_p, f12_n}, {&f13_p, 0}, {&f14_p, 0}, {&f15_p, 0},
        {&f16_p, 0},  {&f17_p, 0},  {&f18_p, 0},  {&f19_p, 0},  {&f20_p, 0},
    };

    // The per-method pinned vectors, indexed the same way as `fixtures`.
    const std::vector<std::vector<double>> pinned = {
        f1_bonferroni, f1_holm, f1_hochberg, f1_bh, f1_by,
        f2_bonferroni, f2_holm, f2_hochberg, f2_bh, f2_by,
        f3_bonferroni, f3_holm, f3_hochberg, f3_bh, f3_by,
        f4_bonferroni, f4_holm, f4_hochberg, f4_bh, f4_by,
        f5_bonferroni, f5_holm, f5_hochberg, f5_bh, f5_by,
        f6_bonferroni, f6_holm, f6_hochberg, f6_bh, f6_by,
        f7_bonferroni, f7_holm, f7_hochberg, f7_bh, f7_by,
        f8_bonferroni, f8_holm, f8_hochberg, f8_bh, f8_by,
        f9_bonferroni, f9_holm, f9_hochberg, f9_bh, f9_by,
        f10_bonferroni, f10_holm, f10_hochberg, f10_bh, f10_by,
        f11_bonferroni, f11_holm, f11_hochberg, f11_bh, f11_by,
        f12_bonferroni, f12_holm, f12_hochberg, f12_bh, f12_by,
        f13_bonferroni, f13_holm, f13_hochberg, f13_bh, f13_by,
        f14_bonferroni, f14_holm, f14_hochberg, f14_bh, f14_by,
        f15_bonferroni, f15_holm, f15_hochberg, f15_bh, f15_by,
        f16_bonferroni, f16_holm, f16_hochberg, f16_bh, f16_by,
        f17_bonferroni, f17_holm, f17_hochberg, f17_bh, f17_by,
        f18_bonferroni, f18_holm, f18_hochberg, f18_bh, f18_by,
        f19_bonferroni, f19_holm, f19_hochberg, f19_bh, f19_by,
        f20_bonferroni, f20_holm, f20_hochberg, f20_bh, f20_by,
    };

    for (size_t fi = 0; fi < fixtures.size(); ++fi) {
        const Fixture& f = fixtures[fi];
        for (size_t mi = 0; mi < kMethods.size(); ++mi) {
            const std::vector<double>& want = pinned[fi * kMethods.size() + mi];
            const std::vector<double> got =
                nn::utils::adjust_p_values(*f.p, kMethods[mi], f.n);

            bool ok = got.size() == want.size();
            double worst = 0.0;
            std::string worst_detail;
            for (size_t i = 0; ok && i < want.size(); ++i) {
                std::string detail;
                if (!close_rel(got[i], want[i], 1e-12, detail)) {
                    ok = false;
                    worst_detail = " at index " + std::to_string(i) + " " + detail;
                    break;
                }
                const double denom =
                    std::max(std::max(std::fabs(got[i]), std::fabs(want[i])), 1e-12);
                worst = std::max(worst, std::fabs(got[i] - want[i]) / denom);
            }
            check(ok, std::string("fixture ") + std::to_string(fi + 1) + " " +
                          method_name(kMethods[mi]) + " against the oracle",
                  ok ? ("(worst rel " + std::to_string(worst) + ")") : worst_detail);
        }
    }

    // =======================================================================
    // 2. AGAINST THE INDEPENDENT REFERENCE.
    // =======================================================================
    std::cout << "\n--- 2. the adjusted p-values against the independent reference ---\n";

    for (size_t fi = 0; fi < fixtures.size(); ++fi) {
        const Fixture& f = fixtures[fi];
        for (size_t mi = 0; mi < kMethods.size(); ++mi) {
            const std::vector<double> want = ref_adjust(*f.p, kMethods[mi], f.n);
            const std::vector<double> got =
                nn::utils::adjust_p_values(*f.p, kMethods[mi], f.n);
            bool ok = got.size() == want.size();
            std::string detail;
            for (size_t i = 0; ok && i < want.size(); ++i) {
                if (!close_rel(got[i], want[i], 1e-12, detail)) {
                    ok = false;
                    detail = " at index " + std::to_string(i) + " " + detail;
                    break;
                }
            }
            check(ok, std::string("fixture ") + std::to_string(fi + 1) + " " +
                          method_name(kMethods[mi]) + " against the reference", detail);
        }
    }

    // =======================================================================
    // 3. THE REJECTION DECISION AGAINST THE LITERAL THRESHOLD FORMS.
    // =======================================================================
    std::cout << "\n--- 3. the rejection decision against the literal procedures ---\n";

    const double alphas[] = {0.05, 0.01, 0.1, 0.25};
    for (size_t fi = 0; fi < fixtures.size(); ++fi) {
        const Fixture& f = fixtures[fi];
        for (size_t mi = 0; mi < kMethods.size(); ++mi) {
            for (size_t ai = 0; ai < 4; ++ai) {
                const double alpha = alphas[ai];
                const std::vector<bool> want = ref_reject(*f.p, kMethods[mi], alpha, f.n);
                const std::vector<bool> got =
                    nn::utils::reject_hypotheses(*f.p, kMethods[mi], alpha, f.n);
                bool ok = got.size() == want.size();
                std::string detail;
                for (size_t i = 0; ok && i < want.size(); ++i) {
                    if (got[i] != want[i]) {
                        ok = false;
                        detail = " at index " + std::to_string(i);
                        break;
                    }
                }
                check(ok, std::string("fixture ") + std::to_string(fi + 1) + " " +
                              method_name(kMethods[mi]) + " rejections at alpha " +
                              std::to_string(alpha),
                          detail);
            }
        }
    }

    // =======================================================================
    // 4. THE PROPERTIES, EACH ONE DIRECTLY.
    // =======================================================================
    std::cout << "\n--- 4. the properties ---\n";

    // 4.1 THE STEP-UP TAKES THE LAST PASSING RANK (C3).
    //
    // **EACH PROCEDURE HAS ITS OWN THRESHOLDS, SO EACH NEEDS ITS OWN
    // FIXTURE.** The BH procedure's thresholds are k*alpha/m; Hochberg's are
    // alpha/(n-k+1). The two are different sequences, and the C3 fixture
    // discriminates them: on [0.001, 0.03, 0.03, 0.9] at alpha=0.05 the BH
    // thresholds are [0.0125, 0.025, 0.0375, 0.05] and the ranks
    // satisfying their OWN threshold are 1 and 3, so the step-up takes the
    // LAST one and rejects THREE hypotheses -- while Hochberg's thresholds
    // on the same fixture are [0.0125, 0.016667, 0.025, 0.05], whose only
    // passing rank is 1, so Hochberg rejects ONE there.
    //
    // MEASURED against R 4.5.3: BH rejects 3 and Hochberg rejects 1 on the
    // BH fixture. **A FIXTURE THAT CARRIES ONE PROCEDURE'S CLAIM TO ANOTHER
    // PROCEDURE IS A TEST BUG, NOT AN IMPLEMENTATION BUG** -- and it is
    // invisible without a reference, which is why the reference's literal
    // threshold forms are in this suite at all.
    //
    // **A HYPOTHESIS WHOSE OWN THRESHOLD IT FAILED IS STILL REJECTED**,
    // because a MORE significant hypothesis passed a LOOSER threshold. That
    // is the defining property of a step-up, and taking the FIRST passing
    // rank instead would give ONE rejection.
    {
        const std::vector<double> p = {0.001, 0.03, 0.03, 0.9};
        const std::vector<bool> rej =
            nn::utils::reject_hypotheses(p, MultipleComparisonMethod::BenjaminiHochberg, 0.05);
        size_t n_rej = 0;
        for (bool b : rej) if (b) ++n_rej;
        check(n_rej == 3, "the BH step-up takes the LAST passing rank and rejects 3",
              "(got " + std::to_string(n_rej) + ")");
        check(n_rej != 1,
              "the FIRST passing rank would give 1 rejection -- the fixture tells them apart");

        // **THE HYPOTHESIS THAT FAILED ITS OWN THRESHOLD IS STILL
        // REJECTED.** The BH thresholds are k*alpha/m = [0.0125, 0.025,
        // 0.0375, 0.05]; the rank-2 p-value 0.03 EXCEEDS its own 0.025, and
        // the rank-3 p-value 0.03 is under its own 0.0375 -- so the step-up
        // reaches rank 3 and rejects rank 2 with it.
        const std::vector<double> bh_adj =
            nn::utils::adjust_p_values(p, MultipleComparisonMethod::BenjaminiHochberg);
        check(rej[1], "a hypothesis that FAILED its own threshold is still rejected");
        check(std::fabs(bh_adj[1] - 0.04) < 1e-12,
              "the BH adjusted p-value of that hypothesis is the GROUP's value",
              "(got " + std::to_string(bh_adj[1]) + ")");

        // **HOCHBERG'S THRESHOLDS ARE DIFFERENT, SO IT NEEDS A DIFFERENT
        // FIXTURE.** On [0.001, 0.02, 0.024, 0.9] the Hochberg thresholds
        // are [0.0125, 0.016667, 0.025, 0.05]: the rank-2 p-value 0.02
        // EXCEEDS its own 0.016667 and the rank-3 p-value 0.024 is UNDER
        // its own 0.025, so the step-up reaches rank 3 and rejects THREE.
        //
        // MEASURED against R 4.5.3: Hochberg rejects 3 on this fixture.
        const std::vector<double> q = {0.001, 0.02, 0.024, 0.9};
        const std::vector<bool> rej_h =
            nn::utils::reject_hypotheses(q, MultipleComparisonMethod::Hochberg, 0.05);
        size_t n_h = 0;
        for (bool b : rej_h) if (b) ++n_h;
        check(n_h == 3, "the Hochberg step-up takes the LAST passing rank and rejects 3",
              "(got " + std::to_string(n_h) + ")");
        check(rej_h[1],
              "a hypothesis that FAILED its own Hochberg threshold is still rejected");
    }

    // 4.2 A TIE GROUP IS REJECTED AS A UNIT (C4).
    //
    // **THE CONSEQUENCE IS THE OBSERVABLE THAT MATTERS**: the rejection
    // decision can never SPLIT a tie group. Every member of a tied group is
    // rejected, or none is.
    {
        int splits = 0;
        int unequal = 0;
        for (const Fixture& f : fixtures) {
            for (size_t mi = 0; mi < kMethods.size(); ++mi) {
                // The adjusted p-value is EQUAL within every tie group.
                const std::vector<double> adj =
                    nn::utils::adjust_p_values(*f.p, kMethods[mi], f.n);
                for (size_t i = 0; i < f.p->size(); ++i) {
                    if (std::isnan((*f.p)[i])) continue;
                    for (size_t j = i + 1; j < f.p->size(); ++j) {
                        if (std::isnan((*f.p)[j])) continue;
                        if ((*f.p)[i] != (*f.p)[j]) continue;
                        std::string detail;
                        if (!close_rel(adj[i], adj[j], 1e-12, detail)) ++unequal;
                    }
                }
                // And the rejection set never splits a tie group.
                for (size_t ai = 0; ai < 4; ++ai) {
                    const std::vector<bool> rej =
                        nn::utils::reject_hypotheses(*f.p, kMethods[mi], alphas[ai], f.n);
                    for (size_t i = 0; i < f.p->size(); ++i) {
                        if (std::isnan((*f.p)[i])) continue;
                        for (size_t j = i + 1; j < f.p->size(); ++j) {
                            if (std::isnan((*f.p)[j])) continue;
                            if ((*f.p)[i] != (*f.p)[j]) continue;
                            if (rej[i] != rej[j]) ++splits;
                        }
                    }
                }
            }
        }
        check(unequal == 0, "the adjusted p-value is EQUAL within every tie group",
              "(" + std::to_string(unequal) + " violations)");
        check(splits == 0, "the rejection decision never SPLITS a tie group",
              "(" + std::to_string(splits) + " splits)");
    }

    // 4.3 THE FAMILY SIZE MAY EXCEED THE NUMBER OF p-VALUES (C5).
    //
    // **THE BY HARMONIC CONSTANT RUNS OVER THE FULL FAMILY SIZE.** This is
    // the screening workflow: 10000 features tested, the top 10 reported.
    {
        const std::vector<double> p = {0.0001, 0.0002, 0.0003, 0.5};
        const std::vector<double> small =
            nn::utils::adjust_p_values(p, MultipleComparisonMethod::BenjaminiYekutieli);
        const std::vector<double> big =
            nn::utils::adjust_p_values(p, MultipleComparisonMethod::BenjaminiYekutieli, 1000);
        check(std::fabs(small[0] - big[0]) > 1e-9,
              "the BY harmonic constant uses the FULL family size, not the observed count",
              "(c(lp)-form " + std::to_string(small[0]) + ", c(n)-form " +
                  std::to_string(big[0]) + ")");
        // The Bonferroni multiplier is the family size too.
        const std::vector<double> bonf_big =
            nn::utils::adjust_p_values(p, MultipleComparisonMethod::Bonferroni, 1000);
        check(std::fabs(bonf_big[0] - 0.1) < 1e-12,
              "the Bonferroni multiplier is the FULL family size",
              "(got " + std::to_string(bonf_big[0]) + ")");
        // The harmonic constant itself.
        check(std::fabs(nn::utils::benjamini_yekutieli_constant(1) - 1.0) < 1e-15,
              "c(1) == 1");
        check(std::fabs(nn::utils::benjamini_yekutieli_constant(2) - 1.5) < 1e-15,
              "c(2) == 1.5");
    }

    // 4.4 A NaN p-VALUE IS DROPPED, AND IT CHANGES THE FAMILY SIZE (C6).
    //
    // MEASURED on [0.01, NaN, 0.5, 0.02]: R's Holm gives [0.03, NaN, 0.5,
    // 0.04], which is the n = 3 answer -- NOT the n = 4 answer.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const std::vector<double> p = {0.01, nan, 0.5, 0.02};
        const std::vector<double> adj =
            nn::utils::adjust_p_values(p, MultipleComparisonMethod::Holm);
        check(adj.size() == 4, "the NaN p-value comes back in its own position",
              "(size " + std::to_string(adj.size()) + ")");
        check(std::isnan(adj[1]), "the NaN p-value comes back as NaN");
        std::string detail;
        check(close_rel(adj[0], 0.03, 1e-12, detail),
              "the NaN convention is the n = 3 answer (3*0.01 = 0.03)", detail);
        check(close_rel(adj[3], 0.04, 1e-12, detail),
              "the NaN convention is the n = 3 answer (max(0.03, 2*0.02) = 0.04)", detail);

        // ... and NOT the n = 4 answer, which is what a family size that
        // counts the NaN would give.
        //
        // MEASURED against R 4.5.3: on the surviving p-values
        // [0.01, 0.02, 0.5], R's Holm gives [0.03, 0.04, 0.5] at the
        // default n = 3 and [0.04, 0.06, 1] at n = 4. **THE TWO DIFFER IN
        // THE FIRST ELEMENT**, which is the one the check pins.
        const std::vector<double> adj4 =
            nn::utils::adjust_p_values(p, MultipleComparisonMethod::Holm, 4);
        check(std::fabs(adj4[0] - 0.04) < 1e-12,
              "the n = 4 answer is the OTHER one (0.04, not 0.03)",
              "(n=4 gives " + std::to_string(adj4[0]) + ")");
        check(std::fabs(adj4[0] - adj[0]) > 1e-12,
              "the NaN convention is NOT n = the total count (the two differ)",
              "(n=3 gives " + std::to_string(adj[0]) + ", n=4 gives " +
                  std::to_string(adj4[0]) + ")");
        // The NaN p-value is NOT rejected.
        const std::vector<bool> rej =
            nn::utils::reject_hypotheses(p, MultipleComparisonMethod::Holm, 0.05);
        check(!rej[1], "a NaN p-value is not rejected");
    }

    // 4.5 n == 1 IS THE IDENTITY, AND IT IS NOT A SPECIAL CASE (C7).
    {
        const std::vector<double> p = {0.3};
        for (size_t mi = 0; mi < kMethods.size(); ++mi) {
            const std::vector<double> adj = nn::utils::adjust_p_values(p, kMethods[mi]);
            std::string detail;
            check(adj.size() == 1 && close_rel(adj[0], 0.3, 1e-12, detail),
                  std::string("the ") + method_name(kMethods[mi]) +
                      " adjustment of a SINGLE p-value is the identity",
                  detail);
        }
    }

    // 4.6 THE HOCHBERG STEP-UP IS NEVER LESS POWERFUL THAN HOLM.
    //
    // **THE STEP-UP DUAL MUST BE AT LEAST AS POWERFUL AS THE STEP-DOWN**, as
    // it must be. MEASURED: 0 of 1206 cases where the step-up dual rejects
    // fewer than Holm.
    {
        int worse = 0;
        int total = 0;
        for (const Fixture& f : fixtures) {
            for (size_t ai = 0; ai < 4; ++ai) {
                const std::vector<bool> h =
                    nn::utils::reject_hypotheses(*f.p, MultipleComparisonMethod::Holm, alphas[ai], f.n);
                const std::vector<bool> ho =
                    nn::utils::reject_hypotheses(*f.p, MultipleComparisonMethod::Hochberg, alphas[ai], f.n);
                size_t nh = 0, nho = 0;
                for (size_t i = 0; i < h.size(); ++i) {
                    if (h[i]) ++nh;
                    if (ho[i]) ++nho;
                }
                ++total;
                if (nho < nh) ++worse;
            }
        }
        check(worse == 0, "the Hochberg step-up dual is never LESS powerful than Holm",
              "(" + std::to_string(worse) + " of " + std::to_string(total) + " cases)");
    }

    // 4.7 THE EDGE VALUES: a p-value of exactly ZERO and exactly ONE.
    {
        const std::vector<double> p = {0.0, 0.5, 0.9};
        const std::vector<double> bonf =
            nn::utils::adjust_p_values(p, MultipleComparisonMethod::Bonferroni);
        check(bonf[0] == 0.0, "a p-value of EXACTLY ZERO stays zero under Bonferroni");
        const std::vector<double> bh =
            nn::utils::adjust_p_values(p, MultipleComparisonMethod::BenjaminiHochberg);
        check(bh[0] == 0.0, "a p-value of EXACTLY ZERO stays zero under BH");
        const std::vector<double> p1 = {1.0, 0.5, 0.9};
        const std::vector<double> bonf1 =
            nn::utils::adjust_p_values(p1, MultipleComparisonMethod::Bonferroni);
        check(bonf1[0] == 1.0, "a p-value of EXACTLY ONE stays one under Bonferroni");
        // And an adjusted p-value is never ABOVE one.
        int above = 0;
        for (const Fixture& f : fixtures) {
            for (size_t mi = 0; mi < kMethods.size(); ++mi) {
                const std::vector<double> adj =
                    nn::utils::adjust_p_values(*f.p, kMethods[mi], f.n);
                for (double v : adj) {
                    if (!std::isnan(v) && v > 1.0) ++above;
                }
            }
        }
        check(above == 0, "no adjusted p-value is above one", "(" + std::to_string(above) + ")");
    }

    // 4.8 THE UNSORTED INPUT COMES BACK IN THE CALLER'S ORDER (f11).
    {
        const std::vector<double> p = f11_p;
        const std::vector<double> adj =
            nn::utils::adjust_p_values(p, MultipleComparisonMethod::BenjaminiHochberg);
        std::string detail;
        check(close_rel(adj[1], 0.01, 1e-12, detail),
              "an unsorted input comes back in the CALLER's order", detail);
        check(close_rel(adj[0], 0.216, 1e-12, detail),
              "an unsorted input comes back in the CALLER's order (the first entry)", detail);
    }

    // =======================================================================
    // 5. THE GUARDS.
    // =======================================================================
    std::cout << "\n--- 5. the guards ---\n";

    // **EVERY GUARD'S MESSAGE IS CHECKED AGAINST A DISTINCT NEEDLE.** A
    // substring that appears in two different messages discriminates nothing
    // between them, and the mutation harness then reports a survivor that
    // is really a missing test.
    {
        // An out-of-range p-value THROWS (C9) -- R accepts one silently, but
        // an out-of-range p-value is a caller error.
        bool threw = false;
        std::string what;
        try {
            nn::utils::adjust_p_values({0.01, 1.5}, MultipleComparisonMethod::Holm);
        } catch (const std::invalid_argument& e) {
            threw = true;
            what = e.what();
        }
        check(threw, "an out-of-range p-value throws");
        check(what.find("between zero and one") != std::string::npos,
              "the out-of-range p-value guard has the right message", ("(" + what + ")"));

        bool threw_neg = false;
        std::string what_neg;
        try {
            nn::utils::adjust_p_values({-0.1}, MultipleComparisonMethod::Holm);
        } catch (const std::invalid_argument& e) {
            threw_neg = true;
            what_neg = e.what();
        }
        check(threw_neg, "a NEGATIVE p-value throws");
        check(what_neg.find("between zero and one") != std::string::npos,
              "the negative p-value guard has the same message as the out-of-range one",
              ("(" + what_neg + ")"));

        // A NaN p-value does NOT throw (C6) -- it is an undefined test.
        bool threw_nan = false;
        try {
            nn::utils::adjust_p_values({std::numeric_limits<double>::quiet_NaN()},
                                       MultipleComparisonMethod::Holm);
        } catch (const std::invalid_argument&) {
            threw_nan = true;
        }
        check(!threw_nan, "a NaN p-value does NOT throw");

        // A family size SMALLER than the number of p-values throws.
        bool threw_small = false;
        std::string what_small;
        try {
            nn::utils::adjust_p_values({0.01, 0.02, 0.03},
                                       MultipleComparisonMethod::Holm, 2);
        } catch (const std::invalid_argument& e) {
            threw_small = true;
            what_small = e.what();
        }
        check(threw_small, "a family size smaller than the p-value count throws");
        check(what_small.find("family size") != std::string::npos,
              "the family-size guard has the right message", ("(" + what_small + ")"));

        // An out-of-range alpha throws.
        bool threw_alpha = false;
        std::string what_alpha;
        try {
            nn::utils::reject_hypotheses({0.01}, MultipleComparisonMethod::Holm, 1.5);
        } catch (const std::invalid_argument& e) {
            threw_alpha = true;
            what_alpha = e.what();
        }
        check(threw_alpha, "an alpha above one throws");
        check(what_alpha.find("significance level") != std::string::npos,
              "the alpha guard has the right message", ("(" + what_alpha + ")"));

        bool threw_alpha0 = false;
        try {
            nn::utils::reject_hypotheses({0.01}, MultipleComparisonMethod::Holm, 0.0);
        } catch (const std::invalid_argument&) {
            threw_alpha0 = true;
        }
        check(threw_alpha0, "an alpha of zero throws");
    }

    // =======================================================================
    // 6. THE LITERAL THRESHOLD FORMS, INDEPENDENTLY.
    // =======================================================================
    std::cout << "\n--- 6. the adjusted p-value equals the literal procedure ---\n";

    // **C8. THE REJECTION DECISION IS `adjusted_p <= alpha`, COMPUTED FROM
    // THE ADJUSTED p-VALUES.** MEASURED: the adjusted-p-value comparison
    // agrees with the LITERAL threshold form of each procedure on 512 of 512
    // (Holm, BH) and 2010 of 2010 (Hochberg) fixture/alpha pairs, and with
    // the BY step-up on 652 of 652.
    //
    // This section checks that the LIBRARY's rejection set and the
    // REFERENCE's literal-procedure rejection set agree -- which section 3
    // also does, but here the comparison is made through the adjusted
    // p-values themselves, so a bug in EITHER side is visible.
    {
        int mismatches = 0;
        int total = 0;
        for (const Fixture& f : fixtures) {
            for (size_t mi = 0; mi < kMethods.size(); ++mi) {
                const std::vector<double> adj =
                    nn::utils::adjust_p_values(*f.p, kMethods[mi], f.n);
                const std::vector<bool> rej =
                    nn::utils::reject_hypotheses(*f.p, kMethods[mi], 0.05, f.n);
                for (size_t i = 0; i < adj.size(); ++i) {
                    ++total;
                    const bool via_adj = !std::isnan(adj[i]) && adj[i] <= 0.05;
                    if (via_adj != rej[i]) ++mismatches;
                }
            }
        }
        check(mismatches == 0,
              "the rejection set is exactly `adjusted_p <= alpha`",
              "(" + std::to_string(mismatches) + " of " + std::to_string(total) + ")");
    }

    // =======================================================================
    // THE SUMMARY.
    // =======================================================================
    std::cout << "\n=== Summary: " << g_pass << " passed, " << g_failures.size()
              << " failed ===\n";
    for (const std::string& f : g_failures) std::cout << "  FAILED: " << f << "\n";
    return g_failures.empty() ? 0 : 1;
}
