#include "multiple_comparison.h"

// ===========================================================================
// utils/multiple_comparison.cpp -- the multiple-comparison correction.
//
// THE SPECIFICATION is tests/multiple_comparison_oracle.py (float64 numpy),
// which was written and run BEFORE this file existed, and whose conventions
// were MEASURED against R 4.5.3's `p.adjust` and statsmodels 0.15.0's
// `multipletests` rather than recalled.
//
// The oracle's own discriminating power is MEASURED, not narrated: the
// oracle's mutation harness breaks its model code in specific ways and
// requires that it FAIL each time.
//
// The conventions -- the five adjusted p-values (C1), the Hochberg threshold
// (C2), the step-up's LAST passing rank (C3), the tie group as a unit (C4),
// the family size (C5), the NaN convention (C6), and the rejection decision
// (C8) -- are stated and justified in the header.
// ===========================================================================

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nn {
namespace utils {

namespace {

// ---------------------------------------------------------------------------
// The guards. EVERY message is DISTINCT, for the reason this repo has hit
// several separate times: a substring that appears in two different messages
// discriminates nothing between them, and the mutation harness then reports
// a survivor that is really a missing test.
//
// The guards are distinct IN KIND:
//   * "between zero and one"        -- a p-value outside its range.
//   * "at least the number of"       -- the family size is too small.
//   * "greater than zero and at most" -- the significance level is out of
//                                       range.
// ---------------------------------------------------------------------------
void require_in_range(double p, size_t index) {
    // **A NaN IS NOT OUT OF RANGE** (C6). It is the honest answer for an
    // undefined test, and the module DROPS it rather than throwing. The
    // comparison below is false for NaN, so NaN falls through -- which is
    // exactly the intended behaviour, and the reason the check is written
    // this way round rather than as `if (!(p >= 0.0 && p <= 1.0))`.
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument(
            "multiple_comparison: the p-value at index " +
            std::to_string(index) + " must be between zero and one");
    }
}

void require_family_size(size_t family_size, size_t observed) {
    if (family_size < observed) {
        throw std::invalid_argument(
            "multiple_comparison: the family size must be at least the "
            "number of p-values");
    }
}

void require_alpha(double alpha) {
    if (!(alpha > 0.0) || alpha > 1.0) {
        throw std::invalid_argument(
            "multiple_comparison: the significance level must be greater "
            "than zero and at most one");
    }
}

// ---------------------------------------------------------------------------
// The family: the SURVIVING p-values, with the index each one came from.
//
// **THE NaN ROWS ARE DROPPED HERE, AND THE FAMILY SIZE IS COUNTED AFTER
// THE DROP** (C6). R's `p.adjust` drops NA rows and its `n = length(p)`
// default argument is evaluated lazily, AFTER the drop -- so the family size
// defaults to the count of the SURVIVING p-values.
//
// MEASURED on [0.01, NaN, 0.5, 0.02]: R's Holm gives [0.03, NaN, 0.5, 0.04],
// which is the n = 3 answer (3*0.01 = 0.03; max(0.03, 2*0.02) = 0.04;
// max(0.04, 1*0.5) = 0.5), NOT the n = 4 answer.
//
// **AND THE FAMILY SIZE MAY EXCEED THE OBSERVED COUNT** (C5) -- the
// screening case, where 10000 features were tested and only the top 10 are
// reported. The multipliers then run over the FULL family size: the
// observed p-values take the multipliers (n+1-j) and n/j of the ranks they
// would take in the full family, and the unobserved ranks are assumed to be
// greater than all the observed ones (bonferroni, holm) or equal to one (the
// FDR procedures).
//
// MEASURED: R's answers at n = 20 and n = 100 are reproduced by these
// formulas with 0.0 worst relative error for all five methods, INCLUDING
// the BY harmonic constant, which runs over the FULL family size.
// ---------------------------------------------------------------------------
struct Family {
    // The surviving p-values, in ASCENDING order (stable, so ties keep
    // their input order -- R's `order()` is the stable radix sort for
    // doubles, and the oracle's `argsort(kind="stable")` matches it).
    std::vector<double> sorted;
    // Where each sorted entry came from in the caller's vector.
    std::vector<size_t> origin;
    // The FULL family size, which the multipliers run over.
    size_t n = 0;
    // How many p-values the CALLER gave, surviving or not. The output is
    // indexed by the caller's positions, so it is this size -- and the
    // dropped (NaN) rows are simply the ones never written.
    size_t input_size = 0;
};

Family build_family(const std::vector<double>& p_values, size_t family_size) {
    Family fam;

    // The RANGE CHECK COMES FIRST, and it is a THROW (C9): R accepts an
    // out-of-range p-value silently, but an out-of-range p-value is a caller
    // error rather than a statistical question, and throwing is this repo's
    // convention. A NaN p-value is NOT out of range -- it falls through the
    // check and is dropped below.
    for (size_t i = 0; i < p_values.size(); ++i) {
        require_in_range(p_values[i], i);
    }

    std::vector<std::pair<double, size_t>> kept;
    kept.reserve(p_values.size());
    for (size_t i = 0; i < p_values.size(); ++i) {
        const double p = p_values[i];
        // C6: a NaN p-value is an UNDEFINED test. It is dropped, it comes
        // back as NaN in the same position, and it does not count toward
        // the family.
        if (std::isnan(p)) continue;
        kept.emplace_back(p, i);
    }

    // **STABLE, so the ties keep their input order.** The sort key is the
    // p-value alone, and `std::stable_sort` preserves the input order of
    // equal keys -- the same convention the oracle's `argsort(kind=
    // "stable")` uses, and R's default `order()` for doubles.
    std::stable_sort(kept.begin(), kept.end(),
                     [](const std::pair<double, size_t>& a,
                        const std::pair<double, size_t>& b) {
                         return a.first < b.first;
                     });

    fam.sorted.reserve(kept.size());
    fam.origin.reserve(kept.size());
    for (const auto& kv : kept) {
        fam.sorted.push_back(kv.first);
        fam.origin.push_back(kv.second);
    }
    fam.input_size = p_values.size();

    // C5/C6: an explicit family size wins; otherwise the family is exactly
    // the surviving p-values.
    if (family_size == 0) {
        fam.n = fam.sorted.size();
    } else {
        require_family_size(family_size, fam.sorted.size());
        fam.n = family_size;
    }
    return fam;
}

// ---------------------------------------------------------------------------
// The adjusted p-values for the whole family, in ASCENDING rank order.
//
// **THE FIVE FORMULAS (C1), AND EVERY MULTIPLIER RUNS OVER THE FULL FAMILY
// SIZE n** -- not over the number of observed p-values (C5).
//
//   bonferroni  min(1, n * p_(i))
//   holm        min(1, max_{j<=i} (n+1-j) * p_(j))
//   hochberg    min(1, min_{j>=i} (n+1-j) * p_(j))
//   BH          min(1, min_{j>=i} (n/j) * p_(j))
//   BY          min(1, c(n) * min_{j>=i} (n/j) * p_(j))
//
// **THE MULTIPLIERS ARE WRITTEN HERE IN THEIR 1-BASED FORM**: with j the
// 1-based rank, the Holm and Hochberg multiplier is (n+1-j) and the FDR
// multiplier is n/j. The 0-based rank k carries (n-k) and n/(k+1), and the
// two are the SAME arithmetic written differently -- which is exactly why
// this function keeps the 1-based form: an off-by-one in the conversion is
// a real possibility, and the suite's reference uses the 1-based form too.
//
// **THE TIE GROUP COMES OUT AS A UNIT FOR FREE** (C4). The multipliers
// (n+1-j) and n/j both DECREASE with j, so within a tie group -- where the
// p-values are equal -- the extremum over the group sits at ONE end, and
// every member of the group therefore carries the SAME adjusted p-value.
//
// MEASURED: the adjusted p-value is EQUAL for every member of a tie group,
// for all five methods, over 122 fixtures (0 violations). **The consequence
// is the observable that matters: the rejection decision can never split a
// tie group.**
//
// **THE RUNNING EXTREMUM, NOT AN EXPLICIT SCAN.** Holm's max_{j<=i} is
// computed by ONE left-to-right pass and the step-ups' min_{j>=i} by ONE
// right-to-left pass, so the whole family costs O(m) after the sort. The
// suite's reference computes the same quantities by an EXPLICIT SCAN over
// the ranks it needs, with no running state at all -- **so the two
// implementations reach the answer by genuinely different routes, and a
// bug in the running state (a wrong direction, a stale value, a missing
// reset) cannot hide behind an agreeing reference.**
// ---------------------------------------------------------------------------
std::vector<double> adjusted_by_rank(const Family& fam,
                                      MultipleComparisonMethod method) {
    const size_t m = fam.sorted.size();
    std::vector<double> out(m, 0.0);
    if (m == 0) return out;

    const double n = static_cast<double>(fam.n);

    switch (method) {
        case MultipleComparisonMethod::Bonferroni:
            for (size_t i = 0; i < m; ++i) {
                out[i] = std::min(1.0, n * fam.sorted[i]);
            }
            return out;

        case MultipleComparisonMethod::Holm: {
            // A RUNNING MAXIMUM over the ranks BELOW i.
            //
            // MEASURED: R 4.5.3 and statsmodels 0.15.0 agree with this to
            // 0.0 over 10160 values across 122 fixtures.
            double run = 0.0;
            for (size_t i = 0; i < m; ++i) {
                const double cand = (n - static_cast<double>(i)) * fam.sorted[i];
                if (cand > run) run = cand;
                out[i] = std::min(1.0, run);
            }
            return out;
        }

        case MultipleComparisonMethod::Hochberg: {
            // A RUNNING MINIMUM over the ranks ABOVE i.
            //
            // **C2. THIS IS THE STEP-UP DUAL OF HOLM, AND ITS CRITICAL
            // VALUES ARE alpha/(m-k+1) -- NOT the reciprocal arrangement
            // (m-k+1)*alpha/m.** A first transcription of Hochberg used the
            // reciprocal arrangement, which is a plausible-looking formula
            // that is NOT FWER-valid: MEASURED global-null FWER at alpha =
            // 0.05, the wrong rule gives 0.39985 at m=10 (8x alpha) and
            // 0.92364 at m=50 (18x alpha), while the valid rule gives
            // 0.04835 and 0.04952.
            //
            // The reason is structural: with the wrong threshold the
            // SMALLEST p-value faces the LOOSEST threshold alpha, so the
            // rejection probability is P(p_(1) <= alpha) = 1-(1-alpha)^m.
            // The valid rule faces the smallest p-value with alpha/m,
            // giving 1-(1-alpha/m)^m -> alpha.
            //
            // The MONTE CARLO is what separated the two -- neither the
            // arithmetic nor the two references did, and R agrees with the
            // valid rule on 2010 of 2010 (fixture, alpha) pairs.
            double run = std::numeric_limits<double>::infinity();
            for (size_t i = m; i-- > 0;) {
                const double cand = (n - static_cast<double>(i)) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
            }
            return out;
        }

        case MultipleComparisonMethod::BenjaminiHochberg: {
            // A RUNNING MINIMUM over the ranks ABOVE i, with the multiplier
            // n/(k+1) for the 0-based rank k.
            //
            // MEASURED: R 4.5.3 and statsmodels 0.15.0 agree with this to
            // 2.4e-16 worst RELATIVE over 10160 values across 122
            // fixtures.
            double run = std::numeric_limits<double>::infinity();
            for (size_t i = m; i-- > 0;) {
                const double cand =
                    (n / (static_cast<double>(i) + 1.0)) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
            }
            return out;
        }

        case MultipleComparisonMethod::BenjaminiYekutieli: {
            // **THE SAME AS BH, SCALED BY THE HARMONIC CONSTANT c(n)**
            // (Benjamini & Yekutieli's Theorem 1.3 form, which holds under
            // ARBITRARY dependence between the hypotheses).
            //
            // **THE CONSTANT RUNS OVER THE FULL FAMILY SIZE n** (C5), NOT
            // over the number of observed p-values. MEASURED: R's BY
            // answers at n = 20 and n = 100 are reproduced with 0.0 worst
            // relative error only when the constant uses the full family
            // size.
            const double c = benjamini_yekutieli_constant(fam.n);
            double run = std::numeric_limits<double>::infinity();
            for (size_t i = m; i-- > 0;) {
                const double cand =
                    c * (n / (static_cast<double>(i) + 1.0)) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
            }
            return out;
        }
    }
    // Unreachable: every enumerator is handled above.
    return out;
}

// ---------------------------------------------------------------------------
// The adjusted p-values for the whole family, in the CALLER's order.
//
// **ONE SOURCE OF TRUTH (C8).** `reject_hypotheses` calls THIS function and
// compares its output to alpha -- it does not re-derive the decision from
// the procedures' literal threshold forms, because two derivations of the
// same decision are two chances to disagree.
//
// MEASURED: the adjusted-p-value comparison agrees with the LITERAL
// threshold form of each procedure on 512 of 512 (Holm, BH) and 2010 of 2010
// (Hochberg) fixture/alpha pairs, and with the BY step-up on 652 of 652.
// ---------------------------------------------------------------------------
std::vector<double> adjusted_in_input_order(const Family& fam,
                                             MultipleComparisonMethod method) {
    // The output is indexed by the CALLER's positions, so it has the
    // caller's size -- and the dropped (NaN) rows are the ones never
    // written, so they come back as NaN in their own positions (C6).
    std::vector<double> out(fam.input_size,
                            std::numeric_limits<double>::quiet_NaN());

    const std::vector<double> by_rank = adjusted_by_rank(fam, method);
    for (size_t i = 0; i < fam.sorted.size(); ++i) {
        out[fam.origin[i]] = by_rank[i];
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// benjamini_yekutieli_constant
// ---------------------------------------------------------------------------
double benjamini_yekutieli_constant(size_t family_size) {
    double c = 0.0;
    for (size_t i = 1; i <= family_size; ++i) {
        c += 1.0 / static_cast<double>(i);
    }
    return c;
}

// ---------------------------------------------------------------------------
// adjust_p_values
// ---------------------------------------------------------------------------
std::vector<double> adjust_p_values(const std::vector<double>& p_values,
                                    MultipleComparisonMethod method,
                                    size_t family_size) {
    const Family fam = build_family(p_values, family_size);
    return adjusted_in_input_order(fam, method);
}

// ---------------------------------------------------------------------------
// reject_hypotheses
// ---------------------------------------------------------------------------
std::vector<bool> reject_hypotheses(const std::vector<double>& p_values,
                                    MultipleComparisonMethod method,
                                    double alpha,
                                    size_t family_size) {
    require_alpha(alpha);
    const Family fam = build_family(p_values, family_size);
    const std::vector<double> adjusted = adjusted_in_input_order(fam, method);

    std::vector<bool> out(p_values.size(), false);
    for (size_t i = 0; i < adjusted.size(); ++i) {
        // C8: the decision is `adjusted_p <= alpha`, computed from the
        // adjusted p-values themselves -- ONE source of truth.
        //
        // **A NaN ADJUSTED p-VALUE IS NOT REJECTED**, because the comparison
        // with NaN is false. An undefined test is not evidence AGAINST the
        // null, and it is not evidence for it either: it is simply not a
        // rejection, and the caller can see the NaN in the adjusted
        // p-values.
        if (adjusted[i] <= alpha) out[i] = true;
    }
    return out;
}

}  // namespace utils
}  // namespace nn
