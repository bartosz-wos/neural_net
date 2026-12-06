// ===========================================================================
// MULTIPLE-COMPARISON CORRECTION -- Bonferroni, Holm, Hochberg,
// Benjamini-Hochberg and Benjamini-Yekutieli.
//
// THE GAP THIS FILLS, MEASURED NOT ASSUMED (2026-12-04)
// ---------------------------------------------------------------------------
//
//   grep -rinE 'bonferroni|holm|benjamini|hochberg|familywise|multiplicity
//                |adjusted.?p' include/ tests/ --include=*.h --include=*.cpp
//                --include=*.py
//   -> ONE hit, and it is a FALSE POSITIVE:
//      layers/generative/flow_matching.h:14 cites "Lipman, Chen, Benjamini,
//      Nickel..." -- the AUTHOR of the flow-matching paper.
//
// **ZERO IMPLEMENTATION.** The repo now ships FIVE families that each
// produce a p-value -- `utils/survival.h` (log-rank), `utils/contingency.h`
// (chi-square, G-test, McNemar, Fisher), `utils/conformal.h`,
// `utils/correlation_tests.h` (Pearson, Spearman, Kendall) -- and NOTHING
// corrects for running many of them at once.
//
// IT IS NOT REDUNDANT WITH THE SHIPPED NEIGHBOURS
// ----------------------------------------------------
//
//   * `utils/survival.h`      -- the log-rank test's p-value, a chi-square
//                                 on a risk set.
//   * `utils/contingency.h`   -- the chi-square test of INDEPENDENCE on a
//                                 table.
//   * `utils/conformal.h`     -- the coverage of a SET.
//   * `utils/correlation_tests.h` -- the p-values for three correlation
//                                 coefficients.
//
// None of them is a correction ACROSS a family. This module is the layer
// that sits ON TOP of all of them.
//
// THE MODEL-FREE SHAPE
// =====================
//
// Every core is a free function over `std::vector<double>` or over plain
// scalars. No `Layer`, no `Model`, no randomness, no optimizer -- the same
// shape `utils/survival.{h,cpp}`, `utils/contingency.{h,cpp}` and
// `utils/correlation_tests.{h,cpp}` were built with.
//
// THE CONVENTIONS, AND EACH ONE IS A MEASURED DECISION
// =====================================================
//
// The full argument for each one, with the numbers, is in the companion
// oracle (tests/multiple_comparison_oracle.py). The references the
// measurements were taken against are R 4.5.3's `p.adjust` and statsmodels
// 0.15.0's `multipletests`, both on this host.
//
// **C1. THE FIVE ADJUSTED p-VALUES.** With the p-values sorted ascending as
// p_(1) <= ... <= p_(m) and n the FAMILY SIZE:
//
//     bonferroni  adj_(i) = min(1, n * p_(i))
//     holm        adj_(i) = min(1, max_{j<=i} (n+1-j) * p_(j))
//     hochberg    adj_(i) = min(1, min_{j>=i} (n+1-j) * p_(j))
//     BH          adj_(i) = min(1, min_{j>=i} (n/j) * p_(j))
//     BY          adj_(i) = min(1, c(n) * min_{j>=i} (n/j) * p_(j))
//
// where c(n) = sum_{i=1..n} 1/i.
//
// MEASURED: R 4.5.3 and statsmodels 0.15.0 agree with these to 0.0
// (bonferroni, holm) and 2.4e-16 worst RELATIVE (BH, BY) over 10160 values
// across 122 fixtures.
//
// **C2. THE HOCHBERG THRESHOLD IS alpha/(m-k+1), NOT (m-k+1)*alpha/m.**
//
// THIS IS THE FINDING OF THE SESSION, AND IT WAS FOUND BY A MONTE CARLO,
// NOT BY ARITHMETIC. Hochberg's step-UP is the step-UP DUAL of Holm: the
// same critical values alpha/(m-k+1), but instead of STOPPING at the first
// failure (Holm) it takes the LAST rank that passes and rejects everything
// below it.
//
// A first transcription of Hochberg used the threshold (m-k+1)*alpha/m -- the
// reciprocal arrangement -- which is a plausible-looking formula that is NOT
// FWER-valid:
//
//     m   global-null FWER,    global-null FWER,   alpha
//         the (m-k+1)*alpha/m   the alpha/(m-k+1)
//         rule                  rule
//     2   0.09706               0.04997             0.05
//     5   0.22808               0.04952             0.05
//     10  0.39985               0.04835             0.05
//     20  0.64189               0.04813             0.05
//     50  0.92364               0.04952             0.05
//
// **The wrong rule's FWER is 8x alpha at m=10 and 18x at m=50.** The reason
// is structural: with that threshold the SMALLEST p-value faces the LOOSEST
// threshold alpha, so P(p_(1) <= alpha) = 1-(1-alpha)^m is the rejection
// probability -- 0.40 at m=10. The valid rule faces the smallest p-value
// with alpha/m, giving 1-(1-alpha/m)^m -> alpha.
//
// THE ORACLE WAS THE BUGGY SIDE, NOT R: R's `p.adjust("hochberg")` agrees
// with the valid rule on 2010 of 2010 (fixture, alpha) pairs, and with the
// invalid rule on only 698 of 2010. **THE MONTE CARLO IS WHAT SEPARATED
// THEM** -- the arithmetic did not, and neither did the two references.
//
// **C3. THE STEP-UP TAKES THE LAST PASSING RANK.** On the BH fixture
// [0.001, 0.03, 0.03, 0.9] at m=4, alpha=0.05, the thresholds are
// k*alpha/m = [0.0125, 0.025, 0.0375, 0.05]. The ranks satisfying their OWN
// threshold are 1 and 3 -- rank 2 (0.03) fails its own 0.025 -- and the
// step-up takes the LAST one, k* = 3, and rejects ranks 1, 2 and 3.
//
// **SO A HYPOTHESIS WHOSE OWN THRESHOLD IT FAILED IS STILL REJECTED**,
// because a MORE significant hypothesis passed a LOOSER threshold. That is
// the defining property of a step-up. Taking the FIRST passing rank instead
// would give 1 rejection, and the suite pins the difference.
//
// **C4. A TIE GROUP IS REJECTED AS A UNIT, FOR EVERY METHOD.** MEASURED: the
// adjusted p-value is EQUAL for every member of a tie group, for all five
// methods, over 122 fixtures (0 violations). The consequence is the
// observable that matters: **the rejection decision can never split a tie
// group** -- every member of a tied group is rejected or none is.
//
// **C5. THE FAMILY SIZE n MAY EXCEED THE NUMBER OF p-VALUES.** R's
// `p.adjust(p, method, n = length(p))` takes n separately, and its doc says
// the unobserved p-values are "assumed to be greater than all the observed
// p for bonferroni and holm methods and equal to 1 for the other methods".
// MEASURED: R's answers at n = 20 and n = 100 are reproduced by this
// module's formulas with 0.0 worst relative error for all five methods,
// INCLUDING the BY harmonic constant, which uses c(n) over the FULL family
// size and not over the number of observed p-values.
//
// This is the screening workflow: you tested 10000 features and report the
// top 10.
//
// **C6. A NaN p-VALUE IS DROPPED, AND IT CHANGES THE FAMILY SIZE.** R's
// `p.adjust` drops NA p-values, and **the family size defaults to the count
// of the SURVIVING p-values** -- because R's `n = length(p)` default
// argument is evaluated lazily, AFTER the NA rows have been removed.
//
// MEASURED on [0.01, NaN, 0.5, 0.02]: R's Holm gives [0.03, NaN, 0.5, 0.04],
// which is the n = 3 answer (3*0.01 = 0.03; max(0.03, 2*0.02) = 0.04;
// max(0.04, 1*0.5) = 0.5), NOT the n = 4 answer.
//
// A NaN p-value is not an error here -- it is an UNDEFINED test, and this
// repo already produces NaN p-values deliberately (`utils/correlation_tests.h`
// returns NaN for n == 2 and for a constant sample). A NaN p-value comes
// back as NaN and does not count toward the family.
//
// **C7. n == 1 IS THE IDENTITY, AND IT IS NOT A SPECIAL CASE.** MEASURED: R
// returns the single p-value unchanged for all five methods. The general
// formulas already produce that (n = 1 makes every multiplier 1), so there
// is NO SPECIAL CASE in the implementation -- the property is a consequence
// of the formulas, and the suite pins it.
//
// **C8. THE REJECTION DECISION IS `adjusted_p <= alpha`, FOR ALL FIVE
// METHODS.** MEASURED: the adjusted-p-value comparison agrees with the
// LITERAL threshold form of each procedure on 512 of 512 (Holm, BH) and
// 2010 of 2010 (Hochberg) fixture/alpha pairs, and with the BY step-up on
// 652 of 652.
//
// So the module computes the adjusted p-value ONCE and compares it to alpha
// -- one source of truth, and no chance of the two paths disagreeing.
//
// **C9. WHAT DIVERGES FROM R, AND WHY IT IS RIGHT TO DIVERGE.** R accepts a
// p-value outside [0, 1] silently. **This module THROWS**, with a distinct
// message, because an out-of-range p-value is a caller error rather than a
// statistical question -- and because that is this repo's convention
// (`utils/contingency.h`'s `chi_square_survival` throws "the statistic must
// not be negative"; `utils/correlation_tests.h` throws "at least two samples
// are required").
//
// **A NaN p-value is NOT out of range.** It is the honest answer for an
// undefined test, it is dropped (C6), and it does not throw. The two are
// different things and the module treats them differently on purpose.
//
// ===========================================================================

#ifndef NN_UTILS_MULTIPLE_COMPARISON_H
#define NN_UTILS_MULTIPLE_COMPARISON_H

#include <cstddef>
#include <vector>

namespace nn {
namespace utils {

// ---------------------------------------------------------------------------
// The five procedures.
//
// The enumeration is the API, not a string: a string method name is a typo
// waiting to happen, and a typo in a METHOD NAME silently selects the wrong
// statistical procedure, which is the worst possible failure for a tool
// whose entire job is to be conservative.
// ---------------------------------------------------------------------------
enum class MultipleComparisonMethod {
    Bonferroni,          // control the FWER: the classic one-shot correction
    Holm,                // the step-DOWN, uniformly more powerful than Bonferroni
    Hochberg,            // the step-UP dual of Holm (C2)
    BenjaminiHochberg,   // control the FDR, the step-UP (C3)
    BenjaminiYekutieli   // the FDR correction under arbitrary dependence
};

// ---------------------------------------------------------------------------
// adjust_p_values -- the ADJUSTED p-VALUES for a family of p-values.
//
//   p_values  the p-values, in the caller's order. A NaN p-value is an
//             UNDEFINED test: it is DROPPED (C6), it comes back as NaN in
//             the same position, and it does not count toward the family
//             size.
//   method    which procedure (C1).
//   family_size  the size of the WHOLE family, when it is larger than the
//             number of observed p-values (C5) -- the screening case, where
//             10000 features were tested and only the top 10 are reported.
//             Pass 0 for "the family is exactly the p-values given", which
//             is the default.
//
// The returned vector has the SAME LENGTH as `p_values`, and the adjusted
// p-value for input i is at index i.
//
// MEASURED against R 4.5.3 and statsmodels 0.15.0: 0.0 (bonferroni, holm)
// and 2.4e-16 worst RELATIVE (BH, BY) over 10160 values across 122
// fixtures.
//
// Throws std::invalid_argument when a p-value is outside [0, 1] (C9). A
// NaN p-value does NOT throw (C6).
// ---------------------------------------------------------------------------
std::vector<double> adjust_p_values(
    const std::vector<double>& p_values,
    MultipleComparisonMethod method,
    size_t family_size = 0);

// ---------------------------------------------------------------------------
// reject_hypotheses -- WHICH hypotheses are rejected, at a significance level.
//
//   p_values  the p-values, as in `adjust_p_values`.
//   method    which procedure (C1).
//   alpha     the significance level, in (0, 1].
//   family_size  as in `adjust_p_values`.
//
// **THE DECISION IS `adjusted_p <= alpha`, COMPUTED FROM THE ADJUSTED
// p-VALUES** (C8) -- so this function and `adjust_p_values` cannot disagree,
// and there is exactly ONE source of truth for the whole module.
//
// MEASURED: the adjusted-p-value comparison agrees with the LITERAL
// threshold form of each procedure on 512 of 512 (Holm, BH) and 2010 of 2010
// (Hochberg) fixture/alpha pairs, and with the BY step-up on 652 of 652.
//
// **A TIE GROUP IS NEVER SPLIT** (C4): every member of a tied group is
// rejected, or none is.
//
// Throws std::invalid_argument when a p-value is outside [0, 1] (C9), or
// when `alpha` is outside (0, 1].
// ---------------------------------------------------------------------------
std::vector<bool> reject_hypotheses(
    const std::vector<double>& p_values,
    MultipleComparisonMethod method,
    double alpha,
    size_t family_size = 0);

// ---------------------------------------------------------------------------
// The Benjamini-Yekutieli constant c(n) = sum_{i=1..n} 1/i.
//
// EXPOSED, because it is the one quantity in this module that a caller has
// to reason about for itself: the BY threshold is the BH threshold scaled by
// c(n), and c(n) grows like log(n) -- so the BY correction is only mildly
// more conservative than BH for a small family and gets steadily more
// conservative as the family grows.
//
// MEASURED: R's BY answers at n = 20 and n = 100 are reproduced with 0.0
// worst relative error using this constant over the FULL family size, and
// NOT over the number of observed p-values (C5).
// ---------------------------------------------------------------------------
double benjamini_yekutieli_constant(size_t family_size);

}  // namespace utils
}  // namespace nn

#endif  // NN_UTILS_MULTIPLE_COMPARISON_H
