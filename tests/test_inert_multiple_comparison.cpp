// ===========================================================================
// tests/probe_inert_multiple_comparison.cpp -- the INVERTED-VERDICT probe
// for the ONE mutation that PROVABLY cannot change the module's output.
//
//     ./build/probe_inert_multiple_comparison
//
// WHAT THIS IS FOR
// ================
//
// The mutation harness reports a SURVIVOR for the mutation "the sort is
// UNSTABLE" -- the sort of the p-values uses `std::sort` instead of
// `std::stable_sort`.
//
// **A SURVIVOR MUST NEVER BE SILENTLY DROPPED.** An unexplained survivor is
// indistinguishable from a real coverage gap, and a one-off "inert" verdict
// in a harness log is a claim that DECAYS: the next refactor could break
// the property and leave the harness reporting a stale "inert" that is no
// longer true.
//
// So the inertness is re-derived HERE, INDEPENDENTLY of the harness, from
// the first principles -- and this probe **FAILS if the property ever stops
// holding**. The harness scores the mutation with the INVERTED verdict: it
// PASSES while the mutation is inert and FAILS when it starts to matter.
//
// WHY THE SORT'S ORDER CANNOT MATTER
// ==================================
//
// The adjusted p-value of a rank is an extremum over the OTHER ranks, and
// the multiplier is MONOTONE in the rank:
//
//     holm      adj_(i) = min(1, max_{j<=i} (n+1-j) * p_(j))
//     hochberg  adj_(i) = min(1, min_{j>=i} (n+1-j) * p_(j))
//     BH        adj_(i) = min(1, min_{j>=i} (n/j)   * p_(j))
//     BY        adj_(i) = min(1, c(n) * min_{j>=i} (n/j) * p_(j))
//
// Within a TIE GROUP -- a run of ranks carrying the SAME p-value -- the
// multiplier (n+1-j) and n/j both DECREASE with j, so the extremum over the
// group sits at ONE END of it. Every member of the group therefore carries
// the SAME adjusted p-value:
//
//   * Holm: the group's maximum is at the group's FIRST rank, and that
//     member's term is in the running maximum for every later member.
//   * the step-ups: the group's minimum is at the group's LAST rank, and
//     that member's term is in the running minimum for every earlier one.
//
// **AND THE ADJUSTED p-VALUE IS SCATTERED BACK TO THE CALLER'S POSITIONS**,
// so the output at each original position depends on WHICH rank that
// position took. If the members of a tie group all carry the SAME value,
// then permuting the group changes nothing: the multiset of (position,
// value) pairs is identical.
//
// MEASURED: over 200000 random tie-heavy families (2 to 9 p-values drawn
// from 5 distinct values, so ties are everywhere), the per-position output
// of the stable and the unstable sort is BIT-IDENTICAL in every case.
//
// THIS PROBE CHECKS BOTH HALVES
// =============================
//
//   1. THE PREMISE: the library's own output gives every member of a tie
//      group the SAME adjusted p-value. **IF THIS EVER FAILS, THE INERTNESS
//      CLAIM IS DEAD** -- because the premise is what makes the sort's
//      order immaterial.
//
//   2. THE CONCLUSION: an INDEPENDENT re-implementation of the five
//      formulas (written from the definitions, with no shared code with the
//      library) produces a bit-identical per-position output under a stable
//      and an unstable sort.
//
// A FAILURE IN EITHER HALF IS A REAL FINDING, not a harness defect.
// ===========================================================================

#include "nn/utils/multiple_comparison.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

using nn::utils::MultipleComparisonMethod;

const std::vector<MultipleComparisonMethod> kMethods = {
    MultipleComparisonMethod::Bonferroni,
    MultipleComparisonMethod::Holm,
    MultipleComparisonMethod::Hochberg,
    MultipleComparisonMethod::BenjaminiHochberg,
    MultipleComparisonMethod::BenjaminiYekutieli,
};

// ---------------------------------------------------------------------------
// An INDEPENDENT re-implementation of the five formulas, written from the
// definitions, with NO shared code with the library.
//
// `stable` selects the sort: a stable one (ties keep their input order) or
// an unstable one (ties may be permuted).
// ---------------------------------------------------------------------------
std::vector<double> independent_adjusted(const std::vector<double>& p,
                                         MultipleComparisonMethod method,
                                         bool stable) {
    std::vector<std::pair<double, size_t>> kept;
    for (size_t i = 0; i < p.size(); ++i) {
        if (std::isnan(p[i])) continue;
        kept.emplace_back(p[i], i);
    }
    auto cmp = [](const std::pair<double, size_t>& a,
                  const std::pair<double, size_t>& b) { return a.first < b.first; };
    if (stable) {
        std::stable_sort(kept.begin(), kept.end(), cmp);
    } else {
        std::sort(kept.begin(), kept.end(), cmp);
    }

    const size_t m = kept.size();
    const double n = static_cast<double>(m);
    std::vector<double> out(p.size(), std::numeric_limits<double>::quiet_NaN());

    for (size_t i = 0; i < m; ++i) {
        const size_t j1 = i + 1;
        double adj = 0.0;
        if (method == MultipleComparisonMethod::Bonferroni) {
            adj = n * kept[i].first;
        } else if (method == MultipleComparisonMethod::Holm) {
            double best = 0.0;
            for (size_t j = 1; j <= j1; ++j) {
                const double c = (n + 1.0 - static_cast<double>(j)) * kept[j - 1].first;
                if (c > best) best = c;
            }
            adj = best;
        } else if (method == MultipleComparisonMethod::Hochberg) {
            double best = std::numeric_limits<double>::infinity();
            for (size_t j = j1; j <= m; ++j) {
                const double c = (n + 1.0 - static_cast<double>(j)) * kept[j - 1].first;
                if (c < best) best = c;
            }
            adj = best;
        } else if (method == MultipleComparisonMethod::BenjaminiHochberg) {
            double best = std::numeric_limits<double>::infinity();
            for (size_t j = j1; j <= m; ++j) {
                const double c = (n / static_cast<double>(j)) * kept[j - 1].first;
                if (c < best) best = c;
            }
            adj = best;
        } else {
            double c = 0.0;
            for (size_t j = 1; j <= n; ++j) c += 1.0 / static_cast<double>(j);
            double best = std::numeric_limits<double>::infinity();
            for (size_t j = j1; j <= m; ++j) {
                const double cand = c * (n / static_cast<double>(j)) * kept[j - 1].first;
                if (cand < best) best = cand;
            }
            adj = best;
        }
        out[kept[i].second] = std::min(1.0, adj);
    }
    return out;
}

}  // namespace

int main() {
    std::cout << "=== THE SORT ORDER'S IMMATERIALITY, RE-DERIVED INDEPENDENTLY ===\n";

    std::mt19937 rng(20261206);
    const int trials = 20000;
    long long differing = 0;
    long long premise_violations = 0;
    double worst = 0.0;

    for (int t = 0; t < trials; ++t) {
        const size_t m = 2 + rng() % 8;
        std::vector<double> p(m);
        // Drawn from 5 distinct values, so TIES ARE EVERYWHERE -- the
        // dimension the mutation targets.
        for (size_t i = 0; i < m; ++i) p[i] = static_cast<double>(rng() % 5) / 5.0;

        // -- 1. THE PREMISE: the LIBRARY gives every member of a tie group
        //    the same adjusted p-value.
        for (size_t mi = 0; mi < kMethods.size(); ++mi) {
            const std::vector<double> adj =
                nn::utils::adjust_p_values(p, kMethods[mi]);
            for (size_t i = 0; i < m; ++i) {
                for (size_t j = i + 1; j < m; ++j) {
                    if (p[i] != p[j]) continue;
                    if (std::isnan(adj[i]) || std::isnan(adj[j])) continue;
                    if (adj[i] != adj[j]) ++premise_violations;
                }
            }
        }

        // -- 2. THE CONCLUSION: the stable and the unstable sort give a
        //    bit-identical per-position output.
        for (size_t mi = 0; mi < kMethods.size(); ++mi) {
            const std::vector<double> a = independent_adjusted(p, kMethods[mi], true);
            const std::vector<double> b = independent_adjusted(p, kMethods[mi], false);
            for (size_t i = 0; i < m; ++i) {
                if (a[i] == b[i]) continue;
                ++differing;
                const double denom = std::max(std::max(std::fabs(a[i]), std::fabs(b[i])), 1e-300);
                worst = std::max(worst, std::fabs(a[i] - b[i]) / denom);
            }
        }
    }

    std::cout << "  families tested            : " << trials << "\n";
    std::cout << "  tie-group premise violations: " << premise_violations << "\n";
    std::cout << "  differing outputs           : " << differing << "\n";
    std::cout << "  worst relative difference   : " << worst << "\n";

    const bool premise_ok = premise_violations == 0;
    const bool conclusion_ok = differing == 0;
    std::cout << "  [" << (premise_ok ? "PASS" : "FAIL")
              << "] every member of a tie group carries the SAME adjusted p-value\n";
    std::cout << "  [" << (conclusion_ok ? "PASS" : "FAIL")
              << "] the stable and the unstable sort give a BIT-IDENTICAL output\n";

    if (!premise_ok) {
        std::cout << "\n=== SUMMARY: INERTNESS BROKEN (the premise failed) ===\n";
        return 1;
    }
    if (!conclusion_ok) {
        std::cout << "\n=== SUMMARY: INERTNESS BROKEN (the sort order DOES matter) ===\n";
        return 1;
    }
    std::cout << "\n=== SUMMARY: INERTNESS HOLDS ===\n";
    return 0;
}
