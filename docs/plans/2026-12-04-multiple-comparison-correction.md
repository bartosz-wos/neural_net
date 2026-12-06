# Multiple-Comparison Correction Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** ship the **multiple-comparison correction** the repo's five p-value families need and do not have — Bonferroni, Holm, Hochberg, Benjamini-Hochberg and Benjamini-Yekutieli, as model-free utilities over a vector of p-values.

**Architecture:** a new `include/nn/utils/multiple_comparison.{h,cpp}` in the same model-free shape as `utils/survival.{h,cpp}`, `utils/rank_correlation.{h,cpp}` and `utils/contingency.{h,cpp}` — every core is a free function over `std::vector<double>` or over plain scalars, no `Layer`, no `Model`, no randomness, no optimizer. The adjusted p-value is computed ONCE, in one place; the rejection decision is that adjusted p-value compared against `alpha`, so there is exactly one source of truth for both.

**Tech Stack:** C++17 (repo's `-std=c++17 -O2 -Wall -Wextra -march=native`), float64 numpy+scipy+statsmodels oracle, an R 4.5.3 cross-check, a bash mutation harness, an oracle-mutation harness, a fixture-splice script, ASan+UBSan.

---

## Why this feature, measured not assumed

The `## Ideas` list was re-seeded 2026-11-20 and its top bullet names this. The absence is total:

```
grep -rinE 'bonferroni|holm|benjamini|hochberg|familywise|multiplicity|adjusted.?p' \
     include/ tests/ --include=*.h --include=*.cpp --include=*.py
-> 1 hit, a FALSE POSITIVE:
   layers/generative/flow_matching.h:14 cites "Lipman, Chen, Benjamini, Nickel..."
   (the AUTHOR of the flow-matching paper)
```

**ZERO implementation.** The repo now ships **FIVE** families that each produce a p-value — `utils/survival.h` (log-rank), `utils/contingency.h` (chi-square, G-test, McNemar, Fisher), `utils/conformal.h`, `utils/correlation_tests.h` (Pearson, Spearman, Kendall) — and **NOTHING corrects for running many of them at once**.

### It is not redundant with the shipped neighbours

- `utils/survival.h` — the log-rank test's p-value, a chi-square on a risk set.
- `utils/contingency.h` — the chi-square test of INDEPENDENCE on a table.
- `utils/conformal.h` — the coverage of a SET.
- `utils/correlation_tests.h` — the p-values for three correlation coefficients.

None of them is a correction across a family. This module is the layer that sits ON TOP of all of them.

---

## The conventions, and the places where the textbook answer is not the answer

Every convention below was **MEASURED** against R 4.5.3's `p.adjust` and statsmodels 0.15.0's `multipletests` on this host, not recalled.

### C1. The five adjusted p-values

With the p-values sorted ascending as `p_(1) <= ... <= p_(m)` and `n` the family size:

| method | adjusted p-value for rank `i` |
|---|---|
| Bonferroni | `min(1, n * p_(i))` |
| Holm | `min(1, max_{j<=i} (n+1-j) * p_(j))` |
| Hochberg | `min(1, min_{j>=i} (n+1-j) * p_(j))` |
| BH | `min(1, min_{j>=i} (n/j) * p_(j))` |
| BY | `min(1, c(n) * min_{j>=i} (n/j) * p_(j))`, `c(n) = sum_{i=1..n} 1/i` |

**MEASURED**: R 4.5.3 and statsmodels 0.15.0 agree with these to **0.0** (Bonferroni, Holm) and **2.4e-16** worst relative (BH, BY) over 10 160 values across 122 fixtures.

### C2. THE HOCHBERG THRESHOLD IS `alpha/(m-k+1)`, NOT `(m-k+1)*alpha/m`

**THIS IS THE FINDING OF THE SESSION, AND IT WAS FOUND BY A MONTE CARLO, NOT BY ARITHMETIC.**

Hochberg's step-UP is the step-UP dual of Holm: the same critical values `alpha/(m-k+1)`, but instead of **stopping at the first failure** (Holm) it takes the **LAST rank that passes** and rejects everything below it.

A first transcription of Hochberg used the threshold `(m-k+1)*alpha/m` — the reciprocal arrangement — which is a plausible-looking formula that is **not FWER-valid**:

| m | global-null FWER, the `(m-k+1)*alpha/m` rule | global-null FWER, the `alpha/(m-k+1)` rule | alpha |
|---|---|---|---|
| 2 | 0.09706 | 0.04997 | 0.05 |
| 5 | 0.22808 | 0.04952 | 0.05 |
| 10 | **0.39985** | **0.04835** | 0.05 |
| 20 | 0.64189 | 0.04813 | 0.05 |
| 50 | 0.92364 | 0.04952 | 0.05 |

**The wrong rule's FWER is 8x alpha at m=10 and 18x at m=50.** The reason is structural: with that threshold the SMALLEST p-value faces the LOOSEST threshold `alpha`, so `P(p_(1) <= alpha) = 1-(1-alpha)^m` is the rejection probability — **0.40 at m=10**. The valid rule faces the smallest p-value with `alpha/m`, giving `1-(1-alpha/m)^m -> alpha`.

**THE ORACLE WAS THE BUGGY SIDE, NOT R.** R's `p.adjust("hochberg")` agrees with the valid rule on **2010 of 2010** (fixture, alpha) pairs, and with the invalid rule on only 698 of 2010. **The Monte Carlo is what separated them** — the arithmetic did not, and neither did the two references.

**THE RULE IS ALSO AT LEAST AS POWERFUL AS HOLM, as it must be**: 0 of 1206 cases where the step-up dual rejects fewer than Holm.

### C3. THE STEP-UP TAKES THE **LAST** PASSING RANK

The queue's own warning applies here: "the Benjamini-Hochberg step-UP procedure's exact behaviour on TIED p-values is the kind of thing that must be MEASURED against a reference, not recalled".

**MEASURED** on the BH fixture `[0.001, 0.03, 0.03, 0.9]` at `m=4, alpha=0.05`, thresholds `k*alpha/m = [0.0125, 0.025, 0.0375, 0.05]`:

- the ranks satisfying their OWN threshold are **1 and 3** — rank 2 (0.03) fails its own 0.025,
- the step-up takes the **LAST** one, `k* = 3`, and rejects ranks 1, 2 and 3,
- **so a hypothesis whose own threshold it FAILED is still rejected**, because a MORE significant hypothesis passed a LOOSER threshold. That is the defining property of a step-up.

**MEASURED**: R, statsmodels and the adjusted-p-value form agree on all three (3 rejections). Taking the **FIRST** passing rank instead would give 1 rejection, and the suite pins the difference.

### C4. A TIE GROUP IS REJECTED AS A UNIT, FOR EVERY METHOD

**MEASURED**: the adjusted p-value is EQUAL for every member of a tie group, for all five methods, over 122 fixtures (**0 violations**).

**The consequence is the observable that matters**: the rejection decision can never split a tie group — every member of a tied group is rejected or none is. This falls out of the formulas (`(n+1-j)` and `n/j` both decrease with `j`, so the extremum over a tie group sits at one end) and is pinned directly.

### C5. THE FAMILY SIZE `n` MAY EXCEED THE NUMBER OF P-VALUES

R's `p.adjust(p, method, n = length(p))` takes `n` separately, and its doc says the unobserved p-values are "assumed to be greater than all the observed p for bonferroni and holm methods and equal to 1 for the other methods". **MEASURED**: R's answers at `n = 20` and `n = 100` are reproduced by this module's formulas with **0.0** worst relative error for all five methods, including the BY harmonic constant, which uses `c(n)` over the FULL family size and not over the number of observed p-values.

This is the screening workflow: you tested 10 000 features and report the top 10.

### C6. A NaN p-VALUE IS DROPPED, AND IT CHANGES THE FAMILY SIZE

R's `p.adjust` drops `NA` p-values, and **the family size defaults to the count of the SURVIVING p-values** — because R's `n = length(p)` default argument is evaluated lazily, AFTER the `NA` rows have been removed.

**MEASURED** on `[0.01, NaN, 0.5, 0.02]`: R's Holm gives `[0.03, NaN, 0.5, 0.04]`, which is the `n = 3` answer (`3*0.01 = 0.03`, `max(0.03, 2*0.02) = 0.04`, `max(0.04, 0.5) = 0.5`), NOT the `n = 4` answer. **A NaN p-value is not an error here — it is an UNDEFINED test**, and this repo already produces NaN p-values deliberately (`utils/correlation_tests.h` returns NaN for `n == 2` and for a constant sample). A NaN p-value comes back as NaN and does not count toward the family.

### C7. `n == 1` IS THE IDENTITY, AND IT IS NOT A SPECIAL CASE

**MEASURED**: R returns the single p-value unchanged for all five methods. The general formulas already produce that (`n = 1` makes every multiplier 1), so there is **no special case in the implementation** — the property is a consequence of the formulas, and the suite pins it.

### C8. THE REJECTION DECISION IS `adjusted_p <= alpha`, FOR ALL FIVE METHODS

**MEASURED**: the adjusted-p-value comparison agrees with the LITERAL threshold form of each procedure on **512 of 512** (Holm, BH) and **2010 of 2010** (Hochberg) fixture/alpha pairs, and with the BY step-up on **652 of 652**. So the module computes the adjusted p-value ONCE and compares it to `alpha` — one source of truth, and no chance of the two paths disagreeing.

### C9. WHAT DIVERGES FROM R, AND WHY IT IS RIGHT TO DIVERGE

R accepts a p-value outside `[0, 1]` silently. **This module THROWS**, with a distinct message, because an out-of-range p-value is a caller error rather than a statistical question — and because that is this repo's convention (`utils/contingency.h`'s `chi_square_survival` throws "the statistic must not be negative"; `utils/correlation_tests.h` throws "at least two samples are required").

**A NaN p-value is NOT out of range.** It is the honest answer for an undefined test, it is dropped (C6), and it does not throw. The two are different things and the module treats them differently on purpose.

---

## Task 1: the oracle

**Files:** Create `tests/multiple_comparison_oracle.py`, `tests/_r_multiple_comparison.R`.

Written and run **before any C++ exists**. Float64 numpy, cross-checked against statsmodels 0.15.0 and R 4.5.3.

Its discriminating power is **measured, not narrated**: `tests/multiple_comparison_mutate_oracle.py` breaks the oracle's model code in specific ways and requires that it fail each time. **A GREEN ORACLE ON ITS FIRST RUN PROVES NOTHING ABOUT ITS OWN SENSITIVITY** — this repo has been bitten by that exact assumption twice.

It also runs the **Monte-Carlo FWER test** from C2, because that is what caught the real defect.

## Task 2: the implementation

**Files:** Create `include/nn/utils/multiple_comparison.{h,cpp}`.

One function computes the adjusted p-values; the rejection decision compares them to `alpha`.

## Task 3: the suite

**Files:** Create `tests/test_multiple_comparison.cpp`, `tests/splice_multiple_comparison_fixture.py`.

The pinned numbers are **transferred** from the oracle's emitted C++ literals, never hand-transcribed.

The suite carries an **independent reference** — its own implementation of all five formulas, written from the definitions with plain scalar loops and **no shared code with the library**.

Every guard's MESSAGE is checked against a DISTINCT needle.

## Task 4: the mutation harness

**Files:** Create `tests/mutate_multiple_comparison.sh`.

Same shape as the sibling harnesses, with every guard this repo has already paid for: a `restore()` that never deletes its backup, the link set from `make print-lib-objs` with a count assertion, the mutated TU compiled separately and swapped into the link set, and `MUT-BROKEN` / `MUT-CRASH` / `MUT-NOOP` as three separate classes.

## Task 5: wire it in

**Files:** Modify `include/nn/nn.h` and `Makefile`.

## Task 6: verify

```
make -j"$(nproc)" build/test_multiple_comparison && ./build/test_multiple_comparison
/usr/bin/python3 tests/multiple_comparison_oracle.py
/usr/bin/python3 tests/multiple_comparison_mutate_oracle.py
bash tests/mutate_multiple_comparison.sh

# ASan + UBSan. A sanitizer needs its OWN object tree, and the repo's link
# rules do NOT put $(CXXFLAGS) on the link line, so the sanitizer runtime has
# to be added there EXPLICITLY.
make BUILD_DIR=build_asan setup
make BUILD_DIR=build_asan \
     CXXFLAGS="-std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer" \
     -j"$(nproc)" build_asan/test_multiple_comparison
g++ -fsanitize=address,undefined -fno-omit-frame-pointer \
    $(make print-lib-objs | sed 's|^build/|build_asan/|' | grep -v 'utils/multiple_comparison.o') \
    build_asan/test_multiple_comparison.o build_asan/utils/multiple_comparison.o \
    -o build_asan/test_multiple_comparison

make run_tests
```

The suite sweep must show **zero new failures**. The only failing suite before this work is `test_neural_ode` (the long-standing entry in `NOT_FIXED.md`), which must be re-measured **identically**.

---

## Out of scope for v1, stated so it cannot creep in

- **Hommel's method.** R ships it; it is a third closed form and nothing in the repo needs it.
- **A `Layer`, any randomness, any model.** This module is model-free.
- **A p-value PRODUCER.** This module corrects p-values; it does not compute them.
- **Changing any shipped family's p-value.** The five families are untouched.
