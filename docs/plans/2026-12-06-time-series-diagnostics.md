# Time-Series Residual Diagnostics Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** ship the **autocorrelation / time-series residual diagnostic** the repo's `## Ideas` queue names — the sample autocorrelation function, the partial autocorrelation function, and the Ljung-Box portmanteau test (with its Box-Pierce sibling) — as model-free utilities over a residual series.

**Architecture:** a new `include/nn/utils/time_series_diagnostics.{h,cpp}` in the same model-free shape as `utils/survival.{h,cpp}`, `utils/rank_correlation.{h,cpp}` and `utils/contingency.{h,cpp}` — every core is a free function over a single-column `Tensor`, no `Layer`, no `Model`, no randomness, no optimizer. The Ljung-Box p-value **reuses** the repo's shipped `utils/contingency.h::chi_square_survival` rather than reimplementing a chi-square tail, so there is one source of truth for the chi-square survival function in the tree.

**Tech Stack:** C++17 (repo's `-std=c++17 -O2 -Wall -Wextra -march=native`), a float64 numpy oracle cross-checked against R 4.5.3 (`acf`, `pacf`, `Box.test`) and statsmodels 0.15.0, an oracle-mutation harness, a fixture-splice script, a bash mutation harness, ASan+UBSan.

---

## Why this feature, measured not assumed

The `## Ideas` list was re-seeded 2026-11-20 and its **last** bullet (LIFO — the next to pop) names it.

The absence is total, and it was measured **by content**, not by filename:

```
grep -rinE 'autocorrel|ljung|box.?pierce|\bpacf\b|partial.autocorr|durbin|levinson|\bacf\b' include/ tests/
-> 0 hits
grep -rinE 'arima|exponential.smoothing|holt.winters|seasonal' include/
-> 0 hits
```

**ZERO implementation.** The repo's optimizers track a moving average of the **gradient** (`optimizers/ademamix.h`, `adabelief.h`); nothing tracks a moving average of the **residuals**.

### It is not redundant with the shipped neighbours

- `utils/survival.h` — reasons about **time-to-event** observed under **censoring**. A hazard set is not a residual series.
- `utils/rank_correlation.h` — **IID** association between two samples. It is explicitly an IID tool; serial correlation is a different question.
- `utils/correlation_tests.h` — the p-values for **Pearson / Spearman / Kendall**. Three *association* coefficients on *paired* samples; nothing about a series correlating **with itself at a lag**.

The shipped `utils/rank_correlation.h` header says of itself that it is an IID-association tool. This module is the **serial** counterpart, and it is the standard way to ask the question the queue poses: *"is there structure left in my residuals that my model is missing?"*

---

## The conventions, and the places where the references disagree

Every convention below was **MEASURED** against R 4.5.3 and statsmodels 0.15.0 on this host, on identical data, not recalled.

### C1. THE ACF IS THE **BIASED** ESTIMATOR

```
r_k = sum_{t=0}^{n-1-k} (x_t - xbar)(x_{t+k} - xbar) / sum_{t=0}^{n-1} (x_t - xbar)^2
```

**MEASURED**: R's `acf(x, lag.max=h, plot=FALSE)$acf` and statsmodels' `acf(x, nlags=h)` (its default, `adjusted=False`) both equal this to **1e-13** on 3 fixtures x 6 lags. statsmodels' `adjusted=True` variant equals the **unbiased** estimator (denominator scaled by `n/(n-k)`) and is a *different* number.

### C2. THE SERIES IS **DEMEANED FIRST**

Both references centre by default (R `demean=TRUE`, statsmodels `demean=True`). **MEASURED**: `acf(x + 1000)` equals `acf(x)` to **5.97e-15**.

### C3. `r_0 == 1` EXACTLY

Both references return `1.0` at lag 0 — it is a property of the normalisation, not a special case in the implementation.

### C4. THE PACF IS DURBIN-LEVINSON ON THE **BIASED** ACF — R's CONVENTION, **NOT** statsmodels'

**THIS IS THE FINDING OF THE SESSION, AND IT IS A REAL FORK BETWEEN THE TWO REFERENCES.**

R's `pacf()` is built from R's own `acf()` — the **biased** one — and then runs the Levinson-Durbin recursion. statsmodels' `pacf(method='yw')` runs the same recursion on the **unbiased** ACF. They **disagree at every lag >= 2**:

| fixture | lag | R's `pacf` | statsmodels' `pacf('yw')` |
|---|---|---|---|
| noise | 2 | `0.0158463568682749` | `0.016594931102` |
| noise | 4 | `-0.351728833289986` | `-0.384676529181` |
| ar1 | 3 | `-0.161720017313297` | `-0.183698845463` |
| trend | 2 | `-0.00377578605355624` | `-0.0009165325605843` |

**MEASURED**: R's `pacf` equals DL(biased ACF) to 1e-12 on all three fixtures; statsmodels' equals DL(unbiased ACF) to 1e-12 on all three.

**We ship R's convention**, for a structural reason: **it is the convention under which this module's own `autocorrelation()` output feeds its own `partial_autocorrelation()` with no hidden re-normalisation.** R's `Box.test` also consumes the biased ACF, so a module that used two different ACFs would make its own ACF and its own portmanteau test disagree about what "the autocorrelation" is. **The statsmodels divergence is documented in the header, and the suite pins the two answers apart.**

### C5. THE LJUNG-BOX STATISTIC

```
Q = n(n+2) * sum_{k=1..h} r_k^2 / (n-k)
```

with `r_k` the **biased** ACF. **MEASURED**: identical to R's `Box.test(type="Ljung-Box")` and to statsmodels' `acorr_ljungbox` `lb_stat` — to 1e-13 relative on all three fixtures.

### C6. THE BOX-PIERCE STATISTIC

```
Q = n * sum_{k=1..h} r_k^2
```

**MEASURED**: identical to R's `Box.test(type="Box-Pierce")` and statsmodels' `bp_stat`.

### C7. THE p-VALUE IS A **SURVIVAL FUNCTION**, AND THIS IS WHERE THE MODULE **DIVERGES FROM R** — DELIBERATELY

**THIS IS THE SECOND FINDING, AND IT IS THE ONE THAT MATTERS MOST.**

R's `Box.test` computes its p-value as `1 - pchisq(STATISTIC, df)`. **That form CANCELS**, and in the tail it cancels to a hard zero:

| statistic | df | `1 - cdf` | true `sf` | relative error |
|---|---|---|---|---|
| 199.40737183476264 | 6 | **`0.0`** | `2.537131287318942e-40` | **-1.0 (100% wrong)** |
| 56.0212024650037 | 6 | `2.8823698983160284e-10` | `2.8823694565422844e-10` | `1.9e-07` |
| 16.493132707445376 | 6 | `0.011338165067340977` | `0.011338165067340969` | `7.7e-16` |

**MEASURED in R itself**: `Box.test(trend, lag=6)` returns `p.value = 0` where the truth is `2.537131287318939e-40`. **A p-value of exactly zero is not a stronger result; it is a lost one.** A test that reports "p = 0" for every strongly autocorrelated residual is a test whose output cannot be compared against any other.

**This module computes the SURVIVAL function directly.** The repo **already ships** it: `utils/contingency.h::chi_square_survival`, measured against `scipy.stats.chi2.sf` over df in 1..100 and x in [1e-8, 1e5] at **2.9e-14** worst relative error. **We reuse it rather than reimplementing a chi-square tail**, so the repo has exactly ONE implementation of the chi-square survival function.

**THE DIVERGENCE FROM R IS STATED IN THE HEADER, IN THE ORACLE, AND PINNED IN THE SUITE**: on a fixture whose statistic is large, this module's p-value is a small non-zero number where R's is exactly `0`.

### C8. `model_df` CHANGES ONLY THE **DEGREES OF FREEDOM**, NOT THE STATISTIC

**MEASURED**: R's `fitdf` and statsmodels' `model_df` both leave the statistic **bit-identical** and change only the df, and hence the p-value. `df = lag - model_df`.

**MEASURED**: when `lag - model_df <= 0` statsmodels returns **NaN** for the p-value. R returns `p = 0` at `df == 0` (which is nonsense — a chi-square with zero degrees of freedom is not a distribution) and NaN at `df < 0`. **We follow statsmodels**: NaN p-value for `df <= 0`, with the statistic still reported.

### C9. A **CONSTANT** SERIES IS NaN, NOT A THROW

The ACF denominator vanishes, so every autocorrelation is `0/0`. **MEASURED**: R's `acf(rep(1,20))` returns all-NaN and R's `Box.test(rep(1,20))` returns `X-squared = NaN, p-value = NA`. This matches the repo's own convention in `utils/correlation_tests.h` C5 (*"A CONSTANT SAMPLE IS NaN, NOT A THROW"*).

### C10. AN EMPTY OR **TOO-SHORT** SERIES THROWS

`n < 2` throws `std::invalid_argument`, and a requested `max_lag >= n` throws too. **R and statsmodels SILENTLY TRUNCATE the lag** (R: `lag.max <- min(lag.max, sampleT - 1)`; statsmodels: `nlags=12` on `n=10` returns 10 entries). **We throw instead**: a silent truncation returns a vector SHORTER than the caller asked for, and the caller's next `acf[max_lag]` is then an out-of-bounds read on a `std::vector`. **A caller error should be an error, not a silently shorter answer.**

### C11. THE MODULE IS **MODEL-FREE**

Free functions over a single-column `Tensor`, like `utils/survival.h`. No `Layer`, no `Model`, no randomness, no optimizer. Nothing here is stochastic, so nothing here has a seed.

---

## Task 1: the oracle

**Files:** Create `tests/time_series_diagnostics_oracle.py`, `tests/_r_time_series_diagnostics.R`.

Written and run **before any C++ exists**. Float64 numpy, cross-checked against R 4.5.3 and statsmodels 0.15.0.

**The oracle carries its OWN second implementation** of every formula — plain Python lists with explicit scalar loops and no numpy vectorisation — so that the numpy/route and the scalar/route are two derivations rather than one. **An oracle that agrees with itself proves nothing.**

Its discriminating power is **measured, not narrated**: `tests/time_series_diagnostics_mutate_oracle.py` breaks the oracle's model code in specific ways and requires that it FAIL each time. **A GREEN ORACLE ON ITS FIRST RUN PROVES NOTHING ABOUT ITS OWN SENSITIVITY** — this repo has been bitten by that exact assumption twice.

It also **pins the C4 fork** (R's `pacf` != statsmodels' `pacf`, both != a third candidate), and the **C7 cancellation** (asserts that `1 - cdf` is wrong where `sf` is right).

## Task 2: the implementation

**Files:** Create `include/nn/utils/time_series_diagnostics.{h,cpp}`.

The header carries the measured conventions C1-C11, including the two places where this module deliberately diverges from R (the PACF's ACF normalisation is *documented*, and the p-value's tail behaviour *differs*). The `.cpp` calls `chi_square_survival` from `utils/contingency.h` rather than reimplementing a chi-square tail.

## Task 3: the suite

**Files:** Create `tests/test_time_series_diagnostics.cpp`, `tests/splice_time_series_diagnostics_fixture.py`.

The pinned numbers are **transferred** from the oracle's emitted C++ literals, never hand-transcribed.

The suite carries an **independent reference** — its own implementation of all four formulas, written from the definitions with plain scalar loops and **no shared code with the library**, and deliberately structured the *other* way round where a shared bug would be invisible.

Every guard's MESSAGE is checked against a DISTINCT needle.

The suite pins the C7 divergence explicitly: on the large-statistic fixture it asserts the p-value is **strictly between 0 and 1e-30**, i.e. NOT the `0` that R's `1 - pchisq` produces.

## Task 4: the mutation harness

**Files:** Create `tests/mutate_time_series_diagnostics.sh`.

Same shape as the sibling harnesses, with every guard this repo has already paid for: a `restore()` that never deletes its backup, the link set from `make print-lib-objs` with a count assertion, the mutated TU compiled separately and swapped into the link set, and `MUT-BROKEN` / `MUT-CRASH` / `MUT-NOOP` / `MUT-ANCHOR` as four separate classes.

## Task 5: wire it in

**Files:** Modify `include/nn/nn.h` and `Makefile`.

## Task 6: verify

```
make -j"$(nproc)" build/test_time_series_diagnostics && ./build/test_time_series_diagnostics
/usr/bin/python3 tests/time_series_diagnostics_oracle.py
/usr/bin/python3 tests/time_series_diagnostics_mutate_oracle.py
bash tests/mutate_time_series_diagnostics.sh

# ASan + UBSan. A sanitizer needs its OWN object tree, and the repo's link
# rules do NOT put $(CXXFLAGS) on the link line, so the sanitizer runtime has
# to be added there EXPLICITLY.
make BUILD_DIR=build_asan setup
make BUILD_DIR=build_asan \
     CXXFLAGS="-std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer" \
     -j"$(nproc)" build_asan/test_time_series_diagnostics
g++ -fsanitize=address,undefined -fno-omit-frame-pointer \
    $(make print-lib-objs | sed 's|^build/|build_asan/|' | grep -v 'utils/time_series_diagnostics.o') \
    build_asan/test_time_series_diagnostics.o build_asan/utils/time_series_diagnostics.o \
    -o build_asan/test_time_series_diagnostics

make run_tests
```

The suite sweep must show **zero new failures**. The only failing suite before this work is `test_neural_ode` (the long-standing entry in `NOT_FIXED.md`), which must be re-measured **identically**.

---

## Out of scope for v1, stated so it cannot creep in

- **Confidence bands on the ACF plot.** A natural companion, but it adds a fourth formula and a fifth convention to pin for a v1 whose job is the diagnostic itself.
- **An AR model fit.** The module diagnoses; it does not model.
- **A `Layer`, any randomness, any model.** This module is model-free.
- **Seasonal adjustment.** `seasonal` measured 0 hits, and a seasonal-decomposition module is a different deliverable from a residual diagnostic.
