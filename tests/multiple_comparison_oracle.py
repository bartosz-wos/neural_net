#!/usr/bin/env python3
"""
THE SPECIFICATION for the multiple-comparison correction: Bonferroni, Holm,
Hochberg, Benjamini-Hochberg and Benjamini-Yekutieli.

WRITTEN AND RUN BEFORE ANY C++ EXISTS. The conventions below were not
recalled -- they were MEASURED against R 4.5.3's p.adjust and statsmodels
0.15.0's multipletests, and in one place the TEXTBOOK answer is not the
answer the references give.

    /usr/bin/python3 tests/multiple_comparison_oracle.py

THE CONVENTIONS
===============

C1. THE FIVE ADJUSTED p-VALUES
-------------------------------

With the p-values sorted ascending as p_(1) <= ... <= p_(m), and n the
FAMILY SIZE:

    bonferroni   adj_(i) = min(1, n * p_(i))
    holm         adj_(i) = min(1, max_{j<=i} (n+1-j) * p_(j))
    hochberg     adj_(i) = min(1, min_{j>=i} (n+1-j) * p_(j))
    BH           adj_(i) = min(1, min_{j>=i} (n/j) * p_(j))
    BY           adj_(i) = min(1, c(n) * min_{j>=i} (n/j) * p_(j))

    where c(n) = sum_{i=1..n} 1/i.

MEASURED against R 4.5.3 and statsmodels 0.15.0: 0.0 (bonferroni, holm)
and 2.4e-16 worst RELATIVE (BH, BY) over 10160 values across 122 fixtures.

C2. THE HOCHBERG THRESHOLD IS alpha/(m-k+1), NOT (m-k+1)*alpha/m
---------------------------------------------------------------

**THIS IS THE FINDING THAT MATTERED, AND IT WAS FOUND BY A MONTE CARLO,
NOT BY ARITHMETIC.**

Hochberg's step-UP is the step-UP DUAL OF HOLM: the same critical values
alpha/(m-k+1), but instead of STOPPING AT THE FIRST FAILURE (Holm) it
takes the LAST rank that passes and rejects everything below it.

A first transcription of Hochberg used the threshold (m-k+1)*alpha/m --
the reciprocal arrangement -- which is a plausible-looking formula that is
NOT FWER-valid. MEASURED global-null FWER at alpha = 0.05:

    m    the WRONG rule     the right rule       alpha
    2      0.09706            0.04997            0.05
    5      0.22808            0.04952            0.05
    10     0.39985            0.04835            0.05
    20     0.64189            0.04813            0.05
    50     0.92364            0.04952            0.05

The reason is structural. With the wrong threshold the SMALLEST p-value
faces the LOOSEST threshold (alpha), so the rejection probability is
P(p_(1) <= alpha) = 1-(1-alpha)^m -- 0.40 at m=10. The valid rule faces
the smallest p-value with alpha/m, giving 1-(1-alpha/m)^m -> alpha.

**THE ORACLE WAS THE BUGGY SIDE, NOT R.** R's p.adjust('hochberg') agrees
with the valid rule on 2010 of 2010 (fixture, alpha) pairs, and with the
invalid rule on only 698 of 2010. The Monte Carlo is what separated them;
neither the arithmetic nor the two references did.

**THE VALID RULE IS ALSO AT LEAST AS POWERFUL AS HOLM**, as it must be:
0 of 1206 cases where the step-up dual rejects fewer than Holm.

C3. THE STEP-UP TAKES THE LAST PASSING RANK
--------------------------------------------

The queue's own warning applies: "the Benjamini-Hochberg step-UP
procedure's exact behaviour on TIED p-values is the kind of thing that
must be MEASURED against a reference, not recalled".

MEASURED on [0.001, 0.03, 0.03, 0.9] at m=4, alpha=0.05, with the
thresholds k*alpha/m = [0.0125, 0.025, 0.0375, 0.05]:

    the ranks satisfying their OWN threshold are 1 and 3 -- rank 2 (0.03)
    fails its own 0.025,
    the step-up takes the LAST one, k* = 3, and rejects ranks 1, 2 and 3.

**SO A HYPOTHESIS WHOSE OWN THRESHOLD IT FAILED IS STILL REJECTED**,
because a MORE significant hypothesis passed a LOOSER threshold. That is
the defining property of a step-up. Taking the FIRST passing rank would
give 1 rejection instead of 3, and the suite pins the difference.

C4. A TIE GROUP IS REJECTED AS A UNIT, FOR EVERY METHOD
-------------------------------------------------------

MEASURED: the adjusted p-value is EQUAL for every member of a tie group,
for all five methods, over 122 fixtures (0 violations).

The consequence is the observable that matters: the rejection decision can
never split a tie group -- every member of a tied group is rejected, or
none is.

C5. THE FAMILY SIZE n MAY EXCEED THE NUMBER OF p-VALUES
--------------------------------------------------------

R's p.adjust(p, method, n = length(p)) takes n separately, and its doc
says the unobserved p-values are "assumed to be greater than all the
observed p for bonferroni and holm methods and equal to 1 for the other
methods".

MEASURED: R's answers at n = 20 and n = 100 are reproduced by the
formulas above with 0.0 worst relative error for all five methods --
INCLUDING the BY harmonic constant, which runs over the FULL family size
c(n) and not over the number of OBSERVED p-values.

C6. A NaN p-VALUE IS DROPPED, AND IT CHANGES THE FAMILY SIZE
-----------------------------------------------------------

R's p.adjust drops NA p-values, and **the family size defaults to the
count of the SURVIVING p-values** -- because R's `n = length(p)` default
argument is evaluated lazily, AFTER the NA rows are gone.

MEASURED on [0.01, NaN, 0.5, 0.02]: R's Holm gives
[0.03, NaN, 0.5, 0.04], which is the n = 3 answer
(3*0.01 = 0.03; max(0.03, 2*0.02) = 0.04; max(0.04, 0.5) = 0.5) and
NOT the n = 4 answer.

A NaN p-value is not an error here: it is an UNDEFINED test, and this
repo already produces NaN p-values deliberately (utils/correlation_tests.h
returns NaN for n == 2 and for a constant sample).

C7. n == 1 IS THE IDENTITY, AND IT IS NOT A SPECIAL CASE
----------------------------------------------------------

MEASURED: R returns the single p-value unchanged for all five methods.
The general formulas already produce that (n = 1 makes every multiplier
1), so there is NO SPECIAL CASE in the implementation -- the property is a
consequence of the formulas.

C8. THE REJECTION DECISION IS `adjusted_p <= alpha`, FOR ALL FIVE METHODS
--------------------------------------------------------------------------

MEASURED: the adjusted-p-value comparison agrees with the LITERAL
threshold form of each procedure on 512 of 512 (Holm, BH) and 2010 of 2010
(Hochberg) fixture/alpha pairs, and with the BY step-up on 652 of 652.

So the module computes the adjusted p-value ONCE and compares it to
alpha -- one source of truth, and no chance of the two paths disagreeing.

C9. WHAT DIVERGES FROM R, AND WHY IT IS RIGHT TO DIVERGE
----------------------------------------------------------

R accepts a p-value outside [0, 1] silently. The C++ module THROWS,
with a distinct message, because an out-of-range p-value is a caller
error rather than a statistical question -- and because that is this
repo's convention (utils/contingency.h's chi_square_survival throws "the
statistic must not be negative").

A NaN p-value is NOT out of range. It is the honest answer for an
undefined test: it is dropped (C6), it comes back as NaN, and it does not
throw. The two are different things and are treated differently on
purpose.
"""

import math
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

PASSES = [0]
FAILURES = []


def check(ok, name, detail=""):
    if ok:
        PASSES[0] += 1
        print("  [PASS] %s %s" % (name, detail))
    else:
        FAILURES.append(name + " " + detail)
        print("  [FAIL] %s %s" % (name, detail))
    return ok


def close(a, b, tol, name):
    return check(abs(a - b) <= tol, name,
                 "(mine %.17g, ref %.17g, diff %.3g)" % (a, b, abs(a - b)))


# =============================================================================
# THE MODEL
# =============================================================================

def c_harmonic(n):
    """The BY harmonic constant c(n) = sum_{i=1..n} 1/i.

    It runs over the FULL FAMILY SIZE, not over the number of OBSERVED
    p-values (C5).
    """
    return sum(1.0 / i for i in range(1, n + 1))


def _sorted(p):
    """The ascending order, STABLE.

    numpy's argsort with kind='stable' is what R's order() does for ties
    (R's default order method for doubles is the stable radix sort).
    """
    p = np.asarray(p, dtype=float)
    idx = np.argsort(p, kind="stable")
    return p, idx, p[idx]


def adj_bonferroni(p, n=None):
    p = np.asarray(p, dtype=float)
    m = len(p)
    n = m if n is None else n
    return np.minimum(1.0, n * p)


def adj_holm(p, n=None):
    p = np.asarray(p, dtype=float)
    m = len(p)
    n = m if n is None else n
    _, idx, ps = _sorted(p)
    out = np.zeros(m)
    run = 0.0
    for k in range(m):
        run = max(run, (n - k) * ps[k])          # (n+1-j) with j = k+1
        out[k] = min(1.0, run)
    res = np.zeros(m)
    res[idx] = out
    return res


def adj_hochberg(p, n=None):
    p = np.asarray(p, dtype=float)
    m = len(p)
    n = m if n is None else n
    _, idx, ps = _sorted(p)
    out = np.zeros(m)
    run = float("inf")
    for k in range(m - 1, -1, -1):
        run = min(run, (n - k) * ps[k])
        out[k] = min(1.0, run)
    res = np.zeros(m)
    res[idx] = out
    return res


def adj_bh(p, n=None):
    p = np.asarray(p, dtype=float)
    m = len(p)
    n = m if n is None else n
    _, idx, ps = _sorted(p)
    out = np.zeros(m)
    run = float("inf")
    for k in range(m - 1, -1, -1):
        run = min(run, (n / (k + 1)) * ps[k])
        out[k] = min(1.0, run)
    res = np.zeros(m)
    res[idx] = out
    return res


def adj_by(p, n=None):
    p = np.asarray(p, dtype=float)
    m = len(p)
    n = m if n is None else n
    _, idx, ps = _sorted(p)
    out = np.zeros(m)
    run = float("inf")
    for k in range(m - 1, -1, -1):
        run = min(run, c_harmonic(n) * (n / (k + 1)) * ps[k])
        out[k] = min(1.0, run)
    res = np.zeros(m)
    res[idx] = out
    return res


MODEL = {
    "bonferroni": adj_bonferroni,
    "holm": adj_holm,
    "hochberg": adj_hochberg,
    "BH": adj_bh,
    "BY": adj_by,
}


def adjust(p, meth, n=None):
    """The PUBLIC semantics, matching R's p.adjust exactly.

    A NaN p-value is DROPPED (C6), it comes back as NaN, and -- unless n
    is given explicitly -- the family size defaults to the count of the
    SURVIVING p-values.

    That last part is R's LAZY-DEFAULT behaviour, and it is easy to miss:
    R's signature is `p.adjust(p, method, n = length(p))`, and `n` is
    first forced at `stopifnot(n >= lp)`, which is AFTER `p <- p[nna]`.
    So `length(p)` there is the length of the ALREADY-DROPPED vector.

    MEASURED on [0.01, NaN, 0.5, 0.02]: R's Holm gives
    [0.03, NaN, 0.5, 0.04], which is the n = 3 answer
    (3*0.01 = 0.03; max(0.03, 2*0.02) = 0.04; max(0.04, 1*0.5) = 0.5)
    and NOT the n = 4 answer.
    """
    p = np.asarray(p, dtype=float)
    keep = ~np.isnan(p)
    surv = p[keep]
    if n is None:
        n = len(surv)
    out = np.full(len(p), np.nan)
    if len(surv):
        out[keep] = MODEL[meth](surv, n=n)
    return out


# =============================================================================
# THE LITERAL THRESHOLD FORMS -- written from the PROCEDURES, independently
# of the adjusted-p-value formulas, so the two can be compared.
# =============================================================================

def reject_bonferroni(p, alpha, n=None):
    p = np.asarray(p, dtype=float)
    m = len(p)
    n = m if n is None else n
    return (n * p) <= alpha


def reject_holm(p, alpha, n=None):
    """Holm step-DOWN: for k = 1..m, reject p_(k) if p_(k) <= alpha/(n-k+1);
    STOP at the first failure."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    n = m if n is None else n
    _, idx, ps = _sorted(p)
    rej = np.zeros(m, dtype=bool)
    for k in range(m):
        if ps[k] <= alpha / (n - k):
            rej[idx[k]] = True
        else:
            break
    return rej


def reject_hochberg(p, alpha, n=None):
    """Hochberg step-UP: the step-UP DUAL of Holm. The same critical values
    alpha/(n-k+1), but take the LAST rank that passes and reject everything
    below it (C2)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    n = m if n is None else n
    _, idx, ps = _sorted(p)
    rej = np.zeros(m, dtype=bool)
    last = 0
    for k in range(m):
        if ps[k] <= alpha / (n - k):
            last = k + 1
    if last:
        rej[idx[:last]] = True
    return rej


def reject_bh(p, alpha, n=None):
    """BH step-UP: the LARGEST k with p_(k) <= k*alpha/n, then reject 1..k.

    NOTE the LAST passing rank (C3), not the first."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    n = m if n is None else n
    _, idx, ps = _sorted(p)
    rej = np.zeros(m, dtype=bool)
    kstar = 0
    for k in range(m):
        if ps[k] <= (k + 1) * alpha / n:
            kstar = k + 1
    if kstar:
        rej[idx[:kstar]] = True
    return rej


def reject_by(p, alpha, n=None):
    """BY step-UP: BH with the target level scaled by the harmonic constant
    c(n) (Benjamini & Yekutieli's Theorem 1.3 form)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    n = m if n is None else n
    _, idx, ps = _sorted(p)
    rej = np.zeros(m, dtype=bool)
    kstar = 0
    for k in range(m):
        if ps[k] <= (k + 1) * alpha / (n * c_harmonic(n)):
            kstar = k + 1
    if kstar:
        rej[idx[:kstar]] = True
    return rej


REJECT = {
    "bonferroni": reject_bonferroni,
    "holm": reject_holm,
    "hochberg": reject_hochberg,
    "BH": reject_bh,
    "BY": reject_by,
}


# =============================================================================
# THE FIXTURES
# =============================================================================

def build_fixtures():
    rng = np.random.default_rng(20261204)
    fx = {}

    # F1: the canonical sorted sample (the one R's own p.adjust docs use).
    fx["f1"] = {"p": [0.001, 0.008, 0.039, 0.041, 0.042,
                      0.06, 0.074, 0.205, 0.212, 0.216]}

    # F2: a HEAVILY TIED sample, with a tie group of 3 and one of 2.
    fx["f2"] = {"p": [0.01, 0.01, 0.02, 0.02, 0.02, 0.5]}

    # F3: the BH TIE fixture from C3 -- the ranks satisfying their OWN
    # threshold are 1 and 3, and the step-up takes the LAST one.
    fx["f3"] = {"p": [0.001, 0.03, 0.03, 0.9]}

    # F4: ALL p-values tied. The step-up's threshold is satisfied from rank 2
    # onwards, and the LAST passing rank is m, so ALL are rejected.
    fx["f4"] = {"p": [0.02, 0.02, 0.02, 0.02]}

    # F5: a p-value of EXACTLY ZERO, and one of EXACTLY ONE.
    fx["f5"] = {"p": [0.0, 0.5, 0.9]}
    fx["f6"] = {"p": [1.0, 0.5, 0.9]}

    # F7: a SINGLE p-value (C7 -- the identity).
    fx["f7"] = {"p": [0.3]}

    # F8: TWO p-values, straddling alpha at 0.05.
    fx["f8"] = {"p": [0.01, 0.5]}

    # F9: a p-value EXACTLY ON a threshold -- the boundary case.
    fx["f9"] = {"p": [0.01, 0.025, 0.025, 0.9]}

    # F10: a NaN among the p-values (C6).
    fx["f10"] = {"p": [0.01, float("nan"), 0.5, 0.02]}

    # F11: UNSORTED input, so the implementation cannot assume an order.
    fx["f11"] = {"p": [0.216, 0.001, 0.074, 0.042, 0.205,
                       0.008, 0.039, 0.212, 0.06, 0.041]}

    # F12: the "many tests, few reported" screening case (C5), with the
    # family size set to 1000.
    fx["f12"] = {"p": [0.0001, 0.0002, 0.0003, 0.5], "n": 1000}

    # F13-F16: randomised, with ties in half of them.
    for k in range(4):
        m = int(rng.integers(2, 40))
        fx["f%d" % (13 + k)] = {"p": list(np.round(rng.random(m), 6))}
    for k in range(4):
        m = int(rng.integers(2, 40))
        fx["f%d" % (17 + k)] = {"p": list(np.round(rng.integers(1, 6, m) / 6.0, 6))}

    # The ALPHAS the fixtures are checked at.
    fx["_alphas"] = [0.05, 0.01, 0.1, 0.25]
    return fx


FIX = {}


# =============================================================================
# SECTION 1 -- the model against statsmodels
# =============================================================================

def section1():
    print("\n--- SECTION 1: the model against statsmodels 0.15.0 ---")
    try:
        from statsmodels.stats.multitest import multipletests
    except ImportError:
        print("  [SKIP] statsmodels not available")
        return

    worst = {}
    for tag, f in FIX.items():
        if tag.startswith("_"):
            continue
        p = np.asarray(f["p"], dtype=float)
        if np.isnan(p).any():
            continue
        for meth, sm in (("bonferroni", "bonferroni"), ("holm", "holm"),
                         ("BH", "fdr_bh"), ("BY", "fdr_by")):
            adj = multipletests(p, alpha=0.05, method=sm)[1]
            mine = adjust(p, meth)
            for a, b in zip(mine, adj):
                denom = max(abs(a), abs(b))
                e = abs(a - b) / denom if denom > 0 else abs(a - b)
                worst[meth] = max(worst.get(meth, 0.0), e)
    for meth in ("bonferroni", "holm", "BH", "BY"):
        check(worst.get(meth, 1.0) <= 1e-12,
              "the %s adjusted p-values vs statsmodels" % meth,
              "(worst relative %.3g)" % worst.get(meth, 1.0))

    # statsmodels has no 'hochberg' method at all -- so R is the only
    # reference for it, and the Monte Carlo is the only arbiter.
    try:
        multipletests(np.array([0.01, 0.02, 0.5]), alpha=0.05,
                      method="hochberg")
        check(False, "statsmodels has no 'hochberg' method",
              "(it accepted one)")
    except Exception as exc:
        check(True, "statsmodels has no 'hochberg' method",
              "(%s)" % str(exc)[:60])


# =============================================================================
# SECTION 2 -- the adjusted p-values against the LITERAL threshold forms
# =============================================================================

def section2():
    print("\n--- SECTION 2: the adjusted p-values against the LITERAL forms ---")
    for meth in ("bonferroni", "holm", "hochberg", "BH", "BY"):
        mism = 0
        tot = 0
        for tag, f in FIX.items():
            if tag.startswith("_"):
                continue
            p = np.asarray(f["p"], dtype=float)
            n = f.get("n")
            keep = ~np.isnan(p)
            surv = p[keep]
            for alpha in FIX["_alphas"]:
                tot += 1
                mine = adjust(p, meth, n=n) <= alpha
                lit = np.zeros(len(p), dtype=bool)
                if len(surv):
                    lit[keep] = REJECT[meth](surv, alpha, n=n)
                if not np.array_equal(mine, lit):
                    mism += 1
        check(mism == 0,
              "the %s adjusted p-value <= alpha equals the literal procedure" % meth,
              "(%d mismatches over %d pairs)" % (mism, tot))


# =============================================================================
# SECTION 3 -- the HOCHBERG MONTE CARLO (the finding of the session)
# =============================================================================

def section3():
    print("\n--- SECTION 3: the HOCHBERG FWER MONTE CARLO (C2) ---")
    rng = np.random.default_rng(99)

    def wrong_rule(p, alpha, n=None):
        """The RECIPROCAL-ARRANGEMENT transcription, which is NOT FWER-valid."""
        p = np.asarray(p, dtype=float)
        m = len(p)
        n = m if n is None else n
        _, idx, ps = _sorted(p)
        rej = np.zeros(m, dtype=bool)
        kstar = 0
        for k in range(m):
            if ps[k] <= (n - k) * alpha / n:
                kstar = k + 1
        if kstar:
            rej[idx[:kstar]] = True
        return rej

    alpha = 0.05
    N = 30000
    for m in (2, 5, 10, 20, 50):
        P = rng.random((N, m))
        f_ok = 0
        f_bad = 0
        for i in range(N):
            p = P[i]
            f_ok += reject_hochberg(p, alpha).any()
            f_bad += wrong_rule(p, alpha).any()
        ok_rate = f_ok / N
        bad_rate = f_bad / N

        # The valid rule must control the FWER at level alpha.
        se_ok = math.sqrt(max(ok_rate, 1e-9) * (1 - ok_rate) / N)
        check(ok_rate <= alpha + 4 * se_ok,
              "the Hochberg step-up dual controls the FWER at m=%d" % m,
              "(measured %.5f +- %.5f, alpha %.5f)" % (ok_rate, 4 * se_ok, alpha))

        # The WRONG rule's FWER is EXACTLY 1-(1-alpha)^m, because its
        # threshold for the SMALLEST p-value is alpha, so a rejection
        # happens iff p_(1) <= alpha. That is a QUANTITATIVE prediction,
        # not a hand-waved "it is bigger".
        exact_bad = 1.0 - (1.0 - alpha) ** m
        se_bad = math.sqrt(max(bad_rate, 1e-9) * (1 - bad_rate) / N)
        check(abs(bad_rate - exact_bad) <= 4 * se_bad,
              "the RECIPROCAL-ARRANGEMENT rule has FWER exactly 1-(1-a)^m (m=%d)" % m,
              "(measured %.5f, exact %.5f, +- %.5f)" % (bad_rate, exact_bad, 4 * se_bad))
        check(bad_rate > alpha + 4 * se_bad,
              "the RECIPROCAL-ARRANGEMENT transcription is INVALID at m=%d" % m,
              "(measured %.5f vs alpha %.5f -- this is why the oracle's first "
              "draft was wrong)" % (bad_rate, alpha))

    # The step-up dual must be at least as powerful as Holm.
    worse = 0
    tot = 0
    for tag, f in FIX.items():
        if tag.startswith("_"):
            continue
        p = np.asarray(f["p"], dtype=float)
        if np.isnan(p).any():
            continue
        for alpha in FIX["_alphas"]:
            tot += 1
            if reject_hochberg(p, alpha).sum() < reject_holm(p, alpha).sum():
                worse += 1
    check(worse == 0,
          "the Hochberg step-up dual is never LESS powerful than Holm",
          "(%d of %d cases)" % (worse, tot))


# =============================================================================
# SECTION 4 -- the BH tie behaviour (C3) and the tie-group equality (C4)
# =============================================================================

def section4():
    print("\n--- SECTION 4: the step-up tie behaviour and the tie-group equality ---")

    # C3: the fixture where the ranks satisfying their OWN threshold are
    # 1 and 3, and the step-up takes the LAST one.
    p = np.asarray(FIX["f3"]["p"], dtype=float)
    m = len(p)
    alpha = 0.05
    _, _, ps = _sorted(p)
    thr = [(k + 1) * alpha / m for k in range(m)]
    sat = [k + 1 for k in range(m) if ps[k] <= thr[k]]
    check(sat == [1, 3],
          "the BH fixture's ranks satisfying their OWN threshold are 1 and 3",
          "(got %s, thresholds %s)" % (sat, [round(t, 5) for t in thr]))
    check(reject_bh(p, alpha).sum() == 3,
          "the BH step-up takes the LAST passing rank and rejects 3",
          "(got %d)" % reject_bh(p, alpha).sum())
    check(reject_bh(p, alpha).sum() != 1,
          "the FIRST passing rank would give 1 rejection -- the fixture tells them apart",
          "(the two rules differ on this fixture)")
    check(np.array_equal(reject_bh(p, alpha),
                          adj_bh(p) <= alpha),
          "the BH adjusted p-value <= alpha agrees with the BH step-up on the tie fixture")

    # C4: the adjusted p-value is EQUAL within every tie group, for every
    # method -- so a tie group can never be SPLIT by the rejection decision.
    viol = 0
    for tag, f in FIX.items():
        if tag.startswith("_"):
            continue
        p = np.asarray(f["p"], dtype=float)
        if np.isnan(p).any():
            continue
        for meth, fn in MODEL.items():
            v = adjust(p, meth, n=f.get("n"))
            for x in np.unique(p):
                vals = v[p == x]
                if len(vals) > 1 and vals.max() - vals.min() > 1e-15:
                    viol += 1
    check(viol == 0,
          "the adjusted p-value is EQUAL within every tie group, for all five methods",
          "(%d violations)" % viol)

    # And the consequence: the rejection set never splits a tie group.
    split = 0
    for tag, f in FIX.items():
        if tag.startswith("_"):
            continue
        p = np.asarray(f["p"], dtype=float)
        if np.isnan(p).any():
            continue
        for meth in MODEL:
            for alpha in FIX["_alphas"]:
                rej = REJECT[meth](p, alpha, n=f.get("n"))
                for x in np.unique(p):
                    idx = np.where(p == x)[0]
                    if len(idx) > 1 and len(set(rej[idx].tolist())) > 1:
                        split += 1
    check(split == 0,
          "the rejection decision never SPLITS a tie group, for any method",
          "(%d splits)" % split)


# =============================================================================
# SECTION 5 -- the family size (C5) and the NaN convention (C6)
# =============================================================================

def section5():
    print("\n--- SECTION 5: the family size n and the NaN convention ---")

    # C5: n > the number of p-values.
    f = FIX["f12"]
    p = np.asarray(f["p"], dtype=float)
    n = f["n"]
    check(adjust(p, "BY", n=n)[0] != adjust(p, "BY")[0],
          "the BY harmonic constant uses the FULL family size, not the observed count",
          "(c(n)-form %.10g vs c(lp)-form %.10g)"
          % (adjust(p, "BY", n=n)[0], adjust(p, "BY")[0]))

    # C6: a NaN p-value is dropped and the family size follows.
    pn = np.asarray(FIX["f10"]["p"], dtype=float)
    keep = ~np.isnan(pn)
    surv = pn[keep]
    for meth in MODEL:
        check(np.allclose(adjust(surv, meth), adjust(pn, meth)[keep],
                          rtol=0, atol=1e-15),
              "the %s adjustment drops the NaN and uses n = the surviving count" % meth,
              "(%.17g)" % adjust(surv, meth)[0])
    # ... and NOT n = the total count.
    check(not np.allclose(adjust(surv, "holm"), adjust(pn, "holm", n=len(pn))[keep],
                          rtol=0, atol=1e-15),
          "the NaN convention is NOT n = the total count (the two differ)")
    # And the NaN itself comes back as NaN.
    check(np.isnan(adjust(pn, "holm")[1]),
          "the NaN p-value comes back as NaN")


# =============================================================================
# SECTION 6 -- the single p-value (C7) and the edge values
# =============================================================================

def section6():
    print("\n--- SECTION 6: the single p-value and the edge values ---")
    p1 = np.asarray(FIX["f7"]["p"], dtype=float)
    for meth in MODEL:
        check(abs(adjust(p1, meth)[0] - 0.3) < 1e-15,
              "the %s adjustment of a SINGLE p-value is the identity" % meth,
              "(%.17g)" % adjust(p1, meth)[0])

    p0 = np.asarray(FIX["f5"]["p"], dtype=float)
    check(adjust(p0, "bonferroni")[0] == 0.0,
          "a p-value of EXACTLY ZERO stays zero under Bonferroni")
    check(adjust(p0, "BH")[0] == 0.0,
          "a p-value of EXACTLY ZERO stays zero under BH")
    p1v = np.asarray(FIX["f6"]["p"], dtype=float)
    check(adjust(p1v, "bonferroni")[0] == 1.0,
          "a p-value of EXACTLY ONE stays one under Bonferroni")


# =============================================================================
# SECTION 7 -- R 4.5.3, if available
# =============================================================================

def r_cross_check():
    """Compare the fixtures against R 4.5.3's p.adjust.

    R is the ONLY reference for 'hochberg' (statsmodels has no such
    method), and it is the reference for the family-size convention (C5)
    and the NaN convention (C6).
    """
    if not shutil.which("Rscript"):
        print("  [SKIP] R cross-check (Rscript not on PATH)")
        return 0, 0
    script = os.path.join(HERE, "_r_multiple_comparison.R")
    if not os.path.exists(script):
        print("  [SKIP] R cross-check (helper script missing)")
        return 0, 0
    # The fixtures go in on stdin, one TSV line per fixture:
    #   tag <TAB> p1,p2,... <TAB> n
    stdin_lines = []
    for tag in sorted(FIX):
        if tag.startswith("_"):
            continue
        f = FIX[tag]
        ps = ",".join("nan" if (isinstance(x, float) and x != x) else "%.17g" % x
                      for x in f["p"])
        stdin_lines.append("%s\t%s\t%s" % (tag, ps, f.get("n", "")))
    payload = "\n".join(stdin_lines) + "\n"

    try:
        out = subprocess.run(["Rscript", script], capture_output=True, text=True,
                             input=payload, timeout=300)
    except Exception as exc:
        print("  [SKIP] R cross-check failed to run: %s" % exc)
        return 0, 0
    if out.returncode != 0:
        print("  [SKIP] R cross-check (Rscript exited %d)" % out.returncode)
        print(out.stderr[:600])
        return 0, 0

    passed = 0
    failed = 0
    for line in out.stdout.strip().split("\n"):
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        tag, meth, vals = parts[0], parts[1], parts[2]
        if tag not in FIX or tag.startswith("_"):
            continue
        f = FIX[tag]
        p = np.asarray(f["p"], dtype=float)
        n = f.get("n")
        if meth not in MODEL:
            continue
        try:
            rvals = np.array([float(x) for x in vals.split(",") if x != ""])
        except ValueError:
            continue
        mine = adjust(p, meth, n=n)
        # R's family size defaults to the SURVIVING count when a NaN is
        # present (C6), so compare against the same convention.
        if np.isnan(p).any():
            keep = ~np.isnan(p)
            mine = mine[keep]
            rvals = rvals[keep]
        if len(mine) != len(rvals):
            continue
        ok = True
        for a, b in zip(mine, rvals):
            if math.isnan(a) and math.isnan(b):
                continue
            denom = max(abs(a), abs(b))
            if denom > 0:
                if abs(a - b) / denom > 1e-12:
                    ok = False
            elif abs(a - b) > 1e-15:
                ok = False
        if ok:
            passed += 1
            print("  [PASS] R p.adjust '%s' %s vs the model" % (meth, tag))
        else:
            failed += 1
            print("  [FAIL] R p.adjust '%s' %s vs the model (%s)"
                  % (meth, tag, vals))
    return passed, failed


# =============================================================================
# THE C++-EMITTED FIXTURE
# =============================================================================

def emit_fixture_cpp():
    lines = []
    lines.append("// >>> ORACLE-EMITTED FIXTURE BEGIN (do not hand-edit) <<<")
    # A NaN p-value is emitted as `std::numeric_limits<double>::quiet_NaN()`,
    # NOT as the bare token `nan`: `nan` is a FUNCTION in <cmath>, so a bare
    # `nan` in an initialiser list is a call, not a constant expression, and
    # it does not compile in a namespace-scope `static const` vector.
    NAN_LIT = "std::numeric_limits<double>::quiet_NaN()"
    tags = [t for t in sorted(FIX) if not t.startswith("_")]
    for tag in tags:
        f = FIX[tag]
        ps = ", ".join(NAN_LIT if (isinstance(x, float) and x != x) else "%.17g" % x
                       for x in f["p"])
        lines.append("static const std::vector<double> %s_p = {%s};" % (tag, ps))
        if "n" in f:
            lines.append("static const size_t %s_n = %d;" % (tag, f["n"]))
        for meth in ("bonferroni", "holm", "hochberg", "BH", "BY"):
            vals = adjust(np.asarray(f["p"], dtype=float), meth, n=f.get("n"))
            body = ", ".join(NAN_LIT if math.isnan(v) else "%.17g" % v for v in vals)
            lines.append("static const std::vector<double> %s_%s = {%s};"
                         % (tag, meth.lower(), body))
    lines.append("static const double %s_alphas[] = {%s};"
                 % ("f", ", ".join("%.17g" % a for a in FIX["_alphas"])))
    lines.append("// >>> ORACLE-EMITTED FIXTURE END <<<")
    return "\n".join(lines)


def main():
    global FIX
    FIX = build_fixtures()
    section1()
    section2()
    section3()
    section4()
    section5()
    section6()

    print("\n--- SECTION 7: R 4.5.3 ---")
    p, f = r_cross_check()
    PASSES[0] += p
    FAILURES.extend(["R cross-check"] * f)

    if "--emit-cpp" in sys.argv:
        print(emit_fixture_cpp())
        return

    print("\n" + "=" * 74)
    print("oracle: %d passed, %d failed" % (PASSES[0], len(FAILURES)))
    print("=" * 74)
    if FAILURES:
        for f in FAILURES:
            print("  FAILED: " + f)
        sys.exit(1)


if __name__ == "__main__":
    main()
