#!/usr/bin/env python3
"""
tests/time_series_diagnostics_mutate_oracle.py -- the mutation harness for
the time-series residual diagnostics ORACLE.

WHY THIS FILE EXISTS
====================

**A GREEN ORACLE PROVES ONLY THAT THE ORACLE AGREES WITH THE IMPLEMENTATION
YOU WROTE BESIDE IT.** It may be asserting things that are true of BOTH, and
a specification that cannot fail cannot certify anything.

This repo has been bitten by that exact assumption twice (the off-policy
evaluation session's 900-line numpy oracle printed "38 passed, 0 failed" on
its first run, and its draft header CLAIMED it had caught two defects in its
own first draft -- it had caught NEITHER, and the claim was deleted rather
than kept as flavour).

So the oracle's discriminating power is MEASURED, not narrated: this
harness breaks the oracle's model code in specific ways and REQUIRES that it
FAIL each time. A mutation that SURVIVES is a hole in the SPECIFICATION, not
in the C++ -- and the interesting output of this run is often "this check
cannot distinguish these two things", which is a specification for a better
check.

    /usr/bin/python3 tests/time_series_diagnostics_mutate_oracle.py

THE MUTATIONS
=============

  OM1  the acf denominator uses n-k instead of n (the UNBIASED estimator)
       -> C1. The whole module is on the BIASED acf, and the statsmodels
          `pacf` fork (C4) turns on exactly this difference.

  OM2  the acf does NOT centre the series
       -> C2. An uncentred acf is a completely different quantity.

  OM3  the acf's lag 0 is set to 0 instead of computed
       -> C3. The lag-0 entry must be 1.

  OM4  the pacf's Levinson-Durbin numerator drops the `phi_{k-1,j} r_{k-j}`
       term
       -> C4. The recursion's reflection coefficient.

  OM5  the pacf's Levinson-Durbin denominator drops the `phi_{k-1,j} r_j`
       term
       -> C4, the other half.

  OM6  the pacf's UPDATE step uses `phi_{k-1,k-j}` where it should use
       `phi_{k-1,k-j}` -- swapped, i.e. the update reads the wrong element
       -> C4. A symmetric-looking index swap that is invisible at lag 1.

  OM7  the pacf is built on the UNBIASED acf (statsmodels' convention)
       -> C4, the fork itself. This is the mutation that proves the suite
          pins WHICH of the two references it follows.

  OM8  the Ljung-Box statistic drops the (n+2) factor
       -> C5.

  OM9  the Ljung-Box statistic's divisor is (n-k+1) instead of (n-k)
       -> C5, an off-by-one in the divisor.

  OM10 the Box-Pierce statistic drops the n factor
       -> C6.

  OM11 the Box-Pierce statistic sums the acf rather than its square
       -> C6.

  OM12 the p-value is computed as `1 - cdf` instead of the survival
       function
       -> C7. **THIS IS THE MUTATION THAT MATTERS MOST.** It reproduces R's
          own behaviour, and the oracle must FAIL on it -- because a
          specification that accepts R's `1 - pchisq` cannot distinguish
          the module's tail-correct p-value from the reference's lost one.

  OM13 the degrees of freedom are `lag` and `model_df` is ignored
       -> C8.

  OM14 the degrees of freedom are `lag - model_df` but the p-value is
       taken at df = lag
       -> C8, the other half.

  OM15 a constant series throws instead of returning NaN
       -> C9.

  OM16 the acf's lag count is capped at n-1 instead of throwing
       -> C10. The references truncate; this module throws.

THE VERDICT CLASSES
===================

  CAUGHT    the mutated oracle FAILED a check -- the check has teeth.
  SURVIVED  the mutated oracle still passed -- a HOLE IN THE SPECIFICATION.
  BROKEN    the mutation did not apply, or the harness itself failed. **A
            BUILD VERDICT IS NOT A COVERAGE VERDICT**, and it is never
            reported as one.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.join(HERE, "time_series_diagnostics_oracle.py")
PYTHON = "/usr/bin/python3"

# (id, anchor, replacement, description)
MUTATIONS = [
    ("OM1",
     "out[k] = float((xd[: n - k] * xd[k:]).sum()) / denom",
     "out[k] = float((xd[: n - k] * xd[k:]).sum()) / (denom * n / float(n - k))",
     "the acf denominator is the unbiased (n-k) scaling"),
    ("OM2",
     "    xd = x - x.mean()",
     "    xd = x + 0.0",
     "the acf does not centre the series"),
    ("OM3",
     "            out[k] = float((xd[: n - k] * xd[k:]).sum()) / denom",
     "            out[k] = 0.0 if k == 0 else float((xd[: n - k] * xd[k:]).sum()) / denom",
     "the acf's lag 0 is set to 0 instead of computed"),
    ("OM4",
     "        num = r[k] - sum(phi[k - 1, j] * r[k - j] for j in range(1, k))",
     "        num = r[k]",
     "the pacf recursion drops the phi_{k-1,j} r_{k-j} term"),
    ("OM5",
     "        den = 1.0 - sum(phi[k - 1, j] * r[j] for j in range(1, k))",
     "        den = 1.0",
     "the pacf recursion drops the phi_{k-1,j} r_j term"),
    ("OM6",
     "            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]",
     "            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, j]",
     "the pacf update reads phi_{k-1,j} where it should read phi_{k-1,k-j}"),
    ("OM7",
     "def pacf_biased(x, max_lag):\n"
     "    \"\"\"C4: DL on the BIASED acf (R's convention).\"\"\"\n"
     "    return dl_pacf_from_acf(acf_biased(x, max_lag), max_lag)",
     "def pacf_biased(x, max_lag):\n"
     "    \"\"\"C4: DL on the BIASED acf (R's convention).\"\"\"\n"
     "    r = acf_biased(x, max_lag)\n"
     "    n = len(x)\n"
     "    r = np.array([r[k] * n / float(n - k) if k else 1.0 for k in range(len(r))])\n"
     "    return dl_pacf_from_acf(r, max_lag)",
     "the pacf is built on the UNBIASED acf (statsmodels' convention)"),
    ("OM8",
     "def ljung_box_stat(x, lag):\n"
     "    \"\"\"C5: n(n+2) * sum r_k^2 / (n-k) on the BIASED acf.\"\"\"\n"
     "    x = np.asarray(x, dtype=float)\n"
     "    n = len(x)\n"
     "    r = acf_biased(x, lag)\n"
     "    s = 0.0\n"
     "    for k in range(1, lag + 1):\n"
     "        s += r[k] * r[k] / float(n - k)\n"
     "    return n * (n + 2.0) * s",
     "def ljung_box_stat(x, lag):\n"
     "    \"\"\"C5: n(n+2) * sum r_k^2 / (n-k) on the BIASED acf.\"\"\"\n"
     "    x = np.asarray(x, dtype=float)\n"
     "    n = len(x)\n"
     "    r = acf_biased(x, lag)\n"
     "    s = 0.0\n"
     "    for k in range(1, lag + 1):\n"
     "        s += r[k] * r[k] / float(n - k)\n"
     "    return n * s",
     "the Ljung-Box statistic drops the (n+2) factor"),
    ("OM9",
     "def ljung_box_stat(x, lag):\n"
     "    \"\"\"C5: n(n+2) * sum r_k^2 / (n-k) on the BIASED acf.\"\"\"\n"
     "    x = np.asarray(x, dtype=float)\n"
     "    n = len(x)\n"
     "    r = acf_biased(x, lag)\n"
     "    s = 0.0\n"
     "    for k in range(1, lag + 1):\n"
     "        s += r[k] * r[k] / float(n - k)\n"
     "    return n * (n + 2.0) * s",
     "def ljung_box_stat(x, lag):\n"
     "    \"\"\"C5: n(n+2) * sum r_k^2 / (n-k) on the BIASED acf.\"\"\"\n"
     "    x = np.asarray(x, dtype=float)\n"
     "    n = len(x)\n"
     "    r = acf_biased(x, lag)\n"
     "    s = 0.0\n"
     "    for k in range(1, lag + 1):\n"
     "        s += r[k] * r[k] / float(n - k + 1)\n"
     "    return n * (n + 2.0) * s",
     "the Ljung-Box divisor is (n-k+1) instead of (n-k)"),
    ("OM10",
     "def box_pierce_stat(x, lag):\n"
     "    \"\"\"C6: n * sum r_k^2 on the BIASED acf.\"\"\"\n"
     "    x = np.asarray(x, dtype=float)\n"
     "    n = len(x)\n"
     "    r = acf_biased(x, lag)\n"
     "    s = 0.0\n"
     "    for k in range(1, lag + 1):\n"
     "        s += r[k] * r[k]\n"
     "    return n * s",
     "def box_pierce_stat(x, lag):\n"
     "    \"\"\"C6: n * sum r_k^2 on the BIASED acf.\"\"\"\n"
     "    x = np.asarray(x, dtype=float)\n"
     "    n = len(x)\n"
     "    r = acf_biased(x, lag)\n"
     "    s = 0.0\n"
     "    for k in range(1, lag + 1):\n"
     "        s += r[k] * r[k]\n"
     "    return s",
     "the Box-Pierce statistic drops the n factor"),
    ("OM11",
     "def box_pierce_stat(x, lag):\n"
     "    \"\"\"C6: n * sum r_k^2 on the BIASED acf.\"\"\"\n"
     "    x = np.asarray(x, dtype=float)\n"
     "    n = len(x)\n"
     "    r = acf_biased(x, lag)\n"
     "    s = 0.0\n"
     "    for k in range(1, lag + 1):\n"
     "        s += r[k] * r[k]\n"
     "    return n * s",
     "def box_pierce_stat(x, lag):\n"
     "    \"\"\"C6: n * sum r_k^2 on the BIASED acf.\"\"\"\n"
     "    x = np.asarray(x, dtype=float)\n"
     "    n = len(x)\n"
     "    r = acf_biased(x, lag)\n"
     "    s = 0.0\n"
     "    for k in range(1, lag + 1):\n"
     "        s += r[k]\n"
     "    return n * s",
     "the Box-Pierce statistic sums the acf rather than its square"),
    ("OM12",
     "    return float(stats.chi2.sf(stat, df))",
     "    return float(1.0 - stats.chi2.cdf(stat, df))",
     "the p-value is computed as 1 - cdf instead of the survival function"),
    ("OM13",
     "    df = lag - model_df\n    if df <= 0:",
     "    df = lag\n    if df <= 0:",
     "the degrees of freedom ignore model_df"),
    ("OM14",
     "    df = lag - model_df\n    if df <= 0:",
     "    df = lag - model_df + 1\n    if df <= 0:",
     "the p-value is taken at df = lag - model_df + 1"),
    ("OM15",
     "        if denom == 0.0:\n            out[k] = np.nan",
     "        if denom == 0.0:\n            raise ValueError('constant series')",
     "a constant series throws instead of returning NaN"),
    ("OM16",
     "    if max_lag >= n:\n"
     "        raise ValueError(\"the lag must be smaller than the number of \"\n"
     "                         \"observations\")",
     "    if max_lag >= n:\n"
     "        max_lag = n - 1",
     "the acf truncates the lag instead of the caller being checked"),
]


def run_oracle(path):
    """Run the oracle at `path`; return (returncode, stdout)."""
    proc = subprocess.run([PYTHON, path], capture_output=True, text=True,
                          timeout=900)
    return proc.returncode, proc.stdout


def main():
    print("THE ORACLE MUTATION HARNESS")
    print("=" * 70)
    print("Proving the oracle can FAIL -- a green oracle that cannot fail")
    print("certifies nothing.")
    print("")

    # The PRISTINE oracle must pass, or every verdict below is meaningless.
    rc, out = run_oracle(ORACLE)
    if rc != 0:
        print("the PRISTINE oracle FAILED (exit=%d) -- fix that first" % rc)
        print(out[-3000:])
        return 1
    m = re.search(r"PASSED: (\d+) checks", out)
    baseline = int(m.group(1)) if m else 0
    print("the pristine oracle passes: %d checks" % baseline)
    print("")

    caught = 0
    survived = 0
    broken = 0
    survivors = []

    with tempfile.TemporaryDirectory() as tmp:
        # **THE R HELPER MUST BE COPIED ALONGSIDE THE MUTATED ORACLE.**
        # The oracle resolves its R script relative to its OWN directory, so a
        # mutated copy in a temp dir without the script makes the R
        # cross-check exit non-zero -- and the harness would then score
        # EVERY mutation "CAUGHT" for the WRONG REASON, with zero [FAIL]
        # lines. **THAT IS A HARNESS THAT LIES**, and it is the exact failure
        # mode this repo has already paid for in the C++ harnesses (a
        # "CAUGHT (compile error)" verdict that was really a double-linked
        # object). So the script is copied, and the verdict additionally
        # REQUIRES that the mutated run reported at least one [FAIL] check.
        r_helper = os.path.join(HERE, "_r_time_series_diagnostics.R")
        shutil.copy2(r_helper, os.path.join(tmp, "_r_time_series_diagnostics.R"))

        for mid, anchor, repl, desc in MUTATIONS:
            src = open(ORACLE).read()
            count = src.count(anchor)
            if count != 1:
                print("%-5s BROKEN  the anchor occurs %d times (need exactly 1)"
                      % (mid, count))
                broken += 1
                continue
            mutated = src.replace(anchor, repl)
            if mutated == src:
                print("%-5s BROKEN  the edit did not apply" % mid)
                broken += 1
                continue
            path = os.path.join(tmp, "mutated_oracle.py")
            with open(path, "w") as f:
                f.write(mutated)
            rc, out = run_oracle(path)
            nfail = out.count("[FAIL]")
            if rc == 0:
                print("%-5s SURVIVED  %s" % (mid, desc))
                print("        -- a HOLE IN THE SPECIFICATION, not in the C++")
                survived += 1
                survivors.append((mid, desc))
            elif nfail == 0:
                # A non-zero exit with NO failing check is a CRASH, not a
                # verdict. The mutation broke the oracle's mechanics rather
                # than being caught by a check.
                print("%-5s BROKEN  the mutated oracle CRASHED (%d failing "
                      "checks, exit=%d)" % (mid, nfail, rc))
                print("        -- a crash is not a verdict")
                broken += 1
            else:
                caught += 1
                print("%-5s CAUGHT   %s  (%d failing checks)"
                      % (mid, desc, nfail))

    print("")
    print("=" * 70)
    print("FINAL: %d caught / %d survived / %d broken" % (caught, survived, broken))
    if survivors:
        print("")
        print("A SURVIVOR IS A SPECIFICATION FOR A BETTER CHECK, NOT A NUDGE TO")
        print("DROP THE MUTATION.")
        for mid, desc in survivors:
            print("  %s: %s" % (mid, desc))
        return 1
    if broken:
        print("")
        print("A BROKEN MUTATION IS A HARNESS DEFECT, NOT A VERDICT.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
