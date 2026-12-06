#!/usr/bin/env python3
"""
tests/multiple_comparison_mutate_oracle.py -- prove that the SPECIFICATION has
teeth, before any C++ is written against it.

WHY THIS FILE EXISTS
====================

A GREEN ORACLE ON ITS FIRST RUN PROVES NOTHING ABOUT ITS OWN SENSITIVITY.
tests/multiple_comparison_oracle.py printed "148 passed, 0 failed" on its
first successful execution. That is a statement about the oracle agreeing
with ITSELF (and with R 4.5.3 and statsmodels 0.15.0), not about the oracle
being able to tell a right implementation from a wrong one.

**THE COROLLARY THAT BIT THIS REPO TWICE ALREADY: the interesting question
is not "does the oracle fail when I break it" but "WHAT WOULD IT NOT
NOTICE".** So the mutations below are not random -- each one breaks the
oracle in a way that a plausible IMPLEMENTATION might also break, and the
harness requires that the oracle notice.

HOW IT WORKS
============

Each mutation is a source-level edit to a COPY of the oracle that breaks the
specification in one specific way. The mutated oracle is then run and MUST
FAIL. A mutation that survives is not a pass -- it is a hole in the
specification, and the harness reports it as such.

THE MUTATIONS, AND THE DECISION EACH ONE TARGETS
==================================================

  OM1  the Holm multiplier is (n - k) -> (n - k + 1)
       -> C1. The Holm multiplier is (n+1-j) with j the 1-based rank, so the
          0-based rank k carries (n - k). An off-by-one here changes every
          Holm and Hochberg answer, and it is the kind of slip that a
          hand-written implementation makes.

  OM2  the Benjamini-Hochberg multiplier is n/(k+1) -> n/(k+2)
       -> C1. The BH multiplier is n/j with j the 1-based rank.

  OM3  the Benjamini-Yekutieli harmonic constant is dropped
       -> C1. BY is BH scaled by c(n) = sum 1/i; dropping the constant
          makes BY identical to BH, which is a WRONG (anti-conservative)
          answer.

  OM4  the BY harmonic constant runs over the OBSERVED count instead of
       the FULL family size
       -> C5. **THE MOST IMPORTANT ONE.** The family size n may exceed the
          number of observed p-values (the "tested 10000 features, report
          the top 10" screening case), and the BY constant is c(n) over the
          FULL family. Using c(observed) is the mistake a naive
          implementation makes, and it is INVISIBLE on every fixture whose
          family size equals its observed count.

  OM5  the NaN p-value is NOT dropped, and the family size counts it
       -> C6. A NaN p-value is an UNDEFINED test; R drops it, and the
          family size then counts only the SURVIVING p-values.

  OM6  the NaN p-value is dropped but the family size still counts it
       -> C6, the other half. Dropping the value and keeping the count is
          a DIFFERENT answer from dropping both, and it is exactly what
          "n = length(p) evaluated eagerly" produces.

  OM7  the step-up takes the FIRST passing rank instead of the LAST
       -> C3. **THE SECOND MOST IMPORTANT ONE.** On the BH tie fixture
          [0.001, 0.03, 0.03, 0.9] the ranks satisfying their OWN
          threshold are 1 and 3, and the step-up must take the LAST one and
          reject THREE hypotheses. Taking the first gives ONE rejection --
          and a suite that only checks "the BH answer matches R" would
          catch it, so this mutation also guards the R cross-check
          itself.

  OM8  the Hochberg threshold is the RECIPROCAL ARRANGEMENT
       -> C2. **THE FINDING OF THE SESSION.** Hochberg's step-up uses
          alpha/(m-k+1), NOT (m-k+1)*alpha/m. The wrong one is not
          FWER-valid -- its global-null FWER is 8x alpha at m=10 -- and
          the oracle's Monte-Carlo section is the ONLY thing that can see
          it, because the two references agree with each other.

  OM9  the adjusted p-value is not clipped to [0, 1]
       -> C1. Every formula is min(1, ...), and the clip is what makes an
          adjusted p-value a probability again.

  OM10 the family size is IGNORED (always the observed count)
       -> C5, the other direction: the n=1000 screening fixture is the
          only one that sees it.

  OM11 the Hochberg adjusted p-value uses the Holm direction (a running
       MAXIMUM instead of a running MINIMUM)
       -> C1, and the oracle's own literal-threshold section compares the
          two forms, so a swap is caught by the consistency check.

  OM12 the tie-group equality is broken by using the rank's own
       multiplier instead of the group's extremum
       -> C4. A tie group must be rejected as a UNIT, so every member
          carries the SAME adjusted p-value.

EXIT CODE
=========

  0  every mutation was caught
  1  at least one mutation survived (a hole in the SPECIFICATION)
  2  the harness itself is broken
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.join(HERE, "multiple_comparison_oracle.py")
PYTHON = "/usr/bin/python3"

# (id, description, search string, replacement string, expectation)
#
# The search string must occur EXACTLY ONCE in the oracle; the harness
# asserts that before editing, because an anchor that matches twice would
# make the edit a coin flip -- and a coin flip is not a verdict.
MUTATIONS = [
    (
        "OM1",
        "the Holm multiplier is (n - k) -> (n - k + 1)",
        "        run = max(run, (n - k) * ps[k])          # (n+1-j) with j = k+1\n",
        "        run = max(run, (n - k + 1) * ps[k])      # (n+1-j) with j = k+1\n",
        "caught",
    ),
    (
        "OM2",
        "the Benjamini-Hochberg multiplier is n/(k+1) -> n/(k+2)",
        "        run = min(run, (n / (k + 1)) * ps[k])\n",
        "        run = min(run, (n / (k + 2)) * ps[k])\n",
        "caught",
    ),
    (
        "OM3",
        "the Benjamini-Yekutieli harmonic constant is dropped",
        "        run = min(run, c_harmonic(n) * (n / (k + 1)) * ps[k])\n",
        "        run = min(run, (n / (k + 1)) * ps[k])\n",
        "caught",
    ),
    (
        "OM4",
        "the BY harmonic constant runs over the OBSERVED count, not the full family size",
        "        run = min(run, c_harmonic(n) * (n / (k + 1)) * ps[k])\n",
        "        run = min(run, c_harmonic(m) * (n / (k + 1)) * ps[k])\n",
        "caught",
    ),
    (
        "OM5",
        "a NaN p-value is NOT dropped",
        "    keep = ~np.isnan(p)\n    surv = p[keep]\n",
        "    keep = np.ones(len(p), dtype=bool)\n    surv = p[keep]\n",
        "caught",
    ),
    (
        "OM6",
        "a NaN p-value is dropped but the family size still counts it",
        "    if n is None:\n        n = len(surv)\n",
        "    if n is None:\n        n = len(p)\n",
        "caught",
    ),
    (
        "OM7",
        "the step-up takes the FIRST passing rank instead of the LAST",
        "    for k in range(m):\n"
        "        if ps[k] <= (k + 1) * alpha / n:\n"
        "            kstar = k + 1\n"
        "    if kstar:\n"
        "        rej[idx[:kstar]] = True\n"
        "    return rej\n"
        "\n"
        "\n"
        "def reject_by(p, alpha, n=None):\n",
        "    for k in range(m):\n"
        "        if ps[k] <= (k + 1) * alpha / n:\n"
        "            kstar = k + 1\n"
        "            break\n"
        "    if kstar:\n"
        "        rej[idx[:kstar]] = True\n"
        "    return rej\n"
        "\n"
        "\n"
        "def reject_by(p, alpha, n=None):\n",
        "caught",
    ),
    (
        "OM8",
        "the Hochberg threshold is the RECIPROCAL ARRANGEMENT (m-k+1)*alpha/m",
        "        if ps[k] <= alpha / (n - k):\n            last = k + 1\n",
        "        if ps[k] <= (n - k) * alpha / n:\n            last = k + 1\n",
        "caught",
    ),
    (
        "OM9",
        "the adjusted p-value is not clipped to [0, 1]",
        "    out = np.zeros(m)\n"
        "    run = 0.0\n"
        "    for k in range(m):\n"
        "        run = max(run, (n - k) * ps[k])          # (n+1-j) with j = k+1\n"
        "        out[k] = min(1.0, run)\n",
        "    out = np.zeros(m)\n"
        "    run = 0.0\n"
        "    for k in range(m):\n"
        "        run = max(run, (n - k) * ps[k])          # (n+1-j) with j = k+1\n"
        "        out[k] = run\n",
        "caught",
    ),
    (
        "OM10",
        "the family size is IGNORED (always the observed count)",
        "def adj_bonferroni(p, n=None):\n"
        "    p = np.asarray(p, dtype=float)\n"
        "    m = len(p)\n"
        "    n = m if n is None else n\n"
        "    return np.minimum(1.0, n * p)\n",
        "def adj_bonferroni(p, n=None):\n"
        "    p = np.asarray(p, dtype=float)\n"
        "    m = len(p)\n"
        "    n = m if n is None else n\n"
        "    return np.minimum(1.0, m * p)\n",
        "caught",
    ),
    (
        "OM11",
        "the Hochberg adjusted p-value uses a running MAXIMUM instead of a running MINIMUM",
        "    out = np.zeros(m)\n"
        "    run = float(\"inf\")\n"
        "    for k in range(m - 1, -1, -1):\n"
        "        run = min(run, (n - k) * ps[k])\n"
        "        out[k] = min(1.0, run)\n",
        "    out = np.zeros(m)\n"
        "    run = float(\"-inf\")\n"
        "    for k in range(m - 1, -1, -1):\n"
        "        run = max(run, (n - k) * ps[k])\n"
        "        out[k] = min(1.0, run)\n",
        "caught",
    ),
    (
        "OM12",
        "the tie-group equality is broken by using the rank's OWN multiplier",
        "    for k in range(m):\n"
        "        run = max(run, (n - k) * ps[k])          # (n+1-j) with j = k+1\n"
        "        out[k] = min(1.0, run)\n",
        "    for k in range(m):\n"
        "        run = max(run, (n - k) * ps[k])          # (n+1-j) with j = k+1\n"
        "        out[k] = min(1.0, (n - k) * ps[k])\n",
        "caught",
    ),
]


def run_oracle(path):
    """Run an oracle copy. Returns (exit_code, stdout)."""
    proc = subprocess.run(
        [PYTHON, path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        timeout=1800,
    )
    return proc.returncode, proc.stdout


def main():
    if not os.path.exists(PYTHON):
        print("MUT-HARNESS-BROKEN: %s not found" % PYTHON)
        return 2

    with open(ORACLE, "r") as fh:
        pristine = fh.read()

    tmpdir = tempfile.mkdtemp(prefix="mc_oracle_mut_")
    try:
        base_path = os.path.join(tmpdir, "pristine.py")
        with open(base_path, "w") as fh:
            fh.write(pristine)
        rc, out = run_oracle(base_path)
        if rc != 0:
            print("MUT-HARNESS-BROKEN: the PRISTINE oracle does not pass (exit=%d)" % rc)
            print(out[-4000:])
            return 2
        print("pristine oracle: PASS")

        caught = []
        survived = []
        broken = []

        for mid, desc, search, repl, expectation in MUTATIONS:
            # THE ANCHOR MUST BE UNIQUE. An anchor that occurs twice would
            # make the edit a coin flip, and a coin flip is not a verdict.
            count = pristine.count(search)
            if count != 1:
                print("%-4s MUT-HARNESS-BROKEN: anchor occurs %d times (must be 1)"
                      % (mid, count))
                broken.append(mid)
                continue

            mutated = pristine.replace(search, repl)

            # CHECKSUM THE SOURCE BEFORE AND AFTER THE EDIT. A mutation that
            # did not apply is a harness defect, not a verdict.
            if mutated == pristine:
                print("%-4s MUT-HARNESS-BROKEN: the mutation did not change the source"
                      % mid)
                broken.append(mid)
                continue

            path = os.path.join(tmpdir, "%s.py" % mid)
            with open(path, "w") as fh:
                fh.write(mutated)

            try:
                rc, out = run_oracle(path)
            except subprocess.TimeoutExpired:
                print("%-4s MUT-BROKEN: the mutated oracle TIMED OUT" % mid)
                broken.append(mid)
                continue

            if rc == 0:
                # The mutation SURVIVED. This is a hole in the SPECIFICATION,
                # and it is reported as such -- never as a pass.
                print("%-4s SURVIVED  %s" % (mid, desc))
                survived.append(mid)
                continue

            m = re.search(r"oracle: (\d+) passed, (\d+) failed", out)
            n_fail = int(m.group(2)) if m else 0
            if n_fail == 0:
                # It exited non-zero but reported no failures -- that is a
                # crash, not a verdict.
                print("%-4s MUT-BROKEN: exited %d but reported 0 failures" % (mid, rc))
                broken.append(mid)
                continue

            first = ""
            for line in out.splitlines():
                if "[FAIL]" in line:
                    first = line.strip()[:160]
                    break
            print("%-4s CAUGHT   %s   [%d failures]" % (mid, desc, n_fail))
            if first:
                print("         first failure: %s" % first)
            caught.append(mid)

        print("")
        print("mutations: %d total, %d CAUGHT, %d SURVIVED, %d MUT-BROKEN"
              % (len(MUTATIONS), len(caught), len(survived), len(broken)))
        if survived:
            print("SURVIVORS ARE HOLES IN THE SPECIFICATION:")
            for mid in survived:
                print("  %s" % mid)
        if broken:
            print("HARNESS DEFECTS (not verdicts):")
            for mid in broken:
                print("  %s" % mid)
        return 1 if (survived or broken) else 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
