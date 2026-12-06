#!/usr/bin/env bash
# =============================================================================
# tests/mutate_time_series_diagnostics.sh -- mutation harness for the
# time-series residual diagnostics: utils/time_series_diagnostics.{h,cpp}.
#
# WHY THIS FILE EXISTS
# =============================================================================
#
# A suite is, by construction, unable to report a coverage gap: it can only
# report what it asserts. This harness breaks the implementation in specific
# ways and requires that the suite FAIL each time. It is the only thing in
# this repo that can find "the suite is green and the behaviour is wrong".
#
# The specifications are the oracle (tests/time_series_diagnostics_oracle.py,
# float64 numpy, measured against R 4.5.3 and statsmodels 0.15.0) and the
# conventions C1-C11 in the header.
#
# =============================================================================
# THE MUTATIONS, AND WHAT EACH ONE IS FOR
# =============================================================================
#
#   M1  the acf's denominator is scaled by n/(n-k) (the UNBIASED estimator)
#       -> C1. The whole module is on the BIASED acf, and the statsmodels
#          `pacf` fork (C4) turns on exactly this difference.
#
#   M2  the acf does NOT centre the series
#       -> C2. An uncentred acf is a completely different quantity.
#
#   M3  the acf's lag-0 entry is set to 0 instead of computed
#       -> C3. The lag-0 entry must be 1.
#
#   M4  the acf's lag-0 entry is set to 0.999 instead of computed
#       -> C3, the OTHER direction. **A "CLOSE ENOUGH" VALUE IS NOT A
#          VALUE.** The module's lag 0 is EXACTLY 1.0, and a mutation that
#          moves it by a thousandth must be caught, not merely one that
#          zeroes it.
#
#   M5  the Levinson-Durbin numerator drops the `phi_{k-1,j} r_{k-j}` term
#       -> C4. The recursion's reflection coefficient.
#
#   M6  the Levinson-Durbin denominator drops the `phi_{k-1,j} r_j` term
#       -> C4, the other half.
#
#   M7  the Levinson-Durbin UPDATE reads `phi_{k-1,j}` where it should read
#       `phi_{k-1,k-j}`
#       -> C4. A symmetric-looking index swap that is INVISIBLE at lag 1.
#
#   M8  the Levinson-Durbin recursion runs on the UNBIASED acf (statsmodels'
#       convention)
#       -> C4, the fork itself. This is the mutation that proves the suite
#          pins WHICH of the two references it follows.
#
#   M9  the Ljung-Box statistic drops the (n+2) factor
#       -> C5.
#
#   M10 the Ljung-Box statistic's divisor is (n-k+1) instead of (n-k)
#       -> C5, an off-by-one in the divisor.
#
#   M11 the Box-Pierce statistic drops the n factor
#       -> C6.
#
#   M12 the Box-Pierce statistic sums the acf rather than its square
#       -> C6.
#
#   M13 the p-value is computed as `1 - cdf` instead of the survival function
#       -> C7. **THE MOST IMPORTANT MUTATION IN THIS HARNESS.** It
#          reproduces R's OWN behaviour -- the form that cancels to exactly
#          0 in the tail -- and the suite must FAIL on it. A specification
#          that accepts `1 - cdf` cannot distinguish the module's
#          tail-correct p-value from the reference's lost one.
#
#   M14 the degrees of freedom ignore model_df
#       -> C8.
#
#   M15 the degrees of freedom are `lag - model_df + 1`
#       -> C8, the other direction.
#
#   M16 a non-positive df yields a p-value of 0 instead of NaN
#       -> C8. R's `Box.test` does exactly this (`p = 0` at df == 0), and it
#          is nonsense: a chi-square with zero degrees of freedom is not a
#          distribution.
#
#   M17 a constant series throws instead of returning NaN
#       -> C9.
#
#   M18 the constant series's pacf lags beyond 0 are 0 instead of NaN
#       -> C9. **THIS IS statsmodels' ANSWER**, and the module follows R's
#          NaN. The mutation proves the suite pins R.
#
#   M19 the lag guard is REMOVED (the lag is truncated instead of rejected)
#       -> C10. The references truncate; this module rejects.
#
#   M20 the "at least two observations" guard is REMOVED
#       -> C10.
#
#   M21 the "a single column" guard is REMOVED
#       -> the shape guard.
#
#   M22 the "at least one row" guard is REMOVED
#       -> the empty-series guard.
#
# =============================================================================
# THE HARNESS'S OWN GUARDS, EACH ONE PAID FOR BY A REAL DEFECT IN THIS REPO
# =============================================================================
#
#   1. `restore()` must NEVER delete its backup. It is called once PER
#      MUTATION to reset the tree, so the first call destroys the snapshot
#      and every later restore is a silent no-op -- and the tree ends up
#      holding whatever mutant ran last.
#   2. The link set comes from `make print-lib-objs`, NEVER from a regex
#      over the Makefile. A regex that fails to match yields an EMPTY link
#      set, and every mutation then scores MUT-BROKEN -- one defect
#      reported as N mutation verdicts, certifying a suite that catches
#      nothing. The object count is ASSERTED before any verdict is issued.
#   3. The mutated TU is compiled SEPARATELY and swapped into the link
#      set. Linking the mutated object AND the library's copy would
#      double-define every symbol and report every mutation "CAUGHT" for
#      the wrong reason.
#   4. `MUT-BROKEN` means "the build failed". It is a separate class and
#      it is never reported as a coverage verdict.
#   5. `MUT-CRASH` means the binary died. That is a THIRD class: it says
#      nothing about whether the suite covers the behaviour.
#   6. A mutation that does not change the source's checksum is a
#      HARNESS DEFECT (MUT-NOOP), not a verdict.
#   7. An anchor that occurs more than once is REFUSED (MUT-ANCHOR): the
#      edit is a coin flip, not a verdict.
#
# =============================================================================

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO}"

SRC="include/nn/utils/time_series_diagnostics.cpp"
HDR="include/nn/utils/time_series_diagnostics.h"
TEST_SRC="tests/test_time_series_diagnostics.cpp"
SUITE_NAME="test_time_series_diagnostics"
MUT_BUILD="build/mutation"

STRICT=0
VERIFY_ONLY=0
POST_VERIFY=0
for arg in "$@"; do
    case "$arg" in
        --strict) STRICT=1 ;;
        --verify-only) VERIFY_ONLY=1 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

if [ ! -f "${SRC}" ]; then
    echo "HARNESS DEFECT: ${SRC} does not exist." >&2
    exit 99
fi

# -----------------------------------------------------------------------------
# The backup. restore() NEVER deletes it; cleanup does, on EXIT.
# -----------------------------------------------------------------------------
BAK="$(mktemp)"
cp "${SRC}" "${BAK}"
SCRATCH="$(mktemp -d)"
MUT_DIR="${SCRATCH}/muts"
mkdir -p "${MUT_DIR}" "${MUT_BUILD}"

restore() {
    # ATOMIC: cp to a temp then mv, so a concurrent reader never sees a
    # half-written source.
    cp "${BAK}" "${SRC}.tmp" 2>/dev/null && mv -f "${SRC}.tmp" "${SRC}"
}

cleanup() {
    local rc=$?
    restore
    rm -f "${BAK}"
    if [ "${VERIFY_ONLY}" -eq 0 ] && [ "${POST_VERIFY}" -eq 1 ]; then
        # THE POST-HARNESS REBUILD-AND-VERIFY DEFENCE. It rebuilds ONLY the
        # one test binary, out of the RESTORED source, and runs it. It never
        # invokes `make tests`.
        rm -f "${MUT_BUILD}/time_series_diagnostics.o" \
              "${MUT_BUILD}/${SUITE_NAME}"
        if build_suite; then
            if "${MUT_BUILD}/${SUITE_NAME}" >/dev/null 2>&1; then
                echo ""
                echo "POST-HARNESS: tree restored, rebuilt, and GREEN."
            else
                echo "" >&2
                echo "POST-HARNESS FAILURE: the restored tree does not pass. STOP." >&2
                rc=1
            fi
        else
            echo "" >&2
            echo "POST-HARNESS FAILURE: the restored tree does not BUILD. STOP." >&2
            rc=1
        fi
    fi
    rm -rf "${MUT_BUILD}" "${SCRATCH}"
    exit $rc
}
trap cleanup EXIT INT TERM

checksum() { md5sum "$1" | cut -d' ' -f1; }

# -----------------------------------------------------------------------------
# The link set, from make itself, with a count assertion.
# -----------------------------------------------------------------------------
mapfile -t ALL_OBJS < <(make print-lib-objs 2>/dev/null)
if [ "${#ALL_OBJS[@]}" -lt 10 ]; then
    echo "HARNESS DEFECT: the link set has only ${#ALL_OBJS[@]} objects (need >= 10)." >&2
    echo "REFUSING TO RUN -- every verdict below would be false." >&2
    exit 99
fi
LIB_LINK=""
for o in "${ALL_OBJS[@]}"; do
    case "$o" in
        */utils/time_series_diagnostics.o|*/${SUITE_NAME}.o) ;;
        *) LIB_LINK="${LIB_LINK} $o" ;;
    esac
done
LIB_COUNT=$(echo "${LIB_LINK}" | wc -w)
if [ "${LIB_COUNT}" -lt 10 ]; then
    echo "HARNESS DEFECT: the link set collapsed to ${LIB_COUNT} objects." >&2
    exit 99
fi
echo "link set: ${LIB_COUNT} objects (the mutated TU is compiled separately and linked in)"

CXXFLAGS_LOCAL="-std=c++17 -O2 -Wall -Wextra -march=native -Iinclude"

build_suite() {
    rm -f "${MUT_BUILD}/time_series_diagnostics.o" "${MUT_BUILD}/${SUITE_NAME}"
    g++ ${CXXFLAGS_LOCAL} -c "${SRC}" -o "${MUT_BUILD}/time_series_diagnostics.o" \
        2> "${MUT_BUILD}/compile.log" || return 1
    g++ ${CXXFLAGS_LOCAL} -c "${TEST_SRC}" -o "${MUT_BUILD}/${SUITE_NAME}.o" \
        2>> "${MUT_BUILD}/compile.log" || return 1
    g++ "${MUT_BUILD}/${SUITE_NAME}.o" "${MUT_BUILD}/time_series_diagnostics.o" ${LIB_LINK} \
        -o "${MUT_BUILD}/${SUITE_NAME}" 2>> "${MUT_BUILD}/compile.log" || return 1
    return 0
}

# -----------------------------------------------------------------------------
# The mutation spec, and the splitter that turns it into one OLD file and one
# NEW file per mutation.
#
#   @@MUTATION <id>
#   @@DESCRIPTION <one line>
#   @@EXPECTATION caught
#   @@OLD
#   ...the exact block in the source...
#   @@NEW
#   ...the exact replacement...
# -----------------------------------------------------------------------------
read -r -d '' MUT_SPEC <<'MUTSPEC'
@@MUTATION M1
@@DESCRIPTION the acf denominator is scaled by n/(n-k) (the unbiased estimator)
@@EXPECTATION caught
@@OLD
        double num = 0.0;
        for (size_t t = 0; t + k < n; ++t) {
            num += c[t] * c[t + k];
        }
        acf[k] = num / denom;
@@NEW
        double num = 0.0;
        for (size_t t = 0; t + k < n; ++t) {
            num += c[t] * c[t + k];
        }
        acf[k] = num / (denom * static_cast<double>(n) /
                        static_cast<double>(n - k));
@@MUTATION M2
@@DESCRIPTION the acf does not centre the series
@@EXPECTATION caught
@@OLD
    for (size_t i = 0; i < n; ++i) {
        c[i] = series[i][0] - mean;
    }
@@NEW
    for (size_t i = 0; i < n; ++i) {
        c[i] = series[i][0];
    }
@@MUTATION M3
@@DESCRIPTION the acf's lag-0 entry is set to 0
@@EXPECTATION caught
@@OLD
        acf[k] = num / denom;
@@NEW
        acf[k] = (k == 0) ? 0.0 : num / denom;
@@MUTATION M4
@@DESCRIPTION the acf's lag-0 entry is set to 0.999 instead of computed
@@EXPECTATION caught
@@OLD
        acf[k] = num / denom;
@@NEW
        acf[k] = (k == 0) ? 0.999 : num / denom;
@@MUTATION M5
@@DESCRIPTION the Levinson-Durbin numerator drops the phi r term
@@EXPECTATION caught
@@OLD
        double num = r[k];
        for (size_t j = 1; j < k; ++j) {
            num -= phi[k - 1][j] * r[k - j];
        }
@@NEW
        double num = r[k];
@@MUTATION M6
@@DESCRIPTION the Levinson-Durbin denominator drops the phi r term
@@EXPECTATION caught
@@OLD
        double den = 1.0;
        for (size_t j = 1; j < k; ++j) {
            den -= phi[k - 1][j] * r[j];
        }
@@NEW
        double den = 1.0;
@@MUTATION M7
@@DESCRIPTION the Levinson-Durbin update reads phi_{k-1,j} instead of phi_{k-1,k-j}
@@EXPECTATION caught
@@OLD
        for (size_t j = 1; j < k; ++j) {
            phi[k][j] = phi[k - 1][j] - phi[k][k] * phi[k - 1][k - j];
        }
@@NEW
        for (size_t j = 1; j < k; ++j) {
            phi[k][j] = phi[k - 1][j] - phi[k][k] * phi[k - 1][j];
        }
@@MUTATION M8
@@DESCRIPTION the Levinson-Durbin recursion runs on the unbiased acf
@@EXPECTATION caught
@@OLD
    const std::vector<double> c = demeaned(series);
    const std::vector<double> acf = biased_acf(c, max_lag);
    return durbin_levinson(acf, max_lag);
@@NEW
    const std::vector<double> c = demeaned(series);
    std::vector<double> acf = biased_acf(c, max_lag);
    const size_t n = acf.size();
    for (size_t k = 0; k < n; ++k) {
        if (k > 0) {
            acf[k] *= static_cast<double>(n) / static_cast<double>(n - k);
        }
    }
    return durbin_levinson(acf, max_lag);
@@MUTATION M9
@@DESCRIPTION the Ljung-Box statistic drops the (n+2) factor
@@EXPECTATION caught
@@OLD
    if (ljung_box) {
        return static_cast<double>(n) * (static_cast<double>(n) + 2.0) * s;
    }
@@NEW
    if (ljung_box) {
        return static_cast<double>(n) * s;
    }
@@MUTATION M10
@@DESCRIPTION the Ljung-Box divisor is (n-k+1) instead of (n-k)
@@EXPECTATION caught
@@OLD
            s += rk * rk / static_cast<double>(n - k);
@@NEW
            s += rk * rk / static_cast<double>(n - k + 1);
@@MUTATION M11
@@DESCRIPTION the Box-Pierce statistic drops the n factor
@@EXPECTATION caught
@@OLD
    return static_cast<double>(n) * s;
@@NEW
    return s;
@@MUTATION M12
@@DESCRIPTION the Box-Pierce statistic sums the acf rather than its square
@@EXPECTATION caught
@@OLD
        if (ljung_box) {
            s += rk * rk / static_cast<double>(n - k);
        } else {
            s += rk * rk;
        }
@@NEW
        if (ljung_box) {
            s += rk * rk / static_cast<double>(n - k);
        } else {
            s += rk;
        }
@@MUTATION M13
@@DESCRIPTION the p-value is computed as 1 - cdf instead of the survival function
@@EXPECTATION caught
@@OLD
    out.p_value = chi_square_survival(out.statistic,
                                       static_cast<double>(out.degrees_of_freedom));
@@NEW
    out.p_value = 1.0 - chi_square_survival(out.statistic,
                                            static_cast<double>(out.degrees_of_freedom));
@@MUTATION M14
@@DESCRIPTION the degrees of freedom ignore model_df
@@EXPECTATION caught
@@OLD
    const long long df = static_cast<long long>(lag) -
                          static_cast<long long>(model_df);
@@NEW
    const long long df = static_cast<long long>(lag);
@@MUTATION M15
@@DESCRIPTION the degrees of freedom are lag - model_df + 1
@@EXPECTATION caught
@@OLD
    const long long df = static_cast<long long>(lag) -
                          static_cast<long long>(model_df);
@@NEW
    const long long df = static_cast<long long>(lag) -
                          static_cast<long long>(model_df) + 1;
@@MUTATION M16
@@DESCRIPTION a non-positive df yields a p-value of 0 instead of NaN
@@EXPECTATION caught
@@OLD
        out.degrees_of_freedom = 0;
        out.p_value = std::numeric_limits<double>::quiet_NaN();
        return out;
@@NEW
        out.degrees_of_freedom = 0;
        out.p_value = 0.0;
        return out;
@@MUTATION M17
@@DESCRIPTION a constant series throws instead of returning NaN
@@EXPECTATION caught
@@OLD
        if (denom == 0.0) {
            // C9: a constant series is NaN, not a throw and not a zero.
            acf[k] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
@@NEW
        if (denom == 0.0) {
            throw std::invalid_argument(
                std::string(kWho) + "the series is constant");
        }
@@MUTATION M18
@@DESCRIPTION the constant series's pacf lags beyond 0 are 0 instead of NaN
@@EXPECTATION caught
@@OLD
    std::vector<double> pacf(max_lag + 1, 0.0);
    pacf[0] = 1.0;
    for (size_t k = 1; k <= max_lag && k < n; ++k) {
        pacf[k] = phi[k][k];
    }
@@NEW
    std::vector<double> pacf(max_lag + 1, 0.0);
    pacf[0] = 1.0;
    for (size_t k = 1; k <= max_lag && k < n; ++k) {
        pacf[k] = (phi[k][k] != phi[k][k]) ? 0.0 : phi[k][k];
    }
@@MUTATION M19
@@DESCRIPTION the lag guard is removed (the lag is truncated instead of rejected)
@@EXPECTATION caught
@@OLD
    if (max_lag >= n) {
        throw std::invalid_argument(
            std::string(kWho) + "the lag must not exceed the number of "
            "observations");
    }
@@NEW
    if (max_lag >= n) {
        max_lag = n - 1;
    }
@@MUTATION M20
@@DESCRIPTION the "at least two observations" guard is removed
@@EXPECTATION caught
@@OLD
    if (series.rows < 2) {
        throw std::invalid_argument(
            std::string(kWho) + "at least two observations are required");
    }
@@NEW
@@MUTATION M21
@@DESCRIPTION the "a single column" guard is removed
@@EXPECTATION caught
@@OLD
    if (series.cols != 1) {
        throw std::invalid_argument(
            std::string(kWho) + "the series must be a single column");
    }
@@NEW
@@MUTATION M22
@@DESCRIPTION the "at least one row" guard is removed
@@EXPECTATION caught
@@OLD
    if (series.rows == 0) {
        throw std::invalid_argument(
            std::string(kWho) + "the series must have at least one row");
    }
@@NEW
MUTSPEC

# -----------------------------------------------------------------------------
# Split the spec into the per-mutation files.
# -----------------------------------------------------------------------------
python3 - "${MUT_SPEC}" "${MUT_DIR}" <<'PYEOF'
import os, sys
spec = sys.argv[1]
outdir = sys.argv[2]
blocks = []
cur = None
mode = None
for line in spec.split("\n"):
    if line.startswith("@@MUTATION "):
        cur = {"id": line[len("@@MUTATION "):].strip(), "old": [], "new": []}
        blocks.append(cur)
        mode = None
    elif line.startswith("@@DESCRIPTION ") or line.startswith("@@EXPECTATION "):
        if cur is not None:
            cur[line.split(" ")[0][2:].lower()] = line.split(" ", 1)[1].strip()
    elif line == "@@OLD":
        mode = "old"
    elif line == "@@NEW":
        mode = "new"
    elif cur is not None and mode:
        cur[mode].append(line)
for b in blocks:
    old = "\n".join(b["old"]).strip("\n")
    new = "\n".join(b["new"]).strip("\n")
    with open(os.path.join(outdir, b["id"] + ".old"), "w") as f:
        f.write(old + "\n")
    with open(os.path.join(outdir, b["id"] + ".new"), "w") as f:
        f.write(new + "\n")
    with open(os.path.join(outdir, b["id"] + ".expect"), "w") as f:
        f.write(b.get("expectation", "caught") + "\n")
    with open(os.path.join(outdir, b["id"] + ".desc"), "w") as f:
        f.write(b.get("description", "") + "\n")
print(len(blocks))
PYEOF
N_MUT=$(ls "${MUT_DIR}"/*.old 2>/dev/null | wc -l)
echo "mutations: ${N_MUT}"

# -----------------------------------------------------------------------------
# The PRISTINE tree must be GREEN before any mutation runs. A harness that
# starts from a red tree reports garbage.
# -----------------------------------------------------------------------------
if ! build_suite; then
    echo "HARNESS DEFECT: the pristine suite does not BUILD. STOP." >&2
    tail -20 "${MUT_BUILD}/compile.log" >&2
    exit 99
fi
if ! "${MUT_BUILD}/${SUITE_NAME}" > "${MUT_BUILD}/pristine.log" 2>&1; then
    echo "HARNESS DEFECT: the pristine suite does not PASS. STOP." >&2
    tail -20 "${MUT_BUILD}/pristine.log" >&2
    exit 99
fi
echo "pristine suite: GREEN"

if [ "${VERIFY_ONLY}" -eq 1 ]; then
    for old_file in "${MUT_DIR}"/*.old; do
        mid="$(basename "${old_file}" .old)"
        count=$(python3 - "${SRC}" "${old_file}" <<'PYEOF'
import sys
src = open(sys.argv[1]).read()
old = open(sys.argv[2]).read()
print(src.count(old.rstrip("\n")))
PYEOF
)
        if [ "${count}" != "1" ]; then
            echo "${mid} MUT-ANCHOR  the anchor occurs ${count} times (need exactly 1)"
        else
            echo "${mid} anchor ok"
        fi
    done
    exit 0
fi

# -----------------------------------------------------------------------------
# The main loop.
# -----------------------------------------------------------------------------
CAUGHT=0
SURVIVED=0
BROKEN=0
CRASHED=0
NOOP=0
ANCHOR_BAD=0

for old_file in "${MUT_DIR}"/*.old; do
    mid="$(basename "${old_file}" .old)"
    new_file="${MUT_DIR}/${mid}.new"
    expect_file="${MUT_DIR}/${mid}.expect"
    desc_file="${MUT_DIR}/${mid}.desc"
    expect="caught"
    if [ -f "${expect_file}" ]; then
        expect="$(head -1 "${expect_file}" | tr -d '[:space:]')"
    fi
    desc="$(head -1 "${desc_file}" 2>/dev/null)"

    # --- restore FIRST. Every iteration starts from the pristine source.
    restore

    before="$(checksum "${SRC}")"

    # --- apply the mutation with python (no shell delimiter hazards).
    python3 - "${SRC}" "${old_file}" "${new_file}" <<'PYEOF'
import sys
path, oldf, newf = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(path).read()
old = open(oldf).read().rstrip("\n")
new = open(newf).read().rstrip("\n")
count = src.count(old)
if count != 1:
    sys.exit(3)
open(path, "w").write(src.replace(old, new, 1))
PYEOF
    if [ $? -ne 0 ]; then
        echo "${mid} MUT-ANCHOR  the anchor is not unique -- harness defect, not a verdict"
        ANCHOR_BAD=$((ANCHOR_BAD + 1))
        continue
    fi

    after="$(checksum "${SRC}")"
    if [ "${before}" = "${after}" ]; then
        echo "${mid} MUT-NOOP  the source's checksum did not change -- harness defect"
        NOOP=$((NOOP + 1))
        continue
    fi

    # --- rebuild ONLY the mutated TU and the suite, and link.
    if ! build_suite; then
        echo "${mid} MUT-BROKEN  the mutated TU did not build -- a BUILD verdict, not a coverage one"
        BROKEN=$((BROKEN + 1))
        continue
    fi

    # --- run the suite. Every outcome is wrapped so a THROW becomes a
    #     reported failure rather than an abort.
    rc=0
    "${MUT_BUILD}/${SUITE_NAME}" > "${MUT_BUILD}/${mid}.log" 2>&1 || rc=$?
    if [ ${rc} -ge 128 ]; then
        echo "${mid} MUT-CRASH  the binary died (rc=${rc}) -- a crash is not a verdict"
        CRASHED=$((CRASHED + 1))
        continue
    fi
    if [ ${rc} -ne 0 ]; then
        nfail=$(grep -c '\[FAIL\]' "${MUT_BUILD}/${mid}.log" || true)
        echo "${mid} CAUGHT  the suite FAILED (${nfail} failing checks)  -- ${desc}"
        grep -m 2 '\[FAIL\]' "${MUT_BUILD}/${mid}.log" | sed 's/^/                 /'
        CAUGHT=$((CAUGHT + 1))
    else
        echo "${mid} SURVIVED  the suite stayed GREEN -- a COVERAGE GAP  -- ${desc}"
        SURVIVED=$((SURVIVED + 1))
    fi
done

# -----------------------------------------------------------------------------
# The report.
# -----------------------------------------------------------------------------
restore
POST_VERIFY=1

echo ""
echo "FINAL: ${CAUGHT} caught / ${SURVIVED} survived / ${BROKEN} broken / ${CRASHED} crashed / ${NOOP} noop / ${ANCHOR_BAD} anchor"

if [ "${SURVIVED}" -ne 0 ]; then
    echo ""
    echo "A SURVIVOR IS A SPECIFICATION FOR A BETTER CHECK, NOT A NUDGE TO DROP"
    echo "THE MUTATION. Each one above names a behaviour the suite does not"
    echo "currently assert."
fi
if [ "${BROKEN}" -ne 0 ]; then
    echo ""
    echo "A BROKEN MUTATION IS A BUILD VERDICT, NOT A COVERAGE ONE. Each one"
    echo "names a mutation that does not compile -- which says nothing about"
    echo "whether the suite covers the behaviour."
fi
if [ "${CRASHED}" -ne 0 ]; then
    echo ""
    echo "A CRASH IS A THIRD VERDICT CLASS. The binary compiled and then died,"
    echo "which says nothing about the suite's coverage."
fi
if [ "${STRICT}" -eq 1 ] && { [ "${SURVIVED}" -ne 0 ] || [ "${BROKEN}" -ne 0 ] || [ "${CRASHED}" -ne 0 ]; }; then
    exit 1
fi
exit 0
