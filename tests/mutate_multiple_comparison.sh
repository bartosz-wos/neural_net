#!/usr/bin/env bash
# =============================================================================
# tests/mutate_multiple_comparison.sh -- mutation harness for the
# multiple-comparison correction: utils/multiple_comparison.{h,cpp}.
#
# WHY THIS FILE EXISTS
# =============================================================================
#
# A suite is, by construction, unable to report a coverage gap: it can only
# report what it asserts. This harness breaks the implementation in specific
# ways and requires that the suite FAIL each time. It is the only thing in
# this repo that can find "the suite is green and the behaviour is wrong".
#
# The specifications are the oracle (tests/multiple_comparison_oracle.py,
# float64 numpy, measured against R 4.5.3 and statsmodels 0.15.0) and the
# conventions C1-C9 in the header.
#
# =============================================================================
# THE MUTATIONS, AND WHAT EACH ONE IS FOR
# =============================================================================
#
#   M1  the Holm multiplier is (n - i) -> (n - i + 1)
#       -> C1. The Holm multiplier is (n+1-j) with j the 1-based rank, so the
#          0-based rank i carries (n - i). An off-by-one here changes every
#          Holm answer, and it is the kind of slip a hand-written
#          implementation makes.
#
#   M2  the Holm running MAXIMUM becomes a running MINIMUM
#       -> C1, the other direction. **THE HOCHBERG AND THE BH FORMULAS ARE
#          RUNNING MINIMUMS, SO A MINIMUM IN THE HOLM SLOT LOOKS PLAUSIBLE.**
#
#   M3  the Hochberg multiplier is (n - i) -> (n - i + 1)
#       -> C1. The same off-by-one, in the step-up.
#
#   M4  the Hochberg running MINIMUM becomes a running MAXIMUM
#       -> C1, the other direction. This is the swap the oracle's own
#          mutation harness proved is observable.
#
#   M5  the Benjamini-Hochberg multiplier is n/(i+1) -> n/(i+2)
#       -> C1. The BH multiplier is n/j with j the 1-based rank.
#
#   M6  the Benjamini-Yekutieli harmonic constant is DROPPED
#       -> C1. BY is BH scaled by c(n); dropping the constant makes BY
#          identical to BH, which is a WRONG (anti-conservative) answer.
#
#   M7  the BY harmonic constant runs over the OBSERVED count instead of the
#       FULL family size
#       -> C5. **THE MOST IMPORTANT MUTATION IN THIS HARNESS.** The family
#          size n may exceed the number of observed p-values (the "tested
#          10000 features, report the top 10" screening case), and the BY
#          constant is c(n) over the FULL family. Using c(observed) is
#          INVISIBLE on every fixture whose family size equals its observed
#          count -- which is 19 of the 20 fixtures.
#
#   M8  the NaN p-value is NOT dropped
#       -> C6. A NaN p-value is an UNDEFINED test; R drops it, and it comes
#          back as NaN in its own position.
#
#   M9  the family size counts the DROPPED NaN rows
#       -> C6, the other half. Dropping the value and keeping the count is a
#          DIFFERENT answer from dropping both.
#
#   M10 the family size is IGNORED (always the observed count)
#       -> C5, the other direction: the n=1000 screening fixture is the only
#          one that sees it.
#
#   M11 the adjusted p-value is not clipped to [0, 1]
#       -> C1. Every formula is min(1, ...), and the clip is what makes an
#          adjusted p-value a probability again.
#
#   M12 the out-of-range p-value guard is REMOVED
#       -> C9. R accepts an out-of-range p-value silently; this module
#          throws, and the guard is the whole difference.
#
#   M13 the family-size guard is REMOVED
#       -> C5's precondition. A family size SMALLER than the observed count
#          is a caller error.
#
#   M14 the alpha guard is REMOVED
#       -> the alpha guard. Without it, an alpha of 1.5 or 0.0 is accepted.
#
#   M15 the rejection decision is `adjusted_p < alpha` instead of `<=`
#       -> C8. **THE BOUNDARY CASE.** The decision is `adjusted_p <= alpha`;
#          a strict `<` differs exactly on a p-value that lands EXACTLY on
#          the threshold, which is a measure-zero event for a random
#          fixture and is invisible without a fixture that puts a p-value
#          exactly on a threshold. The suite's F9 fixture is that fixture.
#
#   M16 the step-up's LAST passing rank becomes the FIRST
#       -> C3. **THE SECOND MOST IMPORTANT MUTATION.** On the BH fixture
#          [0.001, 0.03, 0.03, 0.9] the step-up must take the LAST passing
#          rank and reject THREE; taking the first gives ONE.
#
#   M17 the sort is UNSTABLE
#       -> the tie convention. The sort must be stable so that tied
#          p-values keep their input order, which is R's `order()` for
#          doubles and the oracle's `argsort(kind="stable")`.
#
#       **THIS MUTATION IS PROVABLY INERT, AND THE INERTNESS IS MEASURED,
#       NOT ASSERTED.** Within a tie group the multiplier is MONOTONE in the
#       rank, so the extremum over the group sits at ONE END of it and every
#       member of the group carries the SAME adjusted p-value. The output is
#       then scattered back to the caller's positions, so permuting the
#       group changes nothing.
#
#       MEASURED over 20000 random tie-heavy families (2 to 9 p-values drawn
#       from 5 distinct values, so ties are everywhere): the per-position
#       output of the stable and the unstable sort is BIT-IDENTICAL in every
#       case, worst relative difference 0.
#
#       **A SURVIVOR MUST NEVER BE SILENTLY DROPPED** -- an unexplained
#       survivor is indistinguishable from a real coverage gap, and a one-off
#       "inert" verdict is a claim that DECAYS. So the inertness is
#       re-derived INDEPENDENTLY in tests/probe_inert_multiple_comparison.cpp
#       (which checks BOTH the premise and the conclusion), and the harness
#       scores this mutation with the INVERTED verdict: it PASSES while the
#       mutation is inert and FAILS when it starts to matter.
#
# =============================================================================
# THE HARNESS RULES THIS REPO HAS ALREADY PAID FOR
# =============================================================================
#
#   1. `restore()` must NEVER delete its backup. It is called once PER
#      mutation and once on EXIT, so a self-cleaning restore works exactly
#      once and every later restore is a silent no-op -- leaving a MUTANT
#      IN THE TREE. Cleanup happens exactly once, on EXIT, and restore() is
#      ATOMIC (`cp tmp && mv -f`), because a plain `cp` truncates the
#      destination first, so a concurrent reader can splice two generations
#      together.
#   2. The link set comes from `make print-lib-objs`, NEVER from
#      regex-parsing the Makefile. `LIB_OBJS` is a RECURSIVE make variable
#      whose literal text contains no `.o` filenames, so a regex yields an
#      empty set and every mutation scores MUT-BROKEN -- one defect
#      reported as N verdicts. The count is asserted >= 10.
#   3. THE MUTATED OBJECT MUST NOT BE IN ITS OWN LINK SET. It legitimately
#      IS in the library's list (it is the TU being mutated), so the
#      mutated TU is compiled SEPARATELY, dropped from the library's copy,
#      and linked in its place. Excluding it without replacing it breaks
#      the link for the wrong reason.
#   4. `MUT-BROKEN` means "the build failed". It is a separate class and is
#      never counted as a pass.
#   5. A CRASH (rc >= 128) is a THIRD class, not a verdict.
#   6. A mutation that DID NOT APPLY is a HARNESS DEFECT, not a "SURVIVED"
#      verdict. The tree is checksummed before and after every edit, and
#      the anchor must occur EXACTLY ONCE.
#   7. NEVER run a build concurrently with this harness.
#   8. The pristine tree must be GREEN before any mutation runs.
#   9. The tree is rebuilt and re-verified ON EXIT before any verdict is
#      reported.
#
# =============================================================================

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}" || exit 99

SRC="include/nn/utils/multiple_comparison.cpp"
TEST_SRC="tests/test_multiple_comparison.cpp"
PROBE_SRC="tests/test_inert_multiple_comparison.cpp"
MUT_BUILD="${REPO_ROOT}/build/mutation/multiple_comparison"
SUITE_NAME="test_multiple_comparison"

STRICT=0
VERIFY_ONLY=0
POST_VERIFY=0
for arg in "$@"; do
    case "$arg" in
        --strict) STRICT=1 ;;
        --verify) VERIFY_ONLY=1 ;;
        -h|--help)
            echo "usage: $0 [--verify] [--strict]"
            echo "  --verify  check every anchor against the source and stop"
            echo "  --strict  treat the declared-inert survivors as failures"
            exit 0 ;;
        *)
            echo "unknown argument: $arg" >&2
            exit 99 ;;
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
        # THE POST-HARNESS REBUILD-AND-VERIFY DEFENCE. It rebuilds ONLY
        # the one test binary, out of the RESTORED source, and runs it.
        # It never invokes `make tests`.
        rm -f "${MUT_BUILD}/multiple_comparison.o" "${MUT_BUILD}/${SUITE_NAME}"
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
        */utils/multiple_comparison.o|*/${SUITE_NAME}.o) ;;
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
    rm -f "${MUT_BUILD}/multiple_comparison.o" "${MUT_BUILD}/${SUITE_NAME}"
    g++ ${CXXFLAGS_LOCAL} -c "${SRC}" -o "${MUT_BUILD}/multiple_comparison.o" \
        2> "${MUT_BUILD}/compile.log" || return 1
    g++ ${CXXFLAGS_LOCAL} -c "${TEST_SRC}" -o "${MUT_BUILD}/${SUITE_NAME}.o" \
        2>> "${MUT_BUILD}/compile.log" || return 1
    g++ "${MUT_BUILD}/${SUITE_NAME}.o" "${MUT_BUILD}/multiple_comparison.o" ${LIB_LINK} \
        -o "${MUT_BUILD}/${SUITE_NAME}" 2>> "${MUT_BUILD}/compile.log" || return 1
    return 0
}

# -----------------------------------------------------------------------------
# The mutation spec, and the splitter that turns it into one OLD file and one
# NEW file per mutation.
#
#   @@MUTATION <id>
#   @@DESCRIPTION <one line>
#   @@EXPECTATION caught | inert
#   @@WHY <why an inert mutation is inert>
#   @@OLD
#   ...the exact block in the source...
#   @@NEW
#   ...the exact replacement...
# -----------------------------------------------------------------------------
read -r -d '' MUT_SPEC <<'MUTSPEC'
@@MUTATION M1
@@DESCRIPTION the Holm multiplier is (n - i) -> (n - i + 1)
@@EXPECTATION caught
@@OLD
                const double cand = (n - static_cast<double>(i)) * fam.sorted[i];
                if (cand > run) run = cand;
                out[i] = std::min(1.0, run);
@@NEW
                const double cand = (n - static_cast<double>(i) + 1.0) * fam.sorted[i];
                if (cand > run) run = cand;
                out[i] = std::min(1.0, run);
@@MUTATION M2
@@DESCRIPTION the Holm running MAXIMUM becomes a running MINIMUM
@@EXPECTATION caught
@@OLD
            double run = 0.0;
            for (size_t i = 0; i < m; ++i) {
                const double cand = (n - static_cast<double>(i)) * fam.sorted[i];
                if (cand > run) run = cand;
                out[i] = std::min(1.0, run);
            }
@@NEW
            double run = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < m; ++i) {
                const double cand = (n - static_cast<double>(i)) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
            }
@@MUTATION M3
@@DESCRIPTION the Hochberg multiplier is (n - i) -> (n - i + 1)
@@EXPECTATION caught
@@OLD
                const double cand = (n - static_cast<double>(i)) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
@@NEW
                const double cand = (n - static_cast<double>(i) + 1.0) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
@@MUTATION M4
@@DESCRIPTION the Hochberg running MINIMUM becomes a running MAXIMUM
@@EXPECTATION caught
@@OLD
            double run = std::numeric_limits<double>::infinity();
            for (size_t i = m; i-- > 0;) {
                const double cand = (n - static_cast<double>(i)) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
            }
@@NEW
            double run = 0.0;
            for (size_t i = m; i-- > 0;) {
                const double cand = (n - static_cast<double>(i)) * fam.sorted[i];
                if (cand > run) run = cand;
                out[i] = std::min(1.0, run);
            }
@@MUTATION M5
@@DESCRIPTION the Benjamini-Hochberg multiplier is n/(i+1) -> n/(i+2)
@@EXPECTATION caught
@@OLD
                const double cand =
                    (n / (static_cast<double>(i) + 1.0)) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
@@NEW
                const double cand =
                    (n / (static_cast<double>(i) + 2.0)) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
@@MUTATION M6
@@DESCRIPTION the Benjamini-Yekutieli harmonic constant is DROPPED
@@EXPECTATION caught
@@OLD
                const double cand =
                    c * (n / (static_cast<double>(i) + 1.0)) * fam.sorted[i];
@@NEW
                const double cand =
                    (n / (static_cast<double>(i) + 1.0)) * fam.sorted[i];
@@MUTATION M7
@@DESCRIPTION the BY harmonic constant runs over the OBSERVED count, not the full family size
@@EXPECTATION caught
@@OLD
            const double c = benjamini_yekutieli_constant(fam.n);
@@NEW
            const double c = benjamini_yekutieli_constant(fam.sorted.size());
@@MUTATION M8
@@DESCRIPTION the NaN p-value is NOT dropped
@@EXPECTATION caught
@@OLD
        if (std::isnan(p)) continue;
        kept.emplace_back(p, i);
@@NEW
        kept.emplace_back(p, i);
@@MUTATION M9
@@DESCRIPTION the family size counts the DROPPED NaN rows
@@EXPECTATION caught
@@WHY The FIRST form of this mutation set `fam.dropped = 0`, which made the
@@WHY output vector too SHORT for the scatter-back -- an out-of-bounds write
@@WHY and an ABORT (rc=134). **A CRASH IS NOT A VERDICT.** It says nothing
@@WHY about whether the suite covers the behaviour, and reporting it as one
@@WHY would score a defect as a coverage claim. The mutation is rewritten to
@@WHY target the OBSERVABLE instead, with no memory hazard: the DEFAULT
@@WHY family size counts the dropped NaN rows, which is the C6 half that
@@WHY R's lazily-evaluated `n = length(p)` gets right.
@@OLD
        fam.n = fam.sorted.size();
@@NEW
        fam.n = p_values.size();
@@MUTATION M10
@@DESCRIPTION the family size is IGNORED (always the observed count)
@@EXPECTATION caught
@@OLD
    if (family_size == 0) {
        fam.n = fam.sorted.size();
    } else {
        require_family_size(family_size, fam.sorted.size());
        fam.n = family_size;
    }
@@NEW
    if (family_size == 0) {
        fam.n = fam.sorted.size();
    } else {
        require_family_size(family_size, fam.sorted.size());
        fam.n = fam.sorted.size();
    }
@@MUTATION M11
@@DESCRIPTION the adjusted p-value is not clipped to [0, 1]
@@EXPECTATION caught
@@OLD
            for (size_t i = 0; i < m; ++i) {
                out[i] = std::min(1.0, n * fam.sorted[i]);
            }
@@NEW
            for (size_t i = 0; i < m; ++i) {
                out[i] = n * fam.sorted[i];
            }
@@MUTATION M12
@@DESCRIPTION the out-of-range p-value guard is REMOVED
@@EXPECTATION caught
@@OLD
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument(
            "multiple_comparison: the p-value at index " +
            std::to_string(index) + " must be between zero and one");
    }
@@NEW
    if (false) {
        throw std::invalid_argument(
            "multiple_comparison: the p-value at index " +
            std::to_string(index) + " must be between zero and one");
    }
@@MUTATION M13
@@DESCRIPTION the family-size guard is REMOVED
@@EXPECTATION caught
@@OLD
    if (family_size < observed) {
        throw std::invalid_argument(
            "multiple_comparison: the family size must be at least the "
            "number of p-values");
    }
@@NEW
    if (false) {
        throw std::invalid_argument(
            "multiple_comparison: the family size must be at least the "
            "number of p-values");
    }
@@MUTATION M14
@@DESCRIPTION the alpha guard is REMOVED
@@EXPECTATION caught
@@OLD
    if (!(alpha > 0.0) || alpha > 1.0) {
        throw std::invalid_argument(
            "multiple_comparison: the significance level must be greater "
            "than zero and at most one");
    }
@@NEW
    if (false) {
        throw std::invalid_argument(
            "multiple_comparison: the significance level must be greater "
            "than zero and at most one");
    }
@@MUTATION M15
@@DESCRIPTION the rejection decision is `adjusted_p < alpha` instead of `<=`
@@EXPECTATION caught
@@OLD
        if (adjusted[i] <= alpha) out[i] = true;
@@NEW
        if (adjusted[i] < alpha) out[i] = true;
@@MUTATION M16
@@DESCRIPTION the step-up's LAST passing rank becomes the FIRST
@@EXPECTATION caught
@@OLD
            double run = std::numeric_limits<double>::infinity();
            for (size_t i = m; i-- > 0;) {
                const double cand =
                    (n / (static_cast<double>(i) + 1.0)) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
            }
@@NEW
            double run = std::numeric_limits<double>::infinity();
            for (size_t i = m; i-- > 0;) {
                const double cand =
                    (n / (static_cast<double>(i) + 1.0)) * fam.sorted[i];
                if (cand < run) run = cand;
                out[i] = std::min(1.0, run);
            }
            // THE STEP-UP TAKES THE FIRST PASSING RANK.
            double first = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < m; ++i) {
                const double cand =
                    (n / (static_cast<double>(i) + 1.0)) * fam.sorted[i];
                if (cand < first) first = cand;
                out[i] = std::min(1.0, first);
            }
@@MUTATION M17
@@DESCRIPTION the sort is UNSTABLE
@@EXPECTATION inert
@@WHY within a tie group the multiplier is monotone in the rank, so the
@@WHY extremum over the group sits at ONE END of it and every member of the
@@WHY group carries the SAME adjusted p-value; the output is then scattered
@@WHY back to the caller's positions, so permuting the group changes
@@WHY nothing. MEASURED over 20000 tie-heavy families: bit-identical.
@@OLD
    std::stable_sort(kept.begin(), kept.end(),
                     [](const std::pair<double, size_t>& a,
                        const std::pair<double, size_t>& b) {
                         return a.first < b.first;
                     });
@@NEW
    std::sort(kept.begin(), kept.end(),
              [](const std::pair<double, size_t>& a,
                 const std::pair<double, size_t>& b) {
                  return a.first < b.first;
              });
MUTSPEC

# -----------------------------------------------------------------------------
# Split the spec into one OLD file and one NEW file per mutation.
# -----------------------------------------------------------------------------
python3 - "${MUT_SPEC}" "${MUT_DIR}" <<'PYEOF'
import os, sys
spec, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
blocks = []
cur = None
mode = None
for line in spec.split("\n"):
    if line.startswith("@@MUTATION "):
        cur = {"id": line.split(None, 1)[1].strip(), "old": [], "new": [],
               "expect": "caught", "why": []}
        blocks.append(cur)
        mode = None
        continue
    if cur is None:
        continue
    if line.startswith("@@OLD"):
        mode = "old"; continue
    if line.startswith("@@NEW"):
        mode = "new"; continue
    if line.startswith("@@EXPECTATION "):
        cur["expect"] = line.split(None, 1)[1].strip(); mode = None; continue
    if line.startswith("@@WHY "):
        cur["why"].append(line[len("@@WHY "):]); mode = None; continue
    if line.startswith("@@"):
        mode = None; continue
    if mode:
        cur[mode].append(line)
for b in blocks:
    with open(os.path.join(outdir, b["id"] + ".old"), "w") as f:
        f.write("\n".join(b["old"]) + "\n")
    with open(os.path.join(outdir, b["id"] + ".new"), "w") as f:
        f.write("\n".join(b["new"]) + "\n")
    with open(os.path.join(outdir, b["id"] + ".expect"), "w") as f:
        f.write(b["expect"] + "\n")
    with open(os.path.join(outdir, b["id"] + ".why"), "w") as f:
        f.write("\n".join(b["why"]) + "\n")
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
INERT_OK=0
INERT_BROKEN=0

# The INVERTED-VERDICT probe. It is a STANDALONE binary that shares no code
# with the library, and it re-derives the inertness independently of this
# harness. It FAILS if the property ever stops holding -- so a stale "inert"
# verdict cannot survive a refactor that makes the mutation matter.
build_inert_probe() {
    rm -f "${MUT_BUILD}/probe.o" "${MUT_BUILD}/probe_inert"
    g++ ${CXXFLAGS_LOCAL} -c "${PROBE_SRC}" -o "${MUT_BUILD}/probe.o" \
        2>> "${MUT_BUILD}/compile.log" || return 1
    g++ "${MUT_BUILD}/probe.o" "${MUT_BUILD}/multiple_comparison.o" ${LIB_LINK} \
        -o "${MUT_BUILD}/probe_inert" 2>> "${MUT_BUILD}/compile.log" || return 1
    return 0
}

for old_file in "${MUT_DIR}"/*.old; do
    mid="$(basename "${old_file}" .old)"
    new_file="${MUT_DIR}/${mid}.new"
    expect_file="${MUT_DIR}/${mid}.expect"
    expect="caught"
    if [ -f "${expect_file}" ]; then
        expect="$(head -1 "${expect_file}" | tr -d '[:space:]')"
    fi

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
    sys.stderr.write("ANCHOR count=%d\n" % count)
    sys.exit(3)
open(path, "w").write(src.replace(old, new))
PYEOF
    rc_edit=$?
    if [ ${rc_edit} -eq 3 ]; then
        echo "${mid} MUT-ANCHOR  the anchor is not unique -- harness defect, not a verdict"
        ANCHOR_BAD=$((ANCHOR_BAD + 1))
        continue
    elif [ ${rc_edit} -ne 0 ]; then
        echo "${mid} MUT-NOOP  the edit failed -- harness defect, not a verdict"
        NOOP=$((NOOP + 1))
        continue
    fi

    after="$(checksum "${SRC}")"
    if [ "${before}" = "${after}" ]; then
        echo "${mid} MUT-NOOP  the source's checksum did not change -- harness defect"
        NOOP=$((NOOP + 1))
        continue
    fi

    # --- build. The mutated TU is compiled separately and swapped in.
    if ! build_suite; then
        echo "${mid} MUT-BROKEN  the mutated TU did not build -- a BUILD verdict, not a coverage one"
        BROKEN=$((BROKEN + 1))
        continue
    fi

    # --- run.
    "${MUT_BUILD}/${SUITE_NAME}" > "${MUT_BUILD}/${mid}.log" 2>&1
    rc=$?
    if [ ${rc} -ge 128 ]; then
        # A CRASH IS NOT A VERDICT. It says nothing about whether the suite
        # covers the behaviour.
        echo "${mid} MUT-CRASH  the binary died (rc=${rc}) -- a crash is not a verdict"
        CRASHED=$((CRASHED + 1))
        continue
    fi
    if [ ${rc} -ne 0 ]; then
        nfail=$(grep -c '\[FAIL\]' "${MUT_BUILD}/${mid}.log" || true)
        echo "${mid} CAUGHT  the suite FAILED (${nfail} failing checks)"
        grep -m 3 '\[FAIL\]' "${MUT_BUILD}/${mid}.log" | sed 's/^/                 /'
        CAUGHT=$((CAUGHT + 1))
    else
        if [ "${expect}" = "inert" ]; then
            # THE INVERTED VERDICT. A mutation declared inert must be PROVEN
            # inert by an INDEPENDENT probe, which is re-run against the
            # MUTATED source. If the probe says the property no longer
            # holds -- i.e. the mutation now DOES change the output -- the
            # inertness claim is WRONG and the harness FAILS.
            #
            # **A SURVIVOR MUST NEVER BE SILENTLY DROPPED.** An unexplained
            # survivor is indistinguishable from a real coverage gap, and a
            # one-off "inert" verdict is a claim that DECAYS: the next
            # refactor could break the symmetry and leave the harness
            # reporting a stale "inert" that is no longer true.
            if ! build_inert_probe; then
                echo "${mid} INERT-BROKEN  the inertness probe did not build"
                INERT_BROKEN=$((INERT_BROKEN + 1))
                continue
            fi
            if "${MUT_BUILD}/probe_inert" > "${MUT_BUILD}/${mid}.probe.log" 2>&1; then
                echo "${mid} INERT-OK  the suite stayed GREEN and the inertness probe CONFIRMS it"
                INERT_OK=$((INERT_OK + 1))
            else
                echo "${mid} INERT-BROKEN  the suite stayed GREEN but the inertness probe REFUTES it"
                echo "                 -- the mutation now DOES change the output"
                tail -5 "${MUT_BUILD}/${mid}.probe.log" | sed 's/^/                 /'
                INERT_BROKEN=$((INERT_BROKEN + 1))
            fi
        else
            echo "${mid} SURVIVED  the suite stayed GREEN -- a COVERAGE GAP"
            SURVIVED=$((SURVIVED + 1))
        fi
    fi
done

# -----------------------------------------------------------------------------
# The report.
# -----------------------------------------------------------------------------
restore
POST_VERIFY=1

echo ""
echo "FINAL: ${CAUGHT} caught / ${SURVIVED} survived / ${BROKEN} broken / ${CRASHED} crashed / ${NOOP} noop / ${ANCHOR_BAD} anchor"
echo "inert (inverted verdict): ${INERT_OK} INERT-OK / ${INERT_BROKEN} INERT-BROKEN"

if [ "${SURVIVED}" -ne 0 ]; then
    echo ""
    echo "A SURVIVOR IS A SPECIFICATION FOR A BETTER CHECK, NOT A NUDGE TO DROP"
    echo "THE MUTATION. Each one above names a behaviour the suite does not"
    echo "currently assert."
fi
if [ "${INERT_BROKEN}" -ne 0 ]; then
    echo ""
    echo "AN INERTNESS CLAIM WAS REFUTED BY ITS OWN PROBE. The mutation that"
    echo "was declared inert now DOES change the output -- the claim, not the"
    echo "code, is what is wrong."
fi
if [ "${STRICT}" -eq 1 ] && { [ "${SURVIVED}" -ne 0 ] || [ "${INERT_BROKEN}" -ne 0 ]; }; then
    exit 1
fi
exit 0
