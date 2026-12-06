#!/usr/bin/env python3
"""
tests/splice_multiple_comparison_fixture.py -- transfer the oracle's fixtures
into tests/test_multiple_comparison.cpp.

WHY THIS FILE EXISTS
====================

**A PINNED NUMBER ONLY TRANSFERS ACROSS AN IDENTICAL FIXTURE.** The first
attempt at tests/test_sinkhorn.cpp hand-transcribed plausible numbers instead
of the oracle's, and the pinned values did not transfer: the C++ numbers were
CORRECT for the fixture they were given, and the fixture was simply not the
oracle's.

So the numbers are NOT hand-transcribed here. The oracle emits them, and this
script splices them between the two marker lines in the test file.

THE MARKER BLOCK
================

    // >>> ORACLE-EMITTED FIXTURE BEGIN (do not hand-edit) <<<
    ...
    // >>> ORACLE-EMITTED FIXTURE END <<<

Everything BETWEEN the markers is replaced; everything outside is untouched.

USAGE
=====

    /usr/bin/python3 tests/splice_multiple_comparison_fixture.py
    /usr/bin/python3 tests/splice_multiple_comparison_fixture.py --check
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ORACLE = os.path.join(HERE, "multiple_comparison_oracle.py")
TARGET = os.path.join(REPO, "tests", "test_multiple_comparison.cpp")
PYTHON = "/usr/bin/python3"

BEGIN = "// >>> ORACLE-EMITTED FIXTURE BEGIN (do not hand-edit) <<<"
END = "// >>> ORACLE-EMITTED FIXTURE END <<<"


def emit():
    proc = subprocess.run(
        [PYTHON, ORACLE, "--emit-cpp"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        universal_newlines=True,
        cwd=REPO,
    )
    if proc.returncode != 0:
        raise SystemExit("the oracle failed to emit (exit=%d)" % proc.returncode)
    lines = proc.stdout.split("\n")
    try:
        i = next(k for k, ln in enumerate(lines) if BEGIN in ln)
        j = next(k for k, ln in enumerate(lines) if END in ln)
    except StopIteration:
        raise SystemExit("the oracle's emitted fixture has no marker lines")
    return "\n".join(lines[i:j + 1])


def main():
    check_only = "--check" in sys.argv
    if not os.path.exists(TARGET):
        raise SystemExit("%s does not exist" % TARGET)

    with open(TARGET, "r") as fh:
        src = fh.read()

    if BEGIN not in src or END not in src:
        raise SystemExit("%s has no fixture marker block" % TARGET)

    block = emit()
    i = src.index(BEGIN)
    j = src.index(END) + len(END)
    head = src[:i]
    tail = src[j:]
    new = head + block + tail

    if check_only:
        if new != src:
            print("STALE: the fixture block differs from the oracle's")
            raise SystemExit(1)
        print("fixture: up to date")
        return

    with open(TARGET, "w") as fh:
        fh.write(new)
    print("fixture: spliced %d bytes into %s" % (len(block), os.path.basename(TARGET)))


if __name__ == "__main__":
    main()
