#!/usr/bin/env bash
# Bitwise comparison of two runs made with run_test.sh.
#
#   usage:  tests/compare_runs.sh runs/<A> runs/<B>
#
# The checkpoints (Input = last step, InputR = step 5) are always written in
# double precision, so "byte-identical checkpoints" means "bitwise-identical
# state". Compare runs with the same inputs and the same nprocs only.
# Optional: FCOMPARE=/path/to/fcompare to also print per-variable differences
# of the final plotfiles when the checkpoints differ.

set -uo pipefail

if [ $# -ne 2 ]; then
    sed -n '2,10p' "$0"
    exit 2
fi

a=$1
b=$2
rc=0

npa=$(awk '/^nprocs:/ {print $2}' "$a/run_info.txt" 2>/dev/null)
npb=$(awk '/^nprocs:/ {print $2}' "$b/run_info.txt" 2>/dev/null)
if [ "$npa" != "$npb" ]; then
    echo "warning: different nprocs ($npa vs $npb); results are not expected to match bitwise"
fi
if ! cmp -s "$a/inputs" "$b/inputs"; then
    echo "warning: the two runs used different inputs files"
fi

for chk in InputR Input; do
    if [ ! -d "$a/$chk" ] || [ ! -d "$b/$chk" ]; then
        echo "MISSING    $chk (did both runs finish?)"
        rc=2
        continue
    fi
    if diff -rq "$a/$chk" "$b/$chk" > /dev/null; then
        echo "IDENTICAL  $chk"
    else
        echo "DIFFERENT  $chk"
        diff -rq "$a/$chk" "$b/$chk" | head -10
        rc=1
    fi
done

if cmp -s "$a/Data.dat" "$b/Data.dat"; then
    echo "IDENTICAL  Data.dat (only 7 significant digits are printed)"
else
    echo "DIFFERENT  Data.dat"
fi

if [ $rc -eq 1 ] && [ -n "${FCOMPARE:-}" ]; then
    pa=$(ls -d "$a"/Output/plt* 2>/dev/null | tail -n 1)
    pb=$(ls -d "$b"/Output/plt* 2>/dev/null | tail -n 1)
    if [ -n "$pa" ] && [ -n "$pb" ]; then
        echo "--- fcompare of final plotfiles:"
        "$FCOMPARE" "$pa" "$pb"
    fi
fi

exit $rc
