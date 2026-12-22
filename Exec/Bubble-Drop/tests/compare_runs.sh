#!/usr/bin/env bash
# Bitwise comparison of two runs made with run_test.sh.
#
#   usage:  tests/compare_runs.sh runs/<A> runs/<B>
#
# The checkpoints (Input = last step, InputR = step 5) are always written in
# double precision. If their files differ, tests/chk_diff.py (Python 3 + numpy)
# compares the data value by value, so a different FAB order in the files is
# not counted, and valid and ghost cells are reported separately.
# The modal analysis' files (Output/modes/*.dat) are compared too: the methods of
# sph_method (serial, distributed) give the same real modes but different small values,
# so they differ between those two methods (check them with tests/sph_check instead).
# Exit code: 0 identical, 1 valid data differ, 2 missing, 3 only ghost cells,
# Data.dat or the modes files differ. Compare runs with the same inputs and nprocs only.
# Optional: FCOMPARE=/path/to/fcompare to also compare the final plotfiles.

set -uo pipefail

if [ $# -ne 2 ]; then
    sed -n '2,15p' "$0"
    exit 2
fi

a=$1
b=$2
rc=0
here=$(cd "$(dirname "$0")" && pwd)

# keep the worst result: 1 (valid data differ) > 2 (missing) > 3 (ghost/Data.dat) > 0
worse() {
    case "$rc:$1" in
        1:*) ;;
        *:1) rc=1 ;;
        2:*) ;;
        *:2) rc=2 ;;
        *:3) rc=3 ;;
    esac
}

npa=$(awk '/^nprocs:/ {print $2}' "$a/run_info.txt" 2>/dev/null)
npb=$(awk '/^nprocs:/ {print $2}' "$b/run_info.txt" 2>/dev/null)
if [ "$npa" != "$npb" ]; then
    echo "warning: different nprocs ($npa vs $npb); results are not expected to match bitwise"
fi
tha=$(awk '/^threads:/ {print $2}' "$a/run_info.txt" 2>/dev/null)
thb=$(awk '/^threads:/ {print $2}' "$b/run_info.txt" 2>/dev/null)
if [ "${tha:-1}" != "${thb:-1}" ]; then
    echo "note: ${tha:-1} against ${thb:-1} threads per rank; results are expected to be identical (docs/r3-openmp.md, section 4)"
fi
if ! cmp -s "$a/inputs" "$b/inputs"; then
    echo "warning: the two runs used different inputs files"
fi

have_numpy=0
if python3 -c "import numpy" 2>/dev/null; then
    have_numpy=1
fi

for chk in InputR Input; do
    if [ ! -d "$a/$chk" ] || [ ! -d "$b/$chk" ]; then
        echo "MISSING    $chk (did both runs finish?)"
        worse 2
        continue
    fi
    if diff -rq "$a/$chk" "$b/$chk" > /dev/null; then
        echo "IDENTICAL  $chk"
        continue
    fi
    if [ $have_numpy -eq 0 ]; then
        echo "DIFFERENT  $chk (files differ; install numpy to compare the data value by value)"
        diff -rq "$a/$chk" "$b/$chk" | head -10
        worse 1
        continue
    fi
    out=$(python3 "$here/chk_diff.py" "$a/$chk" "$b/$chk")
    status=$?
    case $status in
        0) echo "IDENTICAL  $chk (data identical; the files differ only in the order the FABs were written)" ;;
        3) echo "GHOST ONLY $chk (valid data identical; some ghost cells differ)"; worse 3 ;;
        1) echo "DIFFERENT  $chk (valid data differ)"; worse 1 ;;
        *) echo "ERROR      $chk (chk_diff.py could not compare)"; worse 2 ;;
    esac
    if [ $status -ne 0 ]; then
        echo "$out" | grep -v -E '^  [^ ]+ +identical|^RESULT' | sed 's/^/  /'
    fi
done

# Data.dat is written with 17 significant digits. On a difference, show where.
if [ ! -f "$a/Data.dat" ] || [ ! -f "$b/Data.dat" ]; then
    echo "MISSING    Data.dat"
    worse 2
elif cmp -s "$a/Data.dat" "$b/Data.dat"; then
    echo "IDENTICAL  Data.dat"
else
    echo "DIFFERENT  Data.dat"
    diffs=$(awk -F'\t' 'NR == FNR { a[FNR] = $0; next }
        { n = split(a[FNR], x, "\t"); m = (NF > n) ? NF : n
          for (i = 1; i <= m; i++) if (x[i] != $i) print FNR, i, x[i], $i }' "$a/Data.dat" "$b/Data.dat")
    echo "    columns that differ: $(echo "$diffs" | awk '{print $2}' | sort -n -u | tr '\n' ' ')"
    echo "$diffs" | head -8 | awk '{printf "    line %s, column %s: %s vs %s\n", $1, $2, $3, $4}'
    worse 3
fi

# The modal analysis' files: one line per call, the time and the coefficients.
for f in "$a"/Output/modes/*.dat; do
    [ -e "$f" ] || continue
    n=$(basename "$f")
    g="$b/Output/modes/$n"
    if [ ! -f "$g" ]; then
        echo "MISSING    modes/$n"
        worse 2
    elif cmp -s "$f" "$g"; then
        echo "IDENTICAL  modes/$n"
    else
        counts=$(awk -F'\t' 'NR == FNR { a[FNR] = $0; next }
            { n = split(a[FNR], x, "\t"); m = (NF > n) ? NF : n
              for (i = 2; i <= m; i++) { if (x[i] == "" && $i == "") continue; t++; if (x[i] != $i) d++ } }
            END { print d + 0, t + 0 }' "$f" "$g")
        echo "DIFFERENT  modes/$n (${counts% *} of ${counts#* } values; expected between sph_method = serial and distributed)"
        worse 3
    fi
done

if [ $rc -eq 1 ] && [ -n "${FCOMPARE:-}" ]; then
    pa=$(ls -d "$a"/Output/plt* 2>/dev/null | tail -n 1)
    pb=$(ls -d "$b"/Output/plt* 2>/dev/null | tail -n 1)
    if [ -n "$pa" ] && [ -n "$pb" ]; then
        echo "--- fcompare of final plotfiles:"
        "$FCOMPARE" "$pa" "$pb"
    fi
fi

exit $rc
