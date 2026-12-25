#!/usr/bin/env bash
# Are the cut-cell fits balanced well enough over the ranks? Runs pairs of the same case with
# ghost.cut_fit_cache = 2 (fits spread over all ranks) and 3 (every rank fits its own cut
# cells), and reports how the work and the waiting are spread (docs/r3-cut-cell-poly.md, section 9).
#
#   usage:  bash test_cut_fit_balance.sh [options]                run the pairs, on the Threadripper
#           bash test_cut_fit_balance.sh --report RUN_A RUN_B     only the report, for any two runs
#                                                                 (run folders or profile files)
#
# Nothing is built: it uses each case folder's run.exe, with 1 thread per rank. Runs go to
# runs/<case>-<size>-np<R>-bal-c<2|3>. Reports, profiles, memlogs, compares and a summary go to
# Exec/results-balance/, to commit and push.
#
# Options:
#   --runs "LIST"     cases and rank counts, in this order (default: "wall-small:64
#                     drop-medium:32 wall-medium:32"). More ranks than cores run on the
#                     cores' second hardware threads
#   --any-memory      run also if the machine has less free memory than the case may need
#   --dry-run         check everything and show the plan, then stop

set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)     # Exec/
root=$(cd "$here/.." && pwd)            # the repository

runs="wall-small:64 drop-medium:32 wall-medium:32"
given=0                 # 1 if --runs was given
dry=0
anymem=0
rep_a=""
rep_b=""
while [ $# -gt 0 ]; do
    case "$1" in
        --runs) [ $# -ge 2 ] || { echo "--runs needs a value (try --help)"; exit 2; }; runs=$2; given=1; shift 2 ;;
        --report) [ $# -eq 3 ] || { echo "--report needs two runs, as the last arguments (try --help)"; exit 2; }
                  rep_a=$2; rep_b=$3; shift 3 ;;
        --any-memory) anymem=1; shift ;;
        --dry-run) dry=1; shift ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (try --help)"; exit 2 ;;
    esac
done

profile_of() {          # a run folder or a profile file -> the profile file, or nothing
    if [ -d "$1" ]; then ls "$1"/profile*.txt 2>/dev/null | head -n 1; elif [ -f "$1" ]; then echo "$1"; fi
}

report() {              # two profile files -> a table. TinyProfiler's first table: exclusive times, min/avg/max over the ranks
    awk '
    function get(f, r, c) { return ((f, r, c) in t) ? t[f, r, c] : 0 }
    function row(name, a, b, note) { printf "  %-58s %9.3f %9.3f   %s\n", name, a, b, note }
    FNR == 1 { f++; n = 0 }
    /TinyProfiler total time/ { k = split($0, a, / \.\.\. /); total[f] = a[k] + 0 }
    /Excl\. Min/ { n++; next }
    /Incl\. Min/ { n += 100; next }
    n == 1 && $NF ~ /%$/ && NF == 6 { t[f, $1, "min"] = $3; t[f, $1, "avg"] = $4; t[f, $1, "max"] = $5 }
    END {
        C = "FillInVelocityComponents()_cutcells"; P = "FillInGhostCLS()"; M = "incFSI::measureCutFits()"   # M: since 0048
        D = "incFSI::distributeCutFitWeights()"; R = "incFSI::remoteEvalCutFits()"
        for (i = 1; i <= 2; i++) {
            own_avg[i] = get(i, C, "avg") + get(i, P, "avg") + get(i, M, "avg")
            own_max[i] = get(i, C, "max") + get(i, P, "max") + get(i, M, "max")
            calc[i] = get(i, D "_compute", "avg") + get(i, R "_compute", "avg")
            exch[i] = get(i, D, "avg") + get(i, R, "avg")
            wait[i] = get(i, "FillBoundary_finish()", "avg") + get(i, "FabArray::ParallelCopy_finish()", "avg") \
                    + get(i, "FillInVelocityComponents()", "avg")
            ratio[i] = (get(i, C, "avg") > 0) ? get(i, C, "max") / get(i, C, "avg") : 0
            split("FIVC_layer_work|incFSI::assignOuterFitPatterns()|Interface::TubeComputeLevelSetRHS()", q, "|")
            for (j = 1; j <= 3; j++) { oa[i] += get(i, q[j], "avg"); om[i] += get(i, q[j], "max") }
            if (total[i] <= 0) bad = 1
        }
        if (bad) { print "  no TinyProfiler total found in one of the files"; exit 1 }
        printf "  %-58s %9s %9s\n", "seconds", "A", "B"
        row("whole run", total[1], total[2], sprintf("B/A = %.3f", total[2] / total[1]))
        row("cut-cell work on own cells: average rank", own_avg[1], own_avg[2], "")
        row("cut-cell work on own cells: busiest rank", own_max[1], own_max[2], "")
        row("  busiest / average (velocity part)", ratio[1], ratio[2], "times")
        row("cut-cell fits handed out: computing, average rank", calc[1], calc[2], "")
        row("cut-cell fits handed out: preparing and exchange, average", exch[1], exch[2], "")
        row("ALL CUT-CELL WORK on the busiest rank (sum of the above)", own_max[1] + calc[1] + exch[1], own_max[2] + calc[2] + exch[2], "")
        row("imbalance: busiest - average rank, own cells", own_max[1] - own_avg[1], own_max[2] - own_avg[2], \
            sprintf("%.1f %% and %.1f %% of the run", 100 * (own_max[1] - own_avg[1]) / total[1], 100 * (own_max[2] - own_avg[2]) / total[2]))
        row("waiting in the exchanges, average rank", wait[1], wait[2], "")
        row("other interface work (outer layers, level set): average", oa[1], oa[2], "")
        row("other interface work (outer layers, level set): busiest", om[1], om[2], "")
    }' "$1" "$2"
}

if [ -n "$rep_a" ]; then
    a=$(profile_of "$rep_a"); b=$(profile_of "$rep_b")
    [ -n "$a" ] || { echo "no profile found in $rep_a"; exit 2; }
    [ -n "$b" ] || { echo "no profile found in $rep_b"; exit 2; }
    echo "A = $a"; echo "B = $b"
    report "$a" "$b"
    exit $?
fi

# ---- the plan, checked before anything runs ------------------------------------------------
cores=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | grep -c '')
cpus=$(nproc --all)       # plain nproc follows OMP_NUM_THREADS
avail=$(awk '/^MemAvailable/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
problems=0
plan=""
problem() { echo "  PROBLEM: $1"; problems=$((problems + 1)); }
parse() {               # one item of --runs -> case, size, ranks, folder, launch line
    case "$1" in *-*:*) ;; *) echo "'$1' in --runs is not of the form wall-small:64"; exit 2 ;; esac
    R=${1#*:}; size=${1%:*}; c=${size%%-*}; size=${size#*-}
    case "$R" in ''|*[!0-9]*|0*) echo "'$1' in --runs has no rank count"; exit 2 ;; esac
    case "$c" in drop) dir=$here/Bubble-Drop ;; wall) dir=$here/Bubble-wall ;; *) echo "unknown case '$c' (drop or wall)"; exit 2 ;; esac
    launch="mpirun"
    [ "$R" -le "$cores" ] || launch="mpirun --use-hwthread-cpus --bind-to hwthread"
    case "$size" in medium) need=90 ;; *) need=12 ;; esac      # GB, a generous guess from the runs at 96 ranks
}
echo "$cores cores, $cpus hardware threads, $avail GB of memory free; commit $(cd "$root" && git rev-parse --short HEAD 2>/dev/null)"
for r in $runs; do
    parse "$r"
    echo "$c-$size at $R ranks: $launch"
    [ -x "$dir/run.exe" ] || problem "no run.exe in ${dir#"$root"/}: build the case first"
    [ -f "$dir/tests/inputs.$c-$size" ] || problem "no tests/inputs.$c-$size in ${dir#"$root"/}"
    if [ "$R" -gt "$cpus" ]; then
        if [ $given -eq 1 ]; then problem "$R ranks do not fit on $cpus hardware threads"
        else echo "  left out: $R ranks do not fit on $cpus hardware threads"; continue; fi
    fi
    [ "$avail" -ge "$need" ] || [ $anymem -eq 1 ] || problem "$avail GB free; the $size case may need up to $need GB (--any-memory runs it all the same)"
    for v in 2 3; do
        [ ! -e "$dir/runs/$c-$size-np$R-bal-c$v" ] || problem "runs/$c-$size-np$R-bal-c$v already exists: remove it, or leave it out of --runs"
    done
    plan="$plan $r"
done
runs=$plan
[ -n "$runs" ] || { echo "Nothing to run."; exit 2; }
[ $problems -eq 0 ] || { echo "Stopped before running: $problems problem(s) above."; exit 2; }
[ $dry -eq 0 ] || { echo "Dry run: nothing was run."; exit 0; }

# ---- run, report, compare --------------------------------------------------------------------
results=$here/results-balance
mkdir -p "$results"
sumfile=$results/summary-balance.txt
start_line=$(( $(grep -c '' "$sumfile" 2>/dev/null || true) + 1 ))
{
    [ -s "$sumfile" ] && printf '\n%s\n\n' "----------------------------------------------------------------------"
    echo "Balance of the cut-cell fits; $(date); host $(hostname); commit $(cd "$root" && git rev-parse --short HEAD 2>/dev/null)"
    echo "A: ghost.cut_fit_cache = 2, fits spread over all ranks. B: 3, every rank fits its own cut cells. 1 thread per rank."
} >> "$sumfile"
for r in $runs; do
    parse "$r"
    base=$c-$size-np$R-bal
    for v in 2 3; do
        echo; echo "=== $base-c$v"
        ( cd "$dir" && OMP_NUM_THREADS=1 MPIRUN="${MPIRUN:-$launch}" \
            tests/run_test.sh "tests/inputs.$c-$size" "$R" "$base-c$v" ghost.cut_fit_cache=$v ) \
            || { echo "STOPPED: run $base-c$v failed; see ${dir#"$root"/}/runs/$base-c$v/stdout.txt"; exit 1; }
        for f in profile.txt memlog run_info.txt; do
            [ -f "$dir/runs/$base-c$v/$f" ] && cp "$dir/runs/$base-c$v/$f" "$results/${f%.txt}-$base-c$v$([ "$f" = memlog ] || echo .txt)"
        done
    done
    out=$results/layout-diff-$base.txt
    ( cd "$dir" && tests/chk_layout_diff.py "runs/$base-c2" "runs/$base-c3" ) > "$out" 2>&1
    {
        echo; echo "$c-$size, $R ranks"
        report "$(profile_of "$dir/runs/$base-c2")" "$(profile_of "$dir/runs/$base-c3")"
        awk '$1 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ { if ($5 + 0 > m) m = $5 + 0; n++ }
             END { if (n) printf "  largest relative difference between the two: %.1e\n", m; else print "  compare failed" }' "$out"
    } >> "$sumfile"
done
echo
echo "======================================================================"
tail -n +"$start_line" "$sumfile"
echo
echo "To share the results through the repository:"
echo "  (cd $root && git add ${results#"$root"/} && git commit -m \"Balance of the cut-cell fits\" && git push)"
exit 0
