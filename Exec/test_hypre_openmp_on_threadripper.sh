#!/usr/bin/env bash
# Measure hypre built with OpenMP against today's hypre, on the Threadripper.
#
#   usage:  bash test_hypre_openmp_on_threadripper.sh --hypre-omp <hypre install> [options]
#   e.g.    bash test_hypre_openmp_on_threadripper.sh \
#                --hypre-omp /data/mahesh/softwares/hypre-2.30.0-omp/src/hypre
#
# The solver is not recompiled and your run.exe is not changed. For Bubble-Drop, then Bubble-wall:
#   1. link:    the objects of your last build are linked against the other hypre, into
#               run-hypre-omp.exe (build-local.sh with HYPRE_DIR=...; run.exe is put back)
#   2. run:     the small case at each ranks x threads of --runs (tests/run_test.sh), into
#               runs/<drop|wall>-small-np<R>-t<T>-hypre-<omp|today>[-bound]
#   3. compare: the runs at 1 thread with your earlier run of --ref at the same rank count (they
#               must be IDENTICAL, unless --set changes the inputs); all others with the run of --ref
#               at 8 ranks, by size of the difference
# Profiles, memlogs, compares and a summary go to Exec/results-hypre-omp/, to commit and push. Each
# call adds its table to the end of the summary.
#
# Options:
#   --hypre-omp DIR   the install folder of the OpenMP hypre (holds include/ and lib/); required
#   --runs "LIST"     what to run, in this order (default: "8x1 8x4o 8x4 8x4b 16x2 4x8").
#                     RxT = R ranks x T threads with the OpenMP hypre; with an o at the end,
#                     today's hypre (your run.exe); with a b, each rank bound to its own cores
#   --set "name=value ..."  settings added to the inputs of every run, e.g. "amr.max_grid_size=64"
#   --label NAME      added to the names of the runs and files; required with --set (e.g. m64)
#   --case "drop wall"  cases to run, in this order (default: drop wall)
#   --ref LABEL       label of the earlier runs to compare with (default: t1-hypre-today-poly, your
#                     runs of 0045 with ghost.cut_fit_cache = 3, which the inputs set since 0046)
#   --dry-run         check everything and show the plan, then stop
#
# With 3 or more threads the OpenMP hypre is not repeatable to the last bit, even from one run to
# the next (docs/r3-openmp.md, section 12). Patches are therefore still tested with today's hypre.

set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)     # Exec/
root=$(cd "$here/.." && pwd)            # the repository

hyp=""
runs="8x1 8x4o 8x4 8x4b 16x2 4x8"
cases="drop wall"
ref="t1-hypre-today-poly"    # your runs of 0045 with ghost.cut_fit_cache = 3, as the -small inputs since 0046
sets=""
label=""
dry=0
while [ $# -gt 0 ]; do
    case "$1" in
        --hypre-omp|--runs|--case|--ref|--set|--label)
            [ $# -ge 2 ] || { echo "$1 needs a value (try --help)"; exit 2; }
            case "$1" in
                --hypre-omp) hyp=$2 ;;
                --runs)      runs=$2 ;;
                --case)      cases=$2 ;;
                --ref)       ref=$2 ;;
                --set)       sets=$2 ;;
                --label)     label=$2 ;;
            esac
            shift 2 ;;
        --dry-run) dry=1; shift ;;
        -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (try --help)"; exit 2 ;;
    esac
done

case_dir() { case "$1" in drop) echo "$here/Bubble-Drop" ;; wall) echo "$here/Bubble-wall" ;; *) return 1 ;; esac; }
threaded_hypre() {      # a library or executable -> how many threaded loops of hypre it holds
    nm "$1" 2>/dev/null | grep -c 'hypre_.*_omp_fn'
}
parse() {               # 8x4b -> R, T, kind (omp|today), bound (0|1), tag
    local s=$1
    kind=omp; bound=0
    case "$s" in *o) kind=today; s=${s%o} ;; *b) bound=1; s=${s%b} ;; esac
    R=${s%x*}; T=${s#*x}
    case "$R$T" in ''|*[!0-9]*) return 1 ;; esac
    [ "$R" -gt 0 ] && [ "$T" -gt 0 ] || return 1
    tag="np$R-t$T-hypre-$kind"; [ $bound -eq 1 ] && tag="$tag-bound"
    [ -n "$label" ] && tag="$tag-$label"
    return 0
}

# ---- check everything first --------------------------------------------------------------
problems=0
problem() { echo "  PROBLEM: $1"; problems=$((problems + 1)); }

[ -n "$hyp" ] || { echo "give the OpenMP hypre with --hypre-omp <folder> (try --help)"; exit 2; }
hyp=${hyp%/}
[ -z "$sets" ] || [ -n "$label" ] || { echo "--set needs a --label, to tell these runs from the others"; exit 2; }
case "$label" in *[!A-Za-z0-9_-]*) echo "--label: letters, digits, _ and - only"; exit 2 ;; esac
echo "OpenMP hypre: $hyp"
if [ ! -f "$hyp/lib/libHYPRE.a" ] || [ ! -f "$hyp/include/HYPRE_config.h" ]; then
    problem "no lib/libHYPRE.a and include/HYPRE_config.h in it"
else
    n=$(threaded_hypre "$hyp/lib/libHYPRE.a")
    if [ "$n" -eq 0 ]; then
        problem "this hypre has no threaded loops. If it was configured with --with-openmp and CFLAGS=..., CFLAGS must also hold -fopenmp (docs/r3-openmp.md, section 12)"
    else
        echo "  threaded loops in the library: $n"
    fi
fi
for r in $runs; do parse "$r" || { echo "--runs: '$r' is not of the form 8x4, 8x4o or 8x4b"; exit 2; }; done
for c in $cases; do
    dir=$(case_dir "$c") || { echo "unknown case '$c' (use drop and/or wall)"; exit 2; }
    echo "$c: ${dir#"$root"/}"
    [ -x "$dir/run.exe" ] || problem "no run.exe: build the case first"
    [ -f "$dir/build-local.sh" ] || [ -f "$here/build-local.sh" ] || problem "build-local.sh not found in ${dir#"$root"/}/ or Exec/"
    for r in $runs; do
        parse "$r"
        [ -e "$dir/runs/$c-small-$tag" ] && problem "runs/$c-small-$tag already exists: remove it, or leave it out of --runs"
        echo "  runs/$c-small-$tag"
    done
done
echo
[ $problems -eq 0 ] || { echo "Stopped before linking: $problems problem(s) above."; exit 2; }
[ $dry -eq 0 ] || { echo "Dry run: nothing was linked or run."; exit 0; }

# ---- link, run, compare -------------------------------------------------------------------
stop() { echo; echo "STOPPED: $1"; echo "Nothing after this step was started."; exit 1; }

region() {              # profile file, region -> its time, the maximum over the ranks
    awk -v r="$2" '$1 == r { print $5; f = 1; exit } END { if (!f) print "?" }' "$1" 2>/dev/null
}
total() { awk -F': ' '/TinyProfiler total time/ { n = split($2, a, / \.\.\. /); print a[n]; exit }' "$1" 2>/dev/null; }
iterations() {          # run folder -> GMRES iterations: the sum over the solves, and the largest
    cat "$1"/log.0* 2>/dev/null | awk '/HypreIJ GMRES Iterations, Relative Residual/ {
        s += $(NF-1); if ($(NF-1) + 0 > m) m = $(NF-1) + 0 } END { if (m) print s " (largest " m ")"; else print "?" }'
}

results=$here/results-hypre-omp
mkdir -p "$results"
sumfile=$results/summary-hypre-omp.txt
{
    [ -s "$sumfile" ] && printf '\n%s\n\n' "----------------------------------------------------------------------"
    echo "hypre with OpenMP against today's hypre; $(date); host $(hostname); commit $(cd "$root" && git rev-parse --short HEAD 2>/dev/null)"
    echo "OpenMP hypre: $hyp ($(sed -n 's/^#define HYPRE_RELEASE_VERSION *//p' "$hyp/include/HYPRE_config.h"))"
    echo "Times in seconds, the maximum over the ranks (TinyProfiler). Iterations: summed over the run's solves."
    [ -z "$sets" ] || echo "Settings added to the inputs: $sets"
} >> "$sumfile"
start_line=$(grep -c '' "$sumfile")

for c in $cases; do
    dir=$(case_dir "$c")
    if [ -f "$dir/build-local.sh" ]; then bscript=$dir/build-local.sh; else bscript=$here/build-local.sh; fi
    mkdir -p "$dir/runs"

    # 1. link. run.exe is set aside, so make has only the link step to do, and then put back
    log=$dir/runs/link-$c-hypre-omp.log
    echo; echo "=== $c: link against the OpenMP hypre (log: ${log#"$root"/})"
    mv "$dir/run.exe" "$dir/run.exe.today" || stop "could not set run.exe aside"
    ( cd "$dir" && bash "$bscript" HYPRE_DIR="$hyp" ) > "$log" 2>&1
    status=$?
    [ -f "$dir/run.exe" ] && mv "$dir/run.exe" "$dir/run-hypre-omp.exe"
    mv "$dir/run.exe.today" "$dir/run.exe"
    [ $status -eq 0 ] || stop "the link failed (exit code $status); see ${log#"$root"/}. Your run.exe is back in place"
    n=$(threaded_hypre "$dir/run-hypre-omp.exe")
    [ "$n" -gt 0 ] || stop "run-hypre-omp.exe holds no threaded hypre: build-local.sh probably sets HYPRE_DIR after the arguments it is given. Send me build-local.sh. Your run.exe is back in place"
    echo "linked; threaded loops of hypre in it: $n"

    # 2. run, one after the other
    for r in $runs; do
        parse "$r"
        name=$c-small-$tag
        echo; echo "=== $c: $name"
        if [ $kind = today ]; then exe=$dir/run.exe; else exe=$dir/run-hypre-omp.exe; fi
        if [ $bound -eq 1 ]; then
            launch="mpirun --map-by slot:PE=$T --bind-to core"
            ( cd "$dir" && EXE=$exe OMP_NUM_THREADS=$T OMP_PLACES=cores OMP_PROC_BIND=close MPIRUN="$launch" \
                tests/run_test.sh "tests/inputs.$c-small" "$R" "$name" $sets ) \
                || { echo "note: the bound run failed and is left out; see ${dir#"$root"/}/runs/$name/stdout.txt"; continue; }
        else
            if [ "$T" -gt 1 ]; then launch="mpirun --bind-to none"; else launch="mpirun"; fi
            ( cd "$dir" && EXE=$exe OMP_NUM_THREADS=$T MPIRUN="${MPIRUN:-$launch}" \
                tests/run_test.sh "tests/inputs.$c-small" "$R" "$name" $sets ) \
                || stop "run $name failed; see ${dir#"$root"/}/runs/$name/stdout.txt"
        fi
    done

    # 3. compare and collect
    {
        echo; echo "$c"
        printf '  %-28s %8s %8s %8s %9s  %-18s %s\n' "ranks x threads, hypre" total solve setup "no hypre" iterations compare
    } >> "$sumfile"
    first=""
    for r in $runs; do
        parse "$r"
        rd=$dir/runs/$c-small-$tag
        [ "$(sed -n 's/^exit: *//p' "$rd/run_info.txt" 2>/dev/null)" = 0 ] || continue
        cp "$rd/run_info.txt" "$results/run_info-$c-$tag.txt"
        [ -f "$rd/profile.txt" ] && cp "$rd/profile.txt" "$results/profile-$c-$tag.txt"
        [ -f "$rd/memlog" ] && cp "$rd/memlog" "$results/memlog-$c-$tag"
        old=$dir/runs/$c-small-np$R-$ref
        base=$dir/runs/$c-small-np8-$ref
        [ -d "$base/Input" ] || base=$first
        if [ "$T" -eq 1 ] && [ -z "$sets" ] && [ -d "$old/Input" ]; then
            out=$results/compare-$c-$tag-vs-$ref.txt
            ( cd "$dir" && tests/compare_runs.sh "runs/${old##*/}" "runs/${rd##*/}" ) > "$out" 2>&1
            case $? in 0) v="IDENTICAL to $ref" ;; *) v="DIFFERENT from $ref (expected identical)" ;; esac
        elif [ -n "$base" ]; then
            out=$results/layout-diff-$c-$tag.txt
            ( cd "$dir" && tests/chk_layout_diff.py "runs/${base##*/}" "runs/${rd##*/}" ) > "$out" 2>&1
            v=$(awk '$1 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ { if ($5 + 0 > m) m = $5 + 0; n++ }
                     END { if (n) printf "largest relative difference %.1e from REF", m; else printf "compare failed" }' "$out")
            v=${v/REF/${base##*-small-}}
        else
            v="(no earlier run to compare with)"
        fi
        [ -n "$first" ] || first=$rd
        p=$rd/profile.txt
        tt=$(total "$p"); s=$(region "$p" HypreIJ::GMRES_solve); u=$(region "$p" HypreIJ::GMRES_setup)
        rest=$(awk -v t="$tt" -v s="$s" -v u="$u" 'BEGIN { printf "%.2f", t - s - u }')
        if [ $kind = today ]; then lab="$R x $T, today's"; else lab="$R x $T, OpenMP"; fi
        [ $bound -eq 1 ] && lab="$lab, bound"
        printf '  %-28s %8s %8s %8s %9s  %-18s %s\n' "$lab" "${tt:-?}" "$s" "$u" "$rest" "$(iterations "$rd")" "$v" >> "$sumfile"
    done
done

echo
echo "======================================================================"
tail -n +"$start_line" "$sumfile"
echo
echo "To share the results through the repository:"
echo "  (cd $root && git add ${results#"$root"/} && git commit -m \"Threadripper results: hypre with OpenMP\" && git push)"
exit 0
