#!/usr/bin/env bash
# Build, run and compare the small test cases after a patch, on the Threadripper.
#
#   usage:  bash test_this_patch_on_threadripper.sh [options]
#
# For Bubble-Drop, then Bubble-wall, one step after the other:
#   1. build:   build-local.sh deepclean && build-local.sh
#               (the output is also saved in runs/build-<drop|wall>-p<N>.log)
#   2. run:     the small case at np = 1, then at np = 8 (tests/run_test.sh), into
#               runs/<drop|wall>-small-np<np>-p<N>; with --threads also at T threads per
#               rank, into runs/<drop|wall>-small-np<np>-t<T>-p<N>
#   3. rename:  in each run folder, profile.txt -> profile-<drop|wall>-np<np>[-t<T>]-p<N>.txt
#               and memlog -> memlog-<drop|wall>-np<np>[-t<T>]-p<N>
#   4. compare: each 1-thread run with the newest earlier 1-thread run of the same case and
#               rank count, saved as compare-<drop|wall>-np<np>-p<N>-vs-p<M>.txt; each run at
#               T threads with the 1-thread run of this patch, saved as
#               compare-<drop|wall>-np<np>-t<T>-p<N>-vs-t1.txt (they must be identical:
#               docs/r3-openmp.md, section 4)
# At the end it prints a summary and copies the files to send back (profiles, memlogs,
# compares, the summary) into Exec/results-p<N>/. That folder is tracked by git: commit and
# push it to share the results (the command is printed at the end).
#
# N is the newest patch entry in CHANGES.md, i.e. the patch just applied with git am.
# The earlier run used for the compare is the newest finished run whose folder name ends
# in -p<M> with M < N, made with the same inputs file (no extra settings), the same
# ghost.cut_fit_cache (which changes results at round-off; 3 in the inputs since 0046), the
# same number of ranks and 1 thread per rank. If there is none, the run of 0045 with that
# setting made by test_hypre_openmp_on_threadripper.sh is used, if it is there
# (<drop|wall>-small-np<np>-t1-hypre-today-poly).
#
# Options:
#   --patch NNNN        label the runs with this patch number instead of CHANGES.md's
#   --ref NNNN          compare with the runs of this patch instead of the newest earlier
#   --np "1 8"          rank counts to run, in this order (default: 1 8)
#   --threads "1 4"     threads per rank to run at each rank count (default: 1). Needs a
#                       build with OpenMP; 1 is added if missing, as the threaded runs are
#                       compared with it
#   --case "drop wall"  cases to run, in this order (default: drop wall)
#   --dry-run           check everything and show the plan, then stop (no build, no run)
#
# Only one build or run is going at any time. If a build or a run fails, the script stops
# there, as a chain of && would. A compare that finds differences does not stop it.
# Needs build-local.sh in each case folder (or in Exec/); it is called with the case
# folder as the working directory, and must pass its arguments on to make.
# MPIRUN, EXE and NPFLAG are passed on to tests/run_test.sh, e.g.
#   MPIRUN="mpirun --bind-to none" bash test_this_patch_on_threadripper.sh
# Runs with more than 1 thread use "mpirun --bind-to none" unless MPIRUN is set: by default
# OpenMPI binds a run of 1 or 2 ranks to one core, which all its threads would then share.

set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)     # Exec/
root=$(cd "$here/.." && pwd)            # the repository

patch=""
ref=""
nps="1 8"
threads="1"
cases="drop wall"
dry=0
while [ $# -gt 0 ]; do
    case "$1" in
        --patch|--ref|--np|--threads|--case)
            [ $# -ge 2 ] || { echo "$1 needs a value (try --help)"; exit 2; }
            case "$1" in
                --patch)   patch=$2 ;;
                --ref)     ref=$2 ;;
                --np)      nps=$2 ;;
                --threads) threads=$2 ;;
                --case)    cases=$2 ;;
            esac
            shift 2 ;;
        --dry-run) dry=1; shift ;;
        -h|--help) sed -n '2,48p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (try --help)"; exit 2 ;;
    esac
done

is_patch_number() { case "$1" in [0-9][0-9][0-9][0-9]) return 0 ;; *) return 1 ;; esac; }
is_count() { case "$1" in ''|*[!0-9]*|0*) return 1 ;; *) return 0 ;; esac; }

# ---- the patch number -----------------------------------------------------------------
if [ -z "$patch" ]; then
    patch=$(sed -n 's/^## \([0-9][0-9][0-9][0-9]\):.*/\1/p' "$root/CHANGES.md" 2>/dev/null | sort -n | tail -n 1)
    [ -n "$patch" ] || { echo "no patch entry found in $root/CHANGES.md: give the number with --patch NNNN"; exit 2; }
    source_of_patch="newest entry in CHANGES.md: $(grep -m 1 "^## $patch:" "$root/CHANGES.md")"
else
    source_of_patch="given with --patch"
fi
is_patch_number "$patch" || { echo "--patch: '$patch' is not a 4-digit patch number"; exit 2; }
if [ -n "$ref" ]; then
    is_patch_number "$ref" || { echo "--ref: '$ref' is not a 4-digit patch number"; exit 2; }
    [ "$ref" != "$patch" ] || { echo "--ref is the same patch as the one being tested ($patch)"; exit 2; }
fi
for np in $nps; do
    is_count "$np" || { echo "--np: '$np' is not a number"; exit 2; }
done
threaded=0
for t in $threads; do
    is_count "$t" || { echo "--threads: '$t' is not a number"; exit 2; }
    [ "$t" -gt 1 ] && threaded=1
done
case " $threads " in
    *" 1 "*) ;;
    *) threads="1 $threads"; echo "note: 1 thread added to --threads; the threaded runs are compared with it" ;;
esac

# git 1.8.3 has no 'git -C': change directory in a subshell instead
commit=$(cd "$root" && git rev-parse --short HEAD 2>/dev/null) || commit=unknown
changed=$(cd "$root" && git status --porcelain --untracked-files=no -- Src Exec 2>/dev/null | grep -c '') || true

# ---- the cases ------------------------------------------------------------------------
case_dir() {
    case "$1" in
        drop) echo "$here/Bubble-Drop" ;;
        wall) echo "$here/Bubble-wall" ;;
        *) return 1 ;;
    esac
}
run_name() {        # case, ranks, threads -> run folder name
    if [ "$3" -eq 1 ]; then echo "$1-small-np$2-p$patch"; else echo "$1-small-np$2-t$3-p$patch"; fi
}
run_tag() {         # case, ranks, threads -> the tag appended to profile, memlog and compare files
    if [ "$3" -eq 1 ]; then echo "$1-np$2-p$patch"; else echo "$1-np$2-t$3-p$patch"; fi
}
run_threads() {     # a run folder -> its threads per rank (runs made before 0031 ran 1)
    local t
    t=$(sed -n 's/^threads: *//p' "$1/run_info.txt" 2>/dev/null)
    echo "${t:-1}"
}
has_openmp() {      # an executable -> success if it is linked with OpenMP
    grep -q 'libgomp\|libomp\|libiomp' < <(readelf -d "$1" 2>/dev/null)
}

fit_setting() {     # an inputs file -> its ghost.cut_fit_cache, the last one given (the code's default: 2)
    local v
    v=$(sed -n 's/^ *ghost\.cut_fit_cache *= *\([0-9]*\).*/\1/p' "$1" 2>/dev/null | tail -n 1)
    echo "${v:-2}"
}

# The newest finished earlier 1-thread run of case $1 at $2 ranks; prints its folder, or nothing.
find_ref() {
    local c=$1 np=$2 dir d n inp want best="" bestn=-1
    dir=$(case_dir "$c")
    want=$(fit_setting "$dir/tests/inputs.$c-small")
    for d in "$dir"/runs/*-p[0-9][0-9][0-9][0-9]; do
        [ -f "$d/run_info.txt" ] || continue
        n=${d##*-p}
        if [ -n "$ref" ]; then
            [ "$n" = "$ref" ] || continue
        else
            [ $((10#$n)) -lt $((10#$patch)) ] || continue
        fi
        [ "$(sed -n 's/^nprocs: *//p' "$d/run_info.txt")" = "$np" ] || continue
        [ "$(run_threads "$d")" = "1" ] || continue
        [ "$(sed -n 's/^exit: *//p' "$d/run_info.txt")" = "0" ] || continue
        inp=$(sed -n 's/^inputs: *//p' "$d/run_info.txt")
        case "$inp" in *"(plus:"*) continue ;; esac            # made with extra settings
        [ "$(basename "$inp")" = "inputs.$c-small" ] || continue
        [ -d "$d/Input" ] || continue
        [ -n "$ref" ] || [ "$(fit_setting "$d/inputs")" = "$want" ] || continue
        # the highest patch number; for two runs of the same patch, the later one
        if [ $((10#$n)) -gt $bestn ] || { [ $((10#$n)) -eq $bestn ] && [ "$d/run_info.txt" -nt "$best/run_info.txt" ]; }; then
            best=$d
            bestn=$((10#$n))
        fi
    done
    d=$dir/runs/$c-small-np$np-t1-hypre-today-poly
    if [ -z "$best" ] && [ -z "$ref" ] && [ -d "$d/Input" ] && [ "$(fit_setting "$d/inputs")" = "$want" ] \
       && [ "$(sed -n 's/^exit: *//p' "$d/run_info.txt" 2>/dev/null)" = "0" ]; then
        best=$d
    fi
    echo "$best"
}

ref_patch() {       # a run folder -> the number of its patch
    case "$1" in *-t1-hypre-today-poly) echo 0045 ;; *) echo "${1##*-p}" ;; esac
}
describe_ref() {    # one line: folder name, patch, commit
    echo "${1##*/} (patch $(ref_patch "$1"), commit $(sed -n 's/^commit: *//p' "$1/run_info.txt"))"
}

# ---- check everything before building -------------------------------------------------
problems=0
problem() { echo "  PROBLEM: $1"; problems=$((problems + 1)); }

echo "Patch $patch ($source_of_patch)"
echo "Repository at commit $commit, $changed changed tracked files under Src/ and Exec/"
echo "Ranks: $nps; threads per rank: $threads"
echo
for c in $cases; do
    dir=$(case_dir "$c") || { echo "unknown case '$c' (use drop and/or wall)"; exit 2; }
    echo "$c: ${dir#$root/}"
    if [ ! -d "$dir" ]; then problem "folder not found"; continue; fi
    if [ -f "$dir/build-local.sh" ]; then
        echo "  build:   build-local.sh deepclean && build-local.sh   (${dir#$root/}/build-local.sh)"
    elif [ -f "$here/build-local.sh" ]; then
        echo "  build:   build-local.sh deepclean && build-local.sh   (Exec/build-local.sh)"
    else
        problem "build-local.sh not found in ${dir#$root/}/ or Exec/"
    fi
    [ -f "$dir/tests/inputs.$c-small" ] || problem "tests/inputs.$c-small not found"
    [ -x "$dir/tests/run_test.sh" ]     || problem "tests/run_test.sh not found"
    [ -x "$dir/tests/compare_runs.sh" ] || problem "tests/compare_runs.sh not found"
    for np in $nps; do
        for t in $threads; do
            name=$(run_name "$c" "$np" "$t")
            if [ -e "$dir/runs/$name" ]; then
                problem "runs/$name already exists: remove it, or label this test with --patch"
                continue
            fi
            if [ "$t" -gt 1 ]; then
                echo "  np $np, $t threads: runs/$name, compared with the 1-thread run of this patch"
                continue
            fi
            r=$(find_ref "$c" "$np")
            if [ -n "$r" ]; then
                echo "  np $np:    runs/$name, compared with runs/$(describe_ref "$r")"
            elif [ -n "$ref" ]; then
                echo "  np $np:    runs/$name, no finished run of patch $ref found to compare with"
            else
                echo "  np $np:    runs/$name, no earlier finished run found to compare with"
            fi
        done
    done
done
echo
if [ $problems -gt 0 ]; then
    echo "Stopped before building: $problems problem(s) above."
    exit 2
fi
if [ $dry -eq 1 ]; then
    echo "Dry run: nothing was built or run."
    exit 0
fi

# ---- build, run, rename, compare -------------------------------------------------------
stop() {
    echo
    echo "STOPPED: $1"
    echo "Nothing after this step was started."
    exit 1
}

profile_total() {   # TinyProfiler's total time, the maximum over the ranks
    [ -f "$1" ] && awk -F': ' '/TinyProfiler total time/ { n = split($2, a, / \.\.\. /); print a[n]; exit }' "$1"
}
profile_gmres() {   # hypre's solve, the maximum over the ranks (code no patch has changed)
    [ -f "$1" ] && awk '$1 == "HypreIJ::GMRES_solve" { print $5; exit }' "$1"
}
verdict() {         # the meaning of compare_runs.sh's exit code
    case "$1" in
        0) echo "IDENTICAL" ;;
        1) echo "DIFFERENT (valid data differ)" ;;
        2) echo "MISSING files (did both runs finish?)" ;;
        3) echo "DIFFERENT only in ghost cells, Data.dat or the modes files" ;;
        *) echo "compare failed (exit code $1)" ;;
    esac
}
compare_into() {    # case folder, earlier run, this run, output file, label -> prints the verdict
    local dir=$1 a=$2 b=$3 out=$4 label=$5 res rc
    res=$(cd "$dir" && tests/compare_runs.sh "runs/${a##*/}" "runs/${b##*/}" 2>&1)
    rc=$?
    {
        echo "Compared:  runs/$(describe_ref "$a"), threads per rank: $(run_threads "$a")"
        echo "with:      runs/$(describe_ref "$b"), threads per rank: $(run_threads "$b")"
        echo "case:      ${dir#$root/}, $label"
        echo "date:      $(date)"
        echo
        echo "$res"
        echo
        echo "compare_runs.sh exit code $rc: $(verdict $rc)"
    } > "$out"
    cat "$out" >&2
    cp "$out" "$results/"
    verdict $rc
}

results=$here/results-p$patch      # made when the first run has finished
summary=""
openmp_line=""
start_all=$(date +%s)
echo "Started $(date)"

for c in $cases; do
    dir=$(case_dir "$c")
    if [ -f "$dir/build-local.sh" ]; then bscript=$dir/build-local.sh; else bscript=$here/build-local.sh; fi
    mkdir -p "$dir/runs"

    # 1. build. The objects of Src/ are shared by both cases (Src/obj), so the second
    #    case's deepclean rebuilds them; the first case's run.exe is already linked.
    log=$dir/runs/build-$c-p$patch.log
    echo
    echo "=== $c: build (log: ${log#$root/})"
    marker=$(mktemp)
    ( cd "$dir" && bash "$bscript" deepclean && bash "$bscript" ) 2>&1 | tee "$log"
    status=${PIPESTATUS[0]}
    if [ "$status" -ne 0 ]; then
        rm -f "$marker"
        stop "the $c build failed (exit code $status); see ${log#$root/}"
    fi
    if [ ! "$dir/run.exe" -nt "$marker" ]; then
        rm -f "$marker"
        stop "the $c build finished but did not write a new run.exe; see ${log#$root/}"
    fi
    rm -f "$marker"
    if has_openmp "$dir/run.exe"; then
        openmp_line="$openmp_line $c: yes;"
    else
        openmp_line="$openmp_line $c: no;"
        [ $threaded -eq 0 ] || stop "the $c build has no OpenMP, so it cannot run with --threads \"$threads\" (build-local.sh should point at an AMReX built with USE_OMP = TRUE: docs/r3-openmp.md, section 5)"
    fi

    # 2. run, one after the other
    for np in $nps; do
        for t in $threads; do
            name=$(run_name "$c" "$np" "$t")
            echo
            echo "=== $c: run $name ($np ranks × $t threads)"
            if [ "$t" -gt 1 ]; then
                ( cd "$dir" && OMP_NUM_THREADS=$t MPIRUN="${MPIRUN:-mpirun --bind-to none}" \
                    tests/run_test.sh "tests/inputs.$c-small" "$np" "$name" ) \
                    || stop "run $name failed; see ${dir#$root/}/runs/$name/stdout.txt and log"
            else
                ( cd "$dir" && OMP_NUM_THREADS=1 tests/run_test.sh "tests/inputs.$c-small" "$np" "$name" ) \
                    || stop "run $name failed; see ${dir#$root/}/runs/$name/stdout.txt and log"
            fi
        done
    done

    # 3. rename the profile and the memory log
    mkdir -p "$results"
    for np in $nps; do
        for t in $threads; do
            rd=$dir/runs/$(run_name "$c" "$np" "$t")
            tag=$(run_tag "$c" "$np" "$t")
            if [ -f "$rd/profile.txt" ]; then
                mv "$rd/profile.txt" "$rd/profile-$tag.txt"
                cp "$rd/profile-$tag.txt" "$results/"
            else
                echo "note: no profile.txt in ${rd#$root/} (AMReX built without TinyProfiler?)"
            fi
            if [ -f "$rd/memlog" ]; then
                mv "$rd/memlog" "$rd/memlog-$tag"
                cp "$rd/memlog-$tag" "$results/"
            else
                echo "note: no memlog in ${rd#$root/} (AMReX built without MEM_PROFILE?)"
            fi
        done
    done

    # 4. compare: 1 thread with the earlier patch, more threads with 1 thread
    for np in $nps; do
        rd1=$dir/runs/$(run_name "$c" "$np" 1)
        tag1=$(run_tag "$c" "$np" 1)
        t1=$(profile_total "$rd1/profile-$tag1.txt")
        g1=$(profile_gmres "$rd1/profile-$tag1.txt")
        for t in $threads; do
            rd=$dir/runs/$(run_name "$c" "$np" "$t")
            tag=$(run_tag "$c" "$np" "$t")
            t_new=$(profile_total "$rd/profile-$tag.txt")
            g_new=$(profile_gmres "$rd/profile-$tag.txt")
            echo
            if [ "$t" -gt 1 ]; then
                out=$rd/compare-$tag-vs-t1.txt
                echo "=== $c: compare $t threads with 1 thread (saved in ${out#$root/})"
                v=$(compare_into "$dir" "$rd1" "$rd" "$out" "tests/inputs.$c-small, np = $np, $t threads against 1")
                line="$c np $np, $t threads: $v against 1 thread | run time ${t_new:-?} s (1 thread: ${t1:-?} s) | hypre solve ${g_new:-?} s (1 thread: ${g1:-?} s)"
            else
                r=$(find_ref "$c" "$np")
                if [ -z "$r" ]; then
                    echo "=== $c: ${rd##*/}: no earlier finished run to compare with"
                    line="$c np $np: no earlier run to compare with | run time ${t_new:-?} s | hypre solve ${g_new:-?} s"
                else
                    m=$(ref_patch "$r")
                    out=$rd/compare-$tag-vs-p$m.txt
                    echo "=== $c: compare (saved in ${out#$root/})"
                    v=$(compare_into "$dir" "$r" "$rd" "$out" "tests/inputs.$c-small, np = $np")
                    pref=$(ls "$r"/profile*.txt 2>/dev/null | head -n 1)
                    t_ref=$(profile_total "$pref")
                    g_ref=$(profile_gmres "$pref")
                    line="$c np $np: $v against p$m | run time ${t_new:-?} s (p$m: ${t_ref:-?} s) | hypre solve ${g_new:-?} s (p$m: ${g_ref:-?} s)"
                fi
            fi
            summary="$summary$line"$'\n'
        done
    done
done

end_all=$(date +%s)
{
    echo "Patch $patch ($source_of_patch)"
    echo "Commit $commit, $changed changed tracked files under Src/ and Exec/; host $(hostname)"
    echo "Finished $(date), after $(( (end_all - start_all) / 60 )) min"
    echo "OpenMP build:$openmp_line threads per rank: $threads"
    echo "Times are TinyProfiler totals and hypre's GMRES solve, the maximum over the ranks."
    echo
    printf '%s' "$summary"
} > "$results/summary-p$patch.txt"
echo
echo "======================================================================"
cat "$results/summary-p$patch.txt"
echo
echo "Files to send back, all in ${results#$root/}/:"
ls -1 "$results" | sed 's/^/  /'
echo
echo "To share them through the repository:"
echo "  (cd $root && git add ${results#$root/} && git commit -m \"Threadripper results of patch $patch\" && git push)"
exit 0
