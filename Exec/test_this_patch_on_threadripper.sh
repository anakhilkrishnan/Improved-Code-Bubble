#!/usr/bin/env bash
# Build, run and compare the small test cases after a patch, on the Threadripper.
#
#   usage:  bash test_this_patch_on_threadripper.sh [options]
#
# For Bubble-Drop, then Bubble-wall, one step after the other:
#   1. build:   build-local.sh deepclean && build-local.sh
#               (the output is also saved in runs/build-<drop|wall>-p<N>.log)
#   2. run:     the small case at np = 1, then at np = 8 (tests/run_test.sh), into
#               runs/<drop|wall>-small-np<np>-p<N>
#   3. rename:  in each run folder, profile.txt -> profile-<drop|wall>-np<np>-p<N>.txt
#               and memlog -> memlog-<drop|wall>-np<np>-p<N>
#   4. compare: each run with the newest earlier run of the same case and rank count
#               (tests/compare_runs.sh); the result is saved in the run folder as
#               compare-<drop|wall>-np<np>-p<N>-vs-p<M>.txt
# At the end it prints a summary and copies the files to send back (profiles, memlogs,
# compares, the summary) into Exec/results-p<N>/. That folder is tracked by git: commit and
# push it to share the results (the command is printed at the end).
#
# N is the newest patch entry in CHANGES.md, i.e. the patch just applied with git am.
# The earlier run used for the compare is the newest finished run whose folder name ends
# in -p<M> with M < N, made with the same inputs file (no extra settings) and the same
# number of ranks.
#
# Options:
#   --patch NNNN        label the runs with this patch number instead of CHANGES.md's
#   --ref NNNN          compare with the runs of this patch instead of the newest earlier
#   --np "1 8"          rank counts to run, in this order (default: 1 8)
#   --case "drop wall"  cases to run, in this order (default: drop wall)
#   --dry-run           check everything and show the plan, then stop (no build, no run)
#
# Only one build or run is going at any time. If a build or a run fails, the script stops
# there, as a chain of && would. A compare that finds differences does not stop it.
# Needs build-local.sh in each case folder (or in Exec/); it is called with the case
# folder as the working directory, and must pass its arguments on to make.
# MPIRUN, EXE and NPFLAG are passed on to tests/run_test.sh, e.g.
#   MPIRUN="mpirun --bind-to none" bash test_this_patch_on_threadripper.sh

set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)     # Exec/
root=$(cd "$here/.." && pwd)            # the repository

patch=""
ref=""
nps="1 8"
cases="drop wall"
dry=0
while [ $# -gt 0 ]; do
    case "$1" in
        --patch|--ref|--np|--case)
            [ $# -ge 2 ] || { echo "$1 needs a value (try --help)"; exit 2; }
            case "$1" in
                --patch) patch=$2 ;;
                --ref)   ref=$2 ;;
                --np)    nps=$2 ;;
                --case)  cases=$2 ;;
            esac
            shift 2 ;;
        --dry-run) dry=1; shift ;;
        -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (try --help)"; exit 2 ;;
    esac
done

is_patch_number() { case "$1" in [0-9][0-9][0-9][0-9]) return 0 ;; *) return 1 ;; esac; }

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
    case "$np" in ''|*[!0-9]*) echo "--np: '$np' is not a number"; exit 2 ;; esac
done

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

# The newest finished earlier run of case $1 at $2 ranks; prints its folder, or nothing.
find_ref() {
    local c=$1 np=$2 dir d n inp best="" bestn=-1
    dir=$(case_dir "$c")
    for d in "$dir"/runs/*-p[0-9][0-9][0-9][0-9]; do
        [ -f "$d/run_info.txt" ] || continue
        n=${d##*-p}
        if [ -n "$ref" ]; then
            [ "$n" = "$ref" ] || continue
        else
            [ $((10#$n)) -lt $((10#$patch)) ] || continue
        fi
        [ "$(sed -n 's/^nprocs: *//p' "$d/run_info.txt")" = "$np" ] || continue
        [ "$(sed -n 's/^exit: *//p' "$d/run_info.txt")" = "0" ] || continue
        inp=$(sed -n 's/^inputs: *//p' "$d/run_info.txt")
        case "$inp" in *"(plus:"*) continue ;; esac            # made with extra settings
        [ "$(basename "$inp")" = "inputs.$c-small" ] || continue
        [ -d "$d/Input" ] || continue
        # the highest patch number; for two runs of the same patch, the later one
        if [ $((10#$n)) -gt $bestn ] || { [ $((10#$n)) -eq $bestn ] && [ "$d/run_info.txt" -nt "$best/run_info.txt" ]; }; then
            best=$d
            bestn=$((10#$n))
        fi
    done
    echo "$best"
}

describe_ref() {    # one line: folder name, patch, commit
    echo "${1##*/} (patch ${1##*-p}, commit $(sed -n 's/^commit: *//p' "$1/run_info.txt"))"
}

# ---- check everything before building -------------------------------------------------
problems=0
problem() { echo "  PROBLEM: $1"; problems=$((problems + 1)); }

echo "Patch $patch ($source_of_patch)"
echo "Repository at commit $commit, $changed changed tracked files under Src/ and Exec/"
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
        name=$c-small-np$np-p$patch
        if [ -e "$dir/runs/$name" ]; then
            problem "runs/$name already exists: remove it, or label this test with --patch"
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

results=$here/results-p$patch      # made when the first run has finished
summary=""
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

    # 2. run, one after the other
    for np in $nps; do
        name=$c-small-np$np-p$patch
        echo
        echo "=== $c: run $name"
        ( cd "$dir" && tests/run_test.sh "tests/inputs.$c-small" "$np" "$name" ) \
            || stop "run $name failed; see ${dir#$root/}/runs/$name/stdout.txt and log"
    done

    # 3. rename the profile and the memory log
    mkdir -p "$results"
    for np in $nps; do
        rd=$dir/runs/$c-small-np$np-p$patch
        tag=$c-np$np-p$patch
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

    # 4. compare with the earlier run
    for np in $nps; do
        name=$c-small-np$np-p$patch
        rd=$dir/runs/$name
        tag=$c-np$np-p$patch
        line="$c np $np:"
        r=$(find_ref "$c" "$np")
        echo
        if [ -z "$r" ]; then
            echo "=== $c: $name: no earlier finished run to compare with"
            line="$line no earlier run to compare with"
        else
            m=${r##*-p}
            out=$rd/compare-$tag-vs-p$m.txt
            echo "=== $c: compare (saved in ${out#$root/})"
            res=$(cd "$dir" && tests/compare_runs.sh "runs/${r##*/}" "runs/$name" 2>&1)
            rc=$?
            {
                echo "Compared:  runs/$(describe_ref "$r")"
                echo "with:      runs/$(describe_ref "$rd")"
                echo "case:      ${dir#$root/}, tests/inputs.$c-small, np = $np"
                echo "date:      $(date)"
                echo
                echo "$res"
                echo
                echo "compare_runs.sh exit code $rc: $(verdict $rc)"
            } > "$out"
            cat "$out"
            cp "$out" "$results/"
            line="$line $(verdict $rc) against p$m"
        fi
        t_new=$(profile_total "$rd/profile-$tag.txt")
        g_new=$(profile_gmres "$rd/profile-$tag.txt")
        line="$line | run time ${t_new:-?} s"
        if [ -n "$r" ]; then
            pref=$(ls "$r"/profile*.txt 2>/dev/null | head -n 1)
            t_ref=$(profile_total "$pref")
            g_ref=$(profile_gmres "$pref")
            line="$line (p$m: ${t_ref:-?} s) | hypre solve ${g_new:-?} s (p$m: ${g_ref:-?} s)"
        else
            line="$line | hypre solve ${g_new:-?} s"
        fi
        summary="$summary$line"$'\n'
    done
done

end_all=$(date +%s)
{
    echo "Patch $patch ($source_of_patch)"
    echo "Commit $commit, $changed changed tracked files under Src/ and Exec/; host $(hostname)"
    echo "Finished $(date), after $(( (end_all - start_all) / 60 )) min"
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
