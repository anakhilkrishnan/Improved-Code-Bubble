#!/usr/bin/env bash
# Run one regression/profiling case into its own directory.
#
#   usage:  tests/run_test.sh <inputs-file> <nprocs> <run-name> [name=value ...]
#   e.g.    tests/run_test.sh tests/inputs.drop-small 1 small-np1-a
#           tests/run_test.sh tests/inputs.drop-small 1 small-np1-c0 ghost.cut_fit_cache=0
#
# Settings given as name=value after the run name are appended to the run's copy of
# the inputs file (a later line overrides an earlier one) and listed in run_info.txt.
# Run it from Exec/Bubble-Drop (where run.exe is built). Results go to
# runs/<run-name>/. Optional environment variables:
#   EXE=/path/to/run.exe      executable (default: ./run.exe)
#   MPIRUN=mpirun             launcher (default: mpirun)
#   NPFLAG=-np                flag placed before <nprocs> (default: -np)
#   OMP_NUM_THREADS=4         threads per rank, for a build with OpenMP (default: 1)
# On the cluster, submit tests/slurm_test.sh instead; it calls this script.

set -uo pipefail

if [ $# -lt 3 ]; then
    sed -n '2,18p' "$0"
    exit 2
fi

inputs=$1
np=$2
name=$3
shift 3
extra=("$@")                 # (the ${a[@]+...} forms below keep bash 4.2 with set -u happy when empty)
for kv in ${extra[@]+"${extra[@]}"}; do
    case "$kv" in
        *=*) ;;
        *) echo "extra setting '$kv' is not of the form name=value"; exit 2 ;;
    esac
done
exe=${EXE:-$PWD/run.exe}
mpirun_cmd=${MPIRUN:-mpirun}
npflag=${NPFLAG--np}
threads=${OMP_NUM_THREADS:-1}
case "$threads" in ''|*[!0-9]*|0*) echo "OMP_NUM_THREADS='$threads' is not a thread count"; exit 2 ;; esac

[ -x "$exe" ]    || { echo "run.exe not found at $exe (build it, or set EXE=...)"; exit 2; }
[ -f "$inputs" ] || { echo "inputs file not found: $inputs"; exit 2; }

dir=runs/$name
[ -e "$dir" ] && { echo "$dir already exists: pick another run name or remove it"; exit 2; }

exe=$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")
mkdir -p "$dir/Output"
cp "$inputs" "$dir/inputs"
extra_txt="${extra[*]+${extra[*]}}"
if [ -n "$extra_txt" ]; then
    echo "" >> "$dir/inputs"
    echo "# ---- added by run_test.sh ----" >> "$dir/inputs"
    for kv in ${extra[@]+"${extra[@]}"}; do echo "${kv%%=*} = ${kv#*=}" >> "$dir/inputs"; done
fi
cd "$dir" || exit 2

# what was run, so profiles from different patch levels can be told apart
srcdir=$(dirname "$exe")
# 'git -C' needs git 1.8.5 or later (the cluster has 1.8.3), so each git call changes
# directory in its own subshell instead; "unknown" when git or the repository is missing
commit=$(cd "$srcdir" 2>/dev/null && git rev-parse --short HEAD 2>/dev/null) || commit=unknown
if gitstatus=$(cd "$srcdir" 2>/dev/null && git status --porcelain -- ../../Src . 2>/dev/null); then
    changes="$(printf '%s' "$gitstatus" | grep -c '') files"
else
    changes=unknown
fi
{
    echo "date:    $(date)"
    echo "host:    $(hostname)"
    echo "nprocs:  $np"
    echo "inputs:  $inputs${extra_txt:+ (plus: $extra_txt)}"
    echo "exe:     $exe"
    echo "commit:  $commit"
    echo "local changes: $changes"
    echo "exe md5: $(md5sum "$exe" 2>/dev/null | cut -d' ' -f1)"
    echo "built by: $(readelf -p .comment "$exe" 2>/dev/null | sed -n 's/^ *\[ *[0-9a-f]*\] *//p' | sort -u | paste -sd ';' -)"
    echo "launch:  $mpirun_cmd $npflag $np"
    echo "threads: $threads"
    echo "openmp:  $(grep -q 'libgomp\|libomp\|libiomp' < <(readelf -d "$exe" 2>/dev/null) && echo yes || echo no)"
    echo "load at start: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null) (1, 5, 15 min averages; $(nproc 2>/dev/null) cores)"
    echo "cpu:     $(lscpu 2>/dev/null | sed -n 's/^Model name: *//p')"
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        echo "slurm:   job $SLURM_JOB_ID, partition ${SLURM_JOB_PARTITION:-?}, nodes ${SLURM_JOB_NODELIST:-?}"
    fi
} > run_info.txt

export OMP_NUM_THREADS=$threads

start=$(date +%s)
$mpirun_cmd $npflag "$np" "$exe" inputs > stdout.txt 2>&1
status=$?
end=$(date +%s)

echo "exit:    $status" >> run_info.txt
echo "wall:    $((end - start)) s" >> run_info.txt
echo "load at end: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null)" >> run_info.txt

echo "run $name finished with exit code $status in $((end - start)) s"
[ -f profile.txt ] || echo "note: no profile.txt (was AMReX built with TINY_PROFILE?)"
exit $status
