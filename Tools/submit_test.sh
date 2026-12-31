#!/usr/bin/env bash
# Run a test case with a program that build.sh made: as a job where there is Slurm, else directly.
# Partition, nodes, launcher and modules come from the machine file, so this is the same on every cluster.
#
#   cd Exec/Bubble-Drop                                  (or Exec/Bubble-wall)
#   ../../Tools/submit_test.sh tests/inputs.drop-medium                 two runs, then compared:
#                                                                       runs/medium-np96-a, -b
#   ../../Tools/submit_test.sh tests/inputs.drop-medium new             ... runs/medium-np96-new-a, -b
#   ../../Tools/submit_test.sh --runs 1 tests/inputs.drop-medium new ghost.singular_check=1
#                                                                       one run, with a setting added
#   ../../Tools/submit_test.sh --threads 4 tests/inputs.drop-medium     fewer ranks, 4 threads each
#
# Options, before the inputs file:
#   --exe FILE       the program (default: the newest run-*.exe that build.sh made here)
#   --nodes N        --ranks N (per node)        --threads N (per rank)
#   --time H:MM:SS   --partition NAME            --runs 1|2
#   --dry-run        only show the command
# By default ranks x threads fills the cores of each node. A program for GPUs (run-gpu*) runs on the GPU nodes,
# one rank per GPU. Uses tests/run_test.sh and compare_checkpoints.cpp.

. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

exe="" nodes="" ranks="" threads=1 time="" partition="" runs=2 dry=no
while [[ ${1:-} == -* ]]; do
    case $1 in
        -h|--help) sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 0 ;;
        --dry-run) dry=yes; shift; continue ;;
        --exe|--nodes|--ranks|--threads|--time|--partition|--runs) [ -n "${2:-}" ] || die "$1 needs a value" ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
    case $1 in --nodes|--ranks|--threads|--runs) [[ $2 =~ ^[1-9][0-9]*$ ]] || die "$1 $2 is not a number" ;; esac
    eval "${1#--}=\$2"
    shift 2
done
[ $# -ge 1 ] || { "$0" --help; exit 2; }
[ -f "$1" ] || die "no inputs file $1 here ($PWD)"
[ -x tests/run_test.sh ] || die "run this in Exec/Bubble-Drop or Exec/Bubble-wall"
load_machine

if [ -z "$exe" ]; then
    exe=$(for r in run-*.build.txt; do [ -x "${r%.build.txt}.exe" ] && echo "${r%.build.txt}.exe"; done | xargs -r ls -t | head -1)
    [ -n "$exe" ] || die "no program from Tools/build.sh here; name one with --exe"
fi
[ -x "$exe" ] || die "no program $exe"
exe=$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")
if [ $threads -gt 1 ] && ! readelf -d "$exe" 2>/dev/null | grep -qE 'libgomp|libomp|libiomp'; then
    die "$(basename "$exe") has no OpenMP, so --threads $threads would leave cores idle. Build with: Tools/build.sh omp"
fi
if gpu_program "$exe"; then
    use_gpu_nodes
    ranks=${ranks:-$GPUS_PER_NODE}
    [ $((ranks % GPUS_PER_NODE)) = 0 ] || [ "$ranks" -lt "$GPUS_PER_NODE" ] || say "note: $ranks ranks share $GPUS_PER_NODE GPUs unevenly"
fi
nodes=${nodes:-$JOB_NODES}
ranks=${ranks:-$((CORES_PER_NODE / threads))}
[ $ranks -gt 0 ] && [ $((ranks * threads)) -le $CORES_PER_NODE ] || die "$ranks ranks x $threads threads do not fit the $CORES_PER_NODE cores of a node"
[ "$runs" = 1 ] || ( load_env > /dev/null 2>&1; comparison_program > /dev/null ) || die "the two runs could not be compared; use --runs 1"
say "$machine: $(basename "$exe"), $nodes node(s) x $ranks ranks x $threads thread(s)"

job=("$top/Tools/job_test.sh" "$top" "$machine" "$exe" "$runs" $((nodes * ranks)) "$threads" "$@")
if [ $SCHEDULER = slurm ]; then
    # shellcheck disable=SC2206
    cmd=(sbatch --job-name=bubble-test --partition="${partition:-$JOB_PARTITION}" --time="${time:-$JOB_TIME}"
         --nodes="$nodes" --ntasks-per-node="$ranks" --cpus-per-task="$threads" $JOB_OPTIONS
         --output=job.%J.out --error=job.%J.err "${job[@]}")
else
    [ "$nodes" = 1 ] || die "$machine has one node"
    cmd=(bash "${job[@]}")
fi
[ $dry = no ] || { printf '%q ' "${cmd[@]}"; echo; exit 0; }
exec "${cmd[@]}"
