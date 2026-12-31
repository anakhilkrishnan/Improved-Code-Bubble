#!/bin/bash
# The job that submit_test.sh starts; not to be called by hand.
# Arguments: folder of the code, machine, program, number of runs, ranks, threads, inputs [tag] [name=value ...]

set -o pipefail
. "$1/Tools/common.sh" || exit 2        # Slurm runs a copy of this file, so the folder has to be given
MACHINE=$2; exe=$3 runs=$4 np=$5 threads=$6 inputs=$7
shift 7
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 2
load_machine
if gpu_program "$exe"; then use_gpu_nodes; fi
load_env || die "load_env of $machine failed"
run_env

tag=""
if [ $# -gt 0 ] && [[ $1 != *=* ]]; then tag=$1; shift; fi
name=$(basename "$inputs" | sed 's/^inputs[.-]//; s/^drop-//; s/^wall-//')-np$np
[ "$threads" = 1 ] || name=$name-t$threads
name=$name${tag:+-$tag}
if [ $want_gpu = yes ]; then
    # shellcheck disable=SC2046
    set -- $(gpu_settings "$(basename "$exe")") "$@"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

export EXE=$exe NPFLAG=-n OMP_NUM_THREADS=$threads MPIRUN=$LAUNCHER
if [ "$threads" -gt 1 ] || [ $want_gpu = yes ]; then
    export OMP_PLACES=cores OMP_PROC_BIND=close
    MPIRUN="$LAUNCHER $(placement "$np" "$threads" "${SLURM_JOB_NUM_NODES:-1}" ||
        echo "--map-by socket:PE=$threads --bind-to core --report-bindings -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND")"
fi

failed=0
for r in $(seq "$runs"); do
    x=$(echo abcdefghi | cut -c"$r")
    tests/run_test.sh "$inputs" "$np" "$name-$x" "$@" || { failed=1; tail -5 "runs/$name-$x/stdout.txt" 2>/dev/null; }
    [ "$threads" = 1 ] || grep -m 2 'bound to' "runs/$name-$x/stdout.txt" 2>/dev/null
    # keep how the program was made with its results
    cp "${exe%.exe}.build.txt" "runs/$name-$x/" 2>/dev/null
done
[ $failed = 0 ] || die "a run failed; no comparison"
[ "$runs" -ge 2 ] || exit 0
if [ "$threads" -gt 2 ] && [[ $(basename "$exe") == run-omp-hypre* ]]; then
    echo "note: this program's hypre has threads. From 3 threads on two runs differ in the last digits"
    echo "      (docs/r3-openmp.md, section 12.2); to test a change of the code use a program made with 'omp'."
fi | tee "runs/$name-compare.txt"
program=$(comparison_program) || die "the two runs were not compared"
"$program" "runs/$name-a" "runs/$name-b" | tee -a "runs/$name-compare.txt"
