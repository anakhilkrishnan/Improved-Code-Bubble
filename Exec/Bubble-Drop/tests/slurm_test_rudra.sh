#!/bin/bash
# SLURM job: run one test case twice with run_test.sh, then compare the pair.
# Version for the Rudra cluster (partition terai, 48 cores per node, libraries from spack). Runs run-0048.exe.
#
#   submit from Exec/Bubble-Drop (or Exec/Bubble-wall), where run-0048.exe and tests/ are:
#     sbatch tests/slurm_test_rudra.sh tests/inputs.drop-medium      -> runs/medium-np96-a, -b
#     sbatch tests/slurm_test_rudra.sh tests/inputs.drop-medium base -> runs/medium-np96-base-a, -b
#     sbatch --nodes=1 --ntasks-per-node=32 tests/slurm_test_rudra.sh tests/inputs.drop-medium
#                                                                     -> runs/medium-np32-a, -b
#     sbatch tests/slurm_test_rudra.sh tests/inputs.drop-medium c2 ghost.cut_fit_cache=2
#                                       -> runs/medium-np96-c2-a, -b, with the setting added to their inputs
#     RUNS=1 sbatch tests/slurm_test_rudra.sh tests/inputs.drop-medium new
#                                       -> runs/medium-np96-new-a only, no compare
#     EXE=$PWD/run.exe sbatch tests/slurm_test_rudra.sh tests/inputs.drop-medium old
#                                       -> the same with another executable (default: ./run-0048.exe)
#
# Threads per rank = --cpus-per-task (default 1). With more than 1, lower --ntasks-per-node so that
# ranks x threads fits the 48 cores of a node. Threaded runs use Open MPI's options to place the
# ranks; they have not been tried on this cluster.
# The #SBATCH lines below are defaults; options given to sbatch override them.
# The compare result is also saved as runs/<name>-compare.txt.
#SBATCH --job-name=incfsi-test
#SBATCH --partition=terai
#SBATCH --time=1:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=48
#SBATCH --mem=184320M
#SBATCH --output=job.%J.out
#SBATCH --error=job.%J.err

set -uo pipefail        # no -e: the second run and the compare should still report if the first run fails

if [ $# -lt 1 ]; then
    sed -n '2,/^#SBATCH/{/^#SBATCH/!p}' "$0"
    exit 2
fi

# ---- environment: the same as this cluster's job script ----
source /home/apps/spack/share/spack/setup-env.sh || exit 2
spack load hypre@3.1.0/hpmoz2j || exit 2
spack load eigen@3.4.1/fbwjo56 || exit 2
spack load boost@1.90.0/ed6rqn4 || exit 2
export HYPRE_DIR=/home/apps/spack/opt/spack/linux-cascadelake/hypre-3.1.0-hpmoz2jwyskua74mwwejnsx7un3ugx5h
export LD_LIBRARY_PATH=${HYPRE_DIR}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
threads=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=$threads

cd "$SLURM_SUBMIT_DIR" || exit 2
export EXE=${EXE:-$PWD/run-0048.exe}   # run_test.sh runs $EXE

# ---- the pair of runs ----
inputs=$1
shift
tag=""
if [ $# -gt 0 ] && [[ "$1" != *=* ]]; then tag=$1; shift; fi
extra=("$@")                           # name=value settings for run_test.sh
runs=${RUNS:-2}
np=$SLURM_NTASKS
case_name=$(basename "$inputs" | sed 's/^inputs\.drop-//; s/^inputs\.//')
if [ "$threads" -gt 1 ]; then
    name=$case_name-np$np-t$threads${tag:+-$tag}
    # each rank gets $threads cores of one socket; -x hands the settings to the ranks on the other nodes
    export OMP_PLACES=cores OMP_PROC_BIND=close
    export MPIRUN="mpirun --map-by socket:PE=$threads --bind-to core --report-bindings -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND"
    if ! grep -q 'libgomp\|libomp\|libiomp' < <(readelf -d "$EXE" 2>/dev/null); then
        echo "$EXE has no OpenMP, so --cpus-per-task=$threads would leave cores idle: build against an AMReX with USE_OMP = TRUE"
        exit 2
    fi
else
    name=$case_name-np$np${tag:+-$tag}
    export MPIRUN=mpirun                   # launch exactly as the job script does
fi
export NPFLAG=-n
show_binding() { [ "$threads" -gt 1 ] && grep -m 2 'bound to' "runs/$1/stdout.txt"; return 0; }

tests/run_test.sh "$inputs" "$np" "$name-a" ${extra[@]+"${extra[@]}"}; status_a=$?
show_binding "$name-a"
if [ "$runs" = 1 ]; then
    echo "RUNS=1: one run only, no compare"
    exit $status_a
fi
tests/run_test.sh "$inputs" "$np" "$name-b" ${extra[@]+"${extra[@]}"}; status_b=$?

if [ $status_a -ne 0 ] || [ $status_b -ne 0 ]; then
    echo "a run failed (exit codes $status_a, $status_b); compare skipped"
    exit 1
fi

tests/compare_runs.sh "runs/$name-a" "runs/$name-b" | tee "runs/$name-compare.txt"
