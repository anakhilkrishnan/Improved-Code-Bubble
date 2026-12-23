#!/bin/bash
# SLURM job: run one test case twice with run_test.sh, then compare the pair.
#
#   submit from Exec/Bubble-Drop:
#     sbatch tests/slurm_test.sh tests/inputs.drop-medium            -> runs/medium-np96-a, -b
#     sbatch tests/slurm_test.sh tests/inputs.drop-medium base       -> runs/medium-np96-base-a, -b
#     sbatch --partition=<other> --nodes=1 --ntasks=32 tests/slurm_test.sh tests/inputs.drop-medium
#                                                                     -> runs/medium-np32-a, -b
#     sbatch tests/slurm_test.sh tests/inputs.drop-medium c0 ghost.cut_fit_cache=0
#                                       -> runs/medium-np96-c0-a, -b, with the setting added to their inputs
#     RUNS=1 sbatch tests/slurm_test.sh tests/inputs.drop-medium new  -> runs/medium-np96-new-a only, no compare
#     RUNS=1 sbatch --exclusive --ntasks=48 --cpus-per-task=2 tests/slurm_test.sh tests/inputs.drop-medium new
#                                       -> runs/medium-np48-t2-new-a: 48 ranks x 2 threads (a build with OpenMP)
#
# Threads per rank = --cpus-per-task (default 1). With more than 1, each rank gets that many cores of one
# socket, one thread per core, and the script prints where the first ranks were bound.
# The #SBATCH lines below are defaults; options given to sbatch override them.
# The debug partition needs at least 2 nodes / 96 CPUs, hence 96 ranks.
# The compare result is also saved as runs/<name>-compare.txt.
#SBATCH --job-name=incfsi-test
#SBATCH --partition=debug
#SBATCH --time=1:00:00
#SBATCH --nodes=2
#SBATCH --ntasks=96
#SBATCH --output=job.%J.out
#SBATCH --error=job.%J.err

set -uo pipefail

if [ $# -lt 1 ]; then
    sed -n '2,21p' "$0"
    exit 2
fi

# ---- environment: same as the cluster's debug job script ----
export OMPI_MCA_btl_openib_allow_ib=1
export OMPI_MCA_btl_openib_if_include="mlx5_0:1"
ulimit -s unlimited
. /opt/ohpc/admin/lmod/8.1.18/init/bash
module load gnu8/8.3.0
module load openmpi/4.0.5
threads=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=$threads

cd "$SLURM_SUBMIT_DIR" || exit 2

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
    export MPIRUN="mpiexec --map-by socket:PE=$threads --bind-to core --report-bindings -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND"
    exe=${EXE:-$PWD/run.exe}
    if ! grep -q 'libgomp\|libomp\|libiomp' < <(readelf -d "$exe" 2>/dev/null); then
        echo "$exe has no OpenMP, so --cpus-per-task=$threads would leave cores idle: build against an AMReX with USE_OMP = TRUE"
        exit 2
    fi
else
    name=$case_name-np$np${tag:+-$tag}
    export MPIRUN=mpiexec                  # launch exactly as the job script does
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
