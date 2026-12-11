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
#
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
    sed -n '2,15p' "$0"
    exit 2
fi

# ---- environment: same as the cluster's debug job script ----
export OMPI_MCA_btl_openib_allow_ib=1
export OMPI_MCA_btl_openib_if_include="mlx5_0:1"
ulimit -s unlimited
. /opt/ohpc/admin/lmod/8.1.18/init/bash
module load gnu8/8.3.0
module load openmpi/4.0.5
export OMP_NUM_THREADS=1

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
name=$case_name-np$np${tag:+-$tag}

export MPIRUN=mpiexec NPFLAG=-n        # launch exactly as the job script does

tests/run_test.sh "$inputs" "$np" "$name-a" ${extra[@]+"${extra[@]}"}; status_a=$?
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
