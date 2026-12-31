# Rudra: login nodes login*, Slurm

is_this_machine() { [ "$CLUSTER" = rudra20pf-hpc ]; }

load_env() {            # compiler and MPI, for building and for running
    . /home/apps/spack/share/spack/setup-env.sh &&
    spack load hypre@3.1.0/hpmoz2j      # for the Open MPI 5 that comes with it; its hypre has 32-bit cell numbers
}

# where to look for installed libraries, in this order (read only)
SOFTWARES="/scratch/$USER/softwares $HOME/softwares"
# where our own builds go, in <folder>/bubble-deps: the first one that we may write to
DEPS_FOLDERS="/scratch/$USER/softwares $HOME/softwares"

AMREX_VERSION=26.09
HYPRE_VERSION=3.1.0
BUILD_JOBS=8            # compile this many files at a time

# test jobs (Tools/submit_test.sh)
SCHEDULER=slurm
JOB_PARTITION=terai     # debug: 1 hour and 4 nodes at most
JOB_NODES=2
CORES_PER_NODE=48
SOCKETS_PER_NODE=2
JOB_TIME=1:00:00
JOB_OPTIONS="--mem=184320M"     # without it a job gets 20 GB per node
LAUNCHER=mpirun
TEST_INPUTS=medium      # size of the case for build.sh --test-run

# ---- GPU nodes: flavours gpu and gpu-omp ----
load_env_gpu() {        # from env-rudra.sh: NVIDIA's HPC SDK 25.11 (CUDA 13 and HPC-X, its Open MPI) with GCC 13.4
    need_module &&
    module purge &&
    module load spack &&
    . /home/apps/spack/share/spack/setup-env.sh &&
    module load nvhpc-hpcx-cuda13/25.11 &&
    spack load gcc@13.4.0/azyvhui || return 1
    [ "$(gcc -dumpfullversion)" = 13.4.0 ] || { echo "gcc is $(gcc -dumpfullversion), not 13.4.0" >&2; return 1; }
    local t
    for t in mpicxx nvcc; do
        case $(command -v $t) in */hpc_sdk/*) ;; *) echo "$t is not from NVIDIA's HPC SDK: $(command -v $t)" >&2; return 1 ;; esac
    done
    export OMPI_CC=gcc OMPI_CXX=g++     # this MPI's own choice is nvc++
}
GPU_ARCH=80                 # A100
GPU_AMREX_VERSION=26.12
GPU_HYPRE_VERSION=3.1.0
GPU_PARTITION=gpu           # Tools/check.sh gpu shows what Slurm says about the GPU nodes
GPU_NODES=1
GPUS_PER_NODE=2
GPU_CORES_PER_NODE=48
GPU_JOB_OPTIONS="--gres=gpu:2 --mem=184320M"
GPU_LAUNCHER=mpirun
