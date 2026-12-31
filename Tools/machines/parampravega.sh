# Param Pravega (SERC, IISc): login nodes login*, Slurm

is_this_machine() { [ "$CLUSTER" = parampravega ]; }

load_env() {            # compiler and MPI, for building and for running
    . /opt/ohpc/admin/lmod/8.1.18/init/bash &&
    module load gnu8/8.3.0 &&
    module load openmpi/4.0.5
}
run_env() {             # needed in jobs only
    export OMPI_MCA_btl_openib_allow_ib=1
    export OMPI_MCA_btl_openib_if_include="mlx5_0:1"
    ulimit -s unlimited
}

# where to look for installed libraries, in this order (read only)
SOFTWARES="/scratch/$USER/softwares $HOME/softwares"
# where our own builds go, in <folder>/bubble-deps: the first one that we may write to
DEPS_FOLDERS="/scratch/$USER/softwares $HOME/softwares"

AMREX_VERSION=24.11     # later ones (26.09) ask for C++20, which GCC 8.3 does not know
HYPRE_VERSION=2.32.0
BUILD_JOBS=8            # compile this many files at a time

# test jobs (Tools/submit_test.sh)
SCHEDULER=slurm
JOB_PARTITION=debug     # needs at least 2 nodes and 96 cores; 1 hour at most
JOB_NODES=2
CORES_PER_NODE=48
SOCKETS_PER_NODE=2
JOB_TIME=1:00:00
JOB_OPTIONS="--exclusive"
LAUNCHER=mpiexec
TEST_INPUTS=medium      # size of the case for build.sh --test-run

# ---- GPU nodes: flavours gpu and gpu-omp ----
load_env_gpu() {        # from env-pravega.sh: NVIDIA's HPC SDK 23.9 (CUDA 12.2 and its Open MPI) with GCC 11.2
    . /opt/ohpc/admin/lmod/8.1.18/init/bash &&
    module purge &&
    module load spack/0.17 &&
    . /home-ext/apps/spack/share/spack/setup-env.sh &&
    module load nvhpc/23.9-gcc-13.1.0-go44 &&
    module load gcc/11.2.0-gcc-4.8.5-yqde || return 1
    local sdk mpi                       # the 12.2 below belongs to nvhpc/23.9
    sdk=$(dirname "$(dirname "$(command -v nvc++)")")/..
    mpi=$sdk/comm_libs/12.2/openmpi4/openmpi-4.1.5
    [ -d "$mpi/bin" ] && [ -d "$sdk/cuda/12.2" ] || { echo "not there: $mpi or $sdk/cuda/12.2" >&2; return 1; }
    export PATH=$mpi/bin:$PATH LD_LIBRARY_PATH=$mpi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    export CUDA_HOME=$sdk/cuda/12.2
    export OMPI_CC=gcc OMPI_CXX=g++     # this MPI's own choice is nvc++
}
run_env_gpu() { ulimit -s unlimited; }
GPU_ARCH="70 80"            # 70: V100, 80: A100. Leaving out the one that is not there halves the compile time
GPU_AMREX_VERSION=26.12
GPU_HYPRE_VERSION=3.1.0
GPU_PARTITION=gpu           # Tools/check.sh gpu shows what Slurm says about the GPU nodes
GPU_NODES=1
GPUS_PER_NODE=2
GPU_CORES_PER_NODE=40
GPU_JOB_OPTIONS="--exclusive --gres=gpu:2"
GPU_LAUNCHER=mpirun
