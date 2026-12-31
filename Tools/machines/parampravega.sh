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
