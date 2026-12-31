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
