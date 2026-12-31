# Any other computer: uses the compiler and MPI that are in the PATH.
# To add a machine, copy this file to <name>.sh and change what differs; build.sh and check.sh find it by
# is_this_machine. $CLUSTER is the name of the Slurm cluster (empty without Slurm), $HOST the short host name.

is_this_machine() { false; }        # e.g.  [ "$HOST" = my-computer ]

# load_env() { module load gcc openmpi; }      # compiler and MPI, for building and for running
# run_env()  { ulimit -s unlimited; }          # needed in jobs only

# where to look for installed libraries, in this order (read only)
SOFTWARES="$HOME/softwares"
# where our own builds go, in <folder>/bubble-deps: the first one that we may write to
DEPS_FOLDERS="$HOME/softwares"

AMREX_VERSION=24.11                 # one of those in Tools/needs.sh
HYPRE_VERSION=2.32.0
BUILD_JOBS=4                        # compile this many files at a time

# tests (Tools/submit_test.sh)
SCHEDULER=none                      # slurm, or none: run directly
# JOB_PARTITION=debug  JOB_TIME=1:00:00  JOB_OPTIONS=""      # with Slurm
JOB_NODES=1
CORES_PER_NODE=$(nproc 2>/dev/null || echo 4)
SOCKETS_PER_NODE=1
LAUNCHER=mpirun
TEST_INPUTS=small                   # size of the case for build.sh --test-run
