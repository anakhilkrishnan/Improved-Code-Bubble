# The lab's Threadripper workstation (cfdlab-ada2000): no job system, compiler and MPI are in the PATH

is_this_machine() { [ "$HOST" = cfdlab-ada2000 ]; }

# where to look for installed libraries, in this order (read only)
SOFTWARES="/data/mahesh/softwares $HOME/softwares"
# where our own builds go, in <folder>/bubble-deps: the first one that we may write to
DEPS_FOLDERS="/data/mahesh/softwares $HOME/softwares"

AMREX_VERSION=26.04
HYPRE_VERSION=2.30.0
BUILD_JOBS=16           # compile this many files at a time

# tests (Tools/submit_test.sh) run directly
SCHEDULER=none
JOB_NODES=1
CORES_PER_NODE=32
SOCKETS_PER_NODE=1
LAUNCHER=mpirun
TEST_INPUTS=small       # size of the case for build.sh --test-run
