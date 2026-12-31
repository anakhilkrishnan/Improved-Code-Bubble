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

# GPUs, for the flavours gpu and gpu-omp. Without GPU_ARCH these flavours are refused. On a cluster the GPU nodes
# usually need other modules and job options than the CPU nodes; what is not set here is taken from above.
if command -v nvcc > /dev/null; then GPU_ARCH=80; fi      # generation: 70 V100, 80 A100, 89 RTX Ada, 90 H100; several: "70 80"
# load_env_gpu() { module load cuda gcc openmpi; }         # nvcc, GCC and MPI; CUDA_HOME if nvcc is a link or a script
# GPU_AMREX_VERSION=26.12  GPU_HYPRE_VERSION=3.1.0
# GPU_PARTITION=gpu  GPU_NODES=1  GPU_CORES_PER_NODE=48  GPU_JOB_OPTIONS="--gres=gpu:2"  GPU_LAUNCHER=mpirun
GPUS_PER_NODE=1
