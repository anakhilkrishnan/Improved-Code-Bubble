#!/bin/bash
# The compiler for the flavours gpu and gpu-omp. build.sh gives it to the usual GNUmakefile as CXX; not to be
# called by hand. The GNUmakefile knows one compiler for three jobs, CUDA needs two:
#
#   compile a file (-c), list its dependencies (-MM)     nvcc, which takes every .cpp file as CUDA code (-x cu)
#   link the program                                     mpicxx as for the CPU, plus NVIDIA's libraries
#
# From build.sh: CUDA_HOME, GPU_ARCH (numbers of the GPU generations), CUDA_LIBS_FOLDERS (folders with
# NVIDIA's libraries), NVCC_STD (the C++ standard that AMReX asks for), NVCC_OPENMP (yes or no).

args=() job=link
for a in "$@"; do
    case $a in
        -c|-MM) job=compile; args+=("$a") ;;
        -std=*|--std=*) ;;                                  # one standard for all files: NVCC_STD
        *) args+=("$a") ;;
    esac
done
omp=(); [ "$NVCC_OPENMP" = yes ] && omp=(-fopenmp)

if [ $job = link ]; then
    libs=()
    # rpath: the program finds these libraries by itself. The driver's libcuda.so, which only GPU nodes have, is not needed
    for d in $CUDA_LIBS_FOLDERS; do libs+=("-L$d" "-Wl,-rpath,$d"); done
    exec mpicxx "${args[@]}" "${omp[@]}" "${libs[@]}" -lcusparse -lcusolver -lcublas -lcurand -lcudart -ldl -lrt -lpthread
fi

arch=()
for g in $GPU_ARCH; do arch+=(--generate-code "arch=compute_$g,code=sm_$g"); done
# AMReX's own flags for nvcc (Tools/GNUMake/comps/nvcc.mak), without the ones for single precision and debugging.
# The first --Werror stops a kernel that calls a CPU function, the second one that reads a class member through
# the CPU's pointer: both would compile and then crash on the GPU.
# EIGEN_NO_CUDA: Eigen stays on the CPU.
# shellcheck disable=SC2046
exec "$CUDA_HOME/bin/nvcc" -x cu -ccbin=g++ -std="${NVCC_STD:-c++17}" -m64 "${arch[@]}" -maxrregcount=255 \
    --expt-relaxed-constexpr --expt-extended-lambda --forward-unknown-to-host-compiler \
    --Werror cross-execution-space-call --Werror ext-lambda-captures-this \
    -Xcudafe --diag_suppress=esa_on_defaulted_function_ignored \
    -Xcudafe --diag_suppress=implicit_return_from_non_void_function \
    -DEIGEN_NO_CUDA $(mpicxx --showme:compile 2>/dev/null) "${omp[@]}" "${args[@]}"
