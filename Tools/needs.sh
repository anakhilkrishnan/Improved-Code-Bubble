# What the code needs from its libraries. The same on every machine; read by the other scripts here.
#
# A machine file (Tools/machines/) picks one AMReX and one hypre version from the lists below.

# Version, and the commit of that release. A download that is not exactly this commit is refused.
AMREX_URL=https://github.com/AMReX-Codes/amrex.git
AMREX_RELEASES="
24.11   4a6e7c87e1494d10893b36f0d7ce6bf9df19fe0d
26.04   9219ba416b7ba2073dd1b12bf19fdce27391f17b
26.09   a52ca73324ac2c7b65ec04f131e6df99eec9c576
26.12   db5d6cd20249c0a559d10361e5b5c05d45b3e9eb
"
HYPRE_URL=https://github.com/hypre-space/hypre.git
HYPRE_RELEASES="
2.30.0  a601d708825555322b9b06f73c83d7b65337a3e3
2.32.0  cb7597ffd998dc5270c2e32025e799e68048b1cd
3.1.0   9dc9e18aed6a945a95f966e57daacfb1c269f6ec
"

# hypre: always with 64-bit cell numbers (--enable-mixedint) and MPI, as libHYPRE.a.
# AMReX: always 3D, double precision, MPI, no debug, as libamrex.a.
# The flavour decides the rest:
#
#   words given to build.sh    threads in our code and AMReX    threads in hypre    NVIDIA GPUs
#   mpi  (default)             no                               no                  no
#   omp                        yes                              no                  no
#   omp-hypre                  yes                              yes                 no
#   gpu                        no                               no                  all three
#   gpu-omp                    the loops that are left on       no                  all three
#                              the CPU
#   prof, added to any of these: AMReX with its time and memory profilers
#
# With 'omp' results do not depend on the number of threads. With 'omp-hypre' they change at round-off,
# as with another number of ranks, and from 3 threads on also from run to run (docs/r3-openmp.md, 12.2).
# With 'gpu' they agree with the CPU's to round-off (docs/r3-gpu-port.md).
#
set_flavour() {     # words -> want_omp, want_hypre_omp, want_gpu, want_prof (yes or no), flavour and amrex_flavour (names)
    want_omp=no want_hypre_omp=no want_gpu=no want_prof=no
    local w
    for w in "$@"; do
        case $w in
            mpi)  ;;
            omp)  want_omp=yes ;;
            omp-hypre) want_omp=yes want_hypre_omp=yes ;;
            prof) want_prof=yes ;;
            gpu)  want_gpu=yes ;;
            gpu-omp) want_gpu=yes want_omp=yes ;;
            *)    die "unknown word '$w' (flavours: mpi, omp, omp-hypre, gpu, gpu-omp, and prof)" ;;
        esac
    done
    flavour=mpi amrex_flavour=mpi
    [ $want_omp = yes ]       && flavour=omp amrex_flavour=omp
    [ $want_hypre_omp = yes ] && flavour="omp-hypre"
    if [ $want_gpu = yes ]; then
        [ $want_hypre_omp = no ] || die "hypre has threads or a GPU, not both"
        flavour=gpu; [ $want_omp = no ] || flavour=gpu-omp
        amrex_flavour=$flavour
    fi
    [ $want_prof = yes ]      && flavour=$flavour-prof amrex_flavour=$amrex_flavour-prof
    return 0
}

# commit of a release:  release_commit "$HYPRE_RELEASES" 2.32.0
release_commit() { echo "$1" | awk -v v="$2" '$1 == v {print $2}'; }

# ---- how we build them ----
# For GPUs, Tools/common.sh (load_compiler) has set CUDA_HOME, the folder of the CUDA toolkit, and the machine
# file GPU_ARCH, the numbers of the GPU generations to compile for (70: V100, 80: A100, 90: H100).
hypre_configure() {     # $1: where to install
    if [ $want_gpu = yes ]; then
        local cuda
        cuda=$(cuda_in_one_folder "$deps/cuda-$cuda_version-links") || return 1
        # --enable-mixedint, not --enable-bigint, is the 64-bit option that works with CUDA.
        # --without-umpire: from 3.0 on hypre asks for this library, to reuse GPU memory instead of asking the
        # driver again for each array. Our code gives hypre such a pool (HypreIJ.cpp), so it is not needed
        ./configure --prefix="$1" CC=mpicc CXX=mpicxx --with-MPI --enable-mixedint --enable-shared=no \
                    --with-cuda --with-cuda-home="$cuda" --with-gpu-arch="$GPU_ARCH" --without-umpire \
                    CFLAGS="-O3 -fPIC -std=gnu17" CXXFLAGS="-O3 -fPIC"
        return
    fi
    # -fopenmp: --with-openmp alone does not add it when CFLAGS is given; hypre then builds without a
    # single threaded loop and without a warning. gnu17: hypre's C code is not valid in C23, the default
    # of GCC 15 and later.
    local omp="" flag=""
    [ $want_hypre_omp = yes ] && omp=--with-openmp flag=" -fopenmp"
    ./configure --prefix="$1" CC=mpicc CXX=mpicxx --with-MPI --enable-mixedint --enable-shared=no $omp \
                CFLAGS="-O3 -fPIC -std=gnu17$flag" CXXFLAGS="-O3 -fPIC$flag"
}
amrex_configure() {     # $1: where to install
    local cuda=()
    # without AMReX's own linear solvers: we use hypre, and nvcc takes long for them
    [ $want_gpu = no ] || cuda=(--with-cuda yes --cuda-arch "$GPU_ARCH" --enable-linear-solver no)
    ./configure --dim 3 --prefix "$1" --with-mpi yes --with-omp $want_omp --enable-tiny-profile $want_prof \
                --with-fortran no --enable-fortran-api no "${cuda[@]}" || return 1
    # each file's GPU code is complete by itself, so that the program links with the usual linker
    if [ $want_gpu = yes ]; then sed -i '/^USE_CUDA = /a USE_GPU_RDC = FALSE' GNUmakefile; fi
    # AMReX's configure has no option for the memory profiler
    if [ $want_prof = yes ]; then sed -i '/^TINY_PROFILE = /a MEM_PROFILE = TRUE' GNUmakefile; fi
}
