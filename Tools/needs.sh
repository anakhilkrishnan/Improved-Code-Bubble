# What the code needs from its libraries. The same on every machine; read by the other scripts here.
#
# A machine file (Tools/machines/) picks one AMReX and one hypre version from the lists below.

# Version, and the commit of that release. A download that is not exactly this commit is refused.
AMREX_URL=https://github.com/AMReX-Codes/amrex.git
AMREX_RELEASES="
24.11   4a6e7c87e1494d10893b36f0d7ce6bf9df19fe0d
26.04   9219ba416b7ba2073dd1b12bf19fdce27391f17b
26.09   a52ca73324ac2c7b65ec04f131e6df99eec9c576
"
HYPRE_URL=https://github.com/hypre-space/hypre.git
HYPRE_RELEASES="
2.30.0  a601d708825555322b9b06f73c83d7b65337a3e3
2.32.0  cb7597ffd998dc5270c2e32025e799e68048b1cd
3.1.0   9dc9e18aed6a945a95f966e57daacfb1c269f6ec
"

# hypre: always with 64-bit cell numbers (--enable-mixedint), MPI, no GPU, as libHYPRE.a.
# AMReX: always 3D, double precision, MPI, no debug, no GPU, as libamrex.a.
# The flavour decides the rest:
#
#   words given to build.sh    threads in our code and AMReX    threads in hypre
#   mpi  (default)             no                               no
#   omp                        yes                              no
#   omp-hypre                  yes                              yes
#   prof, added to any of these: AMReX with its time and memory profilers
#
# With 'omp' results do not depend on the number of threads. With 'omp-hypre' they change at round-off,
# as with another number of ranks, and from 3 threads on also from run to run (docs/r3-openmp.md, 12.2).
#
set_flavour() {     # words -> want_omp, want_hypre_omp, want_prof (yes or no), flavour and amrex_flavour (names)
    want_omp=no want_hypre_omp=no want_prof=no
    local w
    for w in "$@"; do
        case $w in
            mpi)  ;;
            omp)  want_omp=yes ;;
            omp-hypre) want_omp=yes want_hypre_omp=yes ;;
            prof) want_prof=yes ;;
            gpu)  die "the gpu flavour comes with the GPU port" ;;
            *)    die "unknown word '$w' (flavours: mpi, omp, omp-hypre, and prof)" ;;
        esac
    done
    flavour=mpi amrex_flavour=mpi
    [ $want_omp = yes ]       && flavour=omp amrex_flavour=omp
    [ $want_hypre_omp = yes ] && flavour="omp-hypre"
    [ $want_prof = yes ]      && flavour=$flavour-prof amrex_flavour=$amrex_flavour-prof
    return 0
}

# commit of a release:  release_commit "$HYPRE_RELEASES" 2.32.0
release_commit() { echo "$1" | awk -v v="$2" '$1 == v {print $2}'; }

# ---- how we build them ----
hypre_configure() {     # $1: where to install
    # -fopenmp: --with-openmp alone does not add it when CFLAGS is given; hypre then builds without a
    # single threaded loop and without a warning. gnu17: hypre's C code is not valid in C23, the default
    # of GCC 15 and later.
    local omp="" flag=""
    [ $want_hypre_omp = yes ] && omp=--with-openmp flag=" -fopenmp"
    ./configure --prefix="$1" CC=mpicc CXX=mpicxx --with-MPI --enable-mixedint --enable-shared=no $omp \
                CFLAGS="-O3 -fPIC -std=gnu17$flag" CXXFLAGS="-O3 -fPIC$flag"
}
amrex_configure() {     # $1: where to install
    ./configure --dim 3 --prefix "$1" --with-mpi yes --with-omp $want_omp --enable-tiny-profile $want_prof \
                --with-fortran no --enable-fortran-api no || return 1
    # AMReX's configure has no option for the memory profiler
    if [ $want_prof = yes ]; then sed -i '/^TINY_PROFILE = /a MEM_PROFILE = TRUE' GNUmakefile; fi
}
