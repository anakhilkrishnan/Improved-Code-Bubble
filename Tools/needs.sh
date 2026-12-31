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

# hypre: always with 64-bit cell numbers (--enable-mixedint), MPI, no OpenMP, no GPU, as libHYPRE.a.
#   Also in the OpenMP flavour: there the threads work in our code and in AMReX.
# AMReX: always 3D, double precision, MPI, no debug, no GPU, as libamrex.a. The flavour decides the rest:
#
#   words given to build.sh    OpenMP   time and memory profilers
#   mpi  (default)             no       no
#   prof                       no       yes
#   omp                        yes      no
#   omp prof                   yes      yes
#
set_flavour() {     # words -> want_omp, want_prof (yes or no), flavour (its name)
    want_omp=no want_prof=no
    local w
    for w in "$@"; do
        case $w in
            mpi)  ;;
            omp)  want_omp=yes ;;
            prof) want_prof=yes ;;
            gpu)  die "the gpu flavour comes with the GPU port" ;;
            *)    die "unknown word '$w' (flavours: mpi, prof, omp)" ;;
        esac
    done
    flavour=mpi
    [ $want_omp = yes ]  && flavour=omp
    [ $want_prof = yes ] && flavour=$flavour-prof
    return 0
}

# commit of a release:  release_commit "$HYPRE_RELEASES" 2.32.0
release_commit() { echo "$1" | awk -v v="$2" '$1 == v {print $2}'; }

# ---- how we build them ----
hypre_configure() {     # $1: where to install
    # gnu17: hypre's C code is not valid in C23, the default of GCC 15 and later
    ./configure --prefix="$1" CC=mpicc CXX=mpicxx --with-MPI --enable-mixedint --enable-shared=no \
                CFLAGS="-O3 -fPIC -std=gnu17" CXXFLAGS="-O3 -fPIC"
}
amrex_configure() {     # $1: where to install
    ./configure --dim 3 --prefix "$1" --with-mpi yes --with-omp $want_omp --enable-tiny-profile $want_prof \
                --with-fortran no --enable-fortran-api no || return 1
    # AMReX's configure has no option for the memory profiler
    if [ $want_prof = yes ]; then sed -i '/^TINY_PROFILE = /a MEM_PROFILE = TRUE' GNUmakefile; fi
}
