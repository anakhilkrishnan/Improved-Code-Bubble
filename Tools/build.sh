#!/usr/bin/env bash
# Build the code on this machine, with the libraries it needs. Runs no program of ours.
#
#   Tools/build.sh                 MPI only
#   Tools/build.sh prof            with AMReX's time and memory profilers
#   Tools/build.sh omp             with OpenMP in our code and AMReX; hypre without
#   Tools/build.sh omp-hypre       with OpenMP in hypre too
#   Tools/build.sh gpu             for NVIDIA GPUs, hypre too
#   Tools/build.sh gpu-omp         ... with OpenMP for the loops that are left on the CPU
#   Tools/build.sh omp-hypre prof  'prof' goes with each of them
#
# Options:
#   --case Bubble-Drop     build only this folder of Exec/ (default: all)
#   --jobs N               compile N files at a time (default: BUILD_JOBS of the machine file)
#   --amrex V, --hypre V   another release than the machine file's (one of those in Tools/needs.sh)
#   --deps-only            stop when the libraries are there
#   --clean                compile our code from scratch
#   --test-run             when done, start the short drop test: as a job where there is Slurm, else directly
#
# What it does: finds the machine file, loads its compiler and MPI, looks for AMReX and hypre (as
# Tools/check.sh shows), builds the ones that are missing in <softwares>/bubble-deps, and calls the
# usual GNUmakefile of each case with these paths. The programs are Exec/<case>/run-<flavour>-<commit>.exe;
# an existing one is never overwritten. Beside each is a .build.txt that says how it was made.
# MACHINE=<name> reads Tools/machines/<name>.sh; BUBBLE_DEPS=<folder> sets where libraries are built.

. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

words=() cases=() jobs="" amrex="" hypre="" deps_only=no clean=no test_run=no
while [ $# -gt 0 ]; do
    case $1 in
        -h|--help)   sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 0 ;;
        --case|--jobs|--amrex|--hypre) [ -n "${2:-}" ] || die "$1 needs a value"
            case $1 in --case) cases+=("$(basename "$2")") ;; --jobs) jobs=$2 ;; --amrex) amrex=$2 ;; --hypre) hypre=$2 ;; esac
            shift ;;
        --deps-only) deps_only=yes ;;
        --clean)     clean=yes ;;
        --test-run)  test_run=yes ;;
        -*)          die "unknown option $1 (see --help)" ;;
        *)           words+=("$1") ;;
    esac
    shift
done
set_flavour "${words[@]}"
[ ${#cases[@]} -gt 0 ] || for f in "$top"/Exec/*/GNUmakefile; do cases+=("$(basename "$(dirname "$f")")"); done
for c in "${cases[@]}"; do [ -f "$top/Exec/$c/GNUmakefile" ] || die "no Exec/$c/GNUmakefile"; done

# settings of the login shell must not reach the builds
unset CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS LIBS MAKEFLAGS AMREX_HOME HYPRE_DIR COMPILE_CPP_FLAGS COMPILE_LIB_FLAGS

load_machine
[ -z "$amrex" ] || AMREX_VERSION=$amrex
[ -z "$hypre" ] || HYPRE_VERSION=$hypre
jobs=${jobs:-$BUILD_JOBS}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || die "--jobs $jobs is not a number"
[ -n "$(release_commit "$AMREX_RELEASES" "$AMREX_VERSION")" ] || die "AMReX $AMREX_VERSION is not in Tools/needs.sh"
[ -n "$(release_commit "$HYPRE_RELEASES" "$HYPRE_VERSION")" ] || die "hypre $HYPRE_VERSION is not in Tools/needs.sh"
load_compiler
check_external
code_version
say "$machine: GCC $gcc_version, $mpi_name$([ $want_gpu = no ] || echo ", CUDA $cuda_version for GPU generation $GPU_ARCH"); flavour $flavour; code $code_id"

# The only folders that this script ever removes are its own: inside bubble-deps/ or the build/ of this copy.
remove() {
    case ${1:?} in
        *..*) die "will not remove $1" ;;
        */bubble-deps/?*|"$top"/build/?*) rm -rf "${1:?}" ;;
        *) die "will not remove $1" ;;
    esac
}
# A lock is an empty folder beside the thing that is being built.
locks=()
lock() {
    mkdir "${1:?}.lock" 2>/dev/null || die "another build is using $1 (since $(date -r "$1.lock" '+%F %H:%M' 2>/dev/null)).
       If none is running, a build was killed: remove the empty folder  $1.lock"
    locks+=("$1")
}
unlock() { local l; for l in "${locks[@]}"; do rmdir "${l:?}.lock" 2>/dev/null; done; locks=(); }
trap unlock EXIT
trap 'exit 130' INT TERM
first_errors() { grep -m5 -iE "error[: ]|undefined reference|cannot find|No such file" "$1" | cut -c1-300 | sed 's/^/    /' >&2; }

# ---- libraries ---------------------------------------------------------------------------------

build_library() {       # $1: hypre or amrex.  Builds it in bubble-deps and sets 'built' to its folder
    local lib=$1 LIB version url commit tag src work log deps name d
    if [ $lib = hypre ]; then LIB=HYPRE; else LIB=AMREX; fi
    eval "version=\$${LIB}_VERSION url=\$${LIB}_URL commit=\$(release_commit \"\$${LIB}_RELEASES\" \"\$version\")"
    tag=$version; [ $lib = hypre ] && tag=v$version
    [ $lib = hypre ] || command -v python3 > /dev/null || die "AMReX's configure needs python3. Load it, or add it to load_env in Tools/machines/$machine.sh"
    deps=$(deps_folder) || die "$lib $version is missing, and we may not write in any of: $DEPS_FOLDERS.
       Say where:  BUBBLE_DEPS=/some/folder/bubble-deps Tools/build.sh ..."
    [ "$(basename "$deps")" = bubble-deps ] || die "the folder for our libraries must be named bubble-deps ($deps)"
    mkdir -p "$deps/src" "$deps/work" || die "cannot make $deps"
    name=$(own_name $lib) built=$deps/$name
    lock "$built"
    judge_$lib "$built"
    [ -n "$why" ] || { unlock; return 0; }              # made by another build in the meantime

    # the source of this release, kept for other flavours
    src=$deps/src/$lib-$version
    if [ "$(cd "$src" 2>/dev/null && git rev-parse HEAD 2>/dev/null)" != "$commit" ]; then
        say "  downloading $lib $version"
        remove "$src"
        GIT_TERMINAL_PROMPT=0 git clone --quiet --depth 1 --branch "$tag" "$url" "$src" > "$deps/work/$name-download.log" 2>&1 || {
            tail -3 "$deps/work/$name-download.log" >&2
            remove "$src"
            die "download failed. Without internet here, clone it elsewhere and copy the folder to $src:
       git clone --branch $tag $url $lib-$version"; }
        d=$(cd "$src" && git rev-parse HEAD)
        [ "$d" = "$commit" ] || { remove "$src"; die "$url gave commit $d for $version, expected $commit (Tools/needs.sh)"; }
    fi
    [ -z "$(cd "$src" && git status --porcelain)" ] || die "$src has changed files. Remove the folder; it is downloaded again."

    # build in a copy; install in the final place, because an install stores its own path
    work=$deps/work/$name log=$deps/work/$name.log
    remove "$work"; remove "$built"
    cp -R "$src" "$work" || die "cannot copy $src"
    say "  building $lib $version in $built"
    say "    this takes some minutes; log: $log"
    (   cd "$work" || exit 1
        [ $lib != hypre ] || cd src || exit 1
        ${lib}_configure "$built" && make -j "$jobs" && make install ) > "$log" 2>&1 || { first_errors "$log"; die "building $lib failed, see $log"; }
    remove "$work"
    {   echo "$lib $version, commit $commit, from $url"
        echo "built by $(id -un) on $(hostname), $(date '+%F %H:%M'), with Tools/build.sh of the bubble code ($code_id)"
        echo "GCC $gcc_version, $mpi_name$([ $want_gpu = no ] || echo ", CUDA $cuda_version ($CUDA_HOME), GPU generation $GPU_ARCH"); flavour $flavour"
        echo "mpi folder: $mpi_bin"
        echo "files: $(count_files "$built")"
    } > "$built/manifest.txt"
    judge_$lib "$built"
    [ -z "$why" ] || die "the $lib that was just built does not fit: $why ($built)"
    unlock
}

own=$(deps_folder)
installs=""
for lib in hypre amrex; do
    # our own build first: its name says all, so nothing has to be searched
    dir=${own:-/nowhere}/$(own_name $lib)
    judge_$lib "$dir"
    if [ -n "$why" ]; then
        dir=""
        [ -n "$installs" ] || { say "searching $(search_folders | tr '\n' ' ')"; installs=$(list_installs; echo end); }
        while read -r l d; do
            [ "$l" = $lib ] || continue
            judge_$lib "$d"
            [ -n "$why" ] || { dir=$d; break; }
        done <<< "$installs"
    fi
    if [ -z "$dir" ]; then
        say "no fitting $lib found (to see why: Tools/check.sh ${words[*]})"
        build_library $lib; dir=$built
    fi
    dir=$(real "$dir"); read_$lib "$dir"
    say "$lib $l_version  $l_what  GCC $l_gcc"
    say "    $dir"
    if [ $lib = hypre ]; then hypre_dir=$dir hypre_lib=$l_lib hypre_what="$l_version, $l_what, GCC $l_gcc"
    else amrex_dir=$dir amrex_what="$l_version, $l_what, GCC $l_gcc"; fi
done
[ $deps_only = no ] || exit 0

# ---- our code ----------------------------------------------------------------------------------

bdir=$top/build/$machine/${flavour}_gcc${gcc_version}_${mpi_name}_amrex${AMREX_VERSION}_hypre${HYPRE_VERSION}$([ $want_gpu = no ] || echo "_$gpu_name")
mkdir -p "$bdir" || die "cannot make $bdir"
lock "$bdir"

# make does not notice a changed library, compiler or flag: compare with those of the last build here
{   echo "$amrex_dir $hypre_dir $mpi_bin $mpi_dir"
    md5sum < "$amrex_dir/lib/libamrex.a"; md5sum < "$hypre_lib/libHYPRE.a"
    md5sum < "$amrex_dir/include/AMReX_Config.H"; md5sum < "$hypre_dir/include/HYPRE_config.h"
    md5sum < "$ext/SHA256SUMS"
    [ $want_gpu = no ] || { echo "$CUDA_HOME $CUDA_LIBS_FOLDERS"; md5sum < "$top/Tools/nvcc_as_cxx.sh"; }
    for c in "$top"/Exec/*/GNUmakefile; do no_paths < "$c" | md5sum; done
} > "$bdir/libraries.new"
if [ $clean = yes ] || ! cmp -s "$bdir/libraries.new" "$bdir/libraries.last"; then
    remove "$bdir/obj"; remove "$bdir/bin"
fi
mv "$bdir/libraries.new" "$bdir/libraries.last"
mkdir -p "$bdir/bin"

programs=()
for c in "${cases[@]}"; do
    log=$bdir/$c.log
    say "compiling $c with $jobs jobs; log: ${log#$top/}"
    # the usual GNUmakefile, with other paths. Everything it writes goes to $bdir.
    # BOOST_MATH_STANDALONE: External/ has only the Math part of Boost, which asks for this
    set -- "CXX=mpicxx -DBOOST_MATH_STANDALONE" \
           "AMREX_HOME=$amrex_dir" "HYPRE_DIR=$hypre_dir" "LIB_DIRS=$amrex_dir/lib $hypre_lib" \
           "EIGEN_DIR=$ext/eigen" "BOOST_DIR=$ext/boost-math" "ALGOIM_DIR=$ext/algoim/algoim" \
           "SBUILD_DIR=$bdir/obj/Src" "EBUILD_DIR=$bdir/obj/$c" "TARGET=$bdir/bin/$c.exe"
    if [ $want_gpu = yes ]; then
        # nvcc compiles, mpicxx links (Tools/nvcc_as_cxx.sh, which also has the flags that AMReX would pass on)
        NVCC_STD=$(sed -n 's/^Cflags:.*-std=\(c++[0-9a-z]*\).*/\1/p' "$amrex_dir/lib/pkgconfig/amrex.pc")
        export NVCC_STD NVCC_OPENMP=$want_omp
        set -- "$@" "CXX=$top/Tools/nvcc_as_cxx.sh -DBOOST_MATH_STANDALONE" "COMPILE_CPP_FLAGS=-I$amrex_dir/include" "COMPILE_LIB_FLAGS=-lamrex"
    fi
    t0=$(date +%s)
    ( cd "$top/Exec/$c" && make -j "$jobs" "$@" ) > "$log" 2>&1 || { first_errors "$log"; die "$c did not compile or link, see $log"; }

    # what the finished program will load when it starts, read from the file (it is not started)
    needed=$(readelf -d "$bdir/bin/$c.exe" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
    if grep -qiE 'libHYPRE|libamrex' <<< "$needed"; then die "$c would load a shared hypre or AMReX; see $log"; fi
    has_omp=$(yesno grep -qE 'libgomp|libomp|libiomp' <<< "$needed")
    [ $has_omp = $want_omp ] || die "OpenMP in $c: $has_omp, wanted: $want_omp; see $log"

    # give it its name beside the case. The same program again keeps its name; another one gets a number
    base=$top/Exec/$c/run-$flavour-$code_id n=1 exe=""
    while [ -z "$exe" ]; do
        try=$base$([ $n = 1 ] || echo "-$n").exe
        if [ ! -e "$try" ]; then
            cp "$bdir/bin/$c.exe" "$try.tmp" && mv "$try.tmp" "$try" || die "cannot write $try"
            exe=$try new=yes
        elif cmp -s "$bdir/bin/$c.exe" "$try"; then
            exe=$try new=no; touch "$exe"               # submit_test.sh takes the last one built
        else n=$((n + 1)); fi
    done
    if [ $new = yes ]; then
        {   echo "How $(basename "$exe") was made. A record only: no script reads this file."
            echo
            echo "Built $(date '+%F %H:%M') by $(id -un) on $(hostname) (machine file: $machine)."
            echo "Code: $code_id. Flavour: $flavour."
            [ -z "$code_changes" ] || { echo "Files that differ from that commit:"; echo "$code_changes" | sed 's/^/    /'; }
            echo "Compiler: GCC $gcc_version. MPI: $mpi_name in $mpi_bin."
            [ $want_gpu = no ] || echo "CUDA: $cuda_version in $CUDA_HOME, for GPU generation $GPU_ARCH."
            echo "AMReX: $amrex_what"
            echo "    in $amrex_dir"
            echo "hypre: $hypre_what"
            echo "    in $hypre_dir"
            echo "From External/:$(awk '!/^#/ {printf " %s %.12s,", $1, $2}' "$ext/VERSIONS" | sed 's/,$//')."
            echo "md5 of the program: $(md5sum < "$exe" | cut -d' ' -f1)"
        } > "${exe%.exe}.build.txt"
    fi
    say "    Exec/$c/$(basename "$exe")  ($([ $new = yes ] && echo new || echo unchanged), $(( $(date +%s) - t0 )) s)"
    programs+=("$c $exe")
done
unlock
say "done: compiled and linked. It has not been run; the first job will show that."

# ---- only with --test-run ----------------------------------------------------------------------

if [ $test_run = yes ]; then
    for p in "${programs[@]}"; do
        [ "${p%% *}" = Bubble-Drop ] || continue
        cd "$top/Exec/Bubble-Drop" || exit 2
        exec "$top/Tools/submit_test.sh" --exe "${p#* }" --runs 1 "tests/inputs.drop-$TEST_INPUTS" "check-$(date +%m%d-%H%M)"
    done
    die "--test-run needs the case Bubble-Drop"
fi
