# Functions shared by build.sh, check.sh and the test scripts. Not to be run by itself.
# Written for bash 4.2 and git 1.8.3, the oldest on our machines.

top=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ext=$top/External
die()  { echo "error: $*" >&2; exit 2; }
say()  { echo "$*"; }
real() { readlink -f "$1" 2>/dev/null || echo "$1"; }

. "$top/Tools/needs.sh"

# ---- the machine -------------------------------------------------------------------------------

cluster_name() { echo "${SLURM_CLUSTER_NAME:-$(scontrol show config 2>/dev/null | awk '/^ClusterName/ {print $3}')}"; }

load_machine() {        # finds the machine file and reads it; MACHINE=<name> overrides the search
    local f
    machine=${MACHINE:-}
    CLUSTER=$(cluster_name) HOST=$(hostname -s 2>/dev/null)
    if [ -z "$machine" ]; then
        for f in "$top"/Tools/machines/*.sh; do
            if ( is_this_machine() { false; }; . "$f"; is_this_machine ) > /dev/null 2>&1; then
                machine=$(basename "$f" .sh); break
            fi
        done
    fi
    machine=${machine:-generic}
    [ -f "$top/Tools/machines/$machine.sh" ] || die "no Tools/machines/$machine.sh"
    load_env() { :; }; run_env() { :; }     # both optional in a machine file
    . "$top/Tools/machines/$machine.sh"
}

load_compiler() {       # the machine's modules, then what the compiler and MPI say about themselves
    load_env || die "the environment of $machine could not be loaded (load_env in Tools/machines/$machine.sh)"
    local c
    for c in mpicc mpicxx make git strings nm readelf; do
        command -v $c > /dev/null || die "$c not found. Load a compiler and MPI first, or do it in load_env of Tools/machines/$machine.sh"
    done
    gcc_version=$(mpicxx -dumpfullversion -dumpversion 2>/dev/null)
    [[ $gcc_version =~ ^[0-9]+(\.[0-9]+)*$ ]] || die "mpicxx does not tell its compiler version"
    mpicxx --version 2>/dev/null | grep -qiE 'g\+\+|gcc|free software' || say "note: mpicxx is not GCC; this has not been tried"
    mpi_dir=$(dirname "$(real "$(command -v mpicc)")")       # tells two MPI installs apart
    mpi_bin=$(cd "$(dirname "$(command -v mpicc)")" && pwd -P)
    # asking the compiler wrapper starts no MPI program
    mpi_name=$(mpicxx --showme:version 2>/dev/null | sed -n 's/.*Open MPI \([0-9.a-z]*\).*/openmpi\1/p')
    mpi_libs=$(mpicxx --showme:libdirs 2>/dev/null)
    [ -n "$mpi_name" ] || { mpi_name=mpi; mpi_libs=$(mpicxx -show 2>/dev/null | tr ' ' '\n' | sed -n 's/^-L//p'); }
}

# ---- reading what an installed library says about itself ---------------------------------------

defined()  { grep -qE "^#define +$2( |\$)" "$1" 2>/dev/null; }
value()    { grep -E "^#define +$2 " "$1" 2>/dev/null | head -1 | awk '{print $3}' | tr -d '"'; }
gcc_of()   { strings -a "$1" 2>/dev/null | grep -m1 -oE "GCC: \(.*\) [0-9.]+" | awk '{print $NF}'; }
yesno()    { if "$@"; then echo yes; else echo no; fi; }
major()    { echo "${1%%.*}"; }

# The two read_* functions set the facts of an install; the two judge_* functions set 'why', the
# reasons against it. An install fits when 'why' is empty. Nothing is compiled or run.
no() { why="${why:+$why; }$*"; }

judge_common() {        # $1: folder, $2: library file
    [ "$(major "$l_gcc")" = "$(major "$gcc_version")" ] || no "built with GCC ${l_gcc:-?}"
    case $l_mpi in same) ;; other) no "built with another MPI" ;; *) no "does not show which MPI it was built with" ;; esac
    # our own installs have a manifest; it is written last and counts the files
    if [[ $1 == */bubble-deps/* ]]; then
        local n; n=$(sed -n 's/^files: //p' "$1/manifest.txt" 2>/dev/null)
        [ -n "$n" ] || no "not finished"
        [ -z "$n" ] || [ "$(count_files "$1")" = "$n" ] || no "files are missing"
    fi
}
count_files() { find "$1" -type f ! -name manifest.txt | wc -l | tr -d ' '; }

read_hypre() {          # $1: folder with include/ and lib/
    local h=$1/include/HYPRE_config.h log p c
    l_lib=$1/lib; [ -f "$l_lib/libHYPRE.a" ] || l_lib=$1/lib64
    l_version=$(value "$h" HYPRE_RELEASE_VERSION)
    l_64=$(yesno defined "$h" HYPRE_MIXEDINT)
    l_omp=$(yesno defined "$h" HYPRE_USING_OPENMP)
    # the header only says what configure was asked for; the library shows whether it has threaded loops
    l_loops=$(yesno grep -qE ' (GOMP_parallel|__kmpc_fork_call)$' < <(nm "$l_lib/libHYPRE.a" 2>/dev/null))
    l_gpu=$(yesno grep -qE '^#define +HYPRE_USING_(GPU|CUDA|HIP|SYCL|DEVICE_OPENMP)( |$)' "$h")
    l_static=$(yesno test -f "$l_lib/libHYPRE.a")
    l_gcc=$(gcc_of "$l_lib/libHYPRE.a")
    # hypre does not store its MPI. Ours is in the manifest. An install made inside its source folder has
    # configure's log beside it: the MPI was the first mpicc in the PATH listed there.
    l_mpi=unknown l_stale=no
    log=$1/../config.log
    if [ -f "$1/manifest.txt" ]; then
        l_mpi=other; [ "$(sed -n 's/^mpi folder: //p' "$1/manifest.txt")" = "$mpi_bin" ] && l_mpi=same
    elif [ -f "$log" ]; then
        c=$(grep -m1 -E '^ +\$ .*configure' "$log" | tr ' ' '\n' | tr -d "'" | sed -n 's/^CC=//p' | tail -1)
        if [[ $c == /* ]]; then p=$(dirname "$c")
        else for p in $(sed -n 's/^PATH: //p' "$log"); do [ -x "$p/mpicc" ] && break; p=""; done; fi
        [ -n "$p" ] && { l_mpi=other; [ "$(cd "$p" 2>/dev/null && pwd -P)" = "$mpi_bin" ] && l_mpi=same; }
        # configured again after the library was made: header and library may disagree
        [ "$log" -nt "$l_lib/libHYPRE.a" ] && l_stale=yes
    fi
    l_what="$(if [ $l_64 = yes ]; then echo 64-bit; else echo 32-bit; fi)$([ $l_omp = yes ] && echo ', OpenMP')$([ $l_gpu = yes ] && echo ', GPU')"
}
judge_hypre() {
    [ -f "$1/include/HYPRE_config.h" ] || { why="not there"; return; }
    read_hypre "$1"; why=""
    [ "$l_version" = "$HYPRE_VERSION" ] || no "version ${l_version:-?}, not $HYPRE_VERSION"
    [ $l_64 = yes ]     || no "32-bit cell numbers"
    [ $l_omp = $want_hypre_omp ] || no "$([ $l_omp = yes ] && echo with || echo without) OpenMP"
    [ $l_gpu = no ]     || no "built for GPUs"
    [ $l_static = yes ] || { no "no libHYPRE.a"; return; }
    [ $l_loops = $l_omp ] || no "$([ $l_omp = yes ] && echo "configured with OpenMP but compiled without -fopenmp" || echo "compiled with -fopenmp but not configured for it")"
    [ $l_stale = no ]   || no "configured again after it was built"
    judge_common "$1"
}

read_amrex() {
    local h=$1/include/AMReX_Config.H pc=$1/lib/pkgconfig/amrex.pc d m
    l_lib=$1/lib
    l_version=$(sed -n '1s/^# AMReX Version: *//p' "$pc" 2>/dev/null)
    l_dim=$(value "$h" AMREX_SPACEDIM)
    l_mpiuse=$(yesno defined "$h" AMREX_USE_MPI)
    l_omp=$(yesno defined "$h" AMREX_USE_OMP)
    l_tiny=$(yesno defined "$h" AMREX_TINY_PROFILING)
    l_mem=$(yesno defined "$h" AMREX_MEM_PROFILING)
    l_gpu=$(yesno defined "$h" AMREX_USE_GPU)
    l_float=$(yesno grep -qE '^#define +(AMREX_USE_FLOAT|BL_USE_FLOAT|AMREX_SINGLE_PRECISION_PARTICLES)( |$)' "$h")
    l_debug=$(yesno defined "$h" AMREX_DEBUG)
    l_static=$(yesno test -f "$l_lib/libamrex.a")
    l_gcc=$(gcc_of "$l_lib/libamrex.a")
    l_mpi=unknown                           # amrex.pc has the library folder of the MPI
    for d in $(sed -n 's/^Libs: *//p' "$pc" 2>/dev/null | tr ' ' '\n' | sed -n 's/^-L//p' | grep -v libdir); do
        [ $l_mpi = same ] || l_mpi=other
        for m in $mpi_libs; do [ "$(real "$d")" = "$(real "$m")" ] && l_mpi=same; done
    done
    l_what="${l_dim}D$([ $l_mpiuse = yes ] && echo ', MPI')$([ $l_omp = yes ] && echo ', OpenMP')$([ $l_tiny = yes ] && echo ', time profiler')$([ $l_mem = yes ] && echo ', memory profiler')$([ $l_gpu = yes ] && echo ', GPU')$([ $l_debug = yes ] && echo ', debug')"
}
judge_amrex() {
    [ -f "$1/include/AMReX_Config.H" ] || { why="not there"; return; }
    read_amrex "$1"; why=""
    [ "$l_version" = "$AMREX_VERSION" ] || no "version ${l_version:-?}, not $AMREX_VERSION"
    [ "$l_dim" = 3 ]           || no "${l_dim:-?}D"
    [ $l_mpiuse = yes ]        || no "without MPI"
    [ $l_omp = $want_omp ]     || no "$([ $l_omp = yes ] && echo with || echo without) OpenMP"
    [ $l_tiny = $want_prof ]   || no "$([ $l_tiny = yes ] && echo with || echo without) the time profiler"
    [ $l_mem = $want_prof ]    || no "$([ $l_mem = yes ] && echo with || echo without) the memory profiler"
    [ $l_gpu = no ]            || no "built for GPUs"
    [ $l_float = no ]          || no "single precision"
    [ $l_debug = no ]          || no "debug build"
    [ $l_static = yes ]        || { no "no libamrex.a"; return; }
    judge_common "$1"
}

# ---- finding installs --------------------------------------------------------------------------

SEARCH_DEPTH=7
search_folders() {      # the folders of the machine file that exist, each once
    local d r seen=" "
    for d in $SOFTWARES $DEPS_FOLDERS; do
        r=$(real "$d"); [ -d "$r" ] || continue
        case $seen in *" $r "*) ;; *) seen="$seen$r "; echo "$r" ;; esac
    done
}
list_installs() {       # "hypre <folder>" and "amrex <folder>", one per line, in the order of the search folders
    local d f r
    for d in $(search_folders); do
        find "$d" -maxdepth $SEARCH_DEPTH \( -name .git -o -name tmp_build_dir -o -path '*/bubble-deps/work' -o -path '*/bubble-deps/src' \) -prune -o \
             \( -path '*/include/HYPRE_config.h' -o -path '*/include/AMReX_Config.H' \) -print 2>/dev/null | LC_ALL=C sort |
        while read -r f; do
            r=${f%/include/*}
            case $f in *HYPRE_config.h) echo "hypre $r" ;; *) echo "amrex $r" ;; esac
        done
    done
}

deps_folder() {         # where our own builds go: the first folder in which we may write; makes nothing
    local d p
    if [ -n "${BUBBLE_DEPS:-}" ]; then echo "$BUBBLE_DEPS"; return; fi
    for d in $DEPS_FOLDERS; do
        p=$d; [ -d "$p" ] || p=$(dirname "$p")          # softwares/ may be new, the folder above it not
        if [ -d "$p" ] && [ -w "$p" ]; then
            [ -d "$d/bubble-deps" ] && [ ! -w "$d/bubble-deps" ] && continue
            echo "$d/bubble-deps"; return
        fi
    done
    return 1
}
own_name() {            # the name of our own build says how it was made
    case $1 in
        hypre) echo "hypre-${HYPRE_VERSION}_gcc${gcc_version}_${mpi_name}_64bit$([ $want_hypre_omp = yes ] && echo _omp)" ;;
        amrex) echo "amrex-${AMREX_VERSION}_gcc${gcc_version}_${mpi_name}_$amrex_flavour" ;;
    esac
}

check_external() {      # are the files in External/ the ones that were committed?
    ( cd "$ext" && sha256sum --quiet -c SHA256SUMS ) > /dev/null 2>&1 ||
        die "files in External/ differ from External/SHA256SUMS. Restore them:  git checkout -- External   (details: cd External && sha256sum -c SHA256SUMS | grep -v OK)"
}

# ---- which version of our code this is ---------------------------------------------------------

no_paths() { grep -vE '^ *(AMREX_HOME|HYPRE_DIR|ALGOIM_DIR|EIGEN_DIR|BOOST_DIR|LIB_DIRS) *[:?]?='; }
code_version() {        # sets code_id (a commit, with "-changed" if files differ from it) and code_changes (those files)
    local f
    code_changes=""
    if [ "$(cd "$top" && git rev-parse --show-toplevel 2>/dev/null)" = "$(cd "$top" && pwd -P)" ]; then
        code_id=$(cd "$top" && git rev-parse --short=7 HEAD)
        code_changes=$(cd "$top" && {
            git diff --name-only HEAD -- Src 'Exec/*.cpp' 'Exec/*.H'
            git ls-files --others --exclude-standard -- Src 'Exec/*.cpp' 'Exec/*.H'
            # everyone's GNUmakefile has their own library paths, which build.sh does not use: leave those out
            for f in $(git diff --name-only HEAD -- 'Exec/*/GNUmakefile'); do
                [ "$(git show "HEAD:$f" | no_paths)" = "$(no_paths < "$f")" ] || echo "$f"
            done; } 2>/dev/null | sort -u)
        [ -z "$code_changes" ] || code_id=$code_id-changed
    else        # a copy without git; 'git archive' has written the commit into Tools/COMMIT
        code_id=$(cat "$top/Tools/COMMIT" 2>/dev/null)
        [[ $code_id =~ ^[0-9a-f]{7,40}$ ]] && code_id=${code_id:0:7}-copy || code_id=copy
        code_changes="(a copy without git: changes cannot be seen)"
    fi
}

# ---- starting a run ----------------------------------------------------------------------------

# Options for Open MPI that put the ranks evenly on the sockets of all nodes and give each rank its own
# cores: neighbouring ranks side by side, $2 cores each. -x hands the settings to the other nodes.
placement() {           # $1: ranks in all, $2: threads per rank, $3: nodes.  Empty if it does not divide evenly
    local places=$(( $3 * ${SOCKETS_PER_NODE:-0} ))
    [ $places -gt 0 ] && [ $(( $1 % places )) = 0 ] || return 1
    [ $(( $1 / places * $2 )) -le $(( CORES_PER_NODE / SOCKETS_PER_NODE )) ] || return 1
    echo "--map-by ppr:$(( $1 / places )):socket:PE=$2 --bind-to core --report-bindings -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND"
}

# names used by submit_list.sh and job_list.sh, the same as those of submit_test.sh
case_name() { basename "$1" | sed 's/^inputs[.-]//; s/^drop-//; s/^wall-//'; }
run_name()  { echo "np$1$([ "$2" = 1 ] || echo "-t$2")-$3"; }                   # ranks, threads, tag
finished()  { grep -q '^exit: *0$' "$1/run_info.txt" 2>/dev/null; }             # a folder of run_test.sh
program_pattern() { echo "/run-$1-([0-9a-f]{7}(-changed|-copy)?|copy)(-[0-9]+)?\.exe$"; }     # $1: flavour
newest_program() {      # $1: folder in Exec/, $2: flavour
    local f
    f=$(ls -t "$1"/run-"$2"-*.exe 2>/dev/null | grep -E "$(program_pattern "$2")" | head -1)
    [ -n "$f" ] && echo "$f"
}
boxes_of() {            # number of boxes on each level, from a checkpoint of the run: 64/512
    local h b=""
    for h in "$1"/InputR/*/Level_*/P_H; do      # fifth line of a field's header: "(512 0"
        [ -f "$h" ] && b=$b${b:+/}$(awk 'NR == 5 {gsub(/\(/, ""); print $1; exit}' "$h")
    done
    echo "$b"
}
build_words() { case $1 in *-prof) echo "$(build_words "${1%-prof}") prof" ;; *) echo "$1" ;; esac; }

# ---- comparing two runs ------------------------------------------------------------------------

# Tools/compare_checkpoints.cpp, compiled when it is missing or older than its source. Needs the machine's
# compiler (load_env). Nothing is run here: safe on a login node.
comparison_program() {
    local src=$top/Tools/compare_checkpoints.cpp exe=$top/build/$machine/compare_checkpoints cxx
    if [ ! -x "$exe" ] || [ "$src" -nt "$exe" ]; then
        cxx=$(mpicxx --showme:command 2>/dev/null) || cxx=g++
        mkdir -p "$top/build/$machine" &&
        $cxx -O2 -std=c++17 -o "$exe.new" "$src" > "$exe.log" 2>&1 && mv "$exe.new" "$exe" ||
            { echo "the comparison program does not compile, see $exe.log" >&2; return 1; }
    fi
    echo "$exe"
}
