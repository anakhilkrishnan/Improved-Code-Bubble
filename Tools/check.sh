#!/usr/bin/env bash
# Show what build.sh would use on this machine, and why. Changes nothing and runs no program of ours.
#
#   Tools/check.sh              for the MPI-only build
#   Tools/check.sh omp prof     for another flavour (words: mpi, omp, omp-hypre, prof)
#
# MACHINE=<name> reads Tools/machines/<name>.sh instead of finding the machine by itself.

. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
case ${1:-} in -h|--help) sed -n '2,7s/^# \{0,1\}//p' "$0"; exit 0 ;; esac
set_flavour "$@"
load_machine
load_compiler
check_external
code_version

say "machine       $machine ($(hostname))"
say "compiler      GCC $gcc_version"
say "MPI           $mpi_name in $mpi_bin"
say "code          $code_id"
say "flavour       $flavour"
say "needs         AMReX $AMREX_VERSION, hypre $HYPRE_VERSION"
say "External/     unchanged:$(awk '!/^#/ {printf " %s %.12s,", $1, $2}' "$ext/VERSIONS" | sed 's/,$//')"
say "searching     $(search_folders | tr '\n' ' ')"
say

fit_hypre="" fit_amrex=""
while read -r lib dir; do
    [ -n "$lib" ] || continue
    judge_$lib "$dir"
    if [ -z "$why" ]; then
        eval "seen=\$fit_$lib"
        if [ -z "$seen" ]; then mark="USE "; eval "fit_$lib=\$dir"; else mark="fits"; fi
    else mark=" -  "; fi
    say "$mark $lib ${l_version:-?}  $l_what  GCC ${l_gcc:-?}"
    say "       $dir"
    [ -z "$why" ] || say "       no: $why"
done <<< "$(list_installs)"
say
deps=$(deps_folder) || deps=""
for lib in hypre amrex; do
    eval "dir=\$fit_$lib"
    if [ -n "$dir" ]; then say "$lib: found"
    elif [ -n "$deps" ]; then say "$lib: build.sh will build it in $deps/$(own_name $lib)"
    else say "$lib: missing, and there is no folder to build it in ($DEPS_FOLDERS)"; fi
done
