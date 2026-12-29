#!/bin/bash
# Does the surface roughening come from the level-set rebuild (reinitialisation)? See README.md in this folder.
#
#   git checkout scratch/reinit-frequency
#   bash Exec/Bubble-Drop/scratch/reinit-frequency/run.sh
#
# Settings (in front of the command):  NP=8   ranks per run
#                                      JOBS=4 runs at the same time (JOBS x NP cores)
# Everything is built and run in tmp_build_dir/reinit-frequency at the top of the repository (ignored by git), so your
# own builds and runs are left alone. Start it again after a stop: finished builds and runs are skipped.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
np=${NP:-8}
jobs=${JOBS:-4}
bl=$repo/Exec/Bubble-Drop/build-local.sh
[ -f "$bl" ] || { echo "not found: $bl (your build script)"; exit 2; }
work=$repo/tmp_build_dir/reinit-frequency
mkdir -p "$work" || exit 1
export OMP_NUM_THREADS=1

build() {       # name, commit
    local d=$work/$1
    [ -x "$d/Exec/Bubble-Drop/run.exe" ] && { echo "$1: already built"; return 0; }
    mkdir -p "$d"
    (cd "$repo" && git archive "$2") | tar x -C "$d" || { echo "$1: could not unpack commit $2"; return 1; }
    if [ "$1" = original ]; then
        # three "#pragma omp" lines of the original do not compile with an OpenMP build of AMReX (Gpu:: without amrex::).
        # They are ignored without OpenMP, and change nothing with one thread.
        sed -i -E '/#pragma omp/ s/([( ])Gpu::notInLaunchRegion/\1amrex::Gpu::notInLaunchRegion/' "$d/Src/incFSI/incFSI_AMR.cpp"
    fi
    cp "$bl" "$d/Exec/Bubble-Drop/"
    echo "$1: building (log: $work/build-$1.log)"
    (cd "$d/Exec/Bubble-Drop" && bash ./build-local.sh) > "$work/build-$1.log" 2>&1
    [ -x "$d/Exec/Bubble-Drop/run.exe" ] || { echo "$1: BUILD FAILED, please send $work/build-$1.log"; return 1; }
}
build original 384edbf || exit 1        # the authors' code as first received
build scratch HEAD || exit 1            # this branch: main plus the test switches

run() {         # version, run name, settings ...
    local v=$1 n=$2 d=$work/run-$2 st
    shift 2
    grep -qs '^exit 0' "$d/done.txt" && { echo "$n: already done"; return 0; }
    rm -rf "${d:?}"
    mkdir -p "$d/Output" "$d/Input" "$d/InputR"
    cp "$here/inputs.poles" "$d/inputs"
    printf '%s\n' "$@" >> "$d/inputs"
    echo "$n: started $(date +%H:%M)"
    (cd "$d" && mpirun -np "$np" --bind-to none "$work/$v/Exec/Bubble-Drop/run.exe" inputs > out.txt 2>&1)
    st=$?
    echo "exit $st, $np ranks" > "$d/done.txt"
    echo "$n: finished $(date +%H:%M), exit $st"
}
next() { while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do sleep 2; done; }
next; run original original-cfl0.1  "cfl_diff = 0.1" &
next; run original original-cfl0.05 "cfl_diff = 0.05" &
next; run scratch main-cfl0.1       "cfl_diff = 0.1" &
next; run scratch main-cfl0.05      "cfl_diff = 0.05" &
next; run scratch every4-cfl0.05    "cfl_diff = 0.05" "test.reinit_every = 4" &
next; run scratch every16-cfl0.05   "cfl_diff = 0.05" "test.reinit_every = 16" &
next; run scratch times4-cfl0.1     "cfl_diff = 0.1" "test.reinit_times = 4" &
wait

cd "$work" && tar czf "$repo/tmp_build_dir/reinit-frequency-results.tar.gz" build-*.log $(ls -d run-*/{Data.dat,inputs,log*,out.txt,done.txt,Output/Interface-*} 2> /dev/null)
echo "Please send $repo/tmp_build_dir/reinit-frequency-results.tar.gz ($(du -h "$repo/tmp_build_dir/reinit-frequency-results.tar.gz" | cut -f1))"
