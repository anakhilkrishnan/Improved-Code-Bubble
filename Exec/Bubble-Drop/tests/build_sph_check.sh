#!/usr/bin/env bash
# Build tests/sph_check (R1-10) with the Eigen and Boost that the solver uses:
# EIGEN_DIR and BOOST_DIR from the environment, or else from Exec/Bubble-Drop/GNUmakefile.
#
#   usage:  tests/build_sph_check.sh        (from Exec/Bubble-Drop)
#
# The flags match the solver's (-O3, no -march), so that the check builds the same rows.

set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mk="$here/../GNUmakefile"

get() { awk -v k="$1" '$1 == k && $2 == ":=" {print $3}' "$mk"; }
EIGEN_DIR=${EIGEN_DIR:-$(get EIGEN_DIR)}
BOOST_DIR=${BOOST_DIR:-$(get BOOST_DIR)}

${CXX:-g++} -O3 -std=c++17 \
    -I"$EIGEN_DIR" -I"$BOOST_DIR/include" -I"$here/../../../Src/incFSI" \
    -o "$here/sph_check" "$here/sph_check.cc"
echo "built $here/sph_check (Eigen: $EIGEN_DIR, Boost: $BOOST_DIR/include)"
