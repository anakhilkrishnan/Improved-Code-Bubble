# Regression and profiling tests (Bubble-wall)

Two short runs of your regular Bubble-wall setup (the inputs you sent on 2026-12-15: one bubble, radius 1, centre at height 2 above the wall, `P_interface0 = 100`, 8 levels). Physics, solver, level-set and AMR settings are unchanged; each inputs file lists exactly what differs at the top.

| Case | Levels (`max_level`) | Finest spacing | Steps (regrids) | Where | Ranks |
|---|---|---|---|---|---|
| `inputs.wall-small`  | 6 (5) | 1/32, 32 cells per bubble radius | 8 (steps 4, 8) | Threadripper | 1 and 8 |
| `inputs.wall-medium` | 8 (7), as your runs | 1/128, 128 cells per bubble radius | 12 (steps 4, 8, 12) | cluster | 96 on the debug partition |

Both start fresh (`Restart = false`) and switch the region tagging off: your runs tag the region only at the initialisation, and `tag_region_max_level` is not read by the code, so a fresh start would refine the whole region to the finest level until the first regrid (`docs/bubble-wall.md`). The levels then follow the bubble from the start, as in your runs after their first regrid. The modal analysis is off, as in your runs.

The scripts (`run_test.sh`, `compare_runs.sh`, `chk_diff.py`, `chk_layout_diff.py`, `memlog_to_csv.py`, `slurm_test.sh`) are links to those in `Exec/Bubble-Drop/tests`; how to build, run, compare and what to send back is in `Exec/Bubble-Drop/tests/README.md`. Everything there applies here, run from `Exec/Bubble-wall` instead of `Exec/Bubble-Drop`. On the Threadripper, `Exec/test_this_patch_on_threadripper.sh` builds, runs and compares both cases in one go (section 5 there).

## Build

From `Exec/Bubble-wall`, against the same AMReX install as for Bubble-Drop (`build3d-tp`, or `build3d-tpmp` for the memory report):

```bash
cd Exec/Bubble-wall
make -j 16 AMREX_HOME=/scratch/mecpra/softwares/amrex/24.11/build3d-tpmp
```

The objects of `Src/` are shared with Bubble-Drop (`Src/obj`); only `main.cpp` has its own (`Exec/Bubble-wall/obj`). With the same install, the second case therefore only compiles `main.cpp` and links. A switch to another AMReX install needs `make deepclean` first, as for Bubble-Drop.

## The first check: Round 1 on Bubble-wall

Round 1 was checked on Bubble-Drop only (2 levels, no wall). This case runs the same code over 6 or 8 levels and next to a wall, so the first runs compare the 0008 build (the baseline's arithmetic) with the current one:
- **0008 against the current code with `ghost.cut_fit_cache = 1`:** must be identical (that setting reproduces the old cut-cell fits bit for bit);
- **the current default against `ghost.cut_fit_cache = 0`:** must be identical (the agreed exception of R1-3b).

A 0008 tree next to the repository, without touching it (works with any git, the cluster's 1.8.3 included):

```bash
c08=$(git log --format=%h -n1 --grep='^B9: ErrorCheck values start at zero')
mkdir ../solver-0008 && git archive "$c08" | tar -x -C ../solver-0008
cd ../solver-0008/Exec/Bubble-wall && make -j 16 AMREX_HOME=<the same install> && cd -
```

Threadripper, from `Exec/Bubble-wall`:

```bash
tests/run_test.sh tests/inputs.wall-small 1 wsmall-np1-p0019
tests/run_test.sh tests/inputs.wall-small 1 wsmall-np1-p0019-c0 ghost.cut_fit_cache=0
tests/run_test.sh tests/inputs.wall-small 1 wsmall-np1-p0019-c1 ghost.cut_fit_cache=1
EXE=<path to solver-0008>/Exec/Bubble-wall/run.exe tests/run_test.sh tests/inputs.wall-small 1 wsmall-np1-p0008
# the same four at np = 8 (names wsmall-np8-...)

tests/compare_runs.sh runs/wsmall-np1-p0019 runs/wsmall-np1-p0019-c0    # expect IDENTICAL, exit 0
tests/compare_runs.sh runs/wsmall-np1-p0008 runs/wsmall-np1-p0019-c1    # expect IDENTICAL, exit 0
```

Run each compare on its own line (not chained with `&&`): a compare that finds a difference stops a chain. The "different inputs files" warning is expected where the runs had different extra settings.

Cluster, from `Exec/Bubble-wall`, one run each (`RUNS=1`):

```bash
RUNS=1 sbatch tests/slurm_test.sh tests/inputs.wall-medium p0019
EXE=<path to solver-0008>/Exec/Bubble-wall/run.exe RUNS=1 sbatch tests/slurm_test.sh tests/inputs.wall-medium p0008
```

The second gives the baseline's profile of this case, to measure what Round 1 did for it; a third run with `ghost.cut_fit_cache=1` (tag `p0019-c1`) would add the identical-output check at np = 96.

Rough times (unmeasured here): `wall-small` several minutes at np = 1; `wall-medium` a few minutes at np = 96, more with the 0008 build.
