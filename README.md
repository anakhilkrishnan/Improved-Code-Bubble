# incFSI_Multiphase-divfree-eigen (optimised version)

3D incompressible multiphase solver (AMReX + hypre), with the performance and parallel-scaling work applied.
It solves the same equations with the same discretisation as the original code. The optimisations change results
only at round-off level or within the pressure solver's tolerance, with one exception: the ghost cells outside a
wall, a correction that matters only when an interface comes close to a domain boundary (`SETTINGS.md`).

**The inputs files set the newest version of every routine. `SETTINGS.md` says what each one does and how to go
back to an older one for a test.**

## Layout

    Src/                          solver sources
    Exec/Bubble-Drop/inputs       bubble inside a drop (has an exact solution; ErrorCheck = true)
    Exec/Bubble-wall/inputs-Actual  one to 25 bubbles above a wall at ZLO. It has Restart = true: set
                                  Restart = false to start without a checkpoint
    Exec/*/tests/                 short versions of both cases, and scripts to run and compare them (README.md there)
    SETTINGS.md                   the newest versions and how to roll them back
    CHANGES.md                    every change, what it does to the results and how it was checked
    docs/                         one note per topic; start with docs/README.md

## Build

Requirements:
- an MPI C++17 compiler (`mpicxx`);
- **AMReX 24.08 or later** (3D, MPI, installed with `./configure`). Earlier releases have an error in the
  divergence-free interpolation between levels, which this solver uses (fixed by AMReX pull request 4048). With
  24.05 the velocity of a small Bubble-wall case was off by 2e-4 after 4 steps; with that fix alone it was
  identical to 24.11;
- hypre 2.30.0, 2.32.0 or 3.1.0; for more than 2,147,483,647 cells, built with `--enable-mixedint`
  (`docs/64-bit-cell-numbers.md`; run `make deepclean` whenever you change the hypre);
- the headers of Algoim, Eigen 3 (3.3 or later) and Boost (Boost.Math).

The current code was built and tested with AMReX 24.11, 26.04 and 26.09, hypre 2.30.0, 2.32.0 and 3.1.0, and GCC 13.3 and 15.2.
GCC 8.3 built the code up to change 0022; the later changes have not been tried with it.

Set the library paths at the top of the case `GNUmakefile`, or pass them to make:

    cd Exec/Bubble-wall          # or Exec/Bubble-Drop
    make -j8 AMREX_HOME=... HYPRE_DIR=... ALGOIM_DIR=... EIGEN_DIR=... BOOST_DIR=...

(`BOOST_DIR` is the folder that holds `include/boost`.) This produces `run.exe`. Both cases share the objects in
`Src/obj`, so the second case builds in seconds. `make deepclean` removes all objects.

## Run

Plot files go to `Output/`, which must exist:

    cd Exec/Bubble-Drop
    mkdir -p Output
    mpiexec -np 48 ./run.exe inputs

Any input can be overridden on the command line, e.g. `./run.exe inputs MaxIter=200 PlotInt=100`.

**Run with MPI only for now:** an AMReX and a hypre without OpenMP, or `OMP_NUM_THREADS=1`. Threads work and were
tested on one workstation, but not on a cluster (`docs/r3-openmp.md`).

Notes:
- `ErrorCheck = true` (Bubble-Drop) writes the errors against the exact solution to `Data.dat`. It costs little
  early in a run, but its RK integration of the radius ODE restarts from t = 0 at dt = 1e-5 every step, so it
  grows with simulated time.
- Bubble-wall with one bubble: long runs blew up near t ≈ 0.43, when the bubble came within about 2 cells of the
  wall, in the original code too. This was put down to resolution. Two things found since act close to that range,
  and neither has been tested against it: ghost cells outside the wall that were never filled (corrected by
  `ghost.bc_fill_beside_box = 1`; `docs/r3-max-grid-size.md`, section 12), and fits whose fluid cells form only one
  or two layers (`docs/r3-cut-cell-poly.md`, section 6).

## Other options

The versions of the routines are in `SETTINGS.md`. Besides those:

| input | default | meaning |
|---|---|---|
| `hypre.amg_reuse_max` | 8 | rebuild the AMG hierarchy after this many solves, if no regrid came first |
| `sph_dump_points` | 0 | 1 writes the points of each modal analysis to `Output/modes/<name>_points_<step>.bin`, for `tests/sph_check` |
| `lb.memory_order` | 1 (AMReX's) | set to 0 in both runs when comparing two runs value by value on more than one rank |
| `lb.verbose` | 0 | with `lb.weighted = 1`: log the load-balance efficiency at each regrid |
