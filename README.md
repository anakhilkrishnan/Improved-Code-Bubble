# incFSI_Multiphase-divfree-eigen (optimised version)

3D incompressible multiphase solver (AMReX + hypre), with the performance and parallel-scaling work applied.
It solves the same equations with the same discretisation as the original code. All optimisations are on by
default and change results only at round-off level.

## Layout

    Src/                       solver sources
    Exec/Bubble-wall/          bubble rising towards a wall at ZLO
        1bubble/inputs         single bubble (performance test case)
        8bubble/inputs         eight bubbles
    Exec/Bubble-Drop/          bubble inside a drop (has an exact solution)
        Bubble-drop/inputs                   concentric bubble-drop (ErrorCheck = true)
        Bubble-drop-perturbed/inputs
        Pressure-driven-bubble-drop/inputs

The inputs files are the same as in the original code.

## Build

Requirements: MPI C++17 compiler (mpicxx), AMReX 24.05 (3D, MPI), hypre 2.30.0, Algoim 22.04, Eigen 3.3.9.

Set the library paths at the top of the case `GNUmakefile`, or pass them to make:

    cd Exec/Bubble-wall          # or Exec/Bubble-Drop
    make -j8 AMREX_HOME=... HYPRE_DIR=... ALGOIM_DIR=... EIGEN_DIR=...

This produces `run.exe`. Both cases share the objects in `Src/obj`, so the second case builds in seconds.
`make deepclean` removes all objects.

## Run

Run from the directory that holds the inputs file. Plot files go to `Output/`, which must exist:

    cd Exec/Bubble-Drop/Bubble-drop
    mkdir -p Output
    mpiexec -np 8 ../run.exe inputs

Any input can be overridden on the command line, e.g. `../run.exe inputs MaxIter=200 PlotInt=100`.
`./Allclean` clears `Output/`, `log.0` and `Data.dat`.

Notes:
- Bubble-drop: about 12 s/step on 8 ranks (1.49M unknowns, two interfaces), of which about 0.5 s is the Poisson
  solve. `ErrorCheck = true` writes the errors against the exact solution to `Data.dat`. It costs little early
  in a run, but its RK integration of the radius ODE restarts from t = 0 at dt = 1e-5 every step, so it grows
  with simulated time.
- Bubble-wall 1bubble: long runs blow up near t ≈ 0.43, when the bubble comes within about 2 cells of the wall.
  The original code does the same. It is a resolution limit, not a code bug.

## Options added over the original code (all optional)

The defaults are the optimised settings. The inputs files need no changes.

| input | default | meaning |
|---|---|---|
| `hypre.amg_reuse` | 1 | keep the BoomerAMG hierarchy across Poisson solves until the next regrid (0 = original behaviour) |
| `hypre.amg_reuse_max` | 8 | rebuild the hierarchy after this many reuses |
| `ghost.cut_fit_cache` | 2 | cut-cell fits between solves: 2 keeps their factorizations (since 0014; results identical to 0), 1 keeps their weights (the default before 0014), 0 refits every pass |
| `sph_method` | `distributed` | the modal analysis' least squares (since 0017): `distributed` factors each rank's rows and combines them in a tree, with the mean radius subtracted first (no rank gathers all points; the small values come out more accurate, the real modes print as before); `serial` gathers all points on one rank and fits them there, as before 0017 (same files, byte for byte). See `docs/r1-10-modal-analysis.md` |
| `sph_dump_points` | 0 | 1 writes each call's points to `Output/modes/<name>_points_<step>.bin`, for `tests/sph_check` |
| `lb.memory_order` | AMReX default | set to 0 on both runs when comparing two runs value by value at np > 1 |
| `lb.verbose` | 0 | log the load-balance efficiency at each regrid |

The diagnostic log lines of the caches and the AMG reuse (the cache hit counts and the hierarchy status) are
commented out in this package. They are not needed for production runs.
