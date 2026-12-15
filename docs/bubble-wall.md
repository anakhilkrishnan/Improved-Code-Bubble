# Bubble-wall: how it differs from Bubble-Drop, and its test cases

Status: 2026-12-15, patch 0019: test cases added (`Exec/Bubble-wall/tests`), first local check done (section 4). Your runs of the test cases are next (`PROGRESS.md`, Setup).

## 1. Same code, different inputs

Both cases build the same `Src/` with identical `GNUmakefile`s; the solver and its algorithm are the same. A case folder holds only what describes the physical problem:
- **`main.cpp`:** the boundary values. Bubble-wall's differs from Bubble-Drop's in one place: it sets the pressure boundary value on the bottom face (ZLO, the wall) to 0, for a zero-gradient pressure there.
- **The inputs file:** the grid, the levels, the interfaces, the boundary types and the physics.

So the differences below come from settings, and they send the same code down different paths.

## 2. Your regular runs

From the inputs you sent on 2026-12-15; jobs of 50 to 100 nodes are common.

**Against the repository's `Exec/Bubble-wall/inputs-Actual`:**

| setting | your runs | `inputs-Actual` |
|---|---|---|
| `amr.max_level` | 7 (8 levels) | 10 (the comment says "10: shiwalik") |
| `bubble1.P_interface0` | 100 | 10 |
| `Mu` | 1e-2 | 2e-2 |
| `LinearSolver.rel_tol` | 1e-10 | 1e-12 |
| tag region `bub` | ±2 × ±2 × 0–4, with `tag_region_max_level = 4` | ±4 × ±4 × 0–8 |
| `FinalTime`, `PlotInt`, `PlotInt_I`, `ChkInt` | 100, 500, 250, 50 | 50, 800, 400, 50 |
| `hypre.amg_reuse`, `amg_reuse_max` | not set (the code's defaults, 1 and 8) | 1 and 8 |

Everything else is the same: one bubble (`N_interfaces = 1`; the 24 other bubbles listed are not used), `Restart = true`, the grid, the boundary conditions, the level set and the solver settings.

**`tag_region_max_level` is not read by the code.** The region's boxes are made for every level from 0 to `max_level` (`incFSI.cpp`, where `tag_region` is read) and tagged on every level (`ErrorEst`). Because `tag_region_init = true`, this happens only at the initialisation of a fresh start; after that the levels follow the bubble. In a fresh start of your file, level 7 would cover the whole region: 4 × 4 × 4 at spacing 1/128, about 134 million cells, until the first regrid at step 4. Your runs restart from checkpoints, so they never meet this. If a limit on the region's levels is wanted, it is a small addition to the tagging (it changes fresh starts only); not done, your call.

## 3. The differences from Bubble-Drop, roughly in order of their effect on the profile

1. **Refinement depth: 8 levels against 2.**
   - A 64 × 64 × 48 base grid with spacing 1 over [−32, 32]² × [0, 48], refined seven times by 2. The finest spacing is 1/128: 128 cells per bubble radius (`drop-small`: 56, `drop-medium`: about 110).
   - At the start the bubble's surface crosses about 200,000 finest cells (4π R² / h²), about as many as the drop in `drop-medium`, and more as the bubble grows (`P_interface0 = 100` against 1 outside).
   - **Interface work runs on the finest level only** (`MoveInterface`: level-set advection, cut cells, velocity fits). The level set is then averaged down level by level and the masks are rebuilt on the coarse levels. **The flow and the Poisson solve run on all levels.** I found no time subcycling: every level steps with the finest level's time step.
   - **Code the drop case barely uses:** fills and average-downs between seven pairs of levels, interface masks on coarse levels, a Poisson system over 8 levels, regridding 8 levels every 4 steps (`regrid_int = 4`).
   - **Smaller boxes:** blocking factor 16 (32 in Bubble-Drop), the same `max_grid_size = 32`: more boxes, more per-box and messaging overhead.
2. **A wall.** The bottom face has no-slip velocity (Dirichlet) and zero-gradient pressure; the other faces are open (zero-gradient velocity, fixed pressure). The bubble starts at a distance of 1 from the wall (centre at height 2, radius 1) and grows, so cut cells come close to the boundary: stencils near the boundary that the drop case never reaches.
3. **One interface.** A gas bubble at high pressure, not a bubble inside an oscillating drop. Viscosity (`Mu = 1e-2`) and surface tension (`SIGMA = 1.45e-3`) differ; the level-set reinitialisation does 10 iterations, not 20.
4. **Switched off:** the modal analysis (`do_sph_modal_analysis = false`, so R1-10 does not matter here), vorticity tagging, the drop's pressure oscillation.
5. **The same:** the GMRES–AMG settings, RK2, the stencils, the tagging layers.

## 4. The test cases (patch 0019)

`Exec/Bubble-wall/tests`, built from your file with a fresh start and region tagging off (section 2):

| case | levels | finest spacing | steps (regrids) | where |
|---|---|---|---|---|
| `wall-small` | 6 (`max_level = 5`) | 1/32 | 8 (4, 8) | Threadripper, np = 1 and 8 |
| `wall-medium` | 8 (`max_level = 7`), as your runs | 1/128 | 12 (4, 8, 12) | cluster, np = 96 |

The scripts are links to Bubble-Drop's; `Exec/Bubble-wall/tests/README.md` has the commands.

**First local check (Claude's machine, 2 cores, 7 GB):** `wall-small` with `max_level = 4` (5 levels; the 6-level case needs more memory than this machine has) and 4 steps with the regrid at step 4, at np = 1 and 2. "Current" is the code of 0018 (0019 changes no solver code); c0 and c1 are `ghost.cut_fit_cache = 0` and `1`.

| comparison (checkpoints at steps 1 and 4, `Data.dat`) | np = 1 | np = 2 |
|---|---|---|
| 0008 against current with c1 | **identical** | **identical** |
| current (default) against c0 | **identical** | **identical** |
| current, a repeat run | identical | |

- **Round 1 gives identical output on this case too,** with the agreed exception of R1-3b as on Bubble-Drop (the default is identical to `ghost.cut_fit_cache = 0`).
- **The finest level reaches the wall from the start** (its grids include the cells next to the wall); in these 4 steps the bubble itself grows from radius 1 to about 1.07 and stays about 0.9 away from the wall.
- **np = 1 against np = 2 differs at round-off level** (pressure by up to 1e-7, velocities by up to 5e-9), as on Bubble-Drop: the pressure solve stops at a relative tolerance of 1e-10, and a different split over the ranks takes a different path to it.
- **Time and memory here** (not a benchmark: 2 cores, other work on the machine): 0008 66 s and 54 s, current 54 s and 36 s (np = 1 and 2); peak 2.3 GB at np = 1.

## 5. Plan

- **Your runs of the test cases:** on the Threadripper the identical-output check of section 4 at np = 1 and 8 and the profiles; on the cluster the profiles of the 0008 build and the current one (`Exec/Bubble-wall/tests/README.md`).
- **Then the profiles decide the next Round 1 items,** taking first the code that both cases spend time in (your rule of 2026-12-15). With 8 levels I expect more of the time in level-to-level work (fills, average-downs, regrids, the multi-level Poisson solve) than in Bubble-Drop; the profiles will tell.
