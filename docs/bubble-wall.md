# Bubble-wall: how it differs from Bubble-Drop, and its test cases

Status: 2026-12-22, records commit 0029: your runs of 0026 and 0027 (R1-9) recorded (section 10); of 0025 in 0026 (section 9); of 0022 in 0023 (section 8). Your runs of the test cases with 0019 in sections 5–7 (patch 0020). Test cases added in 0019 (`Exec/Bubble-wall/tests`, section 4).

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
5. **The same:** the GMRES–AMG settings apart from the tolerance (1e-10 against the drop's 1e-12), RK2, the stencils (`stencil = 3`), the tagging layers.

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

## 5. Your runs of 0019 (2026-12-16)

`wall-small` on the Threadripper at np = 1 and 8; `wall-medium` on the cluster at np = 96. "c0" and "c1" are the 0019 build with `ghost.cut_fit_cache = 0` and `1`.

**Same results:**

| comparison (checkpoints `InputR` at step 5 and `Input` at the end, `Data.dat`) | np = 1 | np = 8 | np = 96 |
|---|---|---|---|
| 0008 against c1 | **identical** | **identical** (data; FABs written in another order) | not run |
| 0019 (default) against c0 | **identical** | **identical** (data; FABs written in another order) | not run |
| 0008 against 0019 (default) | | | different at round-off level, as expected (below) |

- **The warning "the two runs used different inputs files" is expected.** `run_test.sh` adds the `ghost.cut_fit_cache` line to the run's copy of the inputs.
- **The cluster difference is the agreed exception R1-3b (0014).** The default now matches `ghost.cut_fit_cache = 0`, which differs from the old default by round-off. At step 5 / step 12 the largest differences are:
  - pressure: 1.3e-7 / 2.4e-7 (on values from 1 to 77, so about 3e-9 relative);
  - velocities: 4.8e-10 / 2.8e-10;
  - level set: 4.9e-11 / 3.2e-10;
  - `Data.dat`: the last digits.
- **Why round-off reaches 1e-7 in the pressure:** the pressure solve stops at a relative tolerance of 1e-10. A different last bit in its right-hand side takes GMRES along a slightly different path to that tolerance. np = 1 against np = 2 differs by the same amount (section 4).
- **At np = 96 the bitwise check against 0008 was not run.** The Threadripper checks with c1 cover the code at np = 1 and 8. If you want it at np = 96 too: a run with `ghost.cut_fit_cache=1`, compared with `wall-medium-np96-p0008-a`.

**Time:**

| ranks | 0008 | 0019 | c0 | c1 | speed-up |
|---|---|---|---|---|---|
| 1 (`wall-small`) | 206.4 s | **121.0 s** | 144.7 s | 135.7 s | 1.7× |
| 8 (`wall-small`) | 45.5 s | **34.9 s** | 39.1 s | 37.3 s | 1.3× |
| 96 (`wall-medium`) | 182.4 s | **121.0 s** | | | 1.5× |

- **The totals compare directly.** The GMRES solve, which no patch has touched, takes the same time in each pair to within 0.5 % (42.1 / 42.2 s, 14.1 / 14.1 s, 27.1 / 27.0 s).
- **Almost all of the gain is in the interface velocity fits:**
  - np = 1: 119.6 → 35.1 s;
  - np = 96: 100.9 → 42.8 s on the slowest rank. The outer layers went from about 60 to 19 s and the cut-cell first pass from 18.5 to 7.8 s per rank.
- **At np = 1 the default (cached factorizations) is the fastest setting:** 24 s faster than no cache (c0) and 15 s faster than the old cached weights (c1).

**Peak memory** (`VmHWM`; per rank, min–max):

| ranks | 0008 | 0019 | c0 | c1 |
|---|---|---|---|---|
| 1 | 5,423 MB | **4,931 MB** | 3,955 MB | 5,378 MB |
| 8 | 704–809 MB | **580–766 MB** | 456–638 MB | 644–820 MB |
| 96 | 825–994 MB | **655–870 MB** | | |

The cut-cell factorization cache holds about 0.9 GB at np = 1: after initialisation the run holds 3,323 MB, against 2,394 MB with c0. Details: `docs/memory-profiles.md`, section 6.

## 6. Where the time goes (0019), next to Bubble-Drop (0017)

Slowest rank's time for each item, as a share of the run. "Outer-layer fits" counts the pattern assignment after each move and the layer passes, waiting included. The items overlap with the waiting row.

| | wall np = 1 | wall np = 8 | wall np = 96 | drop np = 1 | drop np = 8 | drop np = 96 |
|---|---|---|---|---|---|---|
| hypre's GMRES solve and setup | 43 % | 48 % | 30 % | 20 % | 24 % | 27 % |
| Our Poisson code around hypre | 11 % | 8 % | 7 % | 6 % | 3 % | 5 % |
| Cut-cell velocity fits | 14 % | 16 % | 24 % | 27 % | 34 % | 23 % |
| Outer-layer fits | 14 % | 18 % | 16 % | 14 % | 13 % | 13 % |
| Cut-cell pressure fits | 4 % | 3 % | 5 % | 8 % | 6 % | 5 % |
| Level set | 4 % | 3 % | 6 % | 14 % | 11 % | 15 % |
| Waiting at halo exchanges (`FillBoundary_finish`) | – | 13 % | 20 % | – | 2 % | 22 % |

**What the wall case shows that the drop did not:**
1. **hypre takes half the run on few ranks** and 30 % at np = 96. It is the numerical method itself, so the bitwise rule keeps it out of Round 1 (`docs/poisson-hypre.md`). Our own code around it is 7–11 %.
2. **The outer-layer patterns hardly repeat.** The bubble grows, so almost every cell's neighbourhood changes at every step. Most of the pattern assignment is therefore computing new fits (`docs/r1-1-outer-fit-pattern-reuse.md`, section 8).
3. **The ranks wait for those that hold the interface.** At np = 96 the waiting at halo exchanges averages 16.9 s and reaches 24.0 s; with 0008 it was 10.1 s and 14.3 s.
   - Since R1-1 each rank does the outer-layer work of its own cells: pattern assignment takes 0 to 4.4 s per rank, the weighted sums 0.005 to 5.4 s.
   - 0008 spread the outer-layer fits over all ranks (37–39 s on every rank). It did eight times more outer-layer work in total but kept the ranks even.
   - Spreading the new-pattern fits and the sums again would keep results bitwise identical (R2-11b in `PROGRESS.md`).
4. **The level set matters less:** 3–6 % against 11–15 % in the drop.
5. **At np = 96, handing the matrix to hypre (4.3 s) costs more than building it (3.0 s).** hypre's `Assemble` exchanges entries between the ranks and waits for the slowest rank's assembly.

## 7. What comes next

In `PROGRESS.md`:
- **Round 1:** R1-8 (our Poisson code around hypre) done in 0022 (section 8); R1-1b (the outer-layer weighted sums, with small trims to the new-pattern fits) done in 0024 and 0025 (section 9); R1-9 (the level-set code) done in 0026 and 0027 (section 10).
- **Round 2:** R2-11b, spreading the outer-layer work over the ranks.
- **Still open, your call:** `tag_region_max_level` (section 2).

## 8. Your runs of 0022 (2026-12-22)

R1-8 (our Poisson code around hypre); details and the drop's numbers: `docs/r1-8-amrex-hypre-guide.md`, section B7.

- **Output identical to your 0019 runs** at np = 1, 8 (Threadripper) and 96 (`wall-medium`, cluster); at np = 8 and 96 only the order of the FABs in the checkpoint files differs.
- **Time** (slowest rank; the GMRES solve agrees within 1 % in each pair):

| ranks | our code around hypre | Poisson step | whole run |
|---|---|---|---|
| 1 (`wall-small`) | 12.96 → 10.09 s | 66.68 → 63.85 s | 121.0 → 118.3 s (−2.2 %) |
| 8 (`wall-small`) | 2.70 → 1.94 s | 19.60 → 19.34 s | 34.9 → 34.8 s |
| 96 (`wall-medium`) | 8.88 → 6.06 s | 45.37 → 41.95 s | 121.0 → 115.6 s (−4.5 %) |

- **np = 96 gained most:** hypre's setup also shrank (8.91 → 7.83 s), because every rank waits there for the slowest rank's assembly.
- **Peak memory:** 4,931 → 4,954 MB at np = 1, 580–766 → 567–785 MB at np = 8, 655–870 → 649–862 MB at np = 96 (`docs/memory-profiles.md`, section 7).

## 9. Your runs of 0025 (Threadripper, 2026-12-22)

R1-1b (the outer-layer weighted sums); details and the drop's numbers: `docs/r1-1-outer-fit-pattern-reuse.md`, section 9.7.

- **Output identical to your 0022 runs** at np = 1 and 8; at np = 8 only the order of the FABs in the checkpoint files differs.
- **Time** (slowest rank; the GMRES solve agrees within 0.7 % in each pair):

| ranks | weighted sums | pattern step | whole run |
|---|---|---|---|
| 1 | 4.45 → 2.31 s | 11.67 → 9.95 s | 118.3 → 112.9 s (−4.6 %) |
| 8 | 1.61 → 1.17 s | 2.45 → 2.05 s | 34.77 → 33.40 s (−3.9 %) |

- **At np = 8 the waiting at halo exchanges fell too** (`FillBoundary_finish` 4.36 → 3.67 s on the slowest rank): the ranks that hold the interface finish their share earlier.
- **Peak memory:** 4,954 → 4,878 MB at np = 1, 567–785 → 564–765 MB at np = 8.
- **The level set is 3.8 % of this case at np = 1** (4.3 s; R1-9 is aimed mostly at the drop, where it is 15.5 %). In the wall the tube identification is a quarter of it, and R1-9 cuts that part by about 85 % locally (`docs/r1-9-level-set.md`, section 7).

## 10. Your runs of 0026 and 0027 (Threadripper, 2026-12-22)

R1-9 (the level-set code); details and the drop's numbers: `docs/r1-9-level-set.md`, section 10.

- **0027 at np = 8 is identical to 0025** (the checkpoints and `Data.dat`).
- **Time, 0025 → 0026** (slowest rank):

| ranks | level-set step | tube identification | right-hand side | whole run |
|---|---|---|---|---|
| 1 | 4.32 → 2.43 s (−44 %) | 1.07 → 0.14 s | 2.44 → 1.92 s | 112.9 → 113.4 s |
| 8 | 0.96 → 0.58 s (−39 %) | 0.18 → 0.04 s | 0.54 → 0.43 s | 33.40 → 32.99 s (0027: 32.95 s) |

- **The whole run at np = 1 is noise:** parts R1-9 did not touch took 2.4 s longer (hypre's solve +0.74 s, the Poisson assembly +0.40 s), so the machine was a few percent slower that day, and the level set is only 4 % of this case.
- **Peak memory:** 4,878 → 4,766 MB at np = 1 (AMReX's arrays 1,827 → 1,584 MB), 564–765 → 544–751 MB at np = 8.
- **The level set is now 2.1 % of this case at np = 1.** What is left of it in the wall sits on the few ranks that hold the bubble (at np = 8 the right-hand side takes 0.43 s on the slowest rank, 0.25 s on average): Round 2.
