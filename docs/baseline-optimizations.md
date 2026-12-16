# Optimizations already in the baseline

Snapshot: commit `384edbf` (bundle of 2026-12-09). Line numbers refer to that snapshot.

An earlier optimization pass, made before this project started, is part of the code we start from. The README's table "Options added over the original code" lists five inputs for it. They belong to four features:

1. BoomerAMG hierarchy reuse (`hypre.amg_reuse`, `hypre.amg_reuse_max`)
2. the cut-cell fit cache (`ghost.cut_fit_cache`)
3. a repeatable rank layout (`lb.memory_order`)
4. a load-balance log line (`lb.verbose`)

Sections 1 to 4 describe each one as the code implements it. The code reads about 20 more inputs from the same pass that the README does not list. Several are on by default, so they are part of every baseline run; section 5 lists them. Section 6 sums up what this means for our baseline, and section 7 lists where the README and the code disagree.

**"Effect on results"** uses three levels:
- **exact:** the same operations in the same order, so the results are bitwise identical with the option on or off;
- **round-off:** the same mathematics computed differently, so the last digits differ (about 1e-12 relative);
- **solver tolerance:** the Poisson solution differs within hypre's convergence tolerance (`LinearSolver.rel_tol = 1e-12` in both inputs files).

## 1. BoomerAMG hierarchy reuse

| input | default | meaning |
|---|---|---|
| `hypre.amg_reuse` | 1 | keep the AMG hierarchy for later solves (0 = original: a new one every solve) |
| `hypre.amg_reuse_max` | 8 | a hierarchy serves at most this many solves |
| `hypre.amg_reuse_extra_its` | 3 | not in the README: how many more iterations than right after the setup count as "stale" |

**What it does.** The pressure Poisson equation is solved by FlexGMRES with BoomerAMG as preconditioner (`hypre.solver = GMRES` in both inputs files). Building the AMG hierarchy (`HYPRE_BoomerAMGSetup`) is the expensive part of a solve. The original code built a new hierarchy for every solve and destroyed it afterwards. Now the hierarchy built for one solve is kept and reused for the next solves, as long as the matrix has the same rows.

**How it works** (`Src/LinearSolver/HypreIJ.cpp`):
- **The cache** is a struct `AMGReuseCache` in an unnamed namespace (line 34). It holds the hierarchy, this rank's row range, the global size, the `BoxArray` of every level (with its `RefID`), how many solves have used the hierarchy, and the iteration count of the solve right after its setup (`base_its`).
- **The validity check** is `HypreIJ::amgCacheValid()` (line 371). The cache is valid if a hierarchy exists, it has served fewer than `amg_reuse_max` solves, the row range and global size are unchanged, and every level's `BoxArray` is still the same object (same `RefID`). Grids change only at a regrid, so in practice a hierarchy lives until the next regrid, for at most 8 solves.
- **Every rank takes the same decision.** The check result goes through `MPI_Allreduce` with `MPI_MIN` (line 439), because the AMG setup is a collective call.
- **A reused solve** (`HypreIJ::GMRESSolver()`, line 385): FlexGMRES always calls its preconditioner's setup function, so the code passes a do-nothing setup (`noopPrecondSetup`, line 65) and the kept hierarchy is used as it is.
- **Stale check and fallback.** After a reused solve, if GMRES did not converge (it hit `max_iter`, or the residual is above `rel_tol`), or it needed more than `base_its + amg_reuse_extra_its` iterations, the hierarchy is destroyed and a new one is built. GMRES then runs again, starting from the current iterate. The logged iteration count is the sum of both runs.
- **Otherwise** a new hierarchy is built, used, and stored in the cache (line 478). It is destroyed in `amrex::Finalize`, before hypre is finalized.
- **`hypre.amg_reuse = 0`** takes the original path (line 422).
- Only the GMRES path reuses. The `AMG`, `PCG` and `PCG_AMG` solver choices still set up a new hierarchy each time.

**Prerequisite: fixed numbering** (`hypre.fixed_numbering`, switched on by `amg_reuse`; `Src/MLPoisson/MLPoisson_solve.cpp:112`).
- **Why it is needed.** The original code gave matrix rows to fluid cells only, so the size and numbering of the matrix changed whenever the interface moved, which is every RK stage. A kept hierarchy would not fit the new matrix.
- **What it does.** Every cell not covered by a finer level gets a row. Non-fluid cells get identity rows (1 on the diagonal, b = 0, x = 0) that no fluid row refers to. Size and numbering then change only at a regrid. The equations of the fluid rows are unchanged.
- **Exception** (marked F3; lines 142 and 266). A singular system (no Dirichlet condition anywhere) without `LinearSolver.pin_point` is pinned at row 0, which must be a fluid row. Fixed numbering, and with it AMG reuse, is then switched off, and the log says `MLPoisson: singular system -> hypre.fixed_numbering disabled` once. This does not happen in Bubble-Drop: it has Dirichlet conditions on the domain boundary and on both interfaces.
- **Companion: `poisson.index_cache`** (default 1, line 155). It keeps the cell numbering (`MLTraverseIndex`) and its coarse/fine index maps across solves while grids, rank layout and masks are unchanged. It only works with fixed numbering, because fluid-only numbering changes every stage.

**Effect on results: solver tolerance.**
- A different preconditioner gives a different iterate that meets the same tolerance.
- The extra identity rows leave the fluid solution mathematically the same, but the hierarchy built for the larger matrix differs, so they also act at the solver-tolerance level.
- With `rel_tol = 1e-12` this is close to round-off, which is how the README describes it.

**Where:** `HypreIJ.cpp:34–68, 112–114, 371–383, 385–509`; `HypreIJ.H:76, 116–121`; `MLPoisson_solve.cpp:110–153, 155–227, 264–270`.

## 2. Cut-cell fit cache (labelled A5 for pressure, A6 for velocity)

| input | default | meaning |
|---|---|---|
| `ghost.cut_fit_cache` | 1 | cache the fit weights of every cut cell for the current geometry (0 = original). Since patch 0014 the default is 2, a cache of the factorizations whose results equal 0 (`docs/r1-3-cut-cell-fits.md`, section 7) |
| `ghost.cut_fit_cache_verify` | 0 | also do the direct fit on cached passes and record the difference (diagnostic) |

**What it does.** Every cut cell (a cell next to the interface that needs a ghost value) gets a local polynomial fit by constrained least squares. The data are the values within ±`stencil` cells, and the interface conditions act as constraints.
- **Pressure** uses `ghostPressure::CLS`.
- **Velocity** uses the third-order shear-free fit, `ghostVelocity::shearFree_Vel_Third_Order`.

The original code assembled the matrix, factorized it (QR) and solved, on every pass. Between two interface moves the geometry is fixed, so the matrix is the same on every pass; only the right-hand side (the current pressure or velocity values) changes. The cache stores, per cut cell, the linear map from right-hand side to fit coefficients. Later passes then do one matrix-vector product instead of assembly and QR.

**How it works:**
- **Where it lives.** `GhostCellIdentification` rebuilds the `InterceptData` of every cut cell whenever the interface moves (each RK stage). The cache is stored inside `InterceptData` (`Src/Interface/InterceptData.H:47–59`: `vel_fit_w`, `p_fit_w`, `vel_pts`, `p_pts`, `vel_fit_rows`, `p_fit_rows`), so a new geometry discards it automatically.
- **First pass of a geometry.**
  - The stencil search records the stencil cells in the order it picks them (`p_pts`, `vel_pts`).
  - The fit is solved the usual way (QR), and that result is what is used.
  - Then the weights are computed in closed form from the same factorization (`constraintLeastSquares::coeffWeightsAll`, `constraintLeastSquares.H:52`) and stored. For pressure that is a (p + m) × 10 matrix acting on [interface values; stencil values] (`ghostPressure.cpp:476–486`). For velocity it is a 3N × 26 matrix acting on the weighted stencil velocities.
- **Later passes.** The recorded stencil replaces the search (`ghostPressure.cpp:83`, `ghostVelocity.cpp:132`). The coefficients are the stored weights times the right-hand side (`ghostPressure.cpp:416–431`, `ghostVelocity.cpp:892–920`). No assembly and no QR.
- **When it applies.**
  - Pressure: only third order (10 coefficients) with a Dirichlet interface condition.
  - Velocity: only the third-order shear-free fit. Its constraint right-hand side is zero, so the coefficients depend only on the weighted stencil velocities.
  - Other fits (second-order fallbacks, singular cases) are solved directly every time.
- **Verify mode** also runs the direct fit on cached passes, records the largest difference, and keeps the cached result. The log lines that would print the difference are commented out (`incFSI_interface.cpp:979–980`), so verify mode currently costs time and shows nothing.
- The settings are read once, into static variables (`cutFitCacheParams`, `incFSI_interface.cpp:948`).

**Effect on results: round-off.**
- The first pass uses the direct QR solve and later passes use the weights.
- The code comment records a 200-step check at np = 32: largest difference 6.0e-12, solver iterations identical.
- At np > 1, the fit distribution (section 5) makes every pass use weights, including the first.

## 3. Repeatable rank layout: `lb.memory_order`

| input | default | meaning |
|---|---|---|
| `lb.memory_order` | 1 | 1 = AMReX's default layout; 0 = the same layout cut, with a fixed assignment of pieces to ranks |

**What it does.** It decides which rank gets which box when a level is made or remade. It is a reproducibility switch, not a speed-up.

**Why it exists.** AMReX's default cuts the list of boxes along a space-filling curve into `nprocs` pieces of about equal cell count. It then gives the heaviest piece to the rank that currently has the least memory allocated in FABs (`DistributionMapping::LeastUsedCPUs`). Memory in use differs slightly from run to run, and changes with any patch that allocates differently. So two runs of the same case can get different rank layouts at a regrid. A different layout changes the order in which global sums are added, and hypre's row numbering. Results then differ at round-off level.

**How it works.** `incFSI::MakeDistributionMap` (`Src/incFSI/incFSI_AMR.cpp:367`) replaces `AmrCore`'s version.
- With `lb.memory_order = 1`, and the weighted balancing of section 4 off, it simply calls AMReX's default (line 400).
- With 0, it builds the same curve cut, with box weights equal to cell counts, but calls `SFCProcessorMap(..., sort = false)`. Curve piece k then goes to rank k (lines 401–409).

**Effect on results.**
- It doesn't change the numerical method. It makes runs at np > 1 repeatable.
- Load balance is unchanged (same pieces); only which rank holds which piece differs.
- Our test inputs set it to 0. The production inputs do not, so production runs get the same pieces as our tests but on different ranks.

**Limit.** It covers only the unweighted path. With `lb.weighted = 1`, the finest level uses `makeSFC` or `makeKnapSack`, whose default sorting again depends on memory in use, and `lb.memory_order` has no effect there.

## 4. Load-balance log: `lb.verbose`

| input | default | meaning |
|---|---|---|
| `lb.verbose` | 0 | 1 = one log line per regrid of the finest level |

**What it does.** It writes to `log`:
- the number of boxes, cells and near-interface cells;
- the estimated efficiency (mean cost per rank / max cost per rank) of AMReX's default layout, against the weighted layout actually chosen, both under the same cost model (`incFSI_AMR.cpp:457–473`).

**Caveat.** It runs only on the weighted path. With `lb.weighted = 0` (the default), `MakeDistributionMap` returns before reaching it, so `lb.verbose = 1` alone prints nothing. The README's "log the load-balance efficiency at each regrid" is true only together with `lb.weighted = 1`, np > 1, on the finest level.

**The weighted balancing it reports on** is off by default:

| input | default | meaning |
|---|---|---|
| `lb.weighted` | 0 | 1 = balance the finest level by estimated interface work |
| `lb.band_weight` | 40 | cost of a near-interface cell relative to a regular cell |
| `lb.band_cells` | `LAYERS + stencil + 1` | half-width of the near-interface band, in fine cells |
| `lb.method` | `sfc` | `sfc` or `knapsack` |

The cost of a box is: cells + `band_weight` × (refinement ratio)³ × (coarse cells of the box near the interface). "Near" means |ψ| < band, measured on the coarser level's level set (`incFSI_AMR.cpp:388–448`). It applies only to the finest level, at np > 1, with interfaces present.

## 5. Other inputs of the same pass, not in the README

| input | default | what it does | effect on results |
|---|---|---|---|
| `ghost.outer_fit_cache` | 1 | (A4) The idea of section 2 applied to the outer-layer fits: the `LAYERS` layers of non-fluid cells beyond the cut cells. Per layer cell it keeps the stencil cells and 9N weights in `outer_fit_cache_[box][layer][cell]` (`incFSI.H:355–366`). The cache is discarded when `GhostCellIdentification` increments `geom_epoch_[lev]` (`incFSI_interface.cpp:249`). First pass: direct fit plus weights; later passes: weighted sums (`incFSI_interface.cpp:1970–2092`, `ghostVelocity::applyCachedFit`). Third order only. | round-off (code comment: 8.6e-13 against uncached) |
| `ghost.outer_fit_cache_verify` | 0 | as in section 2; the log line is commented out | none |
| `ghost.outer_fit_distribute` (+ `_verify`) | 1 if np > 1, else 0 | The weights of a new geometry are computed by all ranks in equal-cost pieces (`MPI_Alltoallv`), not only by the box owners (`distributeOuterFitWeights`, line 1560). The first pass then also applies weights. | round-off; this is why np = 1 and np > 1 take different paths |
| `ghost.outer_fit_remote` | 1 | With the distribution, the helper ranks keep the weights and evaluate the fits layer by layer; the owner sends them the stencil velocities each layer (`remoteEvalOuterLayer`, line 1806). 0 ships the weights to the owners instead. | exact (same products on the same data) |
| `ghost.cut_fit_distribute` (+ `_verify`) | 1 if np > 1, else 0 | the same for the cut-cell weights of section 2 (`distributeCutFitWeights`, line 1064) | round-off; np = 1 and np > 1 differ |
| `ghost.cut_fit_remote` | 1 | Helpers keep the cut-cell weights; owners send the right-hand sides each pass and receive the coefficients (`remoteEvalCutFits`, line 1376). | exact |
| `ghost.layer_fill_ngrow` | `stencil` | The halo exchanges between outer layers fill only `stencil` ghost cells, since the layer fits read no further. The exchange after the last layer stays full (line 1956). | exact |
| `ghost.grid_cover` | 1 | A per-level integer mask (1 where a cell lies in some box of the level) replaces `BoxArray::contains` lookups in the stencil search. It is rebuilt only when the grids change (`incFSI::gridCover`, line 986). | exact |
| `poisson.grid_cover` | 1 | the same mask idea in the Poisson matrix build (`MLPoisson_solve.cpp:156, 359`) | exact |
| `poisson.index_cache` | 1 | see section 1 | exact |
| `hypre.fixed_numbering` | 0, but on whenever `amg_reuse` is | see section 1 | solver tolerance |
| `hypre.diag_offd_sizes` | 1 | Tells hypre how many on-rank and off-rank entries each row has before the values are set, so they go straight into the final matrix arrays (`HypreIJ.cpp:236–262`). | exact, per the code comment (same rows, same order) |
| `ghost.reduce_uv` | 1 | In the third-order velocity fits, the u and v blocks share one matrix; this shrinks them (2N rows to 2·min(N, 10)) before the QR, with the same minimiser (`ghostVelocity.cpp:1128, 1685`; `lsqReduce.H`). | round-off |
| `LS_Reinit.split_box` | 0 (off) | Reinitialises the level set on a separate layout of small boxes that hold tube cells only, balanced by tube-cell count (`Interface::LSReinitSplit`, `LSReinit.cpp:199`). | exact, per the code comment |
| `LinearSolver.pin_point` | none | location of the pinned cell of a singular system, which keeps fixed numbering usable | not used here |
| `prof.sync_exchanges` | 0 | Profiling aid: a timed barrier before the interface-phase halo exchanges, so the profile separates waiting for the slowest rank from communication (`incFSI_interface.cpp:223`). | exact; adds barriers |
| `hypre.bamg_agg_num_levels`, `bamg_agg_interp_type`, `bamg_p_max_elmts`, `bamg_trunc_factor`, `bamg_max_coarse_size`, `bamg_coarse_relax`, `bamg_num_sweeps` | unset | optional BoomerAMG settings, applied only when given (`HypreIJ.cpp:574–583`) | change the solver: solver tolerance |

## 6. What this means for our baseline

- **On by default in every run:** AMG reuse with fixed numbering and the index cache; the cut-cell and outer-layer fit caches; both grid-coverage masks; the reduced exchange depth between layers; the row-size hint to hypre; the u/v reduction.
- **At np > 1 also:** the distributed computation and remote evaluation of both fit caches.
- **np = 1 and np > 1 take different arithmetic paths** (the first pass of a geometry is a direct solve at np = 1 and a weight product at np > 1). Each rank count therefore needs its own baseline.
- **Our test inputs set `lb.memory_order = 0`** so that runs at np > 1 repeat. `lb.weighted` stays off; switching it on would bring memory-dependent layouts back on the finest level.
- **The round-off figures above are quoted from code comments,** not measured again here.

## 7. Where the README and the code disagree

1. The README lists 5 inputs. The pass added about 20 more (section 5), and several of them are on by default.
2. `lb.verbose` prints only together with `lb.weighted = 1` (section 4).
3. The README says all optimizations "change results only at round-off level". AMG reuse and fixed numbering change the pressure at the solver-tolerance level. That is 1e-12 relative here, close to round-off but not the same thing.
4. Code comments cite design notes that are not in the bundle: five `docs/design_*.md` notes, `docs/optimizations.md`, `docs/reproducibility.md`, `docs/solver_tuning_plan.md` and `docs/theory_lsq.md` (the full list with the citing files: `PROGRESS.md`, Documentation). If you still have them, adding them to the repo would help.
5. The log lines for cache counters, verify results and AMG status are commented out. The MPI reductions that feed them still run on every log step (`cutFitCacheLog`; `incFSI_interface.cpp:2094–2097`).
6. Version numbers (README: AMReX 24.05, hypre 2.30; makefile: 24.11, 2.32). This is already in the Round 0 bug list.
