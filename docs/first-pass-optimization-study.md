# incFSI solver: first-pass optimization study (Round 0)

**Status (2026-12-16, patch 0021).** This is the Round 0 study as written on 2026-12-09, before anything was measured. Until 0021 it was kept only as a project doc. The text below the line is unchanged.

**It defines the items of every round.** Avenue n in section 3 is item R1-n, R2-n or R3-n in `PROGRESS.md`, and the bugs of section 6 are B1–B7 there. Since the study:
- **Order and status:** `PROGRESS.md`. The baseline profiles reordered Round 1 (`docs/baseline-profiles.md`, section 4), and the Bubble-wall profiles revised the order again (`docs/round1-results.md`, section 7).
- **Done:**
  - R1-1 (0009), with R1-1c (0013), and R1-3 (0012, 0014).
  - The spherical-harmonic modal analysis, which this study did not list (R1-10, 0017; R2-13 with it).
  - Results: `docs/round1-results.md`.
- **Added:** R1-1b, R1-1c, R1-10, R2-11b.
- **Measured otherwise than rated here:**
  - At test size, FillPatch (item 2) takes 1 % of the single-rank run, the exchanges (item 7) 1.3 %, the diagnostics (item 6) 0.1 % and the coarse/fine mask (item 5) under 0.1 % (`docs/baseline-profiles.md`). They wait for a production-size profile.
  - The pressure solve is larger than section 1 and item 8 assume. In Bubble-wall, hypre takes 30–48 % of the run and our code around it 7–11 % (`docs/poisson-hypre.md`).
  - The modal analysis made the other ranks wait: about 35 % of the 96-rank baseline run, and 60 % after 0014 (`docs/r1-10-modal-analysis.md`).
- **Section 7 is out of date:**
  - `drop-medium` runs at np = 96.
  - The Bubble-wall cases came with 0019, with 6 and 8 levels (`docs/bubble-wall.md`).

The conventions every patch follows are in `docs/round-0.5-portability-conventions.md`.

---

Snapshot studied: commit `384edbf`, from the bundle sent on 2026-12-09. I read all 72 files. I only skimmed the large commented-out blocks and code these two cases never call: the prescribed-motion shapes (Cylinder, Foil, Sphere), the 2D force/Fourier routines and the WENO table helpers.

The rankings come from reading the code. They are not measured yet. Your first TinyProfiler run will confirm or reorder them, and the code already has profiler regions for most of the phases named here.

## 1. Summary

- **The interface code, not the flow solver, is where the time goes.** The README itself says Bubble-Drop takes about 12 s/step on 8 ranks, of which about 0.5 s is the Poisson solve. The rest is mostly near-interface least-squares work: one small dense QR fit for every cut cell and for every cell in a 6-layer band around the interface, redone every time the interface moves (every RK stage).
- **The biggest single-rank win that keeps results bitwise identical:** stop refactoring the least-squares fit of an outer-layer cell when its stencil pattern has not changed. The interface moves a fraction of a cell per step, so most patterns repeat.
- **Next tier:** full-size temporary copies in FillPatch (the base-grid velocity arrays are copied about 9 times per step, pressure 3 times), the coarse/fine mask rebuilt 8 times per level per step, per-step diagnostics that sweep the whole domain, and full-level mask sweeps on every level each RK stage.
- **Neither OpenMP nor GPU parallelism exists yet.** Every kernel uses `[&]` captures with shared scalars, and several call `exit()`, write to a file or `push_back` inside the loop. The interface data lives in host-only containers (`std::vector`, Eigen dynamic matrices, `std::function` for boundary conditions). Many of the fixes leave CPU results bitwise identical, so we can make them in Rounds 1–2 to shrink Round 3.
- **A previous optimization pass is already in this code:** fit caches, distributed fits across ranks, AMG reuse, partial halo exchanges. Those features are switched on by default and are part of our baseline. Some of them make np = 1 and np > 1 take different arithmetic paths (see section 5).

## 2. Rating legend

| rating | meaning |
|---|---|
| **bad** | a clear, large inefficiency, or (for OpenMP/GPU) a structural blocker: host containers, `std::function`, Eigen, sequential logic |
| **mediocre** | moderate waste, or (for OpenMP/GPU) small, local edits needed: captures, shared temporaries, reductions |
| **good** | already efficient, or (for OpenMP/GPU) runs as-is in an AMReX GPU build |
| **no_change** | cold, init-only, unused or out of scope: leave it alone |

Columns follow your rounds: **Single rank (R1)**, **MPI (R2)**, **OpenMP/GPU (R3)**.

## 3. Top 15 avenues (largest expected gain first, within each round)

Overview:

| # | Round | Avenue | Expected gain | Bitwise identical? |
|---|---|---|---|---|
| 1 | R1 | Reuse outer-layer fit weights when the stencil pattern is unchanged | very high | yes at np > 1 (default path); at np = 1 see note |
| 2 | R1 | FillPatch: persistent temporaries, no redundant exchanges, in-place fill on level 0 | high (big base grid) | yes; the level-0 in-place part needs a verify run |
| 3 | R1 | Cut-cell fit passes: drop per-pass geometry recompute, `pow(x,0)`, Eigen temporaries | medium–high | yes |
| 4 | R1 | Mask sweeps: GhostCellIdentification layers and ComputeMasks on every coarse level, each stage | medium–high (big base grid) | yes, if list order is kept |
| 5 | R1 | Cache CFMask per level; rebuild only at regrid | medium | yes |
| 6 | R1 | Per-step diagnostics: fuse sweeps, incremental ErrorFile ODE | medium (high late in ErrorCheck runs) | yes; `Data.dat` identical if sum order is kept |
| 7 | R1 | Remove halo exchanges whose result is never used | medium | yes |
| 8 | R1 | Poisson assembly: fewer heap allocations, reuse structures | low–medium | yes for allocations; partial reassembly needs care |
| 9 | R1 | Level-set tube/reinit housekeeping | low–medium | yes |
| 10 | R2 | Halo-exchange budget: batch u/v/w, limit depth, remove leftover barriers | high at scale | yes (depth limit needs a verify run) |
| 11 | R2 | Interface-work load balance with AMReX's own tools | high at scale | **no**: changes hypre numbering and reduction order |
| 12 | R2 | Batch the many scalar `Allreduce` calls | low–medium | yes at np = 1; very likely at np > 1 |
| 13 | R3 | Kernel hygiene in every `ParallelFor` | enabler | mostly yes on CPU, so it can go early |
| 14 | R3 | GPU-friendly interface data: SoA arrays, scan-built lists, batched fits | enabler (largest custom work) | no (GPU math ≠ CPU math) |
| 15 | R3 | Poisson on GPU: hypre CUDA build, device assembly | enabler | no; may need a smoother choice from you |

### Round 1: single rank

**1. Outer-layer fits: reuse weights when the stencil pattern is unchanged** (custom code)
- *Where:* `FillInVelocityComponents` layer loop (`incFSI_interface.cpp:2029–2092`), `ghostVelocity::LS_Third_Order` (`ghostVelocity.cpp:1596`).
- *Why it costs:* each of the 6 layers of non-fluid cells around every interface gets a dense least-squares fit (QR of roughly (20+N)×26, N up to about 170 stencil points). The cache throws every fit away whenever the geometry changes (`geom_epoch_` bump at `incFSI_interface.cpp:249`), which happens every RK stage. A drop of radius 448 fine cells has about 2.5 M cells per layer.
- *Change:* the fit matrix depends only on which of the 7×7×7 neighbours are included, plus their offsets. Keep weights keyed by that pattern, either per cell across epochs or in a global pattern dictionary, and refactor only when a pattern actually changes.
- *Bitwise:* same matrix gives the same factorization, so the weights are identical. With np > 1 (distribute on, the default) every pass already applies weights, so reuse is bit-identical. At np = 1 the first pass of each geometry uses the direct solve, so we would either cache the QR factors (more memory) or set your np = 1 baseline with `ghost.outer_fit_distribute=1` (an existing switch). The key must use the exact offset doubles; your current grids are powers of two, so the offsets are exact integers.
- *GPU:* afterwards the hot loop is a gather plus a dot product per cell, which suits a GPU well.

**2. FillPatch round-trips** (`incFSI_AMR.cpp:47–111`)
- *Why it costs:* there are about 9 velocity and 3 pressure FillPatch calls per step. Each allocates new full-size MultiFabs (3 per level for velocity), zeroes them, copies all data and swaps. On level 0, FillPatch is only "copy plus ghost exchange", so for Bubble-Drop the whole 512³ base grid is copied 3 times per call. The X/Y/Z boundary routines called right after it start with another full `FillBoundary` (`incFSI_BCs.cpp:11`) that should change nothing (to be verified).
- *Change:* persistent temporaries, rebuilt at regrid; drop the no-op exchange; on level 0, fill ghosts in place, with a one-off verify mode that compares against the copy path (shared faces and deep out-of-domain ghost cells must come out the same). Later, AMReX's `FillPatcher` can fill only the coarse/fine ghost cells on fine levels.

**3. Cut-cell fit passes** (`FillInGhost`, cut part of `FillInVelocityComponents`, `ghostVelocity`/`ghostPressure`)
- *Why it costs:* even on cached passes, `setInterfaceData` recomputes every stencil point's offsets with divisions, a `sqrt` and `pow(·, exp_)` where `exp_ = 0.0` (`ghostVelocity.cpp:399`, `ghostPressure.cpp:226`). Each fresh solve allocates a dozen Eigen temporaries (`constraintLeastSquares` constructor). About two dozen `BL_PROFILE` scopes sit inside per-cell functions, so the profiler adds its own overhead and skews the profile.
- *Change:* skip geometry on cached passes (only constraint points need it); `pow(x, 0.0)` is exactly 1, so return 1; keep same-shape workspaces; move profiler scopes out of the per-cell functions.
- *Bitwise:* identical, provided workspace shapes stay the same (Eigen's vectorized sums depend on memory layout).

**4. Mask sweeps every RK stage** (`GhostCellIdentification`, `ComputeMasks`)
- *Why it costs:* each stage runs `ComputeMasks` on every coarser level, including the whole 512³ level 0 for Bubble-Drop (`incFSI_interface.cpp:4776–4779`), plus 7 full-box sweeps of the finest level to label layers, each followed by a 2-field exchange of all 5 ghost layers. There are explicit barriers at `:253` and `:4566`.
- *Change:* label layers by growing out from the previous layer's list (the band only), keeping list order; recompute coarse masks only where the averaged level set can have changed.

**5. Cache CFMask** (`incFSI.cpp:776, 1076`, `incFSI_interface.cpp:3526`, `incFSI_io.cpp:325, 460`, `MLPoisson_solve.cpp:256`)
- *Why it costs:* the coarse/fine mask depends only on the grids, but it is rebuilt about 8 times per level per step. Each build is a full-level sweep plus an exchange.
- *Change:* build once per regrid. AMReX's `makeFineMask` is the built-in, GPU-ready equivalent. Integer data, so results are identical.

**6. Per-step diagnostics** (`WriteDataFile`, `ErrorFile`, `SpHModalAnalysis`; every step with `WriteDataInt = 1`)
- *Why it costs:* `ComputeBubbleDetails`, `ComputeVolIntegralKE` and the |U| sweep each traverse every cell of every level (with `tanh`). KE allocates a new MultiFab per level per step and builds a `std::vector` per cell. `ErrorFile` integrates its radius ODE from t = 0 with dt = 1e-5 on every rank every step (`incFSI_interface.cpp:4122–4439`), so its cost grows with simulated time.
- *Change:* fuse the sweeps, reuse masks and buffers, and continue the ODE from the last state. Taking the same steps from a stored state gives identical numbers. Raising `WriteDataInt` is a free configuration option too.

**7. Exchanges whose result is never used.** On one rank `FillBoundary` is still box-to-box copying, and with 32³ boxes and 5 ghost layers the ghost region is about 1.26× the valid data. Remove the exchanges that are immediately overwritten or repeated (item 2 is one case).

**8. Poisson assembly** (`MLPoisson::solve`)
- *Why it costs:* every solve (2 per step) rebuilds the hypre matrix for every cell of every level, creates a heap-allocated `Stencil` per row (`MLPoisson_solve.cpp:433`) with a linear-search insert (`Stencil.cpp:97`), and rebuilds CFMask. Small next to the fits (README: Poisson about 0.5 of 12 s), so it is lower priority.
- *Change:* small-buffer stencils, reused hypre objects; later, re-set only rows that changed.

**9. Level-set housekeeping**
- *Why it costs:* `TubeIdentification` checks all 27 neighbours of every far cell (`InterfaceAdvect.cpp:88`), and the index vectors are freed and regrown every call. Reinit runs up to 10–20 iterations, each with 3 exchanges and an allreduce. `Minimum2`/`Maximum2` are out-of-line calls in the reinit hot loop. `ComputePhiFromPsi` recomputes `dx` and `min` for every cell (`Interface.cpp:204`).
- *Change:* precomputed tube flag, kept vector capacity, inlined helpers and hoisted constants. All identical.

### Round 2: MPI

**10. Halo-exchange budget.** I count roughly 100+ exchanges per RK stage, mostly 5-ghost-layer, one component at a time: velocity boundary routines, 7 per `FillInVelocityComponents` call, 7 per `GhostCellIdentification`, up to 60 per reinit. Batch u/v/w with AMReX's multi-MultiFab `FillBoundary` (present in 24.11), limit depth where the readers' stencil depth is known (the code already does this for the layer loop), and remove the leftover profiling barriers.

**11. Load balance of interface work.** The existing custom machinery (`distribute*`/`remoteEval*`) adds one global `Alltoallv` per layer per pass. Once item 1 shrinks the work, re-evaluate it against AMReX-native balancing (the `lb.weighted` cost model already in the code, smaller boxes near the interface). `ghost.outer_fit_remote = 0` vs `1` is documented as exact, so that one comparison stays bitwise. Any change to the distribution map changes hypre's row numbering and reduction order, so expect round-off differences and plan a tolerance check or a new baseline for this item.

**12. Batch scalar reductions.** `ComputeDt` does 3 allreduces per level; `ComputeVolume` one per level per interface; the diagnostics 4–6 per interface per step, plus a dozen more. Packing them into one call each is identical at np = 1, and identical at np > 1 as long as MPI uses the same algorithm for the batched size (usual for small counts, not guaranteed).

### Round 3: OpenMP and GPU

**13. Kernel hygiene.** Use `[=]` captures with `GpuArray` for `dx`; keep temporaries inside the lambda (today `gradPx` at `incFSI_CorrectVel.cpp:169`, the intercept scratch in `GhostCellIdentification` and the reinit products are shared, which is a race under OpenMP/GPU); use `ReduceOps` for sums and maxima; no `exit`/file output/`push_back` in kernels; `MFIter(TilingIfNotGPU())` with `tilebox()` for OpenMP. Most of this leaves CPU bits unchanged and can go in early, alongside Round 1 patches.

**14. Device-friendly interface data.** `InterceptData` is a large array-of-structs with `std::vector`s; index lists are built with `push_back`; fits use Eigen dynamic matrices; boundary conditions call `std::function` (including inside `PhysicalBCFill`, which is marked device code). Needed: structure-of-arrays storage, lists built with a scan, boundary-condition functors, batched small QR, or item 1's dictionary so the device only does gathers.

**15. Poisson on GPU.** Needs hypre built with CUDA, device-side IJ assembly (AMReX's `HypreSolver<MSS>` is worth evaluating) and a check of which BoomerAMG options run on GPU in hypre 2.32. The current smoother (`bamg_smoother = 6`, hybrid symmetric Gauss-Seidel) may need replacing, which is an algorithm-parameter choice for you.

## 4. Ratings by subroutine

| Unit | Key functions | Single rank | MPI | OpenMP/GPU | Why |
|---|---|---|---|---|---|
| Momentum predictor | `ComputeIntermediateVelocity` | good | good | mediocre | clean stencil; captures host `dx`/members by reference |
| Pressure correction | `ComputeFinalVelocityField` | good | good | mediocre | shared `gradPx/y/z` temporaries (race) |
| Poisson right-hand side | `AMGPressurePoisson` (RHS loop) | good | good | mediocre | simple; `[&]` captures |
| Collocated/staggered velocity | `ComputeCollocatedVelocityField`, `ComputeStaggeredVelocityField` | mediocre | mediocre | mediocre | full `setVal` plus a full exchange after each |
| RK2 averaging, copies | `RK2Avg`, `CopyNewToOld`, `CopyFRKVariables` | good | good | mediocre | bandwidth-bound; `MultiFab::LinComb`/`Copy` available |
| Physical boundary conditions | `X/Y/ZVelBoundaryConditions`, `PressureBoundaryConditions`, `CollocatedVelBoundaryConditions`, `PMaskBC`, `PhaseFieldBC` | mediocre | bad | bad | each starts with a full 5-layer exchange; `std::function` per boundary cell |
| FillPatch and average-down | `FillPatchAroundBox*`, `AvgDownVelocity`, `amr_utility` | bad | mediocre | mediocre | reallocation and full copies each call; `PhysicalBCFill` calls `std::function` |
| Time step | `ComputeDt` | mediocre | mediocre | mediocre | CFMask rebuild; 3 allreduces per level |
| Coarse/fine mask | `CFMask::define` (6 call sites) | bad | mediocre | mediocre | rebuilt about 8×/level/step; host loops |
| Level-set advection | `TubeIdentification`, `TubeAdvectLevelSet` | mediocre | mediocre | bad | 27-neighbour scans; lists built by `push_back` |
| Reinitialisation | `LSReinit`, `LSReinitSplit` | mediocre | bad | bad | up to 60 exchanges and 20 allreduces per call; list-based |
| Cut-cell identification | `GhostCellIdentification` | mediocre | bad | bad | 7 full sweeps; barrier and exchange per layer; shared state, `exit` in kernel |
| Coarse-level masks | `ComputeMasks` | bad | mediocre | mediocre | every coarse level, every stage; barrier |
| Bubble volume | `Interface::ComputeVolume` | mediocre | mediocre | mediocre | all cells × interfaces × stages; `tanh`; one allreduce per level |
| Cut-cell velocity fits | `ghostVelocity::fillGhostVelocity`, `shearFree*` | mediocre | mediocre | bad | QR per cut cell per geometry; per-pass geometry recompute; Eigen |
| Outer-layer velocity fits | `FillInVelocityComponents` layers, `LS_Third_Order` | bad | mediocre | bad | QR per layer cell per geometry, redone every stage |
| Cut-cell pressure fits | `FillInGhost`, `ghostPressure::CLS` | mediocre | mediocre | bad | same pattern as the velocity fits, smaller |
| Fit distribution machinery | `distribute*FitWeights`, `remoteEval*` | no_change | mediocre | bad | off at np = 1; one global `Alltoallv` per layer per pass |
| Poisson assembly | `MLPoisson::solve`, `Stencil`, `HypreIJ` set/assemble | mediocre | mediocre | bad | full rebuild per solve; heap per row; host only |
| Poisson solve | `HypreIJ` FlexGMRES + BoomerAMG, AMG reuse | good | good | mediocre | tuned, reused hierarchy; GPU needs a hypre CUDA build and option check |
| Coarse/fine pressure ghosts | `MLPoisson::fillBoundaryFine` | good | good | bad | cached weights; host loops and `std::map` |
| Regrid and tagging | `ErrorEst`, `MakeNewLevel*`, `RemakeLevel`, `MakeDistributionMap` | good | mediocre | mediocre | every 4 steps; default distribution map depends on memory use (see section 5) |
| Per-step diagnostics | `WriteDataFile`, `ComputeBubbleDetails`, `ComputeVolIntegralKE`, `ErrorFile`, `SpHModalAnalysis`, `ErrorInterface` | bad | mediocre | mediocre | full sweeps and allocations every step; ODE restarted from t = 0 |
| Plot/interface/checkpoint output | `WriteFile`, `WriteInterface`, checkpoint | no_change | mediocre | no_change | infrequent; `WriteInterface` writes rank by rank with a barrier each |
| Init-only and cold code | constructors, `SetInitialFlowField`, `*::ComputePsi`, `AlgoimReinit`, `ComputeForces` (2D, unused), `WeightedENO`, `qr.h`, `Viscosity` | no_change | no_change | no_change | not on the per-step path |

## 5. Reproducibility notes (before the first patch)

- **Baseline = this snapshot with its current defaults.** AMG reuse, the fit caches and the fit distribution are on by default. They are part of the reference.
- **For np > 1, run baselines with `lb.memory_order=0`.** With the default, the distribution map at a regrid depends on memory in use, so two identical runs can differ (the README says the same).
- **np = 1 and np > 1 use different arithmetic paths** (fit distribution is on only for np > 1), so keep a separate baseline for each np you test.
- **Compiler flags: settled (2026-12-09).** The build is GCC 8.3.0 + OpenMPI 4.0.5 with `-O3 -std=c++17 -g -Wall` and no `-march`, so code is generated for baseline x86-64 (SSE2), which has no FMA instructions. Inlining or moving code therefore cannot change bits, as long as each expression keeps its order of operations.
- **How AMReX itself is built.** `build3d` was built with AMReX's `./configure`, `make`, `make install` route (with `--enable-pic yes`), not CMake: its `lib/pkgconfig/amrex.pc` is written only by that route, and the solver's GNUmakefile reads compile and link flags from it. Any further AMReX build (profiling now, CUDA in Round 3) must use the same route, or the solver makefile must change. The original settings sit at the top of the `GNUmakefile` in the AMReX source folder.
- **Round 3 cannot be bitwise against the CPU** unless we first make sums order-independent, turn off FMA contraction on both sides, and use identical math functions on host and device (CUDA's `tanh`/`pow` differ from glibc's). Otherwise Round 3 is judged by tolerance against CPU, and bitwise only between GPU runs. You can decide this later; it affects Round 3 only.

## 6. Possible bugs noticed (not touched)

1. `ComputeMasks`, WMask on coarse levels checks `pmask(i, j-1, k)`; it should be `pmask(i, j, k-1)` (`incFSI_interface.cpp:4661`). `GhostCellIdentification` (finest level) has it right.
2. `ComputeVolIntegralKE` uses `dx[0]*dx[1]*dx[1]` for the cell volume (`incFSI_io.cpp:328`). Harmless with cubic cells.
3. `ComputeDt` never resets `umax/vmax/wmax` between levels (`incFSI.cpp:773`), so each level's dt uses velocities from coarser levels too. It may be intended (conservative); please confirm.
4. `WENO3_LS` uses `rp` where `rm` is meant in y and z (`AdvectLS_helper.cpp:48, 68`). Not used by default (WENO5 is).
5. `queryMinMax` computes the max from `minmax.first` (`Utility.cpp:34`). Unused.
6. The README and the makefile disagree on versions (AMReX 24.05 vs 24.11, hypre 2.30 vs 2.32.0), and the README mentions `1bubble/`, `8bubble/` and `docs/`, which are not in the bundle.
7. `last_plt` and `last_chk` are never initialized (`incFSI.H:267`), but `Program()` reads them after the loop to decide whether to write a final plotfile and checkpoint. The test inputs avoid depending on this by writing both inside the loop at the last step.

## 7. What I need for Round 1

1. **Build details:** received (see section 5). The current AMReX install may not include TinyProfiler; `Exec/Bubble-Drop/tests/README.md` explains how to check and how to build a profiling copy (corrected in patch 0002: `./configure` route with `TINY_PROFILE = TRUE`, not CMake).
2. **Regression cases:** provided as patch 0001 (`Exec/Bubble-Drop/tests/`): `inputs.drop-small` (64³, 8 steps, np 1 and 8) and `inputs.drop-medium` (128³, 12 steps, np 32–64). The comparison is byte-identical double-precision checkpoints. A Bubble-wall case with 3–4 levels can follow, once patches touch multi-level code.
3. **Baseline profiles:** pending. Each case run twice at each rank count, with the compare output.
