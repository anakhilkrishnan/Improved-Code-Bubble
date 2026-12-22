# Round 0.5: portability conventions, and incFSI seen through them

**Status (2026-12-16, patch 0021).** This is the Round 0.5 note as written on 2026-12-09. Until 0021 it was kept only as a project doc. The text below the line is unchanged, except the path of the Round 0 study, now `docs/first-pass-optimization-study.md`.

**How it is used.** Round 1's hygiene item in `PROGRESS.md` applies the conventions C1–C18 in every function a Round 1 patch touches. Since the note:
- **C3's open point is settled.** The build has no FMA contraction: `-O3`, no `-march`, so the code is baseline x86-64 (Round 0 study, section 5). Moving arithmetic into inline helpers therefore keeps the bits, as long as each expression keeps its order.
- **C17 is done for the fit code** (0012). The per-cell profiler regions are off by default; `INCFSI_PROFILE_CELLS` in `Src/Header/ProfileCells.H` turns them on.
- **FillPatch did not move up.** The baseline profiles measured it at 1 % of the single-rank run at test size (`docs/baseline-profiles.md`). It waits for a production-size profile (`PROGRESS.md`, R1-2).
- **The counts in section 3** are of the snapshot `384edbf`.

---

Inputs: the seven files you shared from your other AMReX solver (`DomainManager`, `ProjectionWorkspace`, `SpatialDiscretization.H`, `LGFOpenBC`), checked against the AMReX 24.11 source, plus the Round 0 study (`docs/first-pass-optimization-study.md`).

## 1. Your reference solver: what holds up, what doesn't

**Your claims, checked**

| Claim | Verdict |
|---|---|
| Adheres to AMReX types (GpuArray, Array, Vector, BoxArray) | **Yes.** One clarification: `amrex::Array` and `amrex::Vector` are host types (wrappers of `std::array`/`std::vector`). Only `GpuArray`, `Array4`, `Gpu::DeviceVector` and similar can be used inside kernels. You already use them that way. |
| Sync is implicit, "AMReX calls it at the end of a ParallelFor" | **The outcome is right, the mechanism isn't.** `ParallelFor` over a box or a MultiFab returns without synchronizing; kernels run asynchronously on the current stream. Synchronization actually happens at the **end of an MFIter loop** (`MFIter::Finalize` synchronizes the streams), inside **reductions** (`norm0`, `ReduceData::value`), in **`Gpu::copy`** (`dtoh_memcpy` = async copy + `streamSynchronize`), in **communication** (`FillBoundary`, `ParallelCopy`), and in tag-based `ParallelFor` (it must free its tag buffer). `computeSuppBoxArr` is correct because `Gpu::copy` runs on the same stream after both kernels, not because `ParallelFor` synchronized. This matters for two things: when the host may read device data, and how long a temporary used by a kernel outside an MFIter loop must live. |
| DRY, reusable | **Yes.** The operator header (`SpatialDiscretization.H`) is the strongest part: one forced-inline, direction-templated definition per operator, shared by every kernel. |
| "Optimal" portable format | **Portable, yes; optimal, not everywhere.** See the four performance points below. |

**Good practice worth copying into incFSI**
- `[=] AMREX_GPU_DEVICE` lambdas, with members copied to locals first (`tag_thresh = supp_tag_eps`), so `this` is never captured.
- Geometry passed into kernels as `GpuArray` (`InvCellSizeArray()`), never as `const Real*`.
- `MFIter(mf, TilingIfNotGPU())` with `tilebox()`/`growntilebox()`, and one macro (`LGF_NSE_OMP_MFITER`) for the OpenMP pragma.
- Fused launches over many boxes: MultiFab-level `ParallelFor` with `const_arrays()`, and the tag-based copy in `retypeCopy`.
- Persistent scratch, redefined only at regrid (`defineScratch`, `scratchMultiFab` with a high-water ghost count, `buildSolver` kernel cache keyed on length and dx).
- Using an AMReX module for a whole algorithm when it matches exactly (`FFT::OpenBCSolver`).
- Preconditions as `AMREX_ALWAYS_ASSERT_WITH_MESSAGE`, expensive cross-rank checks behind `ENABLE_DEBUG_CHECKS`, and caller contracts written in the headers.
- Inputs gathered into one config struct (`SolverConfig`) and handed to constructors.

**Where it could be faster (performance overrides style here)**
1. **Chains of MultiFab built-ins cost one memory pass each.** In `advanceTimeStep`, assembling r^i is a `Copy` plus i `Saxpy` calls, so 2 + 3i array streams instead of i + 2 for one fused `ParallelFor`. The u^i update (`Copy` + `Saxpy`) and the w^{i,i} update (`Saxpy` + `mult`) are two passes each and can be one. Keep built-ins where they are not hot; fuse chains on the per-stage path.
2. **Per-call allocation is expensive on CPU builds.** Without GPU support (and without `BL_COALESCE_FABS`), `The_Arena` is a plain `malloc` arena (`BArena`). Large fabs then come from `mmap`, so every allocation page-faults through fresh memory. `vor2vel` redefines `psi` and `vel_refresh_err` on every call, which contradicts your own scratch pattern. On GPU builds the pooled `CArena` makes this cheap, so the cost only shows on CPU.
3. **Full deep copies each step.** `stage = state_n` at the start and `state_n = stage` at the end copy all fields twice per step. Swapping at the end leaves one copy.
4. **Recomputed stencils.** `nonLinearTerm` evaluates 4 curls per face, and `divNonLinearTerm` evaluates 24 per cell. On a GPU (memory-bound) that is usually the right trade; on a CPU it may not be. Measure before changing. The alternative is edge vorticity in a scratch MultiFab.

**Smaller fixes**
- `using namespace amrex;` at global scope in `SpatialDiscretization.H` leaks into every file that includes it. Remove it.
- Direction dispatch is a fold expression in `DomainManager` but if/else copies in `ProjectionWorkspace`. `amrex::constexpr_for<0, AMREX_SPACEDIM>` (present in 24.11) covers both.
- Getters return `Geometry`, `BoxArray`, `DistributionMapping` by value. Return `const&`.
- `divU.setVal(0.0)` before a kernel that overwrites every valid cell: `setBndry(0.0)` zeroes only the ghosts.
- The flag early-exit reads `d_flags_ptr[box_no]` without an atomic on the GPU path. That is harmless (flags only go 0 → 1) and can stay.
- `amrex::Abort` inside a kernel does nothing in release GPU builds (it is compiled out under `NDEBUG`). Kernel-side checks need a device flag that the host checks afterwards.

## 2. Conventions for incFSI (the instruction list)

"Bitwise on CPU" means the change cannot alter results on the current CPU build. Every Round 1 patch keeps to the ✔ rules; the ✘ ones wait for a decision or for Round 3.

| # | Rule | Bitwise on CPU |
|---|---|---|
| C1 | Kernels are `[=] AMREX_GPU_DEVICE` lambdas. Copy members (`Mu`, `dt`, `Projection`, flags) to local constants before the loop; never capture `this`. Declare every temporary inside the lambda. | ✔ |
| C2 | Pass geometry as `GpuArray` (`CellSizeArray()`, `ProbLoArray()`). **Keep every arithmetic expression as written**: `/ dx[0]` stays a division. Switching to `* invdx` would change bits. | ✔ (with the rider) |
| C3 | Stencil and pointwise math in `AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE` free functions in headers, templated on direction with `if constexpr`; one definition per operator. | ✔ unless your flags allow FMA contraction (pending your `amrex.pc` line) |
| C4 | Direction dispatch with `amrex::constexpr_for`, not three hand-copied loops. | ✔ |
| C5 | `MFIter(mf, TilingIfNotGPU())` + `tilebox()` + the OpenMP macro, **added together when OpenMP is switched on**. CPU tiles are 1024000×8×8, which changes the cell visit order. That is harmless for element-wise loops but changes running sums and the order of built lists. Without threads, tiling gains nothing. | ✔ element-wise only |
| C6 | Reductions through `ReduceOps`/`ReduceData` or MultiFab built-ins. Min/max can move now. **Sums whose order is part of the result stay explicit loops on the CPU** (`ReduceOps` on GPU builds only): `ReduceOps` promises no order. In AMReX 24.11 its CPU box form added each cell to one running total, but in 26.04 it sums each box into a subtotal of its own, which changed the last bits of the bubble volumes in 0026 (fixed in 0027). The MultiFab form also tiles and reorders. | ✔ min/max; sums as explicit CPU loops |
| C7 | Many small boxes: one fused launch (MultiFab-level `ParallelFor` with `arrays()`, or tags as in `retypeCopy`). | ✔ (pays off on GPU only) |
| C8 | Irregular work (cut cells, tube cells, layer cells) as flat structure-of-arrays in `Gpu::DeviceVector`, processed with `ParallelFor(n, …)`. Build lists by count + `Scan::ExclusiveSum` + fill, never `push_back` inside a kernel. | ✔ if the scan follows the same per-box cell order |
| C9 | Scratch MultiFabs are members, (re)defined only at regrid (your `defineScratch`). Never construct large MultiFabs per call. | ✔ |
| C10 | On hot paths, fuse chains of `Copy`/`Saxpy`/`mult`/`setVal` into one `ParallelFor` with the same per-element operation order. | ✔ |
| C11 | Assume asynchronous execution: the host reads device data only after a syncing call; temporaries used by kernels launched outside an MFIter loop must outlive them; kernel errors go through a device flag. | ✔ |
| C12 | Boundary conditions as small device-callable functor structs (BC type plus parameters), not `std::function`; filled through `PhysBCFunct<GpuBndryFuncFab<F>>` or `FillDomainBoundary`. | ✔ if the functor returns the same values |
| C13 | Communication through AMReX: multi-MultiFab `FillBoundary` for u/v/w, `ParallelCopy`, `ParallelDescriptor` wrappers in place of raw MPI, AMReX's communicator rather than `MPI_COMM_WORLD`. | ✔ (batched reductions: see Round 0, item 12) |
| C14 | Inputs read once into a config struct (like your `SolverConfig`); no `ParmParse` or function-local statics in per-step code. | ✔ |
| C15 | Host containers: `std::string`/`amrex::Concatenate` in place of `new char[]`/`sprintf`/`strcat`; `amrex::Vector` or `Table2D` in place of `double**`. | ✔ |
| C16 | Failures via `amrex::Abort` (which calls `MPI_Abort`), not `exit(1)`, which on one rank leaves the others hanging until walltime. No `using namespace` in headers. | ✔ |
| C17 | `BL_PROFILE` at phase level only, never inside per-cell helpers. | ✔ |
| C18 | Use an AMReX module when it reproduces the result exactly (`makeFineMask`, `FillPatcher`, `FillDomainBoundary` with `reflect_even`, multi-MultiFab `FillBoundary`, `ReduceOps`; `HypreSolver<MSS>` in Round 3). Keep custom code where it would not. | ✔ only where identical |

**Where I override the style for performance**
- **P1. Fuse built-in chains** (C10) on hot paths, even though built-ins read better.
- **P2. Least-squares fits do not go one-per-thread into a `ParallelFor`.** A thread-local (20 + N) × 26 matrix kills GPU occupancy. The path is the pattern dictionary from Round 0, item 1 (host Eigen in Rounds 1–2), then gathers plus small dot products on the device, and batched QR for new patterns.
- **P3. Band-limited work runs over index lists, not whole boxes**, even though box loops are the idiomatic AMReX form. Mask labelling and tube work touch a thin shell; sweeping every box wastes most of the pass.
- **P4. No tiling or OpenMP in Round 1** (C5): no gain without threads, and it reorders sums.

## 3. incFSI through this lens (the Round 0.5 pass)

Counts below exclude commented-out code.

| Convention | State in incFSI | Examples | When |
|---|---|---|---|
| C1 | 64 `[&]` device lambdas, 1 `[=]`; shared temporaries in several | `gradPx` (`incFSI_CorrectVel.cpp:154`), intercept scratch in `GhostCellIdentification`, `Xp…Zm` in reinit, `x,y,z` in every BC routine, `umax` in `ComputeDt` | R1, alongside each perf patch |
| C2 | 97 raw geometry pointers, 0 `GpuArray` | every kernel that uses `dx`/`prob_lo` | R1 (divisions kept) |
| C3 | Helpers out of line in `.cpp` files | `Minimum2/Maximum2` (`WeightedENO.cpp`, used in the reinit hot loop), `WENO5_LS`, `Compute_Normal_Curvature`, `ComputePhiFromPsi` (the level-set ones are in `Src/Interface/LevelSetKernels.H` since R1-9, 0026) | min/max now; arithmetic helpers after the flags check |
| C5 | 91 MFIter loops, 3 tiled | `ErrorEst` only | R3 |
| C6 | 70 scalar MPI reductions; sums and maxima accumulated through captured references | `ComputeDt`, `IsSteady`, `Derive` (max) → now; `ComputeVolume`, `ComputeBubbleDetails`, KE (sums) → explicit CPU loops, `ReduceOps` on GPU (`ComputeVolume` since 0027) | R1 (max/min) |
| C8 | Lists built with `push_back` inside loops; `InterceptData` is a large array-of-structs with vectors | `GhostCellIdentification`, `TubeIdentification`, outer-fit cache | when Round 0 item 4 touches them; R3 |
| C9 | Per-call construction of big MultiFabs on a `malloc` arena | `FillPatchAroundBox*` (3 per level per call), KE field per step, CFMask (about 8/level/step), `MLPoisson` + `HypreIJ` per solve | R1 |
| C10 | `setVal` followed by a full overwrite; separate passes over the same data | U/V/W masks (3 × setVal + loop + exchange) in `ComputeMasks`/`GhostCellIdentification`, `U.setVal(0)` in `ComputeCollocatedVelocityField` | R1 |
| C12 | 144 `std::function` call sites; `PhysicalBCFill` is marked device code but calls `std::function` | all `*BoundaryConditions`, `MLPoisson` boundary rows | R1/R2 (functors return the same values) |
| C13 | 27 raw MPI calls; `MLTraverseIndex` uses `MPI_COMM_WORLD` while everything else uses AMReX's communicator | fit distribution, `SpHModalAnalysis`, numbering | R2 |
| C14 | 39 `ParmParse` constructions, 10 function-local statics reading inputs on first call | `cutFitCacheParams`, `gridCover`, layer exchange depth | R1 |
| C15 | `new char[50]` + `sprintf`/`strcat` for file names; `double**` in `ErrorFile` | `WriteFile`, `WriteInterface`, `ErrorFile` | R1 |
| C16 | 51 `exit(1)` calls (some inside kernels) | intercept checks, cubic solve, Poisson input checks | R1 |
| C17 | About two dozen profiler scopes in per-cell functions | `ghostVelocity`, `ghostPressure`, `leastSquares` | R1 (first patch) |
| C18 | Custom versions of AMReX facilities | `CFMask` (partly `makeFineMask`), `PhaseFieldBC` (= `FillDomainBoundary` with `reflect_even`; verify the corners), FillPatch wrappers (`FillPatcher` for fine levels) | R1/R2, each with a verify run |

**How this changes the Round 0 plan**
- **FillPatch (Round 0, item 2) moves up.** On your CPU build each call `mmap`s and page-faults through fresh arrays of the full level size, several times per RK stage. For Bubble-Drop it is likely a top-two item next to the outer-layer fits. CFMask (item 5) carries the same allocation cost, so it moves up slightly too.
- **A hygiene layer rides along with every Round 1 patch**, not as a separate refactor: C1, C2, C14–C17 in the functions a patch already touches. Each patch stays bitwise-checkable, and Round 3 shrinks as Rounds 1–2 proceed.
- **Rules of engagement for Rounds 1–2:** no reassociated or rewritten arithmetic (C2 rider), no tiling (C5), sums only in order-keeping forms (C6), lists rebuilt only in the same order (C8).
- **No change to the top item:** the outer-layer fit reuse is still the largest single-rank gain, and P2 is its GPU route.
