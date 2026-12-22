# The pressure Poisson solve and its use of hypre

What the code solves for the pressure, how it builds and solves the system, and what it takes from hypre. This describes the code as it stood after patch 0019; nothing here changes it. Written for patch 0020 (2026-12-16). Sections 1–7 describe; section 8 lists what is worth knowing before Round 1 touches anything around hypre; section 9 sorts the possible changes by whether they keep results bitwise identical; section 10 corrects two things I said earlier.

**Since then (patch 0022, R1-8):** the rows are built in place, the coarse/fine masks and the fill list are kept until the next regrid, and the counting pass before the hand-over is gone. The matrix hypre receives is the same, bit for bit, so sections 3–7 still describe what is solved and how hypre solves it. The times of section 6 are the old code's. What changed, how to couple AMReX and hypre well, and the new times: `docs/r1-8-amrex-hypre-guide.md`; your runs of 0022 in its section B7 (our code around hypre about a third less at np = 96, a fifth to a third less at np = 1).

**Where the numbers come from.**
- Times: your Threadripper profiles at np = 1 of `wall-small` (0019, 121 s) and `drop-small` (0017, 178.9 s), 17 solves each.
- Matrix and AMG statistics, the reuse pattern and the split of hypre's setup time: local runs of `wall-small` (2 and 4 steps) and `drop-small` (2 steps) at np = 1, with a scratch build of the 0019 code that only adds printing and timers.

## 1. In short

At every Runge–Kutta stage, once the intermediate velocity u* is known, the code solves one linear system for the pressure on all AMR levels at once. It is a 7-point Laplacian on the fluid cells, with interpolation where levels meet and a ghost-fluid treatment next to the interface. The code builds the matrix itself, cell by cell, and hands it to hypre through hypre's IJ interface. hypre solves it with flexible GMRES, preconditioned by one BoomerAMG V-cycle. The AMG hierarchy is kept and reused for up to 8 solves; the matrix is rebuilt and handed over in full at every solve.

In `wall-small` at np = 1 the Poisson step is 55 % of the run (66.7 of 121 s). Of that, 78 % is inside hypre (GMRES iterations 63 %, AMG setups 15 %) and 22 % is our code around it.

## 2. Where it runs

- `incFSI::Initialize`, fresh starts only: one solve after the initial interface setup.
- `incFSI::Scheme`, every Runge–Kutta stage (two per step with RK2), in the correction phase: `AMGPressurePoisson()`, then `ComputeFinalVelocityField` on every level.
- Order within a stage: move the interface (new geometry, masks, cut-cell fits) → predict u* → **Poisson solve** → correct the velocity → cut-face velocities and cut-cell pressures for the new fields.
- `wall-small` (8 steps) does 17 solves, and so does `drop-small`.

## 3. What is solved

Both cases have `Projection = false`, so the unknown is the pressure itself, not a correction:

    ∇²p = (∇·u*) / Δt   in the fluid,   then   u = u* − Δt ∇p   on the fluid faces.

(`Projection = true` would solve for a correction and add it to the old pressure; no input file uses it.)

- **Right-hand side:** the divergence of the face velocities u*, v*, w* in each fluid cell (`PMask == 1`), divided by Δt, on every level, after u* has been averaged down.
- **Domain boundaries:** Dirichlet or Neumann per face (`lobc_p`, `hibc_p`), with values from the boundary functions in `main.cpp`.
  - Wall: p = 1 on the five open faces, ∂p/∂n = 0 on the wall at z = 0.
  - Drop: Dirichlet on every face, but no fluid cell reaches the boundary, so these never enter.
- **Interface:** Dirichlet. At each interface point of a cut cell the pressure is the gas pressure plus surface tension plus normal viscous stress, `P_interface + σκ + μ·(normal shear)` (`SetInterfacePressureVel`). `P_interface` follows the bubble's volume by the polytropic law; for the drop it is a prescribed oscillation.
- **Unknowns:** one per cell not covered by a finer level, on all levels together (a composite grid).
  - Fluid cells carry the equation.
  - Every other uncovered cell (inside a bubble, or just across the interface) carries an identity row `p = 0` (section 5).
  - Covered coarse cells are not unknowns; after the solve they get the average of the fine values.

## 4. The matrix, row by row

Every row is multiplied by its own level's h² (`scale_fact`). A regular row therefore has 1 for each neighbour and −6 on the diagonal, and its right-hand side is h²·(∇·u*)/Δt. With non-cubic cells the y and z coefficients would be (Δx/Δy)² and (Δx/Δz)².

A fluid cell's row starts as the 7-point stencil. Each of its six neighbours is then handled by the first case that applies:

| the neighbour is … | what replaces it in the row |
|---|---|
| outside the domain | Dirichlet: p_ghost = 2p_b − p_P (diagonal −7, the boundary value goes to the right-hand side). Neumann: p_ghost = p_P − h·g (diagonal −5). |
| on the coarser level (a fine cell at a coarse/fine boundary) | a ghost value by quadratic interpolation along the normal: 8/15·(coarse value) + 10/15·p_P − 3/15·p_next. The coarse value is itself a 3×3 quadratic interpolation of coarse cells in the plane of the face, shifted where those cells are covered or outside the domain (`computeCoarseWts`). The row gains up to 9 coarse columns. |
| covered by the finer level (a coarse cell at a coarse/fine boundary) | the flux through that face becomes the average of the 4 fine fluxes, each computed with the fine ghost value above. The coarse row gains fine and coarse columns. Both sides use the same fluxes, so the scheme is conservative across the boundary. |
| a cut cell (`PMask == 2`, just across the interface) | its ghost pressure, written with the weights of the cut-cell pressure fit (`Interpolation_weights`, from `FillInGhostCLS`). The interface values go to the right-hand side. The fluid cells within ±3 cells (`stencil = 3`, a 7×7×7 box) become columns. The row gains up to about 240–290 columns. |
| an ordinary fluid cell | its own column, coefficient 1. |

Other rows:
- **Non-fluid uncovered cells:** identity row, 1·p = 0, with x₀ = 0. They exist only because of the fixed numbering (section 5); no fluid row refers to them.
- **Singular systems** (only Neumann boundaries and no Dirichlet interface): one row is pinned. Neither test case is singular.

**Initial guess:** the current pressure, i.e. the previous stage's solution.

**Not symmetric:** the coarse/fine interpolation and the cut-cell weights make the matrix nonsymmetric. That is why the Krylov method is GMRES and not CG.

**Checks:** with `LinearSolver.hypre_inputs_check = true` (set in every input file) each row is also checked for NaN, infinity and negative column numbers as it is built.

**The rows in numbers** (first solve, local runs, counted by row length):

| | `wall-small` (6 levels) | `drop-small` |
|---|---|---|
| rows | 2,676,736 | 2,097,152 |
| nonzeros (per row) | 21.6 M (8.1) | 12.1 M (5.8) |
| identity rows (1 entry) | 137,376 (5 %) | 1,363,424 (65 %) |
| fluid rows at the domain boundary (2–6) | 40,540 | 0 |
| regular rows (7) | 2,289,872 (86 %) | 700,584 (33 %) |
| coarse/fine rows (8–20) | 197,632 (7 %) | 0 |
| next to the interface (more than 20) | 11,316 (0.4 %) | 33,144 (1.6 %) |
| longest row | 238 | 290 |

- `drop-small` is in effect one level: level 1 covers the whole domain, so it has no coarse/fine rows. The liquid that is solved for lies inside the drop (radius 7 in a box 16 wide) and around the small bubble. The 65 % of cells outside the drop are identity rows, and no fluid row reaches the domain boundary.
- The rows next to the interface are few but long. In `drop-small` 1.6 % of the rows hold about half of the nonzeros (about 5.8 M); in `wall-small` about a tenth.

## 5. Numbering the unknowns (`MLTraverseIndex`)

- Each rank numbers its own cells: levels from 0 to the finest, its boxes in AMReX's local order, the cells of each box with i fastest.
- Rank r's rows follow rank r−1's, so each rank owns one contiguous block of rows. That block is hypre's row partition: hypre's data are distributed exactly like AMReX's boxes.
- With `hypre.amg_reuse` on (the default), every uncovered cell is numbered, fluid or not (the "fixed numbering"). The numbering and the system size then change only at a regrid. Without it only fluid cells would be numbered, and the size would change as the interface moves.
- The numbering and its copies onto the neighbouring levels are cached between solves and rebuilt when the grids or the distribution change (`poisson.index_cache`).
- The coarse/fine ghost stencils and coarse interpolation weights are cached in the same way. Their cost falls on the first solve after the start and after each regrid. In a 2-step local run all 323,584 ghost stencils were built in the first solve and none afterwards.
- Row numbers are C++ `int`, so the system can have at most 2³¹ − 1 (about 2.1 billion) rows, whatever hypre's own integer size.

## 6. One solve, step by step

Times are from `wall-small` at np = 1 on the Threadripper: 17 solves, 66.7 s in all.

| # | step | who | time |
|---|---|---|---|
| 1 | Right-hand side (∇·u*)/Δt on every level | ours | small |
| 2 | Create `MLPoisson`; boundary types and functions; singular check | ours | small |
| 3 | Numbering (cached); coarse/fine masks per level (`CFMask`, rebuilt every solve) | ours | 0.3 s |
| 4 | Create `HypreIJ`: read the `hypre.*` inputs; `HYPRE_Init` the first time only; create the IJ matrix and the x and b vectors; reserve buffers | ours + hypre | small |
| 5 | **Assembly:** every row built as in section 4 and appended to four flat buffers (row lengths, row numbers, columns, values), plus x₀ and b | ours | 9.3 s |
| 6 | **Hand-over:** count each row's on-rank and off-rank entries; `SetDiagOffdSizes`, `Initialize`, one `SetValues` call with all rows, `Assemble`; the same for x and b | ours + hypre | 2.4 s |
| 7 | **Solve:** FlexGMRES with one BoomerAMG V-cycle as preconditioner; a new AMG hierarchy only when the old one may not be reused (section 7.2) | hypre | 52.0 s: AMG setups 9.8, iterations 42.2 |
| 8 | Read the solution back (`IJVectorGetValues`) into `Pressure`, fluid uncovered cells only | ours + hypre | 0.1 s |
| 9 | Destroy the IJ matrix and vectors (the AMG hierarchy stays) | hypre | 0.2 s |
| 10 | After the solve: pressure inside each bubble set to `P_interface`; average down; coarse/fine ghost values on the fine levels by the same quadratic rule (`fillBoundaryFine`); cut-cell ghost pressures with the same weights (`FillInGhost`); domain boundary values | ours | `fillBoundaryFine` 1.2 s; the rest about 1 s, 0.65 s of it the cut-cell pressures |
| 11 | Velocity correction u = u* − Δt∇p (`ComputeFinalVelocityField`, after `AMGPressurePoisson`) | ours | small |

Details:
- Step 5 includes building the coarse/fine stencil caches at the start and after the regrid: 0.9 s of the 9.3 s.
- Step 6, split by local timers (5 solves): our counting pass about a third, hypre's `SetValues` about half, `Assemble` and `Initialize` the rest. At np = 1 no entry is off-rank.
- Step 7:
  - 6–10 GMRES iterations per solve here, so roughly 0.3 s per iteration (one V-cycle, one matrix product, orthogonalisation against up to 30 vectors).
  - The setup time is the AMG setups alone: with a reused hierarchy, GMRES's own setup takes a fraction of a millisecond (local timers).
- `drop-small` at np = 1, for comparison (49.1 s in all): iterations 31.6 s, AMG setups 4.4 s, assembly 7.6 s, hand-over 1.9 s, `fillBoundaryFine` 0.7 s.
- `wall-medium` at np = 96 (cluster, slowest rank, 25 solves, 45.4 s in all): iterations 27.0 s, AMG setups 8.9 s, assembly 3.0 s, hand-over 4.3 s, `fillBoundaryFine` 1.2 s.
  - At this rank count, handing the matrix to hypre costs more than building it.
  - The hand-over has two parts: our counting pass, and hypre's `Assemble`. `Assemble` exchanges entries between the ranks and is collective, so it also holds the wait for the rank with the most rows to build: the assembly takes 1.2 s on the lightest rank and 3.0 s on the heaviest.

## 7. What is taken from hypre

The version is hypre 2.32.0: the local build, and, by the path in `GNUmakefile`, the cluster's. Both are configured alike: no OpenMP, no GPU support and 32-bit integers, with neither `HYPRE_BIGINT` nor `HYPRE_MIXEDINT` (the cluster's `HYPRE_config.h`, checked 2026-12-16). So hypre runs on one thread per rank, and the system can have at most 2³¹ − 1 rows, the same limit as our own numbering. Round 3 would need hypre rebuilt with OpenMP or CUDA, and threaded or GPU smoothing does not give the same arithmetic. The install does not record its compiler flags, but the cluster's library shows them indirectly (checked 2026-12-16):
- It was built with GCC 8.3.0, the same compiler as the solver there.
- It is optimised: none of its 5,948 functions keeps a frame pointer.
- It has no FMA and no 256-bit AVX instructions.
- It shows no sign of `-ffast-math`: no calls to the `_finite` math functions, which glibc 2.17 would substitute.

So it does plain IEEE double arithmetic, as the solver does. Rebuilding it would gain little and is not needed to keep results unchanged.

| piece | what the code uses | setting | set by |
|---|---|---|---|
| Library start and stop | `HYPRE_Init` once per run, `HYPRE_Finalize` inside `amrex::Finalize` | | code |
| Matrix and vectors | IJ interface, stored as ParCSR | sizes of every row given in advance (`hypre.diag_offd_sizes = 1`); all rows in one `SetValues` call | code |
| Krylov solver | flexible GMRES (`ParCSRFlexGMRES`) | restart length 30; at most 30 iterations (`LinearSolver.max_iter`), so it never restarts | code; inputs |
| Stopping test | ‖r‖₂ ≤ rel_tol·‖b‖₂ | `LinearSolver.rel_tol` = 1e-10 (wall), 1e-12 (drop). `abs_tol` is read but never passed to hypre | inputs |
| Preconditioner | BoomerAMG, one V-cycle per application (at most 1 iteration, tolerance 0) | | code |
| Coarsening | PMIS | `hypre.bamg_coarsening = 8` | inputs |
| Interpolation | extended+e in matrix-matrix form; at most 4 entries per row, no truncation | `hypre.bamg_interp = 18`; P_max 4, truncation 0 | inputs; hypre defaults |
| Strength threshold | 0.25 | `hypre.bamg_strong_threshold` (not set) | code default |
| Smoother | hybrid symmetric Gauss-Seidel: Gauss-Seidel within a rank, Jacobi across ranks; 1 sweep down, 1 up | `hypre.bamg_smoother = 6` | inputs; code |
| Coarsest level | Gaussian elimination, at most 9 rows | | hypre defaults |
| Other AMG choices | V-cycle, at most 25 levels, maximum row sum 0.9, lexicographic smoothing order | | hypre defaults |
| Optional AMG settings | aggressive coarsening, P_max, truncation, coarse size and relaxation, sweeps | only when given in the inputs; none of the input files I have sets them | inputs |
| Hierarchy reuse | section 7.2 | `hypre.amg_reuse = 1`, `amg_reuse_max = 8`, `amg_reuse_extra_its = 3` | code defaults |

Not used: standalone BoomerAMG, PCG and PCG+AMG (selectable with `hypre.solver`), the PETSc path (commented out), hypre's structured-grid interfaces (Struct, SStruct), GPUs and hypre's own threading.

### 7.1 The hierarchy hypre builds

First solve, local runs, from hypre's own printout.

`wall-small`, 8 levels:

| level | rows | nonzeros per row |
|---|---|---|
| 0 | 2,676,736 | 8.1 |
| 1 | 778,722 | 33.3 |
| 2 | 102,794 | 75.4 |
| 3 | 11,067 | 98.4 |
| 4 | 1,187 | 95.5 |
| 5 | 137 | 61.3 |
| 6 | 16 | 14.5 |
| 7 | 2 | 2.0 |

- Grid complexity 1.33, operator complexity 2.62, memory complexity 3.13: the coarse levels together hold 1.6 times as many nonzeros as the matrix itself.
- `drop-small`, 7 levels: 2,097,152 → 227,036 → 31,138 → 3,652 → 499 → 59 → 5 rows; operator complexity 2.04.
- The coarse matrices fill in quickly (33 to 98 entries per row), from the extended+e interpolation and the long rows next to the interface.
- Memory, estimated from the complexities: apart from the finest matrix, which it borrows from the IJ object, the hierarchy is about 2.1 times the size of the matrix. That is roughly 0.55 GB at np = 1 in `wall-small`, kept between solves.

### 7.2 Reusing the hierarchy

This optimisation was already in the code before this project (since 2026-10-06; it was then checked against the original to within 1.6e-11). The rules:

- A hierarchy is kept while the row partition, the global size and every level's grids are unchanged, and for at most 8 solves.
- A reused solve that does not converge, or needs more than 3 iterations more than the solve right after the hierarchy's setup, is followed at once by a fresh setup and more GMRES iterations from the current iterate.
- The decision is made on all ranks together, because BoomerAMG's setup is collective.
- With a reused hierarchy the code gives FlexGMRES a setup function that does nothing.

What hypre does with it: at every V-cycle BoomerAMG puts the current matrix on the finest level (`A_array[0] = A` in `hypre_BoomerAMGSolve`). Smoothing on the finest level therefore uses the current matrix; the interpolation and the coarse matrices are those of the setup solve.

Observed locally (`wall-small`, 4 steps):
- A hierarchy was built at the first solve and reused for the next six (6, 7, 7, 10, 10 and 9 iterations).
- A fresh one was built after the regrid at step 4, which left 1.60 M rows.
- No fallbacks.
- A fresh setup took 5.7 s locally at 2.68 M rows.
- By these rules the Threadripper's 17 solves most likely had three setups (start, regrid, 8-solve limit): 9.8 s.

## 8. Worth knowing before working around it

1. **What hypre receives decides its arithmetic, down to the order of entries.**
   - hypre keeps each row's entries in the order given, diagonal first.
   - PMIS breaks ties with random numbers drawn on each rank in row order, seeded by the rank number (`hypre_BoomerAMGIndepSetInit`).
   - A bitwise-identical result therefore needs the same rows, the same numbering, the same entries in the same order within each row, and the same values.
   - Any change of numbering changes the hierarchy. That includes dropping the identity rows, since each of them takes a random number.
2. **The partition is part of the arithmetic.** The smoother is Gauss-Seidel within a rank and Jacobi across ranks, and PMIS is seeded by rank. This is one reason np = 1 and np = 8 cannot agree bit for bit (the round-off differences seen in every np comparison).
3. **Results depend on the reuse schedule.** Which solves get a fresh hierarchy changes the result at round-off level.
   - A restarted run starts with a fresh hierarchy, so it does not reproduce an uninterrupted run bitwise.
   - Changing `amg_reuse_max`, or anything that moves a regrid, changes results.
4. **Between solves the kept hierarchy still points at the destroyed matrix.** This does no harm, because hypre replaces that pointer at the start of every V-cycle. But anything that called into the hierarchy outside a solve would read freed memory.
5. **The stopping test weights the levels unequally.** hypre stops when ‖r‖₂ ≤ rel_tol·‖b‖₂ on the scaled system, and each row carries its level's h². In that norm a level counts roughly in proportion to its cell size times its volume. So the coarse levels dominate the test, and the finest level, where the interface is, counts least. This is a property of the method as it stands, not a fault. I note it because any change of scaling or of solver would change what the tolerance means.
6. **A solve that does not converge is accepted without a warning.** GMRES stops at 30 iterations. If the solve used a kept hierarchy, the code tries once more with a fresh one; after that, or with a fresh hierarchy from the start, it carries on. The iteration count and final residual go to `Data.dat` every step, which is where to look.
7. **The identity rows are a large part of the drop's system:** 65 % of `drop-small`'s unknowns (5 % in the wall). They cost little per row, but every GMRES vector operation and every smoothing sweep on the finest level runs over them. They are the price of the fixed numbering that hierarchy reuse needs.
8. **Everything on the hypre side is rebuilt at every solve.** The IJ matrix and vectors are created, filled, assembled and destroyed, although the numbering changes only at a regrid and, between regrids, only the rows next to the interface change.
9. **GMRES reserves 62 vectors per solve.** FlexGMRES allocates 31 basis vectors and 31 preconditioned vectors of the full system size, 1.3 GB of address space at np = 1 in `wall-small`, and touches only as many as it iterates. That is likely why your memlogs show `VmPeak` about 1.2 GB above `VmHWM`.

## 9. What Round 1 can and cannot change here

Bitwise identical (Round 1):
- **Assembly** (9.3 of 66.7 s at np = 1 in the wall): build the same rows without a heap-allocated stencil per row and without the copies; same numbers, same order of entries.
- **Hand-over** (2.4 s):
  - Our counting pass is about a third of it.
  - hypre allows keeping its matrix object between solves while the partition is unchanged and resetting the values. That would first have to be shown to give the same matrix, entry for entry.
- **After the solve:** `fillBoundaryFine` (1.2 s) finds its ghost cells with a `BoxArray::contains` call per boundary cell and looks up the cached weights at every solve. The list of cells and weights could be kept until the next regrid.
- **Every solve:** the `CFMask` rebuild (about 0.2 s) could also be kept until the next regrid.
- **How hypre is compiled:** checked on the cluster (section 7). It is optimised, with no FMA and no fast-math, so there is nothing to gain here.

Together these are at most about 20 % of the Poisson step (about 13 of 66.7 s in the wall). The other 80 % is hypre's own work.

**Done in 0022 (R1-8):** the assembly, the counting pass, `fillBoundaryFine` and the `CFMask` rebuild, all bitwise identical. Locally they halved (7.8 → 3.7 s in a 9-solve `wall-small` run); on your machines they lost 22–34 % (guide, section B7). Keeping hypre's matrix object turned out not to work: after `Initialize` on an assembled matrix, hypre can only change entries that exist, and the pattern changes at every stage (`docs/r1-8-amrex-hypre-guide.md`, sections A4 and B).

Not bitwise identical: these are numerical changes, for you to decide, and Round 1 leaves them alone.
- AMG settings (aggressive coarsening, interpolation, P_max, smoother).
- The reuse schedule.
- The tolerance or the norm it is measured in.
- Dropping the identity rows.
- A different solver or library: AMReX's own multigrid, hypre's SStruct interface, PETSc.
- GPU execution (Round 3).

## 10. Corrections to what I said before

- **The coarse/fine stencils.** I said they are recomputed at every solve. In fact they are cached between regrids, an optimisation already in the baseline. What recurs at every solve is `fillBoundaryFine` (1.2 s); the 0.9 s of stencil building falls on the first solve after the start and after each regrid.
- **The pattern neighbourhoods.** I described the outer-layer patterns as 9×9×9 neighbourhoods. The input files set `stencil = 3`, which overrides the code's default of 4, so they are 7×7×7.
