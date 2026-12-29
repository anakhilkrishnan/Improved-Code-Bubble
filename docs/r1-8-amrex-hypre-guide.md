# Coupling AMReX to hypre: a practical guide, and what R1-8 changed

Status: 2026-12-22, patch 0022 (R1-8); your runs of 0022 recorded in 0023 (section B7). Part A is a guide for anyone who hands a linear system built on AMReX data to hypre. Part B records what R1-8 changed in incFSI, what it was measured to gain here and on your machines, and how it was checked. Part C lists what you ran.

**How this note relates to `docs/poisson-hypre.md`.** That note describes exactly what incFSI solves for the pressure and how (the matrix row by row, the numbering, the solver settings). This one says how to do such a coupling well, using incFSI as the worked example.

**Where the facts come from.**
- **hypre:** the 2.32.0 source, mainly `src/IJ_mv/HYPRE_IJ_mv.h` (the documented interface) and `src/IJ_mv/IJMatrix_parcsr.c` (what `SetValues` and `Assemble` do).
- **AMReX:** the 24.11 source, `Src/Extern/HYPRE` and `Src/Base`.
- **Measurements:** local runs on Claude's machine (2 cores, shared, so only back-to-back pairs compare). Every hypre or AMReX behaviour quoted below was read in that source, at the file named.

---

# Part A. The guide

## A1. Which hypre interface, and which AMReX class

hypre takes a linear system through one of three interfaces. AMReX 24.11 wraps each of them for some operators.

| hypre interface | what it describes | AMReX 24.11 classes that use it | choose it when |
|---|---|---|---|
| **Struct** | one structured grid, the same stencil everywhere | `HypreABecLap` (solver PFMG) | one level, a constant-shape stencil |
| **SStruct** (semi-structured) | several structured parts or levels, plus extra couplings | `HypreABecLap2`; `HypreMLABecLap` (several AMR levels, cell-centred, one component, BoomerAMG or SSAMG) | AMR levels with a standard stencil and standard coarse/fine coupling |
| **IJ** | any sparse matrix, row by row, rows split over the ranks | `HypreABecLap3`, `HypreNodeLap` and `HypreSolver<MSS>`, all through `HypreIJIface` | any stencil, any coupling |

**AMReX's general IJ tools.**
- **`HypreSolver<MSS>`** (`AMReX_HypreSolver.H`) solves one level: one `Geometry`, one `BoxArray`, one `DistributionMapping`, with several variables allowed. You give two functions:
  - a *marker*, which says which points are unknowns;
  - a *filler*, which writes one row: its column count, columns and values, at most `MSS` entries.

  AMReX numbers the unknowns (a count per box, then a prefix sum) and fills the rows, on the GPU if there is one. Each row gets `MSS` slots, which are then packed. It makes one `SetValues` call per box and one `Assemble`.
- **`HypreIJIface`** (`AMReX_HypreIJIface.H`) owns the IJ matrix and vectors and sets up the solver and preconditioner from inputs under a prefix (default `hypre`):
  - `hypre_solver`: `BoomerAMG`, `GMRES`, `COGMRES`, `LGMRES`, `FlexGMRES`, `BiCGSTAB`, `PCG` or `Hybrid`;
  - `hypre_preconditioner`: `BoomerAMG`, `Euclid` or `none`;
  - `recompute_preconditioner` (default true; false keeps the first setup);
  - `write_matrix_files`.

**The rule.**
- **If one of AMReX's classes matches your operator and your discretisation, use it.** It is tested, it runs on GPUs, and its numbering and assembly are already done.
- **Build the IJ system yourself when none matches.** incFSI is such a case:
  - one composite matrix over all AMR levels;
  - ghost-fluid rows next to the interface with up to about 300 entries;
  - a quadratic coarse/fine interpolation of its own;
  - identity rows for the cells inside the bubbles.

  `HypreMLABecLap` would mean a different coarse/fine treatment and no cut-cell rows, so a different numerical method. `HypreSolver<MSS>` handles one level only, and its fixed `MSS` slots per row would cost about 300 slots per row everywhere.

The rest of Part A is about building the IJ system yourself.

## A2. Numbering the unknowns

hypre's IJ interface needs every unknown to have one global row number:
- **Each rank owns one unbroken range** `ilower … iupper`, and the next rank's range starts right after it (`HYPRE_IJMatrixCreate`, "the value of ilower on any process p be exactly one more than the value of iupper on process p−1").
- **Number the cells in a fixed order:** rank by rank, then level by level, box by box in local order, cell by cell. incFSI's `MLTraverseIndex` does this, with i fastest. Keep the numbers in an array per level, with ghost cells (an `iMultiFab`, or better `amrex::FabArray<amrex::BaseFab<HYPRE_BigInt>>`, see the next point), so that a row can look up its neighbours' numbers, coarse/fine ones included.
- **Mind the integer width.** Unless hypre was built with `--enable-bigint` or `--enable-mixedint`, `HYPRE_BigInt` is a 32-bit `int`, so a system can have at most 2,147,483,647 rows. Your cluster's hypre has neither option (`docs/poisson-hypre.md`, section 7). Store the numbers as `HYPRE_BigInt` from the start, so that the code follows whatever hypre it is built against, and stop with a message if the total does not fit (incFSI since 0051, `docs/64-bit-cell-numbers.md`).
- **Keep the numbering until the grids or the distribution maps change** (A5). It depends on nothing else.
- **If you reuse hypre's preconditioner (A7), keep the numbering fixed between regrids.** Give every uncovered cell a row, including cells that are not unknowns at the moment; those get identity rows (1 on the diagonal, b = 0). Otherwise the matrix size changes whenever the interface moves, and a kept hierarchy no longer fits. incFSI does this with `hypre.fixed_numbering`, which `hypre.amg_reuse` switches on.

## A3. Building the rows

These are the practices R1-8 introduced, each with the reason.

1. **Build each row directly in the arrays you hand to hypre.**
   - hypre's `HYPRE_IJMatrixSetValues` takes four arrays: `ncols[r]` (entries in row r), `rows[r]` (its number), and `cols[...]`, `values[...]` (its entries, row after row).
   - Append each row's entries to the end of `cols` and `values` while you build it. Do not create an object per row (before R1-8, incFSI made a heap-allocated `Stencil` per row) and do not copy the finished row afterwards.
   - incFSI: `IJRowBuffer` (`Src/LinearSolver/IJRowBuffer.H`): `beginRow`, `push`, `add`, `endRow`.
2. **Merge repeated columns yourself, and in a fixed order.**
   - Several faces of a cell can refer to the same column: two cut-cell neighbours share most of their stencil cells; a coarse/fine stencil contains the cell itself. Add such contributions into one entry.
   - **hypre will not do it for you.** When the row sizes are given in advance, `SetValues` *replaces* the value of a column that is already in the row; it does not add (`IJMatrix_parcsr.c`, `hypre_IJMatrixSetValuesParCSR`).
   - The order of the additions decides the last bits of the value, so keep it fixed: add to an existing entry, or append in the order the contributions come.
   - Look an entry up by a linear search while the row is short. In long rows (incFSI's rows next to a cut cell have about 200 entries) the search costs n² comparisons. `IJRowBuffer` switches to a small hash table beyond 16 entries; it finds the same entry, so the row is identical.
3. **Put the diagonal entry first.** hypre's smoothers expect it there, and `HYPRE_IJMatrixAssemble` *swaps* it to the front of each row otherwise, which also changes the order of the other entries (`IJMatrix_parcsr.c`, "move diagonal element into first space").
4. **Count the on-rank and off-rank entries of each row while you build it,** and pass them with `HYPRE_IJMatrixSetDiagOffdSizes`.
   - "On-rank" (diag) means the column belongs to this rank's range; "off-rank" (offd) means it doesn't.
   - With exact counts, `SetValues` writes straight into hypre's final arrays. Without them, hypre first fills an auxiliary matrix and converts it at `Assemble`.
   - Too small a count fails with "Too many elements".
   - incFSI counted in a second pass over all entries before R1-8; `IJRowBuffer::endRow` now counts each row while it is still in the cache.
5. **Hand all of this rank's rows over in one `SetValues` call, and only rows this rank owns.** hypre's header says a value set for another rank's row is not passed on: "The actual value needs to be set on proc j". Then call `HYPRE_IJMatrixAssemble` once.
6. **Give `x` and `b` the same row array.** `HYPRE_IJVectorSetValues(x, n, rows, xvals)` and `(b, n, rows, bvals)`. Start `x` from the current solution: the solve then starts close to the answer.
7. **Size the arrays from the previous solve, with room to spare.**
   - Reserve the entries the previous solve used plus an eighth. The number of entries grows a little from solve to solve as the interface grows. An array that outgrows its room is copied into one twice as large, and every page of the new block costs a page fault the first time it is touched.
   - Measured here: this alone took two solves from about 0.55 to 0.30 s of row building each.
8. **Free your arrays as soon as `SetValues` has returned.** hypre now holds its own copy, and the solve that follows (AMG setup, Krylov vectors) is where memory peaks.

## A4. What happens inside hypre between `Create` and `Solve`

The sequence incFSI uses, and what each call costs (Bubble-wall at np = 1, 9 solves; section B1):

| call | what it does | time here |
|---|---|---|
| `HYPRE_IJMatrixCreate`, `SetObjectType(HYPRE_PARCSR)` | the empty matrix object, this rank's row and column range | negligible |
| `HYPRE_IJMatrixSetDiagOffdSizes` | the exact space per row | 0.02 s |
| `HYPRE_IJMatrixInitialize` | allocates the diag and offd arrays | 0.20 s |
| `HYPRE_IJMatrixSetValues` (one call) | copies every row in; for each entry it searches the row's entries set so far | 0.83 s |
| `HYPRE_IJVectorSetValues` (x, b) | the vectors | 0.07 s |
| `HYPRE_IJMatrixAssemble` | finishes the off-rank column map, moves diagonals first | 0.15 s |

hypre's own part of the hand-over, about 1.3 s here, does not depend on how the rows were built. Only our counting pass (0.21 s) could go, and R1-8 removed it.

**Keeping the matrix object between solves does not work when the pattern changes.** `HYPRE_IJMatrixInitialize` can reopen an assembled matrix ("allowing users to modify coefficient values"). After that, though, `SetValues` can only change entries that already exist: a new column gives "Error, element … does not exist" (`IJMatrix_parcsr.c`). In incFSI the interface moves at every stage, and with it the columns of the rows next to it. So the matrix is created anew for every solve.

## A5. Keep everything that depends only on the grids

Many things around the solve change only at a regrid:
- the numbering and its coarse/fine copies;
- the coarse/fine ghost stencils and their interpolation weights;
- the masks of covered cells;
- the list of coarse/fine ghost cells that are filled after the solve.

Build them once and keep them until the grids change.

**Keying such a cache safely in AMReX:**
- **The grids:** `BoxArray::getRefID()` identifies a `BoxArray` object. At a regrid, a level whose boxes changed gets a new object; a level whose boxes are unchanged keeps its object (`AmrCore::regrid`).
- **Keep a copy of the `BoxArray` in the cache.** The copy shares the same object, so the ID cannot be handed to a new `BoxArray` while the cache entry exists.
- **Compare the `DistributionMapping` too** (`operator==`). The same grids on other ranks need other local data.
- **Anything that points into another cache** needs that cache's generation number. incFSI's list of coarse/fine ghost cells points into the cache of interpolation weights; the weight cache counts how often it was emptied, and the list is rebuilt when the count changes.
- **Empty caches that hold AMReX objects** (`FArrayBox`, `MultiFab`, `BoxArray`) in a function registered with `amrex::ExecOnFinalize`. Those objects return memory to AMReX's arenas, which are gone after `amrex::Finalize`; a static destroyed at program exit would free into a dead arena.
- **Order of the finalize functions:** AMReX keeps them on a stack (`AMReX.cpp`, `The_Finalize_Function_Stack`), so the last one registered runs first. Register `HYPRE_Finalize` first, and the functions that destroy kept hypre objects after it, so that they run before it.

**In incFSI after R1-8,** kept until the next regrid:
- the numbering (`poisson.index_cache`, already before R1-8);
- the coarse/fine ghost stencils (already before);
- the interpolation weights (already before);
- **new:** the coarse/fine masks and the list of ghost cells for `fillBoundaryFine`.

## A6. Asking "is this cell in the grid?"

`BoxArray::contains(IntVect)` is convenient and slow:
- **What it does:** it calls `intersects`, which builds a `std::vector` and runs a hashed search through the box list (`AMReX_BoxArray.cpp`).
- **What it cost here:** called once per cell, it was 80 % of the time spent computing the coarse/fine interpolation weights (callgrind, section B1).

Two exact replacements:
- **For a few cells near one place:** call `BoxArray::intersections(region, list)` once for a box that holds all the cells you will ask about, then test each cell against the few boxes in `list` with `Box::contains`. The answer is the same, because a cell of the region is in the array exactly when one of the boxes touching the region contains it.
  - incFSI's `computeCoarseWts`: one call per ghost cell instead of up to 14.
  - `fbfCells`: one call per box instead of one per face cell.
- **For many cells of one box:** build a coverage mask over the box (grown as far as you look) from one `intersections` call. incFSI's `poisson.grid_cover` does this for the matrix rows.

## A7. Setting up and running the solver

- **`HYPRE_Init` once per run.** Call `HYPRE_Finalize` from `amrex::ExecOnFinalize`, before MPI ends. incFSI: `hypreInitOnce` in `HypreIJ.cpp`.
- **Choose the solver for the matrix you have.** incFSI's matrix is not symmetric: the coarse/fine rows and the ghost-fluid rows break the symmetry. So it uses flexible GMRES (restart 30, at most 30 iterations), preconditioned by one BoomerAMG V-cycle (`docs/poisson-hypre.md`, section 7).
- **Keeping the AMG hierarchy (setup reuse).** The AMG setup is the expensive part of a solve, and a hierarchy built for one matrix still preconditions the next well when the next matrix is close.
  - **How to do it with FlexGMRES:** FlexGMRES always calls the preconditioner's setup function. Pass a function that does nothing, and the kept hierarchy is used as it is (`noopPrecondSetup` in `HypreIJ.cpp`).
  - **hypre uses the new matrix on the finest level** of a kept hierarchy: `hypre_BoomerAMGSolve` sets `A_array[0] = A` (`par_amg_solve.c`, line 109). Only the coarse levels are old.
  - **Decide on every rank alike.** The setup is collective, so a rank that builds while another reuses hangs; incFSI reduces the decision with `MPI_MIN`.
  - **Check that the hierarchy has not gone stale:** after a reused solve, if it did not converge or took clearly more iterations than right after its setup, build a new one and continue from the current iterate.
  - AMReX's `HypreIJIface` offers the same idea through `recompute_preconditioner = false`, without the staleness check.
- **Check the result of every solve.** Read the iteration count and the final relative residual, and say so when the solve stopped at the iteration limit. incFSI does not yet (B12 in `PROGRESS.md`).
  - Pass both tolerances. hypre's Krylov solvers stop at ‖r‖ ≤ max(rel_tol·‖b‖, abs_tol), but `HYPRE_FlexGMRESSetAbsoluteTol` has to be called for the second. incFSI reads `abs_tol` and never passes it (B11).

## A8. Reproducibility, and how to check a change

**hypre's answer depends on more than the matrix's values.** With the same values, it still changes if any of these change:
- **The row numbering and the order of entries in each row.** BoomerAMG's coarsening draws random numbers in row order. PMIS seeds them with 2747 plus the rank (`par_indepset.c`), and the sums inside hypre follow the entry order.
- **The split of rows over the ranks.** It changes the seeds and the order of the reductions.
- **How hypre was compiled.** FMA contraction or fast-math would change its arithmetic. Your cluster's hypre has neither (`docs/poisson-hypre.md`, section 7).

So a change around hypre keeps results bitwise identical only if hypre receives the same arrays.

**The fastest exact check of a change to the assembly is to compare those arrays.**
- In a scratch build of the old code and of the new, compute a checksum of every array just before `SetValues`, and print it per solve and rank: `rows`, `ncols`, `cols`, `values`, `x`, `b`, and the diag and offd sizes.
- An FNV-1a hash of the bytes is enough. A difference in any bit of any entry shows.
- Then compare the run's output as usual.

This is how R1-8 was checked (section B3). For small cases, incFSI's `LinearSolver.print_system = 1` also writes the matrix with `HYPRE_IJMatrixPrint`.

## A9. Memory

**What lives during a solve** (incFSI's Bubble-wall at np = 1, 2.68 M rows, 21.6 M entries; `docs/poisson-hypre.md`, sections 6–7):
- **hypre's matrix:** about 12 bytes per entry plus the row pointers.
- **The AMG hierarchy:** memory complexity about 3, roughly 0.55 GB.
- **FlexGMRES:** about 2 × (restart + 1) vectors, 62 in all.

**Your own arrays** (entries 12 bytes each, rows about 32 bytes) should be gone by then (A3, point 8).

**Freed memory and the peak.**
- Arrays that were freed do not always lower the peak resident memory. The C library keeps freed heap memory for reuse unless it is at the top of the heap, so a hole left under arrays that hypre allocated later stays resident.
- Measured here (section B5): the same data peaked 45 MB (2 %) apart between two orders of allocation. With the C library asked to return free memory (`malloc_trim`) after the hand-over, both orders peaked within 4 MB of each other.

## A10. Towards GPUs (Round 3)

- **hypre must be built for CUDA, and its arrays must live on the device.** `HYPRE_IJMatrixInitialize_v2` takes the memory location.
- **Build the rows on the device** the way `HypreSolver<MSS>` does: count per box, prefix sum for the row numbers, fill fixed-size slots per row in a kernel, pack.
- **What incFSI still has that cannot run on a device:**
  - the boundary functions are `std::function`;
  - the coarse/fine stencils sit in `std::unordered_map`s;
  - the rows next to a cut cell need a merge (A3, point 2) with up to 300 entries.

  These would become flat arrays prepared on the host after each regrid, plus a per-row merge in a fixed order.
- **`IJRowBuffer` is a host structure** for Rounds 1 and 2.

---

# Part B. What R1-8 changed

## B1. Where the time went before (measured)

Bubble-wall `wall-small` with 5 levels (`amr.max_level = 4`; the 6-level case needs more memory than this machine has), 4 steps with a regrid at step 4, np = 1: 9 solves of 1.24 M rows (0.83 M after the regrid). Scratch timers in the 0021 code (they add about 2.3 s themselves, so read the rows as proportions):

| part | rows | entries | time | per row |
|---|---|---|---|---|
| regular rows (no special neighbour) | 9.0 M | 63.1 M | 3.6 s | 0.4 µs |
| rows next to a domain boundary | 0.30 M | 1.8 M | 0.10 s | 0.3 µs |
| rows next to a cut cell | 27 k | 5.4 M | 0.56 s | 21 µs |
| fine rows next to a coarser level | 0.67 M | 10.2 M | 1.1 s | 1.6 µs |
| coarse rows next to a finer level (4 fine ghost stencils per face) | 0.17 M | 3.1 M | 2.9 s | 17 µs |
| identity rows | 0.17 M | 0.17 M | 0.01 s | |
| copying finished rows into the hand-over arrays | | | 1.9 s | |

**Inside those times:**
- **The column merge:** 88 M searches with 1.16 billion comparisons.
- **The coarse/fine ghost stencils:** every use copied a `Stencil` (a heap-allocated vector) out of its cache, 1.38 M times.
- **The coarse rows next to a finer level:** each face built four more `Stencil` copies, added them through three temporaries, and scaled them through two more.

**Around the assembly:**
- **The hand-over:** our counting pass, 0.21 s; hypre itself, 1.3 s (A4).
- **`fillBoundaryFine`:** 2.0 s for 0.63 M ghost-cell fills. Each fill made a `BoxArray::contains` call and a hash lookup of its weights.
- **After each regrid:** new ghost stencils and their interpolation weights, 2.4 s over the run (`getGhostStencil` 285 k calls, `computeCoarseWts` 101 k calls). callgrind on a 4-level case put 80 % of `computeCoarseWts` in `BoxArray::contains` and 14 % in allocating its three small `FArrayBox`es.

## B2. The changes (`Src/LinearSolver`, `Src/MLPoisson`)

- **`IJRowBuffer.H` (new):** the rows built in place (A3, points 1–4 and 7):
  - entries merged by the old rule (add to the column's entry, or append), found by a hash table once a row has more than 16 entries;
  - on- and off-rank counts made per row;
  - the arrays freed once hypre has its copy.
- **`HypreIJ`:**
  - keeps its rows in an `IJRowBuffer`, offered through `LinearSolver::rowBuffer()`;
  - `set_A_Val`/`set_A_Row`, `set_x_Val`, `set_b_Val` still work and fill the same buffer (a row ends at `set_b_Val`);
  - the counting pass is gone;
  - the room reserved is the previous solve's count plus an eighth.
- **`MLPoisson::solve`, the row loop:**
  - the six faces (W, S, F, E, N, B, the order the rows were always built in) are one loop over a small table, in place of six copies of the same code;
  - every arithmetic step is the old one, in the old order: the same products, the same additions to the same entries, the same additions to the right-hand side, zero contributions included;
  - a coarse/fine ghost stencil is used by reference from its cache instead of copied;
  - the faces next to a finer level use two reusable scratch rows (`SparseRow`), with the arithmetic of the old `Stencil` operators;
  - the four input checks (`hypre_inputs_check`) end with `amrex::Abort` instead of `exit(1)` (convention C16), after writing the same `ErrorLog` line.
- **`MLPoisson::solve`, the coarse/fine masks:** kept in the numbering's cache until the next regrid (A5).
- **`MLPoisson::fillBoundaryFine`:**
  - the list of ghost cells of each fine level, with pointers to their weights, is built once after a regrid (`fbfCells`, profiler region `MLPoisson::fbfCells()_build`);
  - each solve then only computes the values, with the same expressions in the same order.
- **`computeCoarseWts`:** one `intersections` call per ghost cell instead of up to 14 `contains` calls (A6). The weights are computed exactly as before.
- **Profiler regions:** `getGhostStencil` and `computeCoarseWts` run once per coarse/fine ghost cell (hundreds of thousands of calls), so their regions now use `INCFSI_CELL_PROFILE` (convention C17) and are off by default. Their time is now counted in `MLPoisson::solve()_assemble`.

## B3. Checks

**The matrix, as handed to hypre.** Scratch builds of the 0021 code and of the new code printed a checksum (A8) of `rows`, `ncols`, `cols`, `values`, `x`, `b` and the diag/offd sizes, for every solve on every rank:

| case | solves × ranks | checksums identical | output (`compare_runs.sh`) |
|---|---|---|---|
| `wall-small`, 5 levels, np = 1 | 9 | 9 | identical |
| `wall-small`, 5 levels, np = 2 | 18 | 18 | identical |
| drop, 32³ variant, np = 1 | 9 | 9 | identical, modes files included |
| drop, 32³ variant, np = 2 | 18 | 18 | identical, modes files included |
| `wall-small`, 4 levels, np = 2, `poisson.index_cache = 0` (ghost stencils computed, not cached) | 18 | 18 | identical |
| same, `hypre.amg_reuse = 0` (fluid-only numbering, masks built every solve) | 18 | 18 | identical |
| same, `hypre.diag_offd_sizes = 0` (row sizes instead) | (not printed on this path) | | identical |

The first four rows were run again on the final code; all identical.

**Not exercised by any test case:** a singular system (no Dirichlet condition anywhere), whose pinned row is now cleared and rewritten in place. The code is short and follows the old one line by line.

## B4. Time, here

Back-to-back pairs on this machine, np = 1, TinyProfiler inclusive times; the machine's speed drifts, so only pairs compare:

**`wall-small`, 5 levels, 4 steps (9 solves):**

| | old 1 | new 1 | old 2 | new 2 |
|---|---|---|---|---|
| whole run | 56.5 s | 53.1 s | 58.4 s | 52.9 s |
| Poisson step (`AMGPressurePoisson`) | 37.2 | 33.7 | 38.6 | 33.5 |
| — hypre: GMRES solve / setup | 23.9 / 4.9 | 24.4 / 5.0 | 25.0 / 5.0 | 24.3 / 5.0 |
| — assembly (`MLPoisson::solve()_assemble`) | 5.07 | 2.78 | 5.13 | 2.81 |
| — hand-over (`LinearSolver::assembleSystem()`) | 0.86 | 0.69 | 0.86 | 0.70 |
| — `fillBoundaryFine` | 1.83 | 0.17 | 1.88 | 0.17 |

- **Our code around hypre:** 7.8 s → 3.7 s, about half.
- **The Poisson step:** 11 % shorter.
- **The whole run:** 8 % shorter.
- **hypre's own times** agree within the noise, as they should.
- **What remains of the assembly:**
  - about 0.21 s per solve of row building;
  - 0.52 s at the start and 0.30 s at the regrid for new ghost stencils and weights (1.3–1.5 s and 0.5–0.6 s before the `contains` change, over three runs).

**Drop, 32³ variant, 2 levels, 4 steps (9 solves):**

| | old 1 | new 1 | old 2 | new 2 |
|---|---|---|---|---|
| whole run | 37.4 s | 37.4 s | 39.3 s | 36.5 s |
| Poisson step | 6.33 | 5.21 | 6.75 | 5.00 |
| — assembly | 1.21 | 0.72 | 1.27 | 0.68 |
| — hand-over | 0.16 | 0.13 | 0.16 | 0.12 |
| — `fillBoundaryFine` | 0.96 | under 1 % of the run | 0.99 | under 1 % of the run |

The Poisson step is 20 % shorter. In the drop it is a smaller share of the run, so the whole run gains about 1.4 s, within this machine's noise. TinyProfiler gathers regions that add up to less than 1 % of the run into "Other" (`tiny_profiler.print_threshold`, default 1), which is where the new `fillBoundaryFine` went.

**What I expected at your sizes, and what came out** (section B7):
- **Expected for Bubble-wall at np = 1:** the run 5–6 % shorter, because our code around hypre was 11 % of the run and halved here.
- **Measured:** 2.2 % shorter. Our code around hypre lost a fifth there, not half. On your machine the grid lookups that R1-8 removed cost about 1 µs each, against about 6 µs here, so the work after each regrid was already small there (B7). The estimate took this machine's split of the time for yours; it should have been checked against your profile's split first.

## B5. Memory, here

**Peak resident memory (`VmHWM`), `wall-small` at np = 1:**
- 0021 code: 2,124 MB in two runs;
- R1-8: 2,168 MB in two runs.

**Traced per solve, the difference is not data R1-8 keeps:**
- **What R1-8 does keep:** the coarse/fine masks and the ghost-cell list, about 6 MB here. A build that rebuilt the masks every solve peaked at 2,163 MB.
- **What the C library keeps:**
  - In solves 1–3 the new code holds about 35 MB *less* than the old.
  - In solve 4 its hand-over to hypre leaves a hole of freed heap memory, about 40 MB, under arrays hypre allocated meanwhile.
  - With `malloc_trim(0)` after the hand-over, the old code peaked at 2,078 MB and the new at 2,082 MB.
  - Putting the per-row arrays in one block moved the peak to 2,216 MB, so that version was not kept.

**At your sizes** (section B7) the peaks moved by −15 to +23 MB, and the masks kept until the regrid account for most of it. Returning freed memory to the system after each hand-over (`malloc_trim`, proposed in `PROGRESS.md`) is therefore not worth a program-wide change; I suggest dropping that item (your call).

## B6. Not done, and why

- **Keeping hypre's matrix object between solves:** not possible while the pattern changes at every stage (A4).
- **The rest of the work after a regrid** (0.3–0.5 s per regrid here):
  - `computeCoarseWts` still allocates three small `FArrayBox`es per ghost cell;
  - `getGhostStencil` still builds each stencil with a linear merge.

  Both run once per regrid, about 15 % of what remains of our assembly. They could go further with flat arrays, later.
- **`LinearSolver::getSolution`** (0.1–0.2 s): it gathers the solution box by box with a temporary row list; left alone.
- **Reading inputs per solve:** `HypreIJ::init` and `BoomerAMGPreconditioner` read `ParmParse` at every solve (convention C14). Cheap; left for a hygiene pass.
- **hypre's own hand-over** (`SetValues`, `Assemble`, about 1.3 s here): not ours to change.
- **Building hypre's matrix arrays directly** (considered after your runs, B7): writing the ParCSR arrays ourselves would skip the IJ hand-over, at most 2.6 s per rank on average at np = 96 (`wall-medium`). Part of that time is hypre's own communication setup inside `Assemble`, which a direct build would still need, and the arrays would have to match hypre's internal layout exactly to stay bitwise identical, relying on hypre internals rather than its documented interface. Not pursued.
- **Keeping the row buffers between solves** (considered after your runs): each solve first touches about 260 MB of fresh memory at `wall-small` np = 1. Keeping it would save part of the 0.4 s of row building per solve, for about 5 % more peak memory at np = 1, and almost nothing at np = 96, where each rank builds a ninety-sixth of the rows. Not pursued.

---

## B7. Your runs of 0022 (2026-12-22)

**Same results, everywhere:** `tests/compare_runs.sh` reported IDENTICAL for every run (at np = 8 and 96 the checkpoint files differ only in the order of the FABs):

| case | against | np = 1 | np = 8 | np = 96 (cluster, `-medium`) |
|---|---|---|---|---|
| Bubble-wall | your 0019 runs | identical | identical | identical |
| Bubble-Drop | your 0017 runs | identical, modes files too | identical, modes files too | identical, modes files too |

The drop comparisons at np = 8 and 96 warned that the two runs used different inputs files. The test inputs in the repository have not changed since 0008, so the difference is in the copies made for those runs; the identical output shows it does not touch the case.

**Time, slowest rank** (TinyProfiler; "our code" is the assembly with the work after each regrid, the hand-over and `fillBoundaryFine`):

| case | our code around hypre | Poisson step | hypre's GMRES solve (yardstick) | whole run |
|---|---|---|---|---|
| wall, np = 1 | 12.96 → 10.09 s (−22 %) | 66.68 → 63.85 s (−4.2 %) | 42.17 → 42.21 s | 121.0 → 118.3 s (−2.2 %) |
| wall, np = 8 | 2.70 → 1.94 s (−28 %) | 19.60 → 19.34 s | 14.10 → 14.24 s | 34.9 → 34.8 s |
| wall, np = 96 | 8.88 → 6.06 s (−32 %) | 45.37 → 41.95 s (−7.5 %) | 27.03 → 27.04 s | 121.0 → 115.6 s (−4.5 %) |
| drop, np = 1 | 10.20 → at most 6.71 s (−34 %) | 49.07 → 45.55 s (−7.2 %) | 31.59 → 31.63 s | 178.9 → 175.3 s (−2.0 %) |
| drop, np = 8 | 1.47 → 1.06 s (−28 %) | 12.37 → 11.96 s | 9.15 → 9.14 s | 41.9 → 41.8 s |
| drop, np = 96 | 5.11 → 3.49 s (−32 %) | 29.79 → 27.73 s (−6.9 %) | 19.89 → 19.20 s | 90.6 → 89.6 s (−1.1 %) |

- **The parts, slowest rank:** the assembly lost 24 % (wall, np = 1) to 36 %; the hand-over lost up to a quarter at np = 8 and 96 and nothing at np = 1; `fillBoundaryFine` about half. In the drop at np = 1 `fillBoundaryFine` fell below the profiler's cut-off for "Other" (0.14 s), hence "at most".
- **hypre's solve is the same in each pair** within 1 %, except in the drop at np = 96 (−3.5 %). R1-8 hands hypre the same matrix, so that difference comes from the cluster (other nodes, other traffic), and it makes the drop's np = 96 totals less certain than the others.
- **At np = 96 the Poisson step lost more than our code did** (wall: −3.4 s against −2.8 s): hypre's setup also shrank, 8.91 → 7.83 s. Its first collective step makes every rank wait for the slowest one's assembly, so a faster slowest rank shortens everyone's setup.
- **Why less than here at np = 1.** The work after each regrid was 0.86 s in your 0019 wall run, against 2.5 s here: your machine answers the grid lookups R1-8 removed in about 1 µs, this one in about 6 µs. What R1-8 saved on your machines is mostly the row building, about a fifth to a third per solve.
- **Our code around hypre is now** 8.5 %, 5.6 % and 5.2 % of the wall runs (np = 1, 8, 96; it was 10.7 %, 7.8 % and 7.3 %), and 3.8 %, 2.5 % and 3.9 % of the drop runs (was 5.7 %, 3.5 % and 5.6 %).
- **What remains:** row building, about 0.4 s per solve for 2.68 million rows at wall np = 1, and the hand-over, 2.65 s per rank on average at wall np = 96. Both were weighed and not pursued (B6).

**Peak memory (`VmHWM`, per rank min–max where np > 1):**

| case | before | 0022 | AMReX's own arrays (`Fab`) |
|---|---|---|---|
| wall, np = 1 | 4,931 MB | 4,954 MB | +14 MB (1,602 → 1,616) |
| wall, np = 8 | 580–766 MB | 567–785 MB | +2 MB per rank |
| wall, np = 96 (end of run) | 655–870 MB | 649–862 MB | +1 MB per rank |
| drop, np = 1 | 5,832 MB | 5,844 MB | +11 MB (1,449 → 1,460) |
| drop, np = 8 | 793–817 MB | 796–819 MB | +1 MB per rank |
| drop, np = 96 (after step 12) | 466–648 MB | 467–633 MB | +1 MB per rank |

- **The masks kept until the next regrid are counted with AMReX's arrays,** which grew by those 1–14 MB. In the drop at np = 1 they are the whole change in the peak.
- **The rest is the C library's held memory,** about 9 MB in the wall at np = 1, as found here (B5). At np = 96 the worst rank's peak went down.

# Part C. What to run

Done (2026-12-22): every run below came out identical; the results are in B7.

Results should be **bitwise identical** to your runs of 0019 (Bubble-wall) and 0017 (Bubble-Drop): no solver code changed between those patches and 0021.

1. **Threadripper, `wall-small` and `drop-small`, np = 1 and 8,** default inputs as before. `tests/compare_runs.sh` against your 0019 (wall) and 0017 (drop) runs should report IDENTICAL; at np = 8 only the FAB order in the checkpoint files may differ.
2. **The profiles and memlogs of those runs.** The rows to look at:
   - `MLPoisson::solve()_assemble`;
   - `LinearSolver::assembleSystem()`;
   - `MLPoisson::fillBoundaryFine()`, which may now fall into "Other";
   - `AMGPressurePoisson()`;
   - the yardstick, `HypreIJ::GMRES_solve`, which should not change.
3. **Cluster, `wall-medium` and `drop-medium` at np = 96:** compare against your 0019 and 0017 runs, with profiles and memlogs.

Note for reading the profiles: `MLPoisson::getGhostStencil()` and `MLPoisson::computeCoarseWts()` no longer appear (B2). Their time is now inside `MLPoisson::solve()_assemble`, so compare the assembly with those two rows added to the old one.
