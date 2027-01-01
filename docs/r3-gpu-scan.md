# What is ready for the GPU, and what is not

Status: 2026-12-31, at 0057; section 9 updated 2027-01-01 with the measurement after 0057. What has been ported since, and what the first runs on GPUs showed (2027-01-01), is in `docs/r3-gpu-port.md`, section 8. Your question: sort the code into "pretty much GPU ready" and "needs lots of reworking", see whether a third category is needed, and what gains to expect. Start with the ready part; larger problems than today's must fit.

## 1. The answer

**Three categories for our code, plus the two libraries.** The third one is needed: many loops keep their arithmetic and their data but must be written in another form first (boundary conditions, lists, matrix rows).

| | what it is | drop: 96 × 1 | 4 × 24 | wall: 96 × 1 | 4 × 24 |
|---|---|---|---|---|---|
| **Libraries** | hypre, AMReX's ghost cells, copies, interpolation | 75 % | 49.3 s | 79 % | 89.3 s |
| **1. Pretty much ready** | kernels that need small edits | 7 % | 17.5 s | 4 % | 14.5 s |
| **2. Same algorithm, new loop form** | boundary conditions, lists of cells, matrix rows | 4 % | 17.8 s | 3 % | 23.0 s |
| **3. Lots of reworking** | cut-cell records and fits, outer-layer fits, modal analysis | 7 % | 8.8 s | 8 % | 7.7 s |
| Files, regridding | stays on the CPU | 2 % | 1.1 s | 3 % | 1.7 s |
| Waiting for other ranks, rest | | 5 % | 1.0 s | 4 % | 1.6 s |

These are your Param Pravega runs of 2026-12-31 (12 steps, before 0057). The 4 × 24 columns matter more than they seem: two nodes with two GPUs each are 4 ranks, so what stays on the CPU will take about these times.

**What to expect:**
- **Porting category 1 alone will hardly pay.** Even if it and the libraries took no time at all, the rest at 4 ranks would limit the gain over 96 MPI ranks to 1.9 times (drop) and 2.2 times (wall), or 2.9 and 4.4 if the two loops of 0057 now use all their threads. In practice it may well be slower than MPI only for a while, because data moves between CPU and GPU at every change of side.
- **With category 2 as well, the limit is 5.0 and 6.8 times;** with category 3, above 20. These are limits, not forecasts.
- **How much is really gained then depends mostly on hypre.** It is 42 % (drop) and 46 % (wall) of the MPI run, and only a run on your GPU nodes will tell.
- **Larger problems make the GPU look better:** volume work grows with N³, the work at the interface with N² (section 6).

**A correction.** The records said that your hypre smoother (`hypre.bamg_smoother = 6`) does not run on GPUs. It does, and as the same method: hypre solves the same triangular systems with NVIDIA's library (hypre 2.32.0, `parcsr_ls/par_relax_device.c`). So no decision on the solver is needed to start. Triangular solves are slow on GPUs, so another smoother may become a question of speed later, for you to decide with measurements.

## 2. How this was found

1. **A real CUDA compiler judged every source file.** nvcc 12.9 for the A100, AMReX 26.04's headers in their CUDA configuration, AMReX's strict settings (a kernel that uses CPU data is an error). Compiled here, not run: there is no GPU here.
2. **Then the mechanical edits were made by script in a scratch copy** (not in the repository) and compiled again, to see what remains.
3. **Loops without a kernel compile without complaint and still run on the CPU,** so I read the code of every region of your profiles above 0.1 s.
4. **Time shares** are from the profiles in `Exec/results-openmp-2-mixes-parampravega-2026-12-31/`.

**The 76 loops already written as kernels** (`AMREX_GPU_DEVICE`):

| | kernels |
|---|---|
| compile as they are (most of the level set) | 18 |
| need mechanical edits: capture by value, copy members to local constants, make the function public | 42 |
| add to or write a variable shared by all cells: need a reduction, a local variable or a count | 15 |
| other (`getGhostStencil` adds to a C++ map) | 1 |

**What the compiler cannot see:** 18 of the kernels read `dx[...]` or `prob_lo[...]` through a pointer to CPU memory. They compile and would then crash or read wrong values. AMReX's `CellSizeArray()` and `ProbLoArray()` fix it.

## 3. Category 1: pretty much ready

Seconds at 4 × 24. "Threads" says whether the region still needs threading (it took at least 6 times as long with 4 ranks as with 96).

| region | drop | wall | threads | what it needs |
|---|---|---|---|---|
| `InterfaceAdvect::TubeIdentification` | 2.9 | 1.6 | missing | nothing: compiles as it is |
| `WriteDataFile` (largest velocity, pressure range) | 1.4 | 2.1 | missing | reductions |
| `Interface::PhaseFieldBC` | 2.0 | 0.0 | missing | nothing |
| `Interface::TubeComputeLevelSetRHS`, `Reinit`, `TubeAdvectLevelSet` | 2.6 | 1.8 | has | functions made public |
| `Interface::ComputeVolume` | 1.2 | 1.3 | missing | nothing: the GPU form is there |
| `ComputeBubbleDetails` | 1.3 | 1.1 | missing | reductions; two short loops over cut cells wait for category 3 |
| `ErrorFile` | 1.1 | – | partly | reductions (most of the time was the bubble equation, gone with 0056) |
| `ComputeIntermediateVelocity` | 0.4 | 0.9 | has | mechanical |
| `ComputeCollocatedVelocityField`, `ComputeStaggeredVelocityField`, `ComputeFinalVelocityField` | 1.1 | 1.3 | has | mechanical; `Abort` inside a kernel does nothing on a GPU, so a flag |
| `AMGPressurePoisson` (right-hand side) | 0.7 | 0.5 | missing | mechanical, one shared scratch variable |
| `RK2Avg`, `ComputeDt` | 0.7 | 1.1 | missing | mechanical; reductions |
| `CFMask::define`, `ComputeMasks`, face masks of `GhostCellIdentification` | 1.1 | 1.6 | missing | mechanical |
| `WriteFile`, `ErrorEst`, `Bubble::ComputePsi`, the rest of the level-set step | 1.0 | 1.2 | missing | mechanical |

**Results:** equal to the CPU's to round-off. The compiler fuses multiplications and additions on the GPU, and sums run in another order.

## 4. Category 2: same algorithm, new loop form

| region | drop | wall | threads | what it needs |
|---|---|---|---|---|
| `MLPoisson::solve()_assemble`: matrix rows | 4.5 | 14.0 | **0057** | the usual seven-entry rows are in the right form now; the special rows are category 3 |
| `GCI_intercepts`, `GCI_label_work`: cut cells, layers | 6.1 | 5.0 | **0057** | the search is in the right form now; the record it fills is category 3 |
| `CollocatedVelBoundaryConditions`, `X/Y/ZVelBoundaryConditions`, `PressureBoundaryConditions`, `PhysBCFunct`, `PMaskBC` | 6.5 | 0.5 | missing | loops over the faces of the domain as kernels; the boundary values from a table (below) |
| `MLPoisson::fillBoundaryFine`, `fbfCells` | 0.0 | 2.1 | missing | one loop over the list of ghost cells; today it starts one tiny kernel per cell |
| `LinearSolver::getSolution` | 0.7 | 1.2 | missing | mark, count, fill |
| `MLTraverseIndex`: the cell numbers | 0.0 | 0.2 | partly | mark, count, fill |

**Boundary values.** `main.cpp` hands the solver C++ functions of (x, y, z, t), which a GPU cannot call. The least intrusive way: evaluate them on the CPU at the boundary faces, as now, and let the kernel read the numbers from a small array. `main.cpp` stays as it is.

**Mark, count, fill** is the form that both the GPU and many threads need for lists:
1. **Mark:** every cell decides for itself whether it belongs to the list (a cut cell, a matrix row). All cells at once.
2. **Count:** a running sum over the marks gives every entry its place.
3. **Fill:** every entry is written to its place. All at once, in any order.

The list comes out in the order of the plain loop, whatever the number of threads. Before 0057, threads built pieces of the list and then took turns to append them. `Src/Utility/ThreadFor.H` (`cellLists`, `makeSlabs`) and `Src/LinearSolver/IJRowBuffer.H` hold it now; on the GPU the count becomes AMReX's `Scan::PrefixSum`.

## 5. Category 3: lots of reworking

The formulas are mostly fine. What stands in the way is how the data is stored: C++ containers inside containers, which a GPU cannot use, and Eigen matrices that allocate memory inside the loop.

| what | seconds at 4 × 24, drop / wall | why | the way out |
|---|---|---|---|
| **The cut-cell record** (`InterceptData`): 1,320 bytes plus up to ten small arrays per cut cell | used by everything below | arrays of its own in each record | one flat array per quantity for all cut cells of a rank |
| **The cut-cell fits** of velocity and pressure | 1.9 / 2.3 | stored in the record | the arithmetic is ready since 0045 (`ghost.cut_fit_cache = 3`): fixed sizes, no library. The fallback for cells with too few points still uses Eigen; few cells, can stay on the CPU |
| **The outer-layer fits** | 3.2 / 5.4 | patterns in a dictionary keyed by text strings | applying them is a sum per cell: flat arrays of weights. Finding new patterns can stay on the CPU, once per step |
| **The special matrix rows:** next to cut cells, finer or coarser cells, the domain's edge | most of the assembly (below) | rows of up to 300 entries merged in hash tables; stencils in C++ maps | sort and merge on the GPU, or build them on the CPU and send only them: they grow with the interface, not with the volume |
| **The modal analysis** | 3.7 / – | one large QR factorisation per rank (Eigen) | NVIDIA's QR, or keep it on the CPU: the points are few |

**Few special rows, much work.** In `drop-small` they are 5 % of the rows and hold 48 % of the matrix entries; in `wall-small` 10 % and 25 %. Building them takes about 80 % of the wall's assembly time on one core.

This is the ground-up part. The cut-cell record comes first, because the fits, the special rows, the interface pressure and the modal analysis all read it.

## 6. Larger problems

- **Memory decides the size.** With 4 ranks the drop needs about 20 GB for 18.9 million cells: about 1 KB per cell. At that rate an A100 with 80 GB would hold about 75 million cells, four of them 300 million. hypre may need more on a GPU; to be measured early.
- **2³¹ cells (0051) would need about 2.3 TB:** some 30 A100s. The memory per cell is worth reducing before that.
- **Boxes of 64 or 128.** At 4 ranks they cost nothing (`docs/r3-openmp.md`, section 13) and mean fewer kernel launches.
- **The interface's share falls with size.** Doubling the resolution makes 8 times the cells but 4 times the cut cells. So the volume kernels, the ghost cells and hypre set the time of large runs, and category 3 must be on the GPU mainly so that no data has to travel.
- **Counts per rank are 32-bit** in places (list lengths, rows per rank). Enough up to 2 billion per rank, far beyond one GPU's memory.

## 7. Settings that matter

- **Fast math is harmless here.** AMReX's CUDA build compiles with `--use_fast_math` by default. I compared the device code with and without it: for double precision the instructions are the same, the checks for NaN stay, and the level-set files give identical code. It only touches single precision.
- **hypre with CUDA and 64-bit row numbers** (`--with-cuda --enable-mixedint`, a combination in hypre's own tests). The other 64-bit option, `--enable-bigint`, does not work with CUDA. Your settings (coarsening 8, interpolation 18, smoother 6, lexicographic order) are all on hypre's list for GPUs.

## 8. Proposed order of work

| step | what | how to check it |
|---|---|---|
| 1 | The mechanical edits of category 1. They keep the CPU build bit for bit the same | the usual comparison |
| 2 | Category 2: boundary conditions with a table of values, `fillBoundaryFine`, `getSolution`, the cell numbers. Also bit for bit on the CPU, and faster there with few ranks | the usual comparison |
| 3 | The `gpu` flavour in the toolkit: AMReX and hypre with CUDA. First GPU runs, with category 3 still on the CPU: correct, not fast | against the CPU, to round-off |
| 4 | The cut-cell record as flat arrays, then the fits, the interface pressure and the outer layers | bit for bit on the CPU first, then the GPU |
| 5 | The matrix on the GPU: usual rows there, special rows sent over; then those too | hypre's iterations, results |
| 6 | Modal analysis and sums for `Data.dat`; then box sizes, memory, GPU-aware MPI | timing |

Steps 1, 2 and the first half of 4 need no GPU and serve the CPU runs too.

*(Step 3 asked for the machine and its modules; you gave both, and the GPU partitions of Rudra on 2027-01-01: `docs/r3-gpu-port.md`, section 6.)*

## 9. The loops that still need threading

**Measured after 0057** (2027-01-01; details at the end of `docs/r3-openmp.md`, section 13):
- The two rewritten loops fell from 10.6 to 2.3 s (drop) and from 19.0 to 9.4 s (wall) at 4 × 24. About 6 s of what the wall has left were threads waiting for a lock in the 3 assemblies that follow a change of the grids; 0061 removes it.
- 21.6 s (drop) and 17.9 s (wall) were left without threads. 0058 has threaded all of it but 3.6 and 4.9 s: the modal analysis (3.3 s, drop) and parts of AMReX.
- **What a GPU build still does on the CPU** took about 11 s (drop) and 18 s (wall) in these runs: matrix rows, finding the cut cells, computing the fits, modal analysis, regridding, files. With 24 cores per GPU, and if everything else took no time, that would limit the gain over 96 MPI ranks to about 5 and 4 times. The wall's matrix rows are half of its 18 s, before 0061. My estimate; the first GPU runs will show the real shares.

**The forecast of 2026-12-31, before the measurement:**

After 0057, 29 regions above 0.2 s (at 4 × 24, drop or wall) have no or little threading. Together: 22.9 s of the drop's 95 and 18.4 s of the wall's 138.

| | regions | drop, s | wall, s |
|---|---|---|---|
| category 1, pretty much GPU ready | 15 | 12.3 | 10.4 |
| category 2, needs the new loop form | 10 | 7.0 | 4.0 |
| category 3, needs reworking (`SpH_local_qr`) | 1 | 3.3 | – |
| inside AMReX (interpolation and copy plans between levels, regridding) | 3 | 0.4 | 3.9 |

So **11 of the 26 regions of our own code are not GPU ready.** The tables of sections 3 and 4 name them all. Steps 1 and 2 above would thread them on the way: a loop in kernel form gets its threads from `Src/Utility/ThreadFor.H`.

These numbers are from the runs before 0057.
