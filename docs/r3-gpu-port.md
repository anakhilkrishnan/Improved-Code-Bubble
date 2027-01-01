# The GPU port: what was changed, why, and how it was checked

This note goes with entries 0058 and later of `CHANGES.md`. The plan behind it is `docs/r3-gpu-scan.md`, section 8. The steps have the same numbers here.

## 1. Where it stands

| step | what | state |
|---|---|---|
| 1 | the loops that were "pretty much ready" (section 5) | done |
| 2 | boundary conditions, coarse/fine ghost cells, solution, cell numbers (section 4) | done |
| 3 | `gpu` flavours in the toolkit, hypre on the GPU, first runs (section 6) | built and linked here; waits for the first run on a real GPU |
| 4 | the fits near the interface as flat arrays; their passes as kernels (section 7) | the passes are done; finding the cut cells and computing the fits stay on the CPU for now |

**On the CPU nothing changes in the results:** bit for bit the same as before, with and without threads (section 9).

**On a GPU the results should agree with the CPU's to round-off.** I have no GPU here, so this is for your first runs to confirm. I ran the GPU version of the code on a CPU instead, through another of AMReX's GPU backends (section 9.2). That tests the logic of every kernel. It does not test NVIDIA's compiler at run time, the memory of a real GPU, or speed.

## 2. One source for CPU, threads and GPU

A loop over cells is written once, as a *kernel*: a small function of `(i, j, k)` that is given to a loop function. What the loop function does depends on the build:

| loop function | CPU build | CPU build with OpenMP | GPU build |
|---|---|---|---|
| `amrex::ParallelFor(box, f)` | plain loop | plain loop (threads come from tiling in `MFIter`) | kernel on the GPU |
| `amrex::ParallelFor(multifab, f)` | all boxes, one after the other | threads share the boxes, cut into tiles | one kernel for all boxes |
| `threadBoxFor(box, f)`, `threadFor(n, f)` (`Src/Utility/ThreadFor.H`) | plain loop | threads share this one box, or list | kernel on the GPU |
| `cpuBoxFor(box, f)`, `cpuFor(n, f)` (new) | plain loop | threads share it | still a CPU loop, with threads if the build has OpenMP |
| `amrex::ParReduce(...)` | sum, maximum, minimum | per thread, then combined | on the GPU |
| `orderedReduce(...)` (new, `Src/Utility/KernelTools.H`) | the same sum as the plain loop | the same, bit for bit, for any number of threads | `amrex::ParReduce` |

- **AMReX's own functions are used wherever they do the job.** `threadBoxFor` exists because one box often holds all the work (the box with the interface), and AMReX shares boxes or tiles of a standard shape, not one box of our choice.
- **`orderedReduce` exists because of your rule that results must not depend on the number of threads.** A sum of floating-point numbers changes in the last digits when the order of the additions changes, and `ParReduce` adds per thread. `orderedReduce` lets threads compute the values of the cells and then adds them in the order of the plain loop. Maxima and minima do not depend on the order, so they use `ParReduce`.
- **`cpuFor` and `cpuBoxFor` are for what is not a kernel yet.** In a GPU build these loops keep running on the CPU.

## 3. Rules for a kernel

These are the "mechanical edits" of the scan. Whoever adds a loop should follow them; the CUDA compiler, as `Tools/nvcc_as_cxx.sh` calls it, refuses a kernel that breaks rule 1, 2 or 4.

1. **`[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept`, not `[&]`.** `[=]` copies what the kernel uses. `[&]` would hand the GPU addresses of CPU memory.
2. **No class members inside.** Using `Mu` in a kernel really means `this->Mu`, and `this` is a CPU address. So the function first copies what it needs into constants of the same name, and the formulas stay as they were:

   ```cpp
   const amrex::Real Mu = this->Mu, dt = this->dt;
   const auto dx = geom[lev].CellSizeArray();      // not CellSize(), which is a pointer
   threadBoxFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept { ... Mu ... dx[0] ... });
   ```
3. **No pointers to CPU arrays.** `CellSizeArray()`, `ProbLoArray()` and `ProbHiArray()` give small arrays that are copied along. A `std::vector` goes over as `amrex::Gpu::AsyncArray`: it copies the numbers to the GPU and frees the copy once the kernels that read it are done. The compiler does *not* notice a CPU pointer; the program would crash or read nonsense.
4. **The function that contains the kernel must be public.** A rule of the CUDA compiler. This is why the functions of `incFSI` and of the level-set part of `Interface` now stand under `public:`; their data stays private.
5. **No `exit`, `Abort` or `Print` inside.** The kernel raises a `KernelFlag`, and the CPU looks at it after the loop and stops with the same message as before.
6. **A cell writes only what is its own.** Sums, maxima and counters over cells are reductions. A list of cells is made by *mark, count, fill* (`docs/r3-gpu-scan.md`, section 4).
7. **The CPU waits before it reads what a kernel wrote.** Kernels run while the CPU goes on. The end of an `MFIter` loop waits by itself, and so do AMReX's own functions (`setVal`, `FillBoundary`, `ParallelCopy`, reductions). Elsewhere: `amrex::Gpu::streamSynchronize()`. In a CPU build it does nothing.

## 4. Step 2: the loops that needed a new form

### 4.1 Boundary conditions on the domain faces

**Before.** `incFSI_BCs.cpp` had, for each velocity component, for the pressure and for the cell-centred velocity, six hand-written loops, one per face: 1,325 lines. Each cell called the boundary function given in `main.cpp`. No threads. In your runs at 4 ranks × 24 threads they took 4.0 s (drop) and 1.4 s (wall).

**The obstacle.** Those boundary functions are C++ functions of `(x, y, z, t)` that live on the CPU. A kernel cannot call them.

**Now** (`Src/PhysBCFill/BoundaryTable.H`):

- **`BoundaryTable`** calls the functions on the CPU, once per point of the domain faces that a rank's boxes touch, and keeps the values. A kernel reads them from there. A table belongs to one field on one level. It is made again when the time, the grid or the boundary functions change. The boundary conditions are applied many times at the same time level, so this also saves calls.
- **`applyDomainBC`** has the formulas once, for every field and face. With `q` the value inside, `g` the function's value and `h` the cell size:

  | | value given (Dirichlet) | gradient given (Neumann) |
  |---|---|---|
  | the unknown lies on the face (a velocity normal to it) | `q_face = g` | ghost `= q ∓ 2 h g`, with `q` one cell inside |
  | the unknown lies half a cell inside | ghost `= 2 g − q` | ghost `= q ∓ h g` |

  (− on the low side, + on the high side.)
- **The order of the faces is kept:** xlo, ylo, zlo, xhi, yhi, zhi. It matters at the domain's edges, where a later face reads ghost cells that an earlier one has set. Within a face the cells are independent, so they run in parallel.
- **`ghost.bc_fill_beside_box`** and the number of ghost layers work as before.
- **`PMaskBC`,** which mirrors the mask across the domain's faces, is one kernel per face.

What to keep in mind: a boundary function may depend on `(x, y, z, t)` only. That was already required for the results not to depend on the order of the calls. A function that reads other, changing data would now be called less often than before.

### 4.2 Ghost cells between levels: `MLPoisson::fillBoundaryFine`

A fine ghost cell next to a coarser level gets its pressure from 2 fine and 9 coarse cells. The list of these ghost cells was already kept between regrids (0022), but for each of them the loop started three tiny loops of three cells, through pointers to small AMReX arrays.

Now the list is flat: each entry has the ghost cell, the two fine cells, where the three lines of three coarse cells begin, and the nine weights: 152 bytes. One loop runs over the entries of all boxes. The additions keep their order.

**Making the list** after a regrid (`fbfCells`) runs on threads as well: the ghost cells per box and face, then the weights that are missing. Putting them into the table of weights stays serial, because it is a C++ map. *(Since 0061 the table holds the same plain numbers as the list, `CoarseWts`, no longer small AMReX arrays; `docs/r3-openmp.md`, section 9.3.)*

### 4.3 The solution back into the cells: `LinearSolver::getSolution`

**Before,** per box: a list of its rows, one call to hypre for these rows, and a second loop in the same order that wrote the values.

**Now** one call fetches the values of all rows of the rank, and each cell looks up its own: its row number minus the rank's first one. This works because the rows of a rank are numbered without a gap. No list is needed at all.

hypre returns all its local values when it is given no list of rows (`indices = NULL`). I read this in its source for 2.23, 2.30, 2.32 and 3.1.

### 4.4 The cell numbers: `MLTraverseIndex::define`

The unknowns of the pressure system are numbered box by box, cell by cell. The old loop carried a counter from cell to cell, which neither threads nor a GPU can do.

Now it is mark, count, fill:

1. **mark:** 1 where the cell gets a number, 0 where not (solid, or covered by a finer level). The marks go into the array that will hold the numbers, so no extra memory is needed;
2. **count** the marked cells of each slab (a few planes of a box);
3. add the counts up: the first number of each slab;
4. **fill:** each slab numbers its cells from there.

The numbers are the same as before, also the placeholder in cells without a number. On a GPU steps 2 to 4 are a prefix sum per box (`amrex::Scan::PrefixSum`).

### 4.5 Boundary values during interpolation between levels

When AMReX fills a fine level from a coarser one, it asks for the ghost cells outside the domain. `PhysicalBCFill` sets them cell by cell and calls the boundary functions, so it cannot run on a GPU. In a GPU build `HostBndryFuncFab` (`Src/PhysBCFill/HostBndryFuncFab.H`) now runs the same loops on the CPU, in the same order as AMReX's CPU version. CPU builds use AMReX's class as before.

This is the simple solution, not the fast one. These are few cells, but the CPU reads and writes a field for them. Moving it to a table like 4.1 is possible; it needs care, because with more than one ghost layer a cell reads its neighbour further in, which may not be set yet (section 8).

## 5. Step 1: file by file

Loops marked *threads* had no threads before and have them now.

| file | what changed |
|---|---|
| `incFSI_PredictVel.cpp` | predictor (x, y, z), collocated and staggered velocity: rules 1 to 3; the three "Problem computing collocated …" stops are flags now. The second one named the wrong component (z for y); corrected |
| `incFSI_CorrectVel.cpp` | right-hand side, pressure inside the bubbles, corrected velocity: rules 1 to 3; the list of interface pressures goes over as `AsyncArray`; the stops for "merger" and "no bubble" are flags |
| `incFSI.cpp` | `ComputeDt`: three maxima with `ParReduce`; `RK2Avg`, `RK2Avg_Psi`: one shared function; `IsSteady`: a maximum |
| `incFSI_AMR.cpp` | tagging cells for refinement (*threads*); the band around the interface is found by widening in x, then y, then z, instead of searching a cube around every cell. Same cells |
| `incFSI_io.cpp` | plot-file fields, vorticity, kinetic energy, the maxima in `Data.dat`: kernels and reductions (*threads*) |
| `incFSI_interface.cpp` | face masks, nodal mask, `ComputeMasks`, `ComputeBubbleDetails`, the norms in `ErrorFile`, the coverage mask (`gridCover`) (*threads*) |
| `Interface.cpp` | ghost cells of the level sets at the domain faces; both `ComputeVolume` through `orderedReduce` (their separate GPU version is gone) |
| `InterfaceAdvect.cpp`, `LevelSetKernels.H` | finding the tube cells (*threads*); the list of cells in one box is made by slabs |
| `Bubble.cpp`, `Sphere.cpp`, `Cylinder.cpp`, `Foil.cpp` | the initial level set: kernels, except for the perturbed bubble (it calls Boost), which stays on the CPU |
| `CFMask.cpp`, `FineCover.H` | the coarse/fine mask: one small kernel per overlap of two boxes (*threads*) |
| `incFSI.H`, `Interface.H` | functions public, data private (rule 4) |
| `Utility.cpp` | `queryMinMax` stays a CPU loop: nothing calls it |

## 6. Step 3: building and running on GPUs

### 6.1 The commands

```
Tools/check.sh gpu                      what is there; also what Slurm says about the GPU nodes
Tools/build.sh gpu prof                 AMReX, hypre and our code with CUDA, plus AMReX's profilers
Tools/build.sh gpu-omp prof             the same, with OpenMP for the loops that are left on the CPU

cd Exec/Bubble-Drop
../../Tools/submit_test.sh --runs 1 tests/inputs.drop-small gpu1          one job on the GPU nodes, one rank per GPU
```

Or all first tests as two jobs, from the top folder:

```
Tools/build.sh prof                                      if there is no recent CPU program
Tools/submit_list.sh Tools/lists/gpu-0-reference.txt     4 CPU runs on 2 nodes, their checkpoints are kept
Tools/submit_list.sh Tools/lists/gpu-1-first.txt         8 runs on one GPU node, compared with them
```

The first build takes long: nvcc needs several times as long as g++, and AMReX and hypre are built once per compiler and CUDA version.

**On Rudra, the first time.** One small run first; the rest only if that one works:

```
cd <folder of the code> && git pull
Tools/check.sh gpu                                       must name CUDA 13.0, GCC 13.4 and partition gpu-debug
Tools/build.sh gpu-omp prof                              the first program; downloads and builds hypre and AMReX too

cd Exec/Bubble-Drop                                      one short run on one node, both GPUs, 24 cores each
../../Tools/submit_test.sh --runs 1 --threads 24 tests/inputs.drop-small first
```

It worked if `runs/small-np2-t24-first-a/run_info.txt` says `exit: 0`. Then, from the top folder:

```
Tools/build.sh gpu prof
Tools/build.sh prof                                      the CPU program for the comparison
Tools/submit_list.sh Tools/lists/gpu-0-reference.txt     on CPU nodes
Tools/submit_list.sh Tools/lists/gpu-1-first.txt         on a GPU node, when the first job has finished
```

What a GPU job may ask for on Rudra (the cluster's table of limits, which you sent on 2027-01-01). A node has 2 GPUs, 48 cores in 2 sockets, and gives at most 180 GB of memory to a job (20 GB if it does not ask):

| partition | GPUs | nodes | time | jobs per user: in the queue, running | |
|---|---|---|---|---|---|
| `gpu-debug` | 1–8 | 1–4 | 1 h | 4, 2 | the default of `Tools/` |
| `gpu-small` | 10–50 | 5–25 | 24 h | 8, 4 | `--partition gpu-small --nodes 5 --time 2:00:00` and more |
| `gpu-large` | 52–200 | 26–100 | 12 h | 4, 2 | |
| `gpu-massive` | 202–400 | 101–200 | 6 h | 2, 2 | |

**Slurm applies these numbers** (your `sacctmgr show qos`, 2027-01-01): `gpu-debug` takes at most 8 GPUs, 4 nodes and 192 cores per job, with 2 jobs of a user running and 4 in the queue; the 4 GPUs in the text shown at login are out of date. One difference: for `gpu-massive` Slurm allows 512 GPUs on 256 nodes, the table says 400 on 200. Slurm shows only the largest sizes here; the smallest ones are from the table.

A list that the hour of `gpu-debug` ends can be submitted again: finished runs are skipped.

### 6.2 What the toolkit does differently

- **Environment.** `load_env_gpu` in `Tools/machines/parampravega.sh` and `rudra.sh` has the modules and paths of your two files `env-pravega.sh` and `env-rudra.sh`. FFTW and cmake are left out, because nothing here uses them. Jobs load it by themselves; you do not have to source anything.
- **Versions.** AMReX 26.12, the latest release (you run the development branch; a release has a fixed commit, which the toolkit checks), and hypre 3.1.0. CUDA 12.2 with GCC 11.2 on Pravega, CUDA 13 with GCC 13.4 on Rudra.
- **`GPU_ARCH`** is the generation of the GPUs: 80 for Rudra's A100, 70 for Pravega's V100. CUDA 13 no longer knows the V100, so Pravega stays with CUDA 12.
- **AMReX** is built with `USE_GPU_RDC = FALSE`: the GPU code of each file is complete by itself, so the program links with the ordinary linker.
- **hypre** is built with `--with-cuda --enable-mixedint` (64-bit row numbers).
- **`Tools/nvcc_as_cxx.sh`** stands in for the compiler. Our `GNUmakefile` has one variable for the compiler; CUDA needs nvcc to compile and mpicxx to link. The script does the one or the other, so the `GNUmakefile` stays as it is.
- **hypre asks for a memory library, Umpire, from version 3.0 on.** It keeps GPU memory for reuse, because asking the driver for each array is slow. Our code gives hypre such a pool from AMReX (`HypreIJ.cpp`), so hypre is built `--without-umpire` and there is one library less to install. The pool is separate from AMReX's own, because both sides run their kernels independently of each other.
- **NVIDIA's HPC SDK keeps its libraries in two places,** and hypre's `configure` looks in one. `build.sh` makes a folder of links for it, `bubble-deps/cuda-<version>-links`.
- **Only our own GPU builds of the libraries are used,** those in `bubble-deps/`. An install does not show all of its GPU options.

### 6.3 Settings that every GPU run gets

The job scripts add them to the run's copy of the inputs file (`gpu_settings` in `Tools/common.sh`):

| setting | why |
|---|---|
| `amrex.the_arena_is_managed = 1` | fields lie in memory that CPU and GPU can both read. **Needed** as long as some loops run on the CPU |
| `amrex.the_arena_init_size = 0` | AMReX normally takes 3/4 of the GPU's memory at the start; hypre needs room too |
| `tiny_profiler.device_synchronize_around_region = 1` (`prof` only) | the profiler waits for the GPU at the start and end of each region. Without it a region shows only the time to *start* its kernels |

### 6.4 hypre on the GPU

- The matrix, both vectors, the setup and the solve are on the GPU. The rows are still built on the CPU and then copied (step 5 of the plan).
- hypre sorts the entries of each row in its own way, so sums over a row are added in another order than on the CPU. Results agree to round-off, not bit for bit.
- Your settings (coarsening 8, interpolation 18, smoother 6) run on GPUs as the same methods.
- For the sparse products of the setup it uses its own kernels, not NVIDIA's (`HYPRE_SetSpGemmUseVendor(0)`), which need much more memory. AMReX does the same.

### 6.5 What still runs on the CPU in a GPU build

Of category 3 in `docs/r3-gpu-scan.md`: finding cut cells and filling their record, computing the fits (not applying them, section 7), the matrix rows, the forces, the modal analysis, `Algoim`; and section 4.5. Most of these loops read fields that the GPU has just written. The memory pages travel to the CPU and back each time, which is slow. **So the first GPU runs will be correct, not fast.** `gpu-omp` gives these loops threads.

### 6.6 If the first runs fail

| what you see | likely cause | what to do |
|---|---|---|
| `Tools/check.sh gpu` stops with "the environment … could not be loaded" | a module or path in `load_env_gpu` | compare with your `env-*.sh`; correct `Tools/machines/<name>.sh` |
| a compiler process is killed on the login node | nvcc needs much memory | `Tools/build.sh --jobs 2 gpu-omp prof`; what is finished is kept |
| `sbatch` refuses the job | partition or options | `Tools/check.sh gpu` shows Slurm's GPU partitions; correct `GPU_PARTITION`, `GPU_JOB_OPTIONS`, `GPU_CORES_PER_NODE` |
| `mpirun` cannot start on the nodes | NVIDIA's Open MPI and Slurm | `GPU_LAUNCHER` in the machine file; how do your present GPU jobs start their ranks? |
| `CUDA driver version is insufficient for CUDA runtime version` | the node's driver is older than CUDA 13 asks for (580), or the job got no GPU | send me the first lines of `job.<number>.out`: `nvidia-smi` prints the driver there |
| `Segfault in kernel`, `illegal memory access`, or a crash with a `Backtrace` file | a kernel reads CPU memory (section 9.2), or a CPU loop runs before the GPU has finished | send me the run's folder |
| `Out of gpu memory`, `cudaMalloc` or `cudaErrorMemoryAllocation` | fields and hypre together do not fit | more GPUs, or a smaller case first |
| hypre needs more iterations than on the CPU, or does not converge | the coarsening uses the GPU's random numbers, so the coarse grids differ a little | a few iterations are normal; many are not: send me `log` |

## 7. Step 4: the fits near the interface

### 7.1 The idea

After the interface has moved, each cut cell and each cell of the 15 outer layers gets a least-squares fit. That is done once per geometry. Then come several **passes** over the velocity and the pressure, and in each pass a cell's new value is a sum: *stencil values times stored numbers*.

The passes read and write the fields. The making of the fits mostly works on small matrices. So the passes belong on the GPU first: otherwise the fields near the interface travel to the CPU and back in every pass.

What stood in the way was the storage. The stored numbers sat in small arrays, several for each cell, inside the cell's record (`InterceptData`). A GPU cannot follow those.

### 7.2 The flat arrays (`Src/ghostValueComputation/FitStore.H`)

One array per quantity for all cells; each cell knows where its part begins.

**`CutFits`: the cut cells of one interface on one level** (for `ghost.cut_fit_cache = 3`, your setting):

| array | per cell | written by | read by |
|---|---|---|---|
| `cell` | index, box, number of crossings `m`, stencil size `N`, where its parts begin | CPU, once per geometry | kernels |
| `stencil` | `N` block numbers of 2 bytes | CPU | kernels |
| `X` | 30 × (3 + `m`) numbers: velocity | CPU | velocity pass |
| `w` | `m + N` numbers: pressure | CPU | pressure pass, matrix |
| `P` | 6 places: interface pressure | CPU, each pass | pressure pass |
| `stress` | 6 places: normal stress at the crossings | velocity pass | CPU, each pass |
| `moments` | 46 numbers for the measured `Max_P_Comp`, `Max_Vel_Comp` | both passes | CPU, once per step |

**`LayerFits`: the cells of the outer layers.** A cell's fit depends only on the pattern of its stencil, and the patterns were already kept in a dictionary. Now a flat list has, for each cell, where its pattern's stencil and weights are. The list is made once per geometry; before, it was put together again for each of the 15 layers in each pass.

**Where this lies:** on a GPU in *managed* memory, which moves to whoever reads it. The weights are written once by the CPU and then stay on the GPU. What goes back and forth in each pass is small: at most 12 numbers per cut cell.

### 7.3 What runs where now

| part | before | now, in a GPU build |
|---|---|---|
| reading the stencils off the masks (cut cells, outer layers) | CPU | **GPU**, one bit per block cell |
| computing the fits and new patterns | CPU | CPU, from these bits, with threads |
| velocity and pressure passes at the cut cells | CPU | **GPU** |
| the 15 outer layers of each velocity pass | CPU | **GPU**, one kernel per layer |
| interface pressure (`SetInterfacePressureVel`) | CPU | CPU: it uses the records only, no field |
| cells with too few stencil cells (`recursive_order_drop.dat`) | CPU | CPU, the direct fit as before |
| finding the cut cells and their crossings | CPU | CPU |
| matrix rows, forces, modal analysis | CPU | CPU |

The arithmetic of the passes is the old one, operation by operation, so the CPU's results are the same bit for bit.

**Other settings.** `ghost.cut_fit_cache` 0, 1 and 2, `ghost.outer_fit_patterns = 0` and the `..._verify` settings work as before, on the CPU, in a GPU build too. For a GPU run keep `cut_fit_cache = 3` and `outer_fit_patterns = 1`, as in the inputs files.

### 7.4 What is left of step 4

- **Finding the cut cells** (`GhostCellIdentification`) reads the level set and writes the mask, once per stage. It is in the form "mark, count, fill" already (0057); its record is still filled on the CPU.
- **Computing the fits on the GPU.** The functions for it (`cutFitPoly.H`) are written so that they can run there. They need about 8 KB of scratch space per cell.
- **The matrix rows** next to the interface are step 5.

## 8. Noticed on the way, left as it is

None of these was changed, because each would change results or is not ours to decide.

- **`ComputeMasks` builds the mask of the z faces with the cell below in y:** `pmask(i,j-1,k)` where the x and y versions suggest `pmask(i,j,k-1)`. It is so in the authors' original code too (`Original_Src/incFSI/incFSI_interface.cpp`, line 3554), and looks like a copy of the y version. The function sets the masks of the levels below the finest, in every step, and those of a new grid; on the finest level `GhostCellIdentification` sets the right ones. The interface lies on the finest level, so the faces concerned are under finer cells, whose averages replace their values. I therefore expect no effect on results, but have not tested it. A question for the authors.
- **The kinetic energy** in `Data.dat` uses `dx[0]*dx[1]*dx[1]` as the volume of a cell. The same number as long as cells are cubes.
- **`queryMinMax`** computes its maximum from the minimum found so far. Nothing calls it.
- **Two or more ghost layers outside the domain** (`PhysicalBCFill`): on the low side the outer layer is computed from the inner one before that is set. The interpolation that asks for them uses one layer only.

## 9. How it was checked

The three cases below were run after steps 1 and 2 (0058) and again after step 4 (0059), both on the CPU and as the GPU version. The other settings of the fits were run after step 4.

### 9.1 On the CPU

Compared with `fae452a`, the commit before entry 0057, byte by byte: checkpoints with ghost cells, plot files, `Data.dat`, modal amplitudes.

| case | MPI only, 2 ranks (AMReX 24.11, hypre 2.32) | OpenMP, 2 ranks × 2 threads (AMReX 26.04, hypre 2.30) |
|---|---|---|
| `drop-film` (all steps) | identical | identical |
| `drop-small`, 3 steps, with plot files | identical | identical |
| `wall-small`, 3 steps, with plot files | identical | identical |
| `drop-film` with other settings of the fits: `ghost.cut_fit_cache` 0, 1, 2; `grid_cover = 0`; `outer_fit_patterns = 0`; `outer_fit_cache = 0`; `outer_fit_cache_verify = 1` | identical | identical |

### 9.2 The GPU version, run on a CPU

AMReX can also produce GPU code for Intel's GPUs (its SYCL backend), and Intel's compiler can run such code on an ordinary CPU. I built AMReX and our code that way in a scratch folder, not in the repository, with three small changes to that copy of AMReX: it accepts the CPU as "the GPU", it allows loops that are meant for the CPU (switched off in this backend), and it does without Intel's random numbers, which we do not use. Then all kernels run through the GPU branches of AMReX and of our code: `ParallelFor` on a device queue, prefix sums, reductions, copies to and from the device, while the CPU goes on without waiting. hypre was a CPU build.

The largest difference in the last checkpoint, relative to the field's largest value (all fields, all levels):

| case | ranks | GPU version against CPU version, same ranks | for comparison: CPU version, 1 against 2 ranks |
|---|---|---|---|
| `drop-film`, all steps | 1 | 1.9 × 10⁻⁹ | 2.0 × 10⁻⁹ |
| `drop-small`, 3 steps, 2 levels, modal analysis | 1 | 1.6 × 10⁻¹² | 2.6 × 10⁻¹¹ |
| `drop-small`, the same | 2 | 7.1 × 10⁻¹³ | |
| `wall-small`, 3 steps, 6 levels | 1 | 1.8 × 10⁻¹² | 9.0 × 10⁻¹⁰ |

So the GPU version differs from the CPU version no more, and mostly far less, than two CPU runs with different numbers of ranks differ from each other. hypre took the same number of iterations in every solve that I compared.

**What this cannot show:** CPU and "GPU" share one memory here, so a kernel that reads a CPU pointer works in this test and would crash on a real GPU. Against that there are the CUDA compiler's two strict checks, which are on in our build, and the list of everything that the kernels take along (section 9.3). If the first real run crashes with *"Segfault in kernel"* or *"illegal memory access"*, this is the first suspect; please send me the `Backtrace` file.

### 9.3 With NVIDIA's compiler

nvcc 12.9 for the A100 compiles all source files with the strict checks of section 3. With the toolkit's flavours `gpu prof` and `gpu-omp prof` both cases also link, with AMReX 26.12 and hypre 3.1.0, both built with CUDA. Started here, the program finds all its libraries and stops with AMReX's message that there is no CUDA driver.

**With CUDA 13.0, the version on Rudra** (2027-01-01): the toolkit built hypre 3.1.0, AMReX 26.12 and both cases with `gpu-omp prof`, for the A100, with GCC 13.3. Nothing had to be changed in the code. On two cores hypre took about 11 minutes, AMReX 10 and our code 7.

(One exception, corrected in 0059: commit `9d647b8`, entry 0058, does not compile for CUDA. `gridCover` had become a kernel after my last check, in a private function.)

What the kernels take along was also listed automatically, by type, for all 89 kernels: numbers, boxes, small arrays, array descriptors, and pointers. I followed each pointer to where it is set: all of them lead to GPU or managed memory. No kernel takes a pointer to the grid's geometry, a `std::vector`, or `this`. (The few kernels that exist only in GPU builds are not in this list; those I checked by eye.)

### 9.4 Time on the CPU

One core, MPI-only build, 4 steps, the smaller time of two runs. "Before" is 0057. The machine's own noise is about 5 %.

| | drop-small before | now | wall-small before | now |
|---|---|---|---|---|
| whole run, s | 89.8 | 90.2 | 104.2 | 97.1 |
| the same without hypre, s | 59.3 | 59.2 | 48.0 | 45.0 |
| `ErrorEst` (tagging) | 0.32 | 0.00 | 0.20 | 0.00 |
| `CollocatedVelBoundaryConditions` | 1.08 | 0.77 | – | – |
| `fillBoundaryFine` | – | – | 0.30 | 0.05 |

No region is slower beyond the noise. Step 4 (0059), measured the same way: the cut-cell fits 5.6 → 4.8 s (drop) and 1.9 → 1.6 s (wall), the outer layers unchanged. With one core this was not the aim: the gain is in the runs with many threads per rank, where the boundary conditions, the masks and the reductions had none. The list `Tools/lists/openmp-4-after-0057.txt` measures the state before this change; the same list with a new program will show the difference.
