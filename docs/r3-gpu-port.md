# The GPU port: what was changed, why, and how it was checked

This note goes with entries 0058 and later of `CHANGES.md`. The plan behind it is `docs/r3-gpu-scan.md`, section 8. The steps have the same numbers here.

## 1. Where it stands

| step | what | state |
|---|---|---|
| 1 | the loops that were "pretty much ready" (section 5) | done |
| 2 | boundary conditions, coarse/fine ghost cells, solution, cell numbers (section 4) | done |
| 3 | `gpu` flavours in the toolkit, hypre on the GPU, first runs (section 6) | done: first runs on Rudra on 2027-01-01 (section 8.1) |
| 4 | the fits near the interface as flat arrays; their passes as kernels (section 7); finding the cut cells (section 8.5); computing the fits (section 8.18) | done |
| 5 | the matrix rows on the GPU (section 8.7) | done; the rows next to the interface or to another level since 0073 (section 8.19) |
| 6 | the rest: modal analysis (done, section 8.12), box sizes (measured, section 8.16), messages from GPU to GPU (AMReX's are, hypre's not yet, section 8.17), more nodes, memory | partly done |

**On the CPU nothing changes in the results:** bit for bit the same as before, with and without threads (section 10).

**On a GPU the results agree with the CPU's to round-off.** The runs on real GPUs have confirmed it, for both cases and both sizes (sections 8.1 and 8.8).

**Speed** (Rudra, one node with 2 A100, against 96 CPU cores): the third runs (2027-01-02, entries up to 0070) take 33 s for `drop-medium`, where 96 cores take 56 s, and 58 s for `wall-medium`, where they take 91 s. That is 1.7 and 1.6 times as fast, with hypre's smoother 18 and boxes of up to 64³ (section 8.16). The first version, one day earlier, was 3 to 5 times slower than the 96 cores. With smoother 6, the default, hypre's solve takes about 4 times as long (section 8.9). Entries 0072 and 0073 are not in these numbers.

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
8. **A loop on the CPU keeps its hands off the fields.** This is the lesson of the first GPU runs (section 8). A field that the CPU reads, even in a few cells, travels to the CPU and back. What a CPU loop needs, a kernel collects for it first (section 8.3).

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

### 4.5 Ghost cells outside the domain, during the fills between levels

When AMReX fills a fine level from a coarser one, it asks for the ghost cells outside the domain: a *function object* gets the field and sets them. Until 0062 this was our `PhysicalBCFill`, which went from cell to cell and called the boundary functions of `main.cpp`. In a GPU build it ran on the CPU. I had expected little of it, "these are few cells". In the first GPU run of the drop it was the largest item of all: 106 of 307 seconds.

**Now** (entry 0064, `Src/PhysBCFill/DomainGhostFill.H`) it is kernels, in all builds. The values of the boundary functions come from a `BoundaryTable`, as in section 4.1. The formulas are the ones of the table there.

**What needed care is the order.** The old loop set the cells one after the other, and a cell can use the value of its neighbour: with two or more ghost layers, the outer layer is computed from the inner one. So the result depended on the order of the cells, and we want the same numbers as before.

- The old code went through 26 regions: beside the 6 faces of the domain, then the 12 edges, then the 8 corners. These follow one another as before, one kernel each.
- Within a region, the cells that depend on each other form lines at right angles to a face. The kernel runs over the lines, all at once. Along a line it goes cell by cell, with rising index as before. So on the high side a layer uses the one that was just set, and on the low side what was there before (section 9).
- A cell that lies outside of two or three faces gets the formula of the last one in the order xlo, ylo, zlo, xhi, yhi, zhi, as before.
- A velocity component stored *on* a face of the domain gets the given value there. With a given gradient, the face sets nothing on itself, and the face before it in the order decides.

**How it was checked:** a small test program has the old and the new code side by side. It fills random fields on random boxes that reach out of the domain, with all kinds of boundary conditions, periodic directions, 1 to 3 ghost layers and all three velocity components and cell-centred fields: 4,000 cases, 42 million values, all bits equal, with 1 thread and with 3. Then the three test cases of section 10.1. (The first version of the kernel failed this test: AMReX's regions on the high side include the points on the face, which I had overlooked.)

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

- The matrix, both vectors, the setup and the solve are on the GPU. Since 0066 the rows are built there too (section 8.7).
- hypre sorts the entries of each row in its own way, so sums over a row are added in another order than on the CPU. Results agree to round-off, not bit for bit.
- Your settings (coarsening 8, interpolation 18, smoother 6) run on GPUs as the same methods.
- For the sparse products of the setup it uses its own kernels, not NVIDIA's (`HYPRE_SetSpGemmUseVendor(0)`), which need much more memory. AMReX does the same.

### 6.5 What still runs on the CPU in a GPU build

Since 0073: computing the crossings of the cut cells, the direct fit of the few cells whose stencil does not determine a quadratic, what the coarse/fine faces add to the matrix (once after each change of the grids), the interface pressure, the modal analysis, `Algoim`, and writing files. (`ComputeForces` is not called by anything.) Writing files reads whole fields, and so does `Algoim` where a run uses it for the reinitialisation. The others work on the records of the cut cells, or on what kernels have collected for them (section 8). `gpu-omp` gives these loops threads, so it is the flavour to use.

The modal analysis took 8.5 of the drop's 307 s, nearly all of it for its system of equations, on one core per rank (step 6).

### 6.6 If the first runs fail

| what you see | likely cause | what to do |
|---|---|---|
| `Tools/check.sh gpu` stops with "the environment … could not be loaded" | a module or path in `load_env_gpu` | compare with your `env-*.sh`; correct `Tools/machines/<name>.sh` |
| a compiler process is killed on the login node | nvcc needs much memory | `Tools/build.sh --jobs 2 gpu-omp prof`; what is finished is kept |
| `sbatch` refuses the job | partition or options | `Tools/check.sh gpu` shows Slurm's GPU partitions; correct `GPU_PARTITION`, `GPU_JOB_OPTIONS`, `GPU_CORES_PER_NODE` |
| `mpirun` cannot start on the nodes | NVIDIA's Open MPI and Slurm | `GPU_LAUNCHER` in the machine file; how do your present GPU jobs start their ranks? |
| `CUDA driver version is insufficient for CUDA runtime version` | the node's driver is older than CUDA 13 asks for (580), or the job got no GPU | send me the first lines of `job.<number>.out`: `nvidia-smi` prints the driver there |
| `Segfault in kernel`, `illegal memory access`, or a crash with a `Backtrace` file | a kernel reads CPU memory (section 10.2), or a CPU loop runs before the GPU has finished | send me the run's folder |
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

**Where this lies:** until 0062 in *managed* memory, which moves to whoever reads it. Since 0065 the arrays that the CPU writes once and the kernels read many times exist twice, and the others lie in CPU memory that kernels can reach (section 8.6).

### 7.3 What runs where now

| part | before | now, in a GPU build |
|---|---|---|
| reading the stencils off the masks (cut cells, outer layers) | CPU | **GPU**, one bit per block cell |
| computing the fits and new patterns | CPU | CPU, from these bits, with threads; since 0072 **GPU** (section 8.18) |
| velocity and pressure passes at the cut cells | CPU | **GPU** |
| the 15 outer layers of each velocity pass | CPU | **GPU**, one kernel per layer |
| interface pressure (`SetInterfacePressureVel`) | CPU | CPU: it uses the records only, no field |
| cells with too few stencil cells (`recursive_order_drop.dat`) | CPU | CPU, the direct fit as before |
| finding the cut cells; the labels of the outer layers | CPU | CPU; since 0065 **GPU** (section 8.5) |
| the crossings in the cut cells | CPU | CPU, since 0065 from values that a kernel collects |
| matrix rows | CPU | CPU; since 0066 **GPU**, except the special ones (section 8.7); since 0073 those too (section 8.19) |
| forces, modal analysis | CPU | CPU |

The arithmetic of the passes is the old one, operation by operation, so the CPU's results are the same bit for bit.

**Other settings.** `ghost.cut_fit_cache` 0, 1 and 2, `ghost.outer_fit_patterns = 0` and the `..._verify` settings work as before, on the CPU, in a GPU build too. For a GPU run keep `cut_fit_cache = 3` and `outer_fit_patterns = 1`, as in the inputs files.

### 7.4 What is left of step 4

**Computing the fits on the GPU:** done in 0072, section 8.18.

## 8. The runs on GPUs, and what was done after each (0064 to 0073)

### 8.1 The first runs: the results are right

Program `cb6d6df` (entry 0062), one node of Rudra with 2 A100 (80 GB), 2027-01-01. The results are in `Exec/results-gpu-0-reference-rudra-2027-01-01` and `Exec/results-gpu-1-first-rudra-2027-01-01`. All eight runs ended normally. The largest difference from the CPU run in the last checkpoint, relative to the field's largest value:

| case | GPU runs | largest difference from the CPU |
|---|---|---|
| drop, small and medium | 1 GPU; 2 GPUs; 2 GPUs with 16 threads each | 7.0 × 10⁻¹¹ or less |
| wall, small and medium | 1 GPU; 2 GPUs with 16 threads each | 2.0 × 10⁻⁸ or less |

Two CPU runs with different numbers of ranks differ by as much, for instance `wall-medium` with 96 × 1 against 4 × 24 by 4.7 × 10⁻⁸ (`Exec/results-openmp-2-mixes-parampravega-2026-12-31`): the pressure equation is solved to a relative residual of 10⁻¹² (drop) and 10⁻¹⁰ (wall), not exactly.

### 8.2 The time, and where it went

Seconds for the steps, without start and end:

| case | CPU | 2 GPUs, 16 threads each |
|---|---|---|
| `drop-small` | 23.6 (8 cores) | 46.0 |
| `wall-small` | 30.0 (8 cores) | 28.9 |
| `drop-medium` | 56.3 (96 cores) | 306.7 (boxes of 64³ at most: 284.8) |
| `wall-medium` | 90.7 (96 cores) | 249.1 |

The medium cases by kind of work, in seconds:

| kind of work | drop: 96 cores | 2 GPUs | wall: 96 cores | 2 GPUs | ran on |
|---|---|---|---|---|---|
| hypre, solve | 18.5 | 44.5 | 24.7 | 68.5 | GPU |
| hypre, setup | 4.5 | **1.6** | 8.2 | **1.9** | GPU |
| ghost cells outside the domain | 0.4 | 105.7 | 0.0 | 2.5 | CPU |
| cut cells: finding, labels of the layers | 0.4 | 58.8 | 0.3 | 51.7 | CPU |
| fits: computing them | 2.4 | 27.3 | 4.0 | 49.6 | CPU |
| matrix rows, and handing them to hypre | 2.2 | 25.9 | 3.8 | 45.7 | CPU |
| modal analysis | 1.2 | 8.5 | – | – | CPU |
| writing files | 1.7 | 9.4 | 3.4 | 7.6 | CPU |
| copies between boxes and ranks | 18.3 | 12.4 | 40.7 | 12.6 | GPU |
| everything else | 8.9 | 21.8 | 9.8 | 21.1 | GPU |

**What is a kernel already is fast.** The advection of the level set, the predictor, the passes of the fits and hypre's setup take less time on two GPUs than on 96 cores.

**What still runs on the CPU takes 10 to 200 times as long as on 96 cores.** With 32 threads it should take 3 times as long. The arithmetic is the same, so it is not that. It is the memory. The fields lie in *managed* memory: GPU and CPU can both use the same address, and the driver moves the *page* (4 KB to 2 MB) that is touched to the side that touches it. Each time it stops the program, looks up the page, copies it and goes on. Labelling the layers reads the whole mask, so the whole mask moved to the CPU, and at the next kernel all of it moved back, 156 times in this run. The ghost cells outside the domain are few, but they lie in nearly every page of the boxes at the boundary, and the fills ask for them 531 times.

**hypre's solve is the exception.** It runs on the GPU and is still slower than on 96 cores. Section 8.9.

### 8.3 The cure

A field stays on the GPU. The CPU gets what it needs in one piece, collected by a kernel, and returns its results in one piece. A copy of 100 MB in one piece takes about 10 ms.

`Src/Utility/HostDevice.H` has three forms for data that both sides need. In a CPU build they cost nothing: the first two are ordinary arrays, the third is the field itself.

| form | where it lies | for |
|---|---|---|
| `Mirrored<T>` | twice, in CPU and in GPU memory; `upload()` and `download()` copy it over | everything that both sides need |
| `HostCopy<FAB>` | a copy of a field in CPU memory, made by `update()` | CPU loops that read a field that seldom changes |
| `Pinned<T>` | in CPU memory, at a fixed place | the CPU's side of such copies |

*(Until 0067 kernels also read and wrote `Pinned` arrays directly, over the bus. Section 8.10.)*

### 8.4 Ghost cells outside the domain (0064)

Section 4.5.

### 8.5 Cut cells and layers (0065)

`GhostCellIdentification` is in the form *mark, count, fill* since 0057. The two marks are now small structs with an operator (`CutCellMark`, `LayerMark` in `Src/incFSI/CutCellKernels.H`), which the CPU build calls from its loop and the GPU build from a kernel. They are the old tests, word for word.

- **In a GPU build** one kernel goes over the cells of all boxes (AMReX's `ParallelFor` over a list of boxes). A cell that is marked takes the next free place in a list. If the list turns out too short, the kernel runs again with a longer one; that is allowed because a mark writes the same values when it runs twice. The CPU gets the list and sorts it, box by box, into the order of the old loop. So the lists are those of the CPU build, and everything that follows from their order too.
- **The crossings** (where the interface crosses the lines to the neighbouring cells, with its normal and curvature there) are still computed on the CPU: 500 lines with many cases. They read the level set within two cells of the cut cell. In a GPU build a kernel copies these 5 × 5 × 5 values for every cut cell, 1 KB each, into one array, which then goes to the CPU, and the 500 lines read them there, unchanged (`PsiBlocks`).

### 8.6 The arrays of the fits (0065)

| array (`FitStore.H`) | form now | why |
|---|---|---|
| cells, stencils, weights of velocity and pressure, basis | `Mirrored` | written by the CPU once per geometry, read by kernels in every pass |
| bits of the stencils, interface pressure, normal stress, moments | `Mirrored` (until 0067 `Pinned`) | written by one side and read by the other, once |
| the patterns of the outer layers | host arrays, and `PatternStore` in GPU memory | see below |

**The patterns.** During the medium drop each rank met about 220,000 different stencil patterns. Each had two small arrays of its own in managed memory, together up to 1.25 GB at a time, and they moved to the GPU page by page. Now a pattern's numbers are ordinary CPU arrays, and a new geometry's *new* patterns are copied to the GPU together, into one piece of memory. Patterns that were not used for 8 geometries are dropped as before. When more than half of a piece has been dropped, the rest of it moves to the newest piece and the memory is given back. So at most twice the memory in use is held.

### 8.7 The matrix (0066)

Step 5 of the plan. On the CPU, `MLPoisson::solve` marks each cell's kind of row, counts, and fills (0057). A *regular* row is seven numbers that follow from the cell alone. An *identity* row belongs to a cell that is not fluid. A *special* row lies next to a cut cell, to another level or to the domain's boundary; in the small cases these are 5 to 10 % of the rows, with up to half of all entries.

The test for the kind of row is now one struct, `RowKind` (`Src/LinearSolver/DeviceRows.H`), for the CPU loop and the kernel alike. In a GPU build:

1. a kernel marks the cells of a level. It notes the length, first guess and right-hand side of each regular and identity row, and lists the special cells with their two values of the fields;
2. the CPU's threads build the special rows with the same code as before. The cell numbers, the coarse/fine mask and the mask come from `HostCopy`s; the first two change only with the grids, so they are copied once per grid;
3. a prefix sum over the lengths gives every row its place;
4. kernels write the regular and identity rows, and copy the special ones to their places.

hypre then gets the arrays where they are. Before, all rows were built in CPU memory and copied over: 0.8 GB (drop) and 1.7 GB (wall) per GPU and solve in the medium cases.

**The place of a row follows from its number,** so the order in which the cells come does not matter. In the CPU build the rows stand in the order of the cells. hypre sorts them by number in both cases.

### 8.8 The second runs (2027-01-02)

Program `e10108c` (entry 0067), one node of Rudra with 2 A100. The results are in `Exec/results-gpu-2-after-0067-rudra-2027-01-02`. All ten runs ended normally and agree with the CPU as closely as the first ones: the drop to 7.9 × 10⁻¹¹ or better, the wall to 2.0 × 10⁻⁸ or better, with every smoother.

Seconds for the steps, without start and end, and without writing files:

| case | 96 CPU cores | 2 GPUs, first runs | 2 GPUs now, smoother 6 | smoother 18 | smoother 12 | smoother 11 |
|---|---|---|---|---|---|---|
| `drop-medium` | 56.3 | 306.7 | 89.6 | **56.3** | 58.2 | 57.6 |
| `wall-medium` | 90.7 | 249.1 | 126.1 | **77.3** | 80.2 | 80.4 |

By kind of work, as in section 8.2:

| kind of work | drop: 96 cores | first runs | now, smoother 18 | wall: 96 cores | first runs | now, smoother 18 |
|---|---|---|---|---|---|---|
| hypre, solve | 18.5 | 44.5 | 11.3 | 24.7 | 68.5 | 18.7 |
| hypre, setup | 4.5 | 1.6 | 1.1 | 8.2 | 1.9 | 1.9 |
| ghost cells outside the domain | 0.4 | 105.7 | **0.6** | 0.0 | 2.5 | 0.3 |
| cut cells: finding, labels of the layers | 0.4 | 58.8 | **2.3** | 0.3 | 51.7 | **3.1** |
| fits: computing them | 2.4 | 27.3 | 6.0 | 4.0 | 49.6 | 12.1 |
| matrix rows, and handing them to hypre | 2.2 | 25.9 | 7.8 | 3.8 | 45.7 | 16.8 |
| modal analysis | 1.2 | 8.5 | 9.6 | – | – | – |
| writing files | 1.7 | 9.4 | 13.3 | 3.4 | 7.6 | 18.4 |
| copies between boxes and ranks | 18.3 | 12.4 | 5.0 | 40.7 | 12.6 | 9.2 |
| everything else | 8.9 | 21.8 | 12.6 | 9.8 | 21.1 | 15.3 |

- **The moves of pages were the cause.** The four kinds of work that had run on the CPU took 218 s in the drop and 150 s in the wall; now 17 and 32 s. I had estimated 10 to 20 s for both, so the wall is worse than that.
- **Two GPUs now do the work of about 96 CPU cores** (drop) **or a little more** (wall).
- **What the CPU still does took too long for its work.** With 32 threads, building the matrix rows and computing the fits should take about 3 times what 96 cores take: together 6 s (drop) and 13 s (wall). They took 12 and 25 s. Sections 8.10 and 8.11 say why, and what has changed since.
- **Writing files** varies from run to run (7 to 18 s for the same files), so it is the file system. Two ranks write two files; 96 ranks write many at once.

### 8.9 hypre's solve and its smoother

The smoother of the inputs files, `hypre.bamg_smoother = 6`, is a symmetric Gauss–Seidel sweep: forward, then backward. In such a sweep each unknown uses the new values of the ones before it. A CPU core does this at full speed. On a GPU hypre solves two triangular systems for it (`hypre_BoomerAMGRelaxHybridGaussSeidelDevice` in its source): the unknowns are sorted into groups that do not depend on each other, and the groups are taken one after the other. That is many small steps per sweep, and a GPU is good at few large ones.

hypre's manual lists the smoothers that it supports on GPUs: 3, 4, 6, 7, 11, 12, 16 and 18. Four of them update all unknowns at once:

| `hypre.bamg_smoother` | name |
|---|---|
| 18 | l1-Jacobi: the residual divided by a sum over the row, chosen so that it needs no tuning to converge |
| 11, 12 | two-stage Gauss–Seidel: the sweep replaced by one or two products with the lower part of the matrix |
| 16 | Chebyshev polynomial |

**Iterations per solve, measured here on the CPU** (small cases, 3 steps, two solves per step, 2 ranks):

| smoother | `drop-small` | `wall-small` | hypre's solve on the CPU, drop and wall |
|---|---|---|---|
| 6, as now | 8 8 11 10 12 10 | 6 7 7 10 10 9 | 13.6 s, 24.9 s |
| 18 | 13 14 18 16 19 16 | 11 12 11 17 17 15 | 15.0 s, 23.6 s |
| 12 | 10 11 15 13 15 14 | 8 9 9 13 13 12 | 26.5 s, 51.4 s |
| 11 | 11 12 16 14 17 15 | 9 10 10 14 14 13 | 22.7 s, 42.0 s |
| 16 | 60 each, **not converged** | not run | |

So 16 is out for our matrix. With 18, a solve needs about 1.6 times as many iterations, each of them cheaper; even on the CPU it costs the same time as 6.

**Measured on the GPUs** (second runs, hypre's solve for all steps, seconds):

| smoother | `drop-medium` | `wall-medium` |
|---|---|---|
| 6, as now | 44.7 | 68.7 |
| **18** | **11.3** | **18.7** |
| 12 | 13.1 | 21.6 |
| 11 | 12.9 | 21.6 |

**18 is the fastest in both cases, 4 times as fast as 6.** My recommendation for GPU runs is 18. It has no settings of its own to tune.

**One thing had to be corrected first (0067).** We keep hypre's hierarchy of coarse grids for up to 8 solves (`hypre.amg_reuse`). Smoothers 7, 8, 11 to 14 and 18 divide each row by a number that is computed with the hierarchy. When the interface has uncovered a cell since then, its row was an identity row and is a fluid row now, and the old number is far off and of the wrong sign. With 18, such solves did not converge within 30 iterations, and the program then made a new hierarchy and started again: 41 iterations instead of 19 in the drop, 38 instead of 17 in the wall. Now these numbers are computed again, for the finest level, whenever a hierarchy is used again (`refreshSmootherNorms` in `HypreIJ.cpp`). Smoother 6 stores nothing, so nothing changes for it.

**This changes the way to the solution, not the equations:** the same matrix, the same right-hand side, the same tolerance. The results differ as they do between two runs with different numbers of ranks.

**Your decision (2027-01-02): the smoother stays an input, with 6 as the default,** as the code was received, in GPU builds too. You will discuss 18 with the authors. For a single run, one line is enough: `hypre.bamg_smoother = 18`. The lists of GPU runs in `Tools/lists/` set it themselves, so their times are those of 18.

### 8.10 Kernels that reach into CPU memory (0068)

For the numbers that one side writes once and the other reads once, 0065 and 0066 had let the kernels reach into the CPU's memory over the bus: the special rows of the matrix, the level set around the cut cells, the normal stresses, the bits of the stencils. It avoids a second array. It is also slow, and I should have seen that: each number is a small transfer of its own, with its own address and overhead. Rudra's bus (PCIe, third generation) moves about 12 GB/s, so 160 MB in one piece need 13 ms. As 20 million separate numbers they may well take ten times as long (my estimate).

Now kernels use GPU memory only. Every such array is a `Mirrored` one and goes over in one piece, before (`upload`) or after (`download`) the kernel. In a CPU build nothing changes.

How much of the excess of section 8.8 this explains, the next runs will show. The profile now has the assembly in parts for that: `MLPoisson::solve()_mark`, `_copyMask`, `_special`, `_place`.

### 8.11 Less work for a single thread, and in order (0068)

- **The special rows in the order of the rows.** Until 0067 the GPU listed the special cells in the order in which its threads found them, so the CPU jumped between distant cells. Now all levels are marked first, a prefix sum over the rows gives each special cell its place, and the list comes in the order of the plain loop. The CPU finds neighbouring cells in its cache, and the list can no longer turn out too short.
- **Kept between solves** (GPU builds only): the arrays on the CPU that depend on the grids only (which cells the grids cover), and the threads' buffers for the special rows.
- **The patterns of the outer layers** (`assignOuterFitPatterns`): one thread went over all cells of the 15 layers several times, and every cell asked for memory for its key. Now the threads share these loops, and each thread has one key that it uses again. All builds; the dictionary grows in the same order as before.

### 8.12 The modal analysis in blocks (0069)

Each rank reduces its rows, one per crossing, to a 101 × 101 triangle (`docs/r1-10-modal-analysis.md`). One thread did this. With 96 ranks each has few rows; with 2 ranks it took 9 s in the drop.

With `sph_qr_block = 1024`, the rows are cut into blocks of about 1,024. The threads reduce the blocks, and the triangles are combined pairwise, as the ranks' triangles are. The blocks follow from the number of rows, so the result does not depend on the number of threads.

- **It is another order of the same operations,** so the coefficients differ by round-off. In `drop-small` the largest difference in the files `Output/modes` (7 digits per number) was 4.5 × 10⁻²⁰, where the largest coefficient is 7. The modes are output only; nothing in the flow uses them.
- **Default (your decision, 2027-01-02; 0071): on in GPU builds and in OpenMP builds, off (0) in MPI-only builds.** It goes by the build and not by the number of threads, so an OpenMP build writes the same files with 1 thread and with 24. An MPI-only build writes the same files as before. `sph_qr_block` overrides the default in any build.
- **On the CPU it helps too:** on one core here the step takes 0.44 instead of 0.74 s, because a block fits into the cache. In your runs with 4 ranks and 24 threads it took 3.3 s.
- **Consequence for tests:** an OpenMP build and an MPI-only build now differ in the modes files, by round-off. For a comparison byte by byte, set `sph_qr_block = 0` in the OpenMP run, as the lists `openmp-1-check.txt` and `openmp-1b-cells.txt` now do.

### 8.13 hypre keeps its transposes (0070)

On the way down the levels hypre multiplies with the transpose of the interpolation matrix. On a GPU a product with a stored transpose is faster than a transposed product, and hypre's manual sets `KeepTranspose` for GPUs. Our code did not. Now it does in GPU builds (`hypre.bamg_keep_transpose = 1`, the default there; 0 switches it off). Same numbers, added up in another order; the transposes need some more GPU memory.

### 8.14 Larger boxes on GPUs

Each loop over the boxes starts one kernel per box, and starting one takes some microseconds whatever its size. With boxes of 32³ there are several hundred per GPU. The first runs had one run with boxes of up to 64³ (`amr.max_grid_size = 64`), where these parts took much less time:

| region, `drop-medium`, first runs | boxes of 32³ | of up to 64³ |
|---|---|---|
| coarse/fine mask (`CFMask::define`) | 1.7 s | 0.2 s |
| velocity at the domain's faces (`CollocatedVelBoundaryConditions`) | 1.4 s | 0.4 s |
| finding the tube (`TubeIdentification`) | 1.1 s | 0.2 s |
| level set at the domain's faces (`PhaseFieldBC`) | 0.9 s | 0.3 s |
| ghost cells between boxes (`FB::...`) | 9.4 s | 6.0 s |

It was lost among the large items then; now it matters. It is a setting, not a change in the code, and results change by round-off only (`docs/r3-max-grid-size.md`). Section 8.16 has the sizes 32, 64 and 128 for both cases.

### 8.15 The list of the third runs

`Tools/lists/gpu-3-after-0070.txt`: one job on one node, 8 runs. The CPU runs of `gpu-0-reference.txt` must still be there, for the comparison.

### 8.16 The third runs (2027-01-02)

Program `0b12228` (entry 0070), one node of Rudra with 2 A100, hypre's smoother 18 in all runs. Files: `Exec/results-gpu-3-after-0070-rudra-2027-01-02`. All eight runs ended normally and agree with the CPU as before: the drop to 7.9 × 10⁻¹¹ or better, the wall to 2.0 × 10⁻⁸ or better, with every box size.

Seconds for the steps, without writing files:

| case | 96 CPU cores | second runs | third runs, boxes up to 32³ | up to 64³ | up to 128³ |
|---|---|---|---|---|---|
| `drop-medium` | 56.3 | 56.3 | 39.5 | **33.2** | 32.3 |
| `wall-medium` | 90.7 | 77.3 | 65.5 | **57.9** | 57.6 |

By kind of work (mean of the two ranks):

| kind of work | drop: second runs | 32³ | 64³ | 128³ | wall: second runs | 32³ | 64³ | 128³ |
|---|---|---|---|---|---|---|---|---|
| hypre, solve | 11.3 | 11.3 | 12.2 | 22.1 | 18.7 | 18.5 | 18.4 | 16.6 |
| hypre, setup | 1.1 | 0.9 | 1.1 | 1.1 | 1.9 | 1.6 | 2.0 | 2.1 |
| matrix rows, and handing them to hypre | 7.8 | 5.1 | 6.9 | 6.0 | 16.8 | 12.7 | 12.2 | 12.9 |
| fits: computing them | 6.0 | 4.5 | 4.3 | 4.2 | 12.1 | 9.9 | 9.6 | 9.6 |
| copies between boxes and ranks | 5.1 | 5.0 | 2.8 | 2.3 | 9.3 | 9.1 | 6.6 | 6.9 |
| cut cells: finding, labels of the layers | 2.3 | 0.7 | 0.6 | 0.7 | 3.1 | 0.8 | 0.8 | 0.8 |
| modal analysis | 9.6 | 1.2 | 1.2 | 1.2 | – | – | – | – |
| ghost cells outside the domain | 0.6 | 0.6 | 0.2 | 0.1 | 0.3 | 0.3 | 0.2 | 0.2 |
| everything else | 12.5 | 10.3 | 4.1 | 3.2 | 15.2 | 12.6 | 8.1 | 8.7 |
| writing files (not in the sums above) | 13.3 | 9.1 | 3.4 | 14.5 | 18.4 | 7.9 | 6.2 | 21.8 |

**What each change brought:**
- **Data in one piece, less for one thread (0068):** the matrix, the fits and the cut cells together took 16.1 s in the drop and 32.0 s in the wall; now 10.3 and 23.4 s.
- **The modal analysis in blocks (0069):** its factorisation 7.9 → 0.6 s, measured in this list with and without (`g3qr0`). Without it every value of both checkpoints and `Data.dat` is the same; only the modes files differ.
- **hypre's stored transposes (0070):** its solve 12.7 → 11.3 s in the drop (`g3kt0`, one run each).
- **Larger boxes:** 32³ → 64³ saves another 6.3 s (drop) and 7.6 s (wall), almost all of it in the loops that start one kernel per box, and in the exchange of ghost cells.

**Use boxes of up to 64³ on GPUs** (`amr.max_grid_size = 64`). 128³ gains next to nothing more here, and has two open points:
- **hypre's solve in the drop took 22 s with 128³ instead of 12 s.** I do not know why. It is not the number of iterations if the GPU behaves like the CPU: here, `drop-small` needs the same number with boxes of 32³, 64³ and 128³, within 1 per solve. In the wall 128³ had the fastest solve. It is one run, so it may have been a disturbance. The results table shows hypre's iterations from now on (`iters`, 0071), which will help to tell.
- **With more GPUs, 128³ leaves fewer boxes than are needed** to share the work evenly.

The times of the CPU's parts vary between runs: building the special rows took 1.6, 2.5 and 3.1 s in the three drop runs with 32³, which do the same work there. So differences of about a second mean nothing.

### 8.17 What was left after the third runs, by weight

Seconds in the third runs with boxes of 64³, drop and wall:

| what | drop | wall | what can be done |
|---|---|---|---|
| hypre's solve | 12.2 | 18.4 | its settings are the method's; the smoother is for you and the authors |
| matrix: the rows next to the interface or another level, and handing all rows to hypre | 6.9 | 12.2 | **done in 0073** (section 8.19), except the hand-over: hypre sorts all entries itself, 1.6 and 3.9 s |
| computing the fits | 4.3 | 9.6 | **done in 0072** (section 8.18); in the wall 6.3 s of it were new patterns of the outer layers |
| copies between boxes and ranks | 2.8 | 6.6 | AMReX's messages already go from GPU to GPU on Rudra (below). hypre's own do not: it has an option for that, `--enable-gpu-aware-mpi`, which the toolkit does not set yet |
| writing files | 3.4 | 6.2 | the file system decides; AMReX can write in the background (`amrex.async_out = 1`) |

**GPU-aware MPI, a correction.** Until now this note said that the exchange of ghost cells between the two GPUs goes through CPU memory. It does not: AMReX asks the MPI library at the start and then keeps its message buffers in GPU memory. The memory tables of these runs show it (`FillBoundary_nowait` and `ParallelCopy_nowait` under *Device Memory Usage*). Nothing has to be switched on.

**Not measured yet:** more than one node, larger grids, and how much GPU memory a run needs in all. AMReX's fields take at most 7 GB per GPU in `wall-medium`, of 80; hypre's share is not in the files.

**For production runs with `LS_Reinit.use_FMM = true`:** that rebuild of the level set is Algoim's, which runs on the CPU only. In a GPU build the level set would travel to the CPU and back once per step. The medium test cases use `false`, so these times do not include it.

### 8.18 The fits as kernels (0072)

**Cut cells.** The arithmetic was ready since 0045: small matrices of fixed size. Now `cutFits` runs as four kernels:
1. read each cell's stencil off the masks, as bits, and count its cells;
2. a prefix sum gives each cell its place in the arrays;
3. write the stencil, factor the 10 × 10 matrix, and compute the velocity and pressure fits;
4. later, once per step: measure how well the fits meet their conditions (`Max_P_Comp`, `Max_Vel_Comp`), as before.

The CPU sends the crossings (offsets and normals, 36 numbers per cell) and gets back which cells have a fit. A cell whose stencil does not determine a quadratic (a thin film, say) keeps the direct fit, which needs a matrix library, on the CPU. In a CPU build the same functions run as threaded loops: the results are the same, bit for bit.

**Outer layers: no dictionary of patterns any more.** Until now each cell looked up its stencil pattern in a dictionary, and a pattern that was not there got a fit on the CPU. In the wall nearly all patterns are new at every step, so this took 6.3 s. But an outer-layer fit is the fit of a cut cell without crossings: one quadratic each for u, v and w, with zero divergence, over the same cells with the same weights. In the reduced form it is

- **small to compute:** sums over the stencil, one 10 × 10 factorisation, and a 30 × 4 projection;
- **small to keep:** 90 numbers per cell instead of 9 for each stencil cell (up to about 3,000).

So on a GPU every cell simply computes its own (`makeLayerFits`, `ghost.outer_fit_reduced = 1`). A pass then sums the 30 moments of u, v and w over the stencil and multiplies them by the 90 numbers. The note on the cut cells had this in its outlook (`docs/r3-cut-cell-poly.md`, section 8).

- **It is the same least-squares problem, solved in another order:** round-off. On the CPU, old against new form: 1.7 × 10⁻¹³ at most, in `drop-small` and in `wall-small`, 3 steps.
- **Default: on in GPU builds, off in CPU builds.** There your rule is identical results unless agreed.
- **On the CPU it helps the wall too** (one core, MPI only, 3 steps):

| | `drop-small`, dictionary | reduced | `wall-small`, dictionary | reduced |
|---|---|---|---|---|
| computing the fits | 3.4 s | 3.6 s | 4.6 s | 0.9 s |
| the passes (`FIVC_layer_work`) | 6.3 s | 4.3 s | 1.9 s | 1.1 s |
| whole run | 58.2 s | 57.7 s | 71.4 s | 66.3 s |
| process peak | 2,839 MB | 2,602 MB | 4,001 MB | 3,383 MB |

**Your decision:** `ghost.outer_fit_reduced = 1` in CPU builds as well? It also removes the restriction of the dictionary to grids whose cell size is a power of two, and much of the imbalance between ranks that the new patterns cause in the wall (R2-11b). It changes results by round-off.

### 8.19 The special rows as kernels (0073)

**What a special row is.** The row of a fluid cell next to a cut cell, to a coarser or finer level, or to the domain's edge. Each of the cell's six faces adds its part, and parts with the same column are added up. In the small cases they are 5 to 10 % of the rows.

**What was in the way,** and how it is done now (`Src/MLPoisson/SpecialRows.H`):

| a face next to | needs | now |
|---|---|---|
| the domain's edge | the boundary function, which only the CPU can call | its values in a table (`BoundaryTable`), made once per solve |
| a coarser level | 11 numbers that follow from the grids | made by the CPU once after each change of the grids, for all faces, then kept on the GPU |
| a finer level | up to 48 numbers, likewise | likewise, already combined into the part that the face adds |
| a cut cell | the weights of its pressure fit, up to 735 | on the GPU already since 0072 |

**Adding up entries of the same column.** The CPU uses a hash table. On the GPU:
- **Rows without a coarse/fine face:** every entry belongs to a cell within 5 cells of the row's own. A small table of these 11 × 11 × 11 cells says where each one's entry is. To count the entries beforehand, one bit per cell is enough. So these rows are written straight to their final place.
- **Rows with a coarse/fine face:** the columns can be anywhere, so a new entry is searched among those so far. There are few. These rows are made in a scratch array and then copied.

**The order of the additions is the CPU's.** So the rows are the same, entry by entry. `poisson.special_rows = 2` makes them both ways in every solve and prints the largest difference. Here, with the GPU version run on a CPU, it was **exactly 0**: the same lengths, columns and bits, right-hand sides included. Tested with `drop-film` (with cells that keep the direct fit), `drop-small` on 1 and 2 ranks, `wall-small` with 6 levels and a change of the grids, and a system without any given pressure, where one row is pinned. On a real GPU I expect differences in the last digits, because it joins a multiplication and an addition into one rounding.

**When the CPU still makes them:** without the kept numbering of the cells (`poisson.index_cache = 0`), with `ghost.cut_fit_cache` other than 3, or with `poisson.special_rows = 0`. Also if a kernel finds an infinite or undefined number: then the CPU's code runs, finds the cell and writes the message it always wrote.

### 8.20 The next runs

One job on one node of Rudra, about 15 minutes. The CPU runs of `gpu-0-reference.txt` must still be there, for the comparison:

```
git pull
Tools/build.sh gpu-omp prof
Tools/submit_list.sh Tools/lists/gpu-4-after-0073.txt
```

It measures 0072 and 0073 with boxes of 64³, compares the rows made by GPU and CPU on a real GPU, tries row numbers beyond 32 bits, and repeats the run with 128³ in which hypre's solve was slow.

**What to expect:** in the third runs the parts that are now kernels took about 9 of the drop's 33 s and 17 of the wall's 58 s. If they need a tenth of that, the runs take about 25 and 42 s. My estimate.

**Left after that, by weight:** hypre's solve; handing the matrix to hypre (1.6 and 3.9 s), which sorts all entries again although ours are sorted by row; hypre's own messages between the GPUs; regridding; more than one node.

## 9. Noticed on the way, left as it is

None of these was changed, because each would change results or is not ours to decide.

- **`ComputeMasks` builds the mask of the z faces with the cell below in y:** `pmask(i,j-1,k)` where the x and y versions suggest `pmask(i,j,k-1)`. It is so in the authors' original code too (`Original_Src/incFSI/incFSI_interface.cpp`, line 3554), and looks like a copy of the y version. The function sets the masks of the levels below the finest, in every step, and those of a new grid; on the finest level `GhostCellIdentification` sets the right ones. The interface lies on the finest level, so the faces concerned are under finer cells, whose averages replace their values. I therefore expect no effect on results, but have not tested it. A question for the authors.
- **The kinetic energy** in `Data.dat` uses `dx[0]*dx[1]*dx[1]` as the volume of a cell. The same number as long as cells are cubes.
- **`queryMinMax`** computes its maximum from the minimum found so far. Nothing calls it.
- **Two or more ghost layers outside the domain** (`PhysicalBCFill`): on the low side the outer layer is computed from the inner one before that is set. The interpolation that asks for them uses one layer only.

## 10. How it was checked

The three cases below were run after steps 1 and 2 (0058), again after step 4 (0059), again after 0064 to 0067, after 0068 to 0070, and after 0072 and 0073, each time both on the CPU and as the GPU version. The other settings of the fits were run after step 4.

### 10.1 On the CPU

Compared with `fae452a`, the commit before entry 0057, byte by byte: checkpoints with ghost cells, plot files, `Data.dat`, modal amplitudes.

| case | MPI only, 2 ranks (AMReX 24.11, hypre 2.32) | OpenMP, 2 ranks × 2 threads (AMReX 26.04, hypre 2.30) |
|---|---|---|
| `drop-film` (all steps) | identical | identical |
| `drop-small`, 3 steps, with plot files | identical | identical |
| `wall-small`, 3 steps, with plot files | identical | identical |
| `drop-film` with other settings of the fits: `ghost.cut_fit_cache` 0, 1, 2; `grid_cover = 0`; `outer_fit_patterns = 0`; `outer_fit_cache = 0`; `outer_fit_cache_verify = 1` | identical | identical |

### 10.2 The GPU version, run on a CPU

AMReX can also produce GPU code for Intel's GPUs (its SYCL backend), and Intel's compiler can run such code on an ordinary CPU. I built AMReX and our code that way in a scratch folder, not in the repository, with three small changes to that copy of AMReX: it accepts the CPU as "the GPU", it allows loops that are meant for the CPU (switched off in this backend), and it does without Intel's random numbers, which we do not use. Then all kernels run through the GPU branches of AMReX and of our code: `ParallelFor` on a device queue, prefix sums, reductions, copies to and from the device, while the CPU goes on without waiting. hypre was a CPU build.

The largest difference in the last checkpoint, relative to the field's largest value (all fields, all levels):

| case | ranks | GPU version against CPU version, same ranks | for comparison: CPU version, 1 against 2 ranks |
|---|---|---|---|
| `drop-film`, all steps | 1 | 1.9 × 10⁻⁹ | 2.0 × 10⁻⁹ |
| `drop-small`, 3 steps, 2 levels, modal analysis | 1 | 1.6 × 10⁻¹² | 2.6 × 10⁻¹¹ |
| `drop-small`, the same | 2 | 7.1 × 10⁻¹³ | |
| `wall-small`, 3 steps, 6 levels | 1 | 1.8 × 10⁻¹² | 9.0 × 10⁻¹⁰ |

**After 0067,** the same comparison: `drop-film` 1.9 × 10⁻⁹, `drop-small` 1.6 × 10⁻¹² (1 rank), `wall-small` 1.8 × 10⁻¹². `drop-film` also with `poisson.index_cache = 0`, `ghost.outer_fit_patterns = 0` and `ghost.cut_fit_cache = 1`: 1.9 to 2.3 × 10⁻⁹. `drop-small` on 2 ranks with hypre's smoother 18 against the CPU run with smoother 6: 3.4 × 10⁻¹¹.

**After 0073:** `drop-film` 2.6 × 10⁻⁹ (1 rank) and 2.2 × 10⁻⁹ (2 ranks); `drop-small` 1.6 × 10⁻¹² (1 rank) and 1.2 × 10⁻¹² (2 ranks); `wall-small` 1.8 × 10⁻¹², and 9.2 × 10⁻¹¹ after 5 steps with a change of the grids. `drop-film` with `ghost.outer_fit_reduced = 0`, `poisson.special_rows = 0`, `ghost.cut_fit_cache = 2`, `poisson.index_cache = 0`, `ghost.outer_fit_patterns = 0`, `ghost.singular_check = 1`: 2.2 to 2.6 × 10⁻⁹. No step of these cases sends an outer-layer cell to the direct fit, so I forced it once, for every cell with fewer than 250 stencil cells: 2.6 × 10⁻⁹.

**After 0070:** `drop-film` 1.9 × 10⁻⁹, also with `poisson.index_cache = 0`; `drop-small` 1.6 × 10⁻¹² (1 rank) and 7.1 × 10⁻¹³ (2 ranks); `wall-small` 1.8 × 10⁻¹².

So the GPU version differs from the CPU version no more, and mostly far less, than two CPU runs with different numbers of ranks differ from each other. hypre took the same number of iterations in every solve that I compared.

**What this cannot show:** CPU and "GPU" share one memory here, so a kernel that reads a CPU pointer works in this test and would crash on a real GPU. Against that there are the CUDA compiler's two strict checks, which are on in our build, and the list of everything that the kernels take along (section 10.3). If the first real run crashes with *"Segfault in kernel"* or *"illegal memory access"*, this is the first suspect; please send me the `Backtrace` file.

### 10.3 With NVIDIA's compiler

nvcc 12.9 for the A100 compiles all source files with the strict checks of section 3. With the toolkit's flavours `gpu prof` and `gpu-omp prof` both cases also link, with AMReX 26.12 and hypre 3.1.0, both built with CUDA. Started here, the program finds all its libraries and stops with AMReX's message that there is no CUDA driver.

**With CUDA 13.0, the version on Rudra** (2027-01-01): the toolkit built hypre 3.1.0, AMReX 26.12 and both cases with `gpu-omp prof`, for the A100, with GCC 13.3. Nothing had to be changed in the code. On two cores hypre took about 11 minutes, AMReX 10 and our code 7.

(One exception, corrected in 0059: commit `9d647b8`, entry 0058, does not compile for CUDA. `gridCover` had become a kernel after my last check, in a private function.)

What the kernels take along was also listed automatically, by type, for all 89 kernels: numbers, boxes, small arrays, array descriptors, and pointers. I followed each pointer to where it is set: all of them lead to GPU or managed memory. No kernel takes a pointer to the grid's geometry, a `std::vector`, or `this`. (The few kernels that exist only in GPU builds are not in this list; those I checked by eye.)

**After 0067:** the toolkit built both cases again with CUDA 13.0, AMReX 26.12 and hypre 3.1.0 (`gpu-omp prof`), with the strict checks. I followed the pointers that the new kernels take along by eye: GPU memory, or pinned CPU memory.

**After 0070 and after 0073:** built and linked again in the same way.

### 10.4 Time on the CPU

One core, MPI-only build, 4 steps, the smaller time of two runs. "Before" is 0057. The machine's own noise is about 5 %.

| | drop-small before | now | wall-small before | now |
|---|---|---|---|---|
| whole run, s | 89.8 | 90.2 | 104.2 | 97.1 |
| the same without hypre, s | 59.3 | 59.2 | 48.0 | 45.0 |
| `ErrorEst` (tagging) | 0.32 | 0.00 | 0.20 | 0.00 |
| `CollocatedVelBoundaryConditions` | 1.08 | 0.77 | – | – |
| `fillBoundaryFine` | – | – | 0.30 | 0.05 |

No region is slower beyond the noise. Step 4 (0059), measured the same way: the cut-cell fits 5.6 → 4.8 s (drop) and 1.9 → 1.6 s (wall), the outer layers unchanged. With one core this was not the aim: the gain is in the runs with many threads per rank, where the boundary conditions, the masks and the reductions had none. The list `Tools/lists/openmp-4-after-0057.txt` measures the state before this change; the same list with a new program will show the difference.

**After 0066,** again on one core, 4 steps, two runs each, against the program of 0061: the whole run 92.8–94.9 → 92.4–95.4 s (drop) and 103.0–106.7 → 102.9 s (wall). The matrix 3.2 → 3.2–3.4 s and 4.2–4.4 → 4.3–4.5 s, the cut cells and labels 0.8 s before and after, the fits unchanged. So the MPI-only program is as fast as before.

**After 0073,** one run each against the program of 0071: 77.2 → 77.6 s (drop) and 86.5 → 86.3 s (wall). No change beyond the noise, as intended.

**After 0070,** one run each against the program of 0067: the whole run 95.4 → 93.7 s (drop) and 106.8 → 104.0 s (wall). The matrix, the fits and the outer layers are each 2 to 7 % faster, which is within the noise of this machine.
