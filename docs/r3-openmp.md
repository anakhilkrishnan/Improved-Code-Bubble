# Round 3, part 1: the OpenMP build

Status: 2026-12-23. Your decision of 2026-12-22: the OpenMP build is now the top priority, then the GPU build; the cluster runs of R1-1b and R1-9 wait. Each step below is a commit to `main` and a run of `Exec/test_this_patch_on_threadripper.sh` on your side. Step 1 is done (0031, section 7), and confirmed on your Threadripper (p0033); the rule of section 4 is decided. What the other libraries need: section 8 (0032). What a larger `max_grid_size` does, per level, and a dependence of the drop's results on the boxes found with it: `docs/r3-max-grid-size.md` (0033; its cause found and fixed behind a switch in 0036). Step 2, the solver's own loops on threads: section 9 (0037–0040, 0042), confirmed on your Threadripper at 1 to 16 threads (p0041, section 10). The cluster runs: section 11. Step 5, hypre with OpenMP: section 12; on your Threadripper 8 ranks × 4 threads are now level with 32 ranks (12.4).

## 1. What OpenMP will change, and what it will not

**Ghost cells belong to boxes, not to ranks.** In AMReX every box of a field carries its own ghost layers. With fewer ranks and the same boxes, the number of ghost cells and the number of copies that fill them stay the same; only more of those copies happen inside a rank (a memory copy) instead of between ranks (an MPI message).

**The ghost-cell saving comes from larger boxes, which threads make affordable.** Your cases use `amr.max_grid_size = 32` and `Nghost = 5` for the velocity, pressure and level-set fields. A field then stores, per valid cell:

| box size | cells stored per valid cell |
|---|---|
| 32³ (now) | 2.26 |
| 64³ | 1.55 |
| 128³ | 1.25 |

- **Going from 32³ to 64³ boxes cuts each such field by 31 %,** and the cells that halo exchanges fill by the same share.
- **With MPI only, large boxes cost balance:** fewer, bigger boxes are harder to spread evenly over 96 ranks. With threads, a rank splits its large boxes into tiles, one per thread, so the boxes can grow without idle cores.
- **A new box layout changes results at round-off** (hypre's matrix is numbered by box, and the GMRES path changes with it). That is within the bar you set for Round 3. The wall case does so; the drop case does so with `ghost.bc_fill_beside_box = 1` (0036; `docs/r3-max-grid-size.md`, section 11), and beyond round-off without it.

**Memory that each rank holds for itself goes down with fewer ranks.** In your runs most memory lies outside AMReX's arrays (`wall-medium`, np = 96: peaks of 649–862 MB per rank against 169–232 MB of arrays). Part of it is per rank whatever the work: the MPI library and its buffers, hypre's setup, AMReX's communication caches, and the outer-layer pattern dictionary, which holds a copy of the same patterns on every rank that meets them. Fewer ranks hold fewer such copies. How much this saves will be measured (step 4), not guessed.

**Time goes down only for code that runs in threaded loops.** Before step 2 almost nothing did: 4 of the 124 box loops were tiled, and 5 regions had an OpenMP directive (step 2 since: section 9). If a node ran 8 ranks × 12 threads before the heavy loops were threaded, everything else would run on one core in twelve, and the run would get slower. So the heavy loops are threaded first, in the order of the profiles, and the mix of ranks and threads changes only after that.

**A gain you get for free:** at np = 96, 20–22 % of the run is waiting for the few ranks that hold the interface. Threads give those ranks more cores for exactly that work.

**hypre is the open question.** It takes 30–48 % of the Bubble-wall runs. The cluster's hypre has no OpenMP, so in a threaded build it would run on one thread per rank: with fewer ranks it would get slower. hypre can be built with OpenMP, but its threaded AMG often scales less well than its MPI version, and its threads change results with the thread count (section 8). This is measured in step 5 before a final mix of ranks and threads is chosen. The other libraries need no OpenMP build of their own (section 8).

## 2. Where the code stood before step 2 (2026-12-22)

| item | count | why it matters for threads |
|---|---|---|
| box loops (`MFIter`) | 124, of which 4 tiled | an untiled loop gives each thread whole boxes; tiles balance better |
| OpenMP regions | 5 (tagging, Poisson numbering) | they become live in an OpenMP build; checked in step 1 |
| `ParallelFor` kernels | 80; 61 with `[&]`, 29 with `[=]` | `[&]` kernels may share temporaries between threads (rule C1) |
| function-local `static` variables | 24 | mostly inputs read once; two are sets (patterns seen in the counting mode, names already reported in a log line), which threads must not fill at the same time |
| `push_back` | 48 | lists built inside loops must keep their order (rule C8) |
| files using Eigen | 13 | the least-squares fits; scratch must be per thread |

The level-set code (R1-9) is already in the threaded form, apart from the tiling and the directive.

## 3. The steps

1. **Ground work, results unchanged.**
   - An AMReX with OpenMP next to your current one (section 5). Your `GNUmakefile` needs no change: an OpenMP AMReX puts `-fopenmp` into `amrex.pc`, which the makefile reads.
   - The OpenMP build at 1 thread must give results identical to today's build, on AMReX 24.11 and 26.04.
   - `run_test.sh` takes the thread count from the environment (today it forces 1) and records it; the test script gets a thread option and sets the core binding (section 6).
   - The 5 existing OpenMP regions are checked with several threads.
2. **The heavy loops, in the order of the profiles,** one commit each, each run on your Threadripper at 1 and several threads:
   - cut-cell fits (27–34 % of the drop runs): one cell per iteration, scratch per thread, the factorization cache filled in a fixed order;
   - outer-layer fits: new patterns found in a fixed order, fitted in parallel, stored in the same order; the weighted sums by tiles;
   - level set: tiles and the directive;
   - our Poisson code: assembly and the coarse/fine fill;
   - fills, boundary conditions, masks, and whatever the profiles show next.
3. **The rest of the per-step work,** until the share left on one thread is small.
4. **The mix of ranks and threads, and larger boxes:** for example 48 × 1, 8 × 6, 4 × 12 and 2 × 24 per node, with `max_grid_size` 32 and 64. Memory and halo traffic are measured here. Before it: the drop's results must stop depending on how boxes are cut, and the heavy loops must be tiled (`docs/r3-max-grid-size.md`, sections 5 and 6).
5. **hypre with OpenMP,** against hypre on one thread per rank, measured together with step 4 (section 8). Until then the solver links the hypre you have, without OpenMP.

The GPU build follows. The kernels of steps 2–3 are the GPU kernels; the fits go through the pattern dictionary and batched solves (rule P2), and hypre gets its CUDA build (R3-15).

## 4. Results with threads: the working rule (decided 2026-12-22)

The bar you set for Round 3 allows round-off wherever threads change the order of operations. You agreed to a stricter working rule while threading: **results stay identical, except in commits discussed beforehand where a change is expected.**

- **The thread count must not change results,** except at sums named in the commit that changes them. Most loops compute each cell on its own, so they give the same bits on any number of threads; lists and caches are filled in a fixed order.
- **Why:** a race between threads shows up as results that change from run to run. If any thread count must reproduce the 1-thread run, every race is caught by the compare, at the commit that brings it. If round-off is allowed everywhere, a race hides among the expected differences.
- **Cheap sums stay in order** where they matter, as the bubble volumes do (0027). Expensive ones may be split by thread; their commit names them.
- **The larger boxes of step 4 change results at round-off,** within your bar; from then on the new layout is the reference.

## 5. Building AMReX with OpenMP

**On the Threadripper,** AMReX 26.04 was built by your `build_deps.sh` (in the folder that holds `amrex-26.04/`), which runs AMReX's `./configure` in a scratch copy of `amrex-26.04/src` for each variant and keeps only the installs. Its updated version (2026-12-23, sent in the conversation) adds one variant, `build3d-memprof-omp`: the same settings as `build3d-memprof` (TinyProfiler, memory profiler, no EB) plus `--with-omp=yes`, and a check after the install that `AMReX_Config.H` has `AMREX_USE_OMP`. The other variants keep `--with-omp=no`, and the script skips every variant already installed, so only the new one is built:

```bash
cd /data/mahesh/softwares              # the folder with build_deps.sh and amrex-26.04/
cp build_deps.sh build_deps.sh.orig    # keep your current script
cp /path/to/the/new/build_deps.sh .    # the updated script
bash build_deps.sh amrex -j 16         # expect: four "already installed, skipping", then "Building AMReX 26.04 -> build3d-memprof-omp"
grep -c AMREX_USE_OMP amrex-26.04/build3d-memprof-omp/include/AMReX_Config.H   # expect 1 or more
grep -c fopenmp amrex-26.04/build3d-memprof-omp/lib/pkgconfig/amrex.pc          # expect 1 or more
```

- **Checked here (2026-12-23):** the updated script, run for real on AMReX 26.04 with the other four variants present, skipped them, built and installed `build3d-memprof-omp` (OpenMP, TinyProfiler and memory profiler all in `AMReX_Config.H`; `-fopenmp` in `amrex.pc`) and removed its scratch copy; with a stand-in for `make`, a plain variant still gets `USE_OMP = FALSE`. Both solvers built against it. The local drop at 1 and 2 threads and the wall at 2 threads gave checkpoints and `Data.dat` identical to the earlier runs, the drop's modes files identical to the earlier AMReX 26.04 run, and the memory log was written as before.
- **hypre stays as it is for now:** without OpenMP, called by one thread per rank. Its OpenMP build is step 5 (section 8).
- **On the cluster** AMReX 24.11 was built another way; its OpenMP install (`build3d-tp-mem` → `build3d-tp-mem-omp`) is not needed before the cluster runs. When it is, send me how the current install was built.

To build the solver against it, point the `AMREX` line of `build-local.sh` in both case folders at `/data/mahesh/softwares/amrex-26.04/build3d-memprof-omp`. Until step 1 is confirmed, keep the old line, commented out, to switch back.

## 6. Running with threads

- **`OMP_NUM_THREADS`** sets the threads per rank. Since 0031 `run_test.sh` takes it from the environment (default 1) and records it in `run_info.txt`, with whether the executable has OpenMP; `compare_runs.sh` notes runs with different thread counts. The test script runs thread counts with `--threads "1 4"`.
- **Core binding matters more than usual.** OpenMPI binds a run of 1 or 2 ranks to one core by default, so all its threads would share that core. With threads, each rank needs as many cores as threads: `mpirun --map-by ppr:R:socket:pe=T --bind-to core` for R ranks per socket with T threads each, and `OMP_PLACES=cores OMP_PROC_BIND=close`. For now the test script uses `mpirun --bind-to none` for threaded runs (unless `MPIRUN` is set), which is enough for the checks; the binding for timings comes with step 4.
- **Hyperthreads:** the CPU nodes have 96 hardware threads on 48 cores. Whether the second thread per core helps is measured in step 4, as it was for your MPI runs.

## 7. Step 1: what was done and found (0031)

- **The code did not compile with OpenMP.** The three tagging loops in `incFSI::ErrorEst` carry an OpenMP directive written as `Gpu::notInLaunchRegion()`, without `amrex::`; only a build with OpenMP compiles that line, so no one had seen it. Fixed. The loops themselves are safe: each thread writes tags only in its own tile.
- **Eigen threads its large products on its own** in a build with OpenMP, and splits them by the thread count, which can change the last bits (the modal analysis at `drop-medium` size is the candidate). Every solver file now includes Eigen through `Src/Header/EigenConfig.H`, which sets `EIGEN_DONT_PARALLELIZE`. Without OpenMP the define changes nothing.
- **The other two OpenMP regions** (the Poisson numbering in `MLTraverseIndex`) give the same numbers with any thread count: each box's cell count is summed into the rank's total, an integer.
- **Checks** (local; 32³ drop 4 steps, `wall-small` with 5 levels 4 steps; against 0025's runs, which equal 0027's):

| build | runs | result |
|---|---|---|
| AMReX 24.11 with OpenMP, 1 thread | drop np = 1 and 2, wall np = 1 and 2 | identical |
| AMReX 24.11 with OpenMP, 2 threads per rank | drop np = 1 and 2, wall np = 1 | identical |
| AMReX 26.04 with OpenMP (built like yours), 1 and 2 threads | drop np = 1 and 2 × 2 threads, wall np = 1 × 2 threads | identical |
| without OpenMP, AMReX 24.11 and 26.04 | drop np = 1 (24.11), wall np = 2 (26.04); both solvers built on both | identical |

- **What runs on threads so far:** AMReX's own copies, fills and interpolations, which are threaded inside the library, and the 5 regions above. The solver's own loops come in step 2. This 2-core machine cannot say what that gains: the same 1-thread drop run took 33 s once and 40 s another time. Your Threadripper runs will show it.
- **The test tools take a thread count** (section 6), and a threaded run is compared with the 1-thread run of the same patch.
- **Confirmed on the Threadripper (p0033, 2026-12-23,** `Exec/results-p0033/summary-p0033.txt`): AMReX 26.04 with OpenMP; both cases at 1 and 8 ranks, each at 1, 2 and 4 threads per rank. All 1-thread runs identical to p0025, all 2- and 4-thread runs identical to the 1-thread run. Time with 4 threads: drop 157.5 → 149.4 s at 1 rank and 40.03 → 38.42 s at 8 ranks; wall 112.6 → 108.7 s and 33.65 → 33.16 s (1.5–5 %, from AMReX's own threaded loops; the runs did not test hyperthreads).

## 8. The other libraries: what each needs (2026-12-22)

Only AMReX and hypre are compiled libraries that the solver links. The others are header-only: their code is compiled into the solver's own files, so it runs on threads exactly when the solver's loop around it does. What they need is to be safe when several threads call them at once.

| library | what the solver uses it for | OpenMP build | GPU build |
|---|---|---|---|
| AMReX | everything | its own install, `USE_OMP = TRUE` (section 5) | its own install, `USE_CUDA = TRUE` |
| hypre | the Poisson solve: 30–48 % of the wall runs | its own install, `--with-openmp`; changes results with the thread count (below) | its own install, `--with-cuda` (R3-15) |
| Eigen | the least-squares fits | nothing to build. Its own threading is off (0031); the solver's threads each call it on their own matrices, which Eigen 3.3 and later allow with no set-up | its dynamic-size matrices (`MatrixXd`, `VectorXd`, `HouseholderQR`) allocate memory and cannot run inside a GPU kernel: fixed-size matrices or our own small solves (R3-14) |
| Boost.Math | spherical harmonics: the initial shape when a level is made, and the modal analysis | nothing to build; plain functions that keep no shared state | stays on the CPU: neither runs every step |
| Algoim | the level-set reinitialisation only with `LS_Reinit.use_FMM = true`; your inputs set `false`, so your runs never call it | nothing to build; the part used keeps only constant tables | CPU only, if ever turned on |
| MPI (OpenMPI) | halo exchanges, reductions, hypre's messages | nothing to rebuild. AMReX starts MPI with `MPI_Init`; only the main thread calls MPI, outside threaded loops. Steps 2–3 keep every MPI call outside threaded loops | |
| the compiler's OpenMP runtime | | comes with GCC (`libgomp`), 8.3 on the cluster included | |

**Eigen's version:** 3.3 or later needs no set-up for calls from several threads. An older Eigen needs one call, `Eigen::initParallel()`, at start-up. The local one is 3.4.0.

**hypre's threads change results with the thread count.** Two places in hypre 2.32.0's source:
- **The smoother.** Your inputs set `hypre.bamg_smoother = 6`: Gauss-Seidel within a rank, Jacobi across ranks. With T threads, hypre splits each rank's rows into T blocks, one per thread, and uses Jacobi between the blocks too (`parcsr_ls/par_relax.c`, the branch `num_threads > 1`, which splits rows with `hypre_partition1D`). So each thread count gives a slightly different smoother, not only a different order of sums: the GMRES iterations can change, and the answer changes within the solver's tolerance (1e-10 relative in the wall, 1e-12 in the drop).
- **The sums in GMRES.** hypre's inner products are summed by thread (`seq_mv/vector.c`, an OpenMP `reduction`), so their order depends on the thread count: round-off.

What follows:
- **Steps 2–3 keep the hypre you have,** without OpenMP. hypre then runs on one thread per rank, the compares at several threads stay exact, and with the number of ranks unchanged hypre's time does not change.
- **Steps 4 and 5 are measured together.** With fewer ranks and no threads in hypre, hypre gets fewer cores: at 8 ranks × 6 threads per node instead of 48 ranks, hypre would run on 8 cores of 48. A second hypre, built with `--with-openmp` beside the current one, is measured there (section 12): whether it gives identical results at 1 thread (yes, locally), how far results and iteration counts move at several threads, and its time against ranks.
- **Taking hypre's threads would be one of the commits discussed beforehand** (section 4), your call then. If its iteration counts grow with the thread count, the smoother is the setting to look at, again your call.

**For the GPU build,** your AMG settings (PMIS coarsening 8, extended+e interpolation 18, smoother 6, lexicographic order) are all on hypre's list of options that run on GPUs (hypre's manual, "GPU-supported Options"). The GPU smoother does different arithmetic from the CPU one, so results change there too (R3-15).

## 9. Step 2: the solver's loops on threads (from 0037)

**The rule of section 4 holds for every loop below: any thread count gives the same bits as one thread.** A loop is shared among threads only where each item (a cell, a fit) writes only its own outputs and reads nothing another item of the same loop writes; lists and caches are filled in a fixed order; sums stay in their order. Each commit is checked locally at 1, 2 and 3 or 4 threads, on AMReX 24.11 and 26.04, and without OpenMP.

**How the work is shared.** AMReX threads a box loop through `MFIter`: with tiling, each thread takes tiles of the boxes. Most of this solver's heavy work is not spread over the boxes: it sits on the cells near the interfaces, and those cells lie in the few boxes the interfaces pass through (in `wall-small` half of the finest boxes have none). Sharing boxes or tiles would leave most threads idle. So the heavy loops list their items across all of a rank's boxes (the cut cells of an interface, the cells of an outer layer, the tube cells of a box) and share the list among the threads. The box loops whose box is the solver's own (face boxes) are cut into slabs of planes, one per thread (section 9.4); loops that build an ordered list (matrix rows, intercepts) build each plane on one thread and join the planes in order (sections 9.3, 9.4).

### 9.1 The ghost-fluid fits (0037)

In your Threadripper profiles at 1 rank (p0033) these are 45 % of `drop-small` and 30 % of `wall-small`: the cut-cell fits of the velocity (`FillInVelocityComponents()_cutcells`, 30 % and 15 %) and of the pressure (`FillInGhostCLS()`, 9 % and 4 %), the outer-layer fits (`FIVC_layer_work`, 6 % and 2 %) and the fits of new stencil patterns (`incFSI::assignOuterFitPatterns()`, 3 % and 9 %).

- **Cut-cell fits** (`FillInVelocityComponents`, `FillInGhost` in `incFSI_interface.cpp`). For each interface, its cut cells on all of the rank's boxes form one list, shared among the threads in chunks of 8 (`schedule(dynamic)`: the fits differ in cost). A cut-cell fit reads the velocity or pressure only in fluid cells (`pmask` 1) and writes only its own ghost cell and its own `InterceptData` (the stored stencil, weights or factors of the fit caches). No fit reads another's output, so the order of the fits does not matter. The interfaces stay one after the other, as before: a cell cut by two interfaces gets the second one's fit, as it always did.
- **Outer layers** (`FillInVelocityComponents`). Layer by layer, as before; within a layer, its cells on all boxes form one list, shared in chunks of 32. A cell of layer L reads only cells that pass `ghostVelocity::inOuterLayerStencil(L, pmask)`: fluid, cut cells and layers 0 to L−1, never a cell of layer L (its `pmask` is 100 + L). It writes only its own velocity and its own cache entry. The counters of cached and computed fits are integer sums; the verify mode's difference is a maximum. The exchange after each layer stays where it was, outside the threaded loop.
- **New stencil patterns** (`assignOuterFitPatterns`), in four phases that give the dictionary of the one loop, entry for entry: (1) every cell's pattern key from the masks, threaded; (2) each key looked up in the dictionary, threaded (lookups only, nothing is inserted); (3) on one thread, in the order of the one loop (boxes, layers, cells), the keys not found, each with the first cell that has it: the cell that computed that pattern's fit in the one loop; (4) those fits, threaded (each fit is independent), then inserted in that same order.
- **Each thread has its own fit objects.** `ghostVelocity` and `ghostPressure` hold the scratch of the fit in hand (the stencil's offsets and values, the matrices) and counters. Thread 0 uses the solver's `ghost_U` and `ghost_P`; each further thread uses a copy (`incFSI::prepareFitThreads`, made outside threaded regions, so the inputs are read once). After each pass the copies' counters are added to `ghost_U`'s and `ghost_P`'s, integers in any order.
- **Corrected 2026-12-23:** this list first said that at 8 ranks only the exchanges stay on one thread. That was wrong. With more than one rank the cut-cell fits are spread over all ranks by other routines (`distributeCutFitWeights`, `remoteEvalCutFits`), which 0037 did not thread. Your p0041 profiles showed it; done in 0042 (section 9.6).

**Found on the way: the fallback average reads stale scratch.** When a cut cell has fewer than 3 fluid cells in its stencil, no polynomial can be fitted and the code takes the plain average of the points it has (`computeWeightedAvg` in `ghostVelocity.cpp` and `ghostPressure.cpp`). That average runs over the whole scratch vectors of the fit object (349 entries for `stencil = 3`, as in all inputs here), not over the fit's own entries: it also takes the entries an earlier, larger fit left there, and, in entries no fit has filled yet, uninitialised memory. So its value depends on which fits the object ran before. On one thread that history is fixed (the same run gives the same value); with threads it depends on how the cells were shared, so a run that uses the fallback could differ between thread counts at those cells.
- **Corrected 2026-12-25: a singular fit does not end in the average.** This section first said so. The code is written that way (`if (Sing_) …`: a lower order, then the average), but no fit ever sets `Sing_`, and that was already so in the first version of the code. A singular fit is never stepped down: its result is kept, amplified round-off included. It matters in films one or two cells thick (`docs/r3-cut-cell-poly.md`, section 6). Since 0050, `ghost.singular_check = 1` steps such fits down and lists the cells (`docs/singular-fits.md`).
- **What a cut cell gets, by its number of fluid cells** (`PORDER = 3`): 10 or more, the quadratic fits with the interface conditions; 6–9, quadratic fits without the stress condition, the interface pressures as ordinary points; 3–5, the same but linear; fewer than 3, the average.
- **None of the test cases uses the average.** For the velocity fit the solver writes " Inside first " to the log with the average, " Second first " with 3–5 fluid cells and " Third first " with 6–9. None of 244 local logs has the first. Eight have the last: test runs with the bubble half a cell from the wall. Your logs can be searched for them.
- **A run with threads now says so when it happens:** "incFSI: N cut-cell fit(s) fell back to the plain average with T threads; their values depend on the thread schedule", at most three times per run and rank.
- **`ghost.fallback_avg_fix = 1`** averages over the fit's own points only. Default 0, so nothing changes; making 1 the default changes results wherever the fallback is used (nowhere in the test cases): your decision.

**Log files in OpenMP builds.** AMReX's `PrintToFile` adds the thread number to the file name in a build with OpenMP: the log is `log.0.0`, not `log.0` (since step 1). A message written from inside a threaded loop goes to `log.0.<thread>`, so the fit messages above can land in `log.0.1`, `log.0.2`, … The same holds for `ErrorLog`.

**Checks** (local; the drop: 32³ base, 2 levels, `max_grid_size` 16, 4 steps; `wall-small` with 5 levels, 4 steps; against the runs of 0036's code with the default settings):

| build | runs | result |
|---|---|---|
| AMReX 24.11 with OpenMP | drop at 1, 2, 3 and 4 threads; drop at 2 ranks × 2 threads; wall at 2 threads | identical (checkpoints, `Data.dat`, modes files) |
| AMReX 24.11 with OpenMP, other fit settings, 2 threads against 1 | `ghost.outer_fit_patterns = 0` (per-cell weights); `ghost.outer_fit_cache = 0` (no weights); `ghost.cut_fit_cache = 1` (cut-cell weights); `ghost.cut_fit_cache_verify = 1` with `ghost.outer_fit_cache_verify = 1` | identical |
| AMReX 26.04 with OpenMP | drop at 1 and 2 threads | identical (to the AMReX 26.04 run of 0031) |
| AMReX 24.11 without OpenMP | drop | identical |

**Time on this 2-core machine** (the drop at 1 rank; seconds, from the profiles; the second core takes the work it can):

| | 1 thread | 2 threads |
|---|---|---|
| cut-cell fits, velocity | 12.21 | 7.31 |
| cut-cell fits, pressure | 3.74 | 2.28 |
| outer-layer fits | 2.63 | 1.66 |
| new patterns | 2.60 | 1.55 |
| whole run | 34.6 | 25.5 |

The wall at 2 threads: 52.2 → 45.6 s; hypre, a third of it, stays on one thread. What 4, 8 or 16 threads give needs your Threadripper.

### 9.2 The level set (0038)

In your profiles at 1 rank: `Interface::TubeComputeLevelSetRHS()` is 7.7 % of `drop-small` and 1.7 % of `wall-small`, and the rest of the level-set work about 1.5 % more. Since R1-9 (0026) every loop of the reinitialisation and the advection is a loop over the tube cells of a box, listed in `Index_` (the cells within the tube around the interface), each cell computed on its own. The tube lies in the one or two boxes the interface passes through, so the loops share each box's list of tube cells among the threads:

- **`Src/Utility/ThreadFor.H` (new):** `threadFor(n, f)` runs `f(m)` for the `n` items of a list, as `amrex::ParallelFor(n, f)` does; in a CPU build with OpenMP and more than one thread it splits the list into one contiguous range per thread (lists of fewer than 128 items stay on one thread). `threadForMax(n, f)` does the same for a loop that also returns a value and gives the largest (a maximum is the same in any order). GPU builds and builds without OpenMP run `amrex::ParallelFor`, as before.
- **Threaded:** in the reinitialisation (`LSReinit.cpp`), the start values (`LSReinitStart`), the right-hand side (`TubeComputeLevelSetRHS`, three times per iteration) and the three Runge-Kutta stages, the last one with its residual; in the advection (`InterfaceAdvect.cpp`), the source of each tube cell and the update. Each cell writes only its own entries; the right-hand side of every cell is computed before any cell changes (as since R1-9).
- **The residual** (the largest change of psi in an iteration, which ends the iterations) was taken by AMReX's `ReduceOps`; CPU builds now take it with `threadForMax`, which gives the same number (a maximum). GPU builds keep `ReduceOps`.
- **Kept on one thread:** the tube identification and the boundary fills of psi (0.2–0.6 %, loops over whole boxes and faces), and the volumes of the drops and bubbles (`ComputeVolume`), whose sums stay in their order (0027).

**Checks:** as in 9.1: identical to 0036's runs at 1, 2 and 4 threads, at 2 ranks × 2 threads, the wall at 2 threads, AMReX 26.04 at 2 threads, and without OpenMP.

**Time here** (the drop at 1 rank, seconds): the right-hand side 2.06 → 1.33 at 2 threads, the whole reinitialisation 2.46 → 1.67; the whole run 36.7 → 21.3 (with 0037; this machine's totals vary by about 10 %).

### 9.3 The Poisson assembly (0039)

`MLPoisson::solve()_assemble` builds the matrix rows that go to hypre: 3 % of `drop-small` and 6 % of `wall-small` at 1 rank in your profiles. Since R1-8 (0022) every row is built in place in the arrays handed to hypre (`IJRowBuffer`), one row after the other, in the order of the levels, the boxes and the cells (k, then j, then i).

*Since 0057 the rows are no longer appended in turns (`docs/r3-gpu-scan.md`, section 4), and since 0061 no thread waits for another one's stencils. First 0061, then the original text of 0039.*

**Since 0061: no locks.** A row next to a coarser or finer level needs, for each such face, a stencil of 2 fine and 9 coarse cells. Computing one means asking AMReX which boxes cover the nine cells, then Lagrange weights. So they are kept in a table, which is emptied when the grids change.

- **The problem:** after a change of the grids the table is empty, and every stencil is missing in the next assembly. They were computed inside a critical section: one thread at a time. In `wall-medium` with 4 ranks × 24 threads the first assembly of the run took 2.1 s, an ordinary one about 0.13 s (with 96 ranks: 0.13 and 0.05 s). The grids change 3 times in its 25 solves, the start included, so about 6 of the assembly's 9.0 s were spent there. The drop's fine level covers the whole domain, so it has no such faces: 1.8 s in all.
- **Now:** during a level's assembly nobody changes the table. A thread that misses a stencil computes it into a table of its own (`gst_new`). After the level, the threads' tables are moved into the common one (`std::unordered_map::merge`: no copies), each of the 12 tables of a level by one thread. The coarse weights behind the stencils are treated in the same way (`prepareCoarseWts`, `getCoarseWts`, `keepNewCoarseWts`).
- **Why the results cannot change:** a stencil depends only on its cell and the grids. Whoever computes it gets the same numbers, and if two threads compute the same one, both copies are equal.
- **A second lock, inside AMReX.** Removing ours gained nothing at first. The nine weights were stored in three small `FArrayBox` objects, and in a build with the profiler AMReX counts every allocation behind a lock. They are plain numbers now (`CoarseWts`). **A rule to keep:** no `FArrayBox` per cell inside a threaded loop.
- **hypre's copy of the rows.** `LinearSolver::assembleSystem()` hands the finished rows to hypre. Its largest part (about 60 % here), `HYPRE_IJMatrixSetValues`, runs on one thread unless `HYPRE_IJMatrixSetOMPFlag` is set; OpenMP builds set it now. Every row is given once, so the threads write different rows and the matrix is the same.

**The original text (0039):**

- **Plane by plane.** With threads, each box's rows are built one plane (fixed k) at a time; each plane is built by one thread into a chunk of its own (`IJRowBuffer::resetChunk`), with its own scratch rows, and the chunks are appended to the row buffer in plane order (`appendChunk`, inside `#pragma omp ordered`). The arrays hypre receives are those of the one loop: the same rows in the same order, each built by the same additions in the same order. The on- and off-rank entry counts of each row, which hypre needs for its memory, travel with the chunk and are added to the buffer's counts.
- **What a row reads:** the masks, the cell numbers, the right-hand side and the intercept data of the cut cells (all only read), and the coarse/fine ghost stencils. Those come from a cache (per cell numbering, emptied at a regrid) that is filled on first use, as is the cache of coarse interpolation weights behind it. A stencil depends only on its cell and the grids, so whichever thread computes it first gets the same numbers.
  - **The first assembly after a regrid** looks up and fills the cache inside one critical section.
  - **Later assemblies of the same level** look it up without a lock: a whole assembly of the level has put every stencil its rows need into the cache, so no thread inserts during the level. A row that is new since then (the fluid mask moves with the interface, so a cell can join the matrix between regrids) computes its stencil into the thread's own list, with the weight cache inside the critical section, and those stencils join the cache after the box, on one thread.
- **The pinned-row count** of singular systems is an integer sum (`reduction`).
- **Kept on one thread:** the per-box set-up (grid coverage, the map from cut cells to their intercept data; below 1 % of a run), and everything after the rows: hypre's own assembly (`LinearSolver::assembleSystem()`, 1–2 %), its set-up and the solve.

**Checks:** as in 9.1: identical to 0036's runs at 1, 2 and 4 threads (drop and wall), at 2 ranks × 2 threads, AMReX 26.04 at 2 threads, without OpenMP, and with the cell-numbering cache off (`poisson.index_cache = 0`, the path that computes every stencil anew) at 2 threads against 1.

**Time here:** the drop's assembly 0.74 → 0.63 s at 2 threads, the wall's 3.06 → 2.81 s. These two cores scale poorly for this kind of work (memory and hash lookups more than arithmetic), and their timings vary by 10–30 % from run to run; the Threadripper will show what the plane-by-plane split gives at 4 to 16 threads.

### 9.4 Velocity steps, intercepts, modal rows (0040)

The next loops in the profiles, each 0.1–1.6 % of a run:

- **The velocity steps** (`incFSI_PredictVel.cpp`, `incFSI_CorrectVel.cpp`): the predictor (`ComputeIntermediateVelocity`, 0.4 % of `drop-small` and 1.3 % of `wall-small`), the averages between the face and cell velocities (`ComputeCollocatedVelocityField`, `ComputeStaggeredVelocityField`), the corrector (`ComputeFinalVelocityField`) and the right-hand side of the pressure equation (`AMGPressurePoisson`). Their boxes are the valid box or the solver's face boxes (`get_valid_face_box`), which AMReX's tiling does not know, so `threadBoxFor` (new in `ThreadFor.H`) cuts each such box into one slab of planes per thread (boxes of fewer than 2048 cells stay on one thread). Each cell writes only its own value of one field and reads other fields. In the corrector, the pressure gradient was one variable shared by all cells of a loop (written, then read, in each cell); it is now each cell's own: the same values, and safe on threads.
- *(The intercepts and layers were written anew in 0057: `docs/r3-gpu-scan.md`, section 4.)*
- **The intercepts** (`GhostCellIdentification`, `GCI_intercepts`: 1.4 % of `drop-small`, 0.9 % of `wall-small`): each cell finds where the interface crosses its six faces and appends a record to its box's list. With threads, plane by plane, as in the assembly: each plane's records in a list of the thread's own, appended to the box's list in plane order, so the list is the one of the one loop. The cell's scratch values (the crossing fraction, normals, curvatures, flags) were variables of the whole function, written before being read in each cell; they are now the cell's own. Boxes of fewer than 32768 cells stay on one thread (most cells only test the sign of psi, and a plane of a small box is less work than handing it to a thread).
  - **Most of this region's time is not the cells:** it is freeing the previous step's records, which hold the fit caches of 0037 (stencils, weights, factors). Here that took 0.24 s of the region's 0.36 s (the drop at `max_grid_size` 32, 4 steps). Freeing them on threads was tried and was 3 times slower: the records were allocated by different threads, and freeing memory of another thread's allocator area takes its lock. So they are freed on one thread, as before.
- **The modal analysis** (`SpH_rows`: 1.6 % of `drop-small`): each interface point fills its row of the least-squares matrix (spherical harmonics up to degree 9), on threads; the radii are then added up on one thread, in point order, as before.

Checks as in 9.1 (1, 2, 3 and 4 threads; 2 ranks × 2 threads; the wall; AMReX 26.04, the wall included; without OpenMP), plus the drop at `max_grid_size` 32 and `drop-small` on one level at `max_grid_size` 64, where the intercepts take the threaded path: all identical.

### 9.5 Where step 2 stands, and what to run on the Threadripper

**On threads now**, by the shares of your p0033 profiles at 1 rank:

| | `drop-small` | `wall-small` |
|---|---|---|
| this solver's loops, threaded in 0037–0040 | about 62 % | about 40 % |
| AMReX's own work (ghost-cell exchanges and fills, copies, `setVal`, interpolation), threaded inside AMReX since step 1 | about 9 % | about 7 % |
| hypre (solve, set-up, its assembly): one thread per rank until step 5 | about 24 % | about 48 % |
| the rest on one thread (each below 0.5 %: boundary fills of our own, masks, the tube identification, the bubble volumes and details, files; and freeing the intercept records, section 9.4) | about 5 % | about 4 % |

**What that allows** (Amdahl's law, per rank, if the threaded parts scaled perfectly): the drop about 2.1 times faster at 4 threads, 2.6 at 8, 3.0 at 16; the wall about 1.6 at 4 and 1.7 at 8. hypre is the limit, and in the wall decisively: step 5 (hypre with OpenMP) is where the wall's gain lies. Its threads change results with the thread count (section 8), so that is your decision when we get there.

**Memory with threads.** Each thread allocates through its own area of the C library's allocator (glibc gives each thread an "arena"). Memory freed in one area is reused only by that area, so a process's peak (VmHWM) can grow with the thread count even when AMReX's arrays do not. If the memory logs show that, `MALLOC_ARENA_MAX=2` (or 4) in the environment of the run caps the number of areas, at some cost in allocation speed. Not tried here.

**The test setting (since 0041, your decision of 2026-12-23):** `inputs.drop-small` and `inputs.wall-small` set `ghost.bc_fill_beside_box = 1` and `ghost.fallback_avg_fix = 1`, as results must not depend on how the domain is divided. The code's own defaults are still 0, and the `-medium` inputs follow since 0042. Making 1 the default comes later. Since 0047 all inputs files set both, the production ones included (`SETTINGS.md`).

**Run on your Threadripper on 2026-12-23 (p0041):** results in section 10. The next run is in section 11.

- **More threads than cores cost far more than they give:** here 2 ranks × 2 threads on 2 cores took 113 s against 31 s for 2 ranks × 1 thread, because waiting threads keep the cores busy. With `OMP_WAIT_POLICY=PASSIVE` in the environment (waiting threads sleep) the same kind of run took 21 s. Not needed when every thread has a core of its own.

### 9.6 The cut-cell fits at more than one rank (0042)

**What was missed.** With one rank, each rank fits its own cut cells: the loops threaded in 0037. With more than one rank, the default (`ghost.cut_fit_distribute = 1`) spreads the fits evenly over all ranks, because the cut cells sit on the few ranks that hold the interface. Those routines were not threaded. At 8 ranks they took 13.9 s of the drop's 39.4 s and 5.1 s of the wall's 33.2 s, the same at 1, 2 and 4 threads (p0041).

**Four loops, now on threads,** each over a list whose places are set before the loop, so the buffers sent by MPI are those of the one loop, number for number:
- **the owner's stencil search and task description** (`distributeCutFitWeights`): each cut cell writes its own stencil and its own part of the send buffer;
- **the helper's fits** (`..._compute`): each received task has its slot in the store of factors and its place in the return buffer; each thread has its own fit objects and work boxes;
- **the owner's right-hand sides** (`remoteEvalCutFits`, every pass): a right-hand side's length is known from its fit, so its place in the send buffer is too;
- **the helper's solves** (`..._compute`, every pass): 26 or 10 numbers per solve, in the order received.

Every MPI call stays outside the threaded loops, on the main thread.

**Checks** (local, 4 steps, against the code of 0036): the drop at 2 ranks × 1, 2 and 3 threads; the wall at 2 ranks × 1 and 2 threads; the drop with these routines switched on at 1 rank, 1 and 2 threads; at 2 ranks × 2 threads with `ghost.cut_fit_cache = 1`, the same with `ghost.cut_fit_remote = 0`, `ghost.cut_fit_distribute_verify = 1`, and both test switches on; AMReX 26.04 with OpenMP, drop and wall at 2 × 2; without OpenMP at 2 ranks. All identical.

**Time here** (the drop, these routines switched on at 1 rank, 1 → 2 threads): the fits 10.8 → 6.1 s, the solves 7.1 → 3.9 s, the whole run 39.6 → 27.4 s.

## 10. Your Threadripper runs of step 2 (p0041, 2026-12-23)

**Every threaded run is identical to the 1-thread run,** at 1 rank × 2, 4, 8 and 16 threads and at 8 ranks × 2 and 4, drop and wall. The wall at 1 thread is identical to p0033. The drop at 1 thread differs from p0033 on purpose (the box fix is on), and with both switches off it is identical to p0033 at 8 ranks (your compare). Files: `Exec/results-p0041/`.

Time in seconds: the whole run, and what is left of it without hypre (its solve, set-up and our hand-over to it). Peak memory (`VmHWM`) per rank, the largest.

| ranks × threads | drop | without hypre | peak | wall | without hypre | peak |
|---|---|---|---|---|---|---|
| 1 × 1 | 158.6 | 120.0 | 5,414 MB | 113.9 | 58.9 | 4,753 MB |
| 1 × 2 | 106.6 | 68.4 | 5,417 MB | 89.4 | 34.3 | 4,769 MB |
| 1 × 4 | 79.5 | 41.1 | 5,471 MB | 76.3 | 21.5 | 4,832 MB |
| 1 × 8 | 67.8 | 29.5 | 5,567 MB | 71.5 | 16.4 | 4,857 MB |
| 1 × 16 | 61.2 | 22.8 | 5,718 MB | 68.7 | 13.8 | 4,932 MB |
| 8 × 1 | 39.4 | 28.8 | 756 MB | 33.2 | 15.4 | 752 MB |
| 8 × 2 | 35.7 | 25.1 | 778 MB | 31.0 | 13.2 | 759 MB |
| 8 × 4 | 33.0 | 22.6 | 794 MB | 29.6 | 11.7 | 794 MB |

- **Without hypre, 8 threads do as well as 8 ranks:** 29.5 against 28.8 s in the drop, 16.4 against 15.4 s in the wall.
- **The heaviest loops scale well:** from 1 to 16 threads the cut-cell velocity fits run 12.7 times faster, the pressure fits 9–11 times, the level set 9–10 times, the new patterns 9–11 times. The outer-layer sums (4–5 times) and the Poisson assembly (2.5–4 times, almost no gain past 8 threads) scale less.
- **hypre is the limit:** on one thread it takes 38 s of the drop's 61 s and 55 of the wall's 69 s at 1 × 16. With 8 ranks it takes 10.6 and 17.8 s. This is why 8 ranks beat 8 threads in total.
- **At 8 ranks threads gave only 12–19 %** (8 × 1 to 8 × 4), because of the routines of section 9.6. Fixed in 0042; measured below.
- **Memory:** threads add little: 6 % (drop) and 4 % (wall) from 1 to 16 threads, 5–6 % from 8 × 1 to 8 × 4. The allocator areas of section 9.5 are not a problem here.

**With 0042 (p0042, the same day, 8 ranks).** All compares identical: 1 thread against p0041, 2 and 4 threads against 1. Files: `Exec/results-p0042/`.

| ranks × threads | drop, p0041 | drop, p0042 | without hypre, p0042 | wall, p0041 | wall, p0042 | without hypre, p0042 |
|---|---|---|---|---|---|---|
| 8 × 1 | 39.4 | 38.3 | 27.7 | 33.2 | 32.8 | 15.0 |
| 8 × 2 | 35.7 | 28.9 | 18.3 | 31.0 | 27.7 | 10.4 |
| 8 × 4 | 33.0 | **22.5** | 13.2 | 29.6 | **26.1** | 8.5 |

- **The missed routines now scale:** from 1 to 4 threads 12.9 → 5.1 s in the drop and 4.7 → 1.9 s in the wall (p0041 at 4 threads: 13.8 and 5.1 s). What is left of them is mostly the exchange between ranks (`remoteEvalCutFits()` outside its compute part, 1.6 s in the drop).
- **4 threads now make 8 ranks 1.7 times faster in the drop** (1.2 before) **and 1.26 times in the wall** (1.12 before).
- **hypre is what is left:** 9–10 of the drop's 22.5 s and 17.6 of the wall's 26.1 s at 8 × 4. Without it the wall runs 1.8 times faster on 4 threads.
- **Memory:** the largest process peak at 8 × 4 is 817 MB (drop) and 783 MB (wall), against 733 and 749 MB at 8 × 1.

## 11. What to run next: a short Threadripper check, then the cluster

### 11.1 Threadripper, 8 ranks only (done 2026-12-23: section 10)

```bash
cd /data/Akhil/Improved-Code-Bubble && git pull
cd Exec && bash test_this_patch_on_threadripper.sh --np 8 --threads "1 2 4"
```

Labelled p0042, compared with p0041. Every compare was IDENTICAL.

**Optional, any time (about 3 minutes, no rebuild):** the same 32 cores filled with 32 × 1 and 16 × 2 instead of 8 × 4. This is the cluster's question on one machine: ranks or threads, for the same cores.

```bash
cd /data/Akhil/Improved-Code-Bubble/Exec
for c in drop wall; do
  case $c in drop) d=Bubble-Drop ;; wall) d=Bubble-wall ;; esac
  ( cd $d
    tests/run_test.sh tests/inputs.$c-small 32 $c-small-np32-p0042
    OMP_NUM_THREADS=2 MPIRUN="mpirun --bind-to none" tests/run_test.sh tests/inputs.$c-small 16 $c-small-np16-t2-p0042
    for r in np32 np16-t2; do
      cp runs/$c-small-$r-p0042/profile.txt ../results-p0042/profile-$c-$r-p0042.txt
      cp runs/$c-small-$r-p0042/memlog ../results-p0042/memlog-$c-$r-p0042
    done )
done
```

### 11.2 Cluster: AMReX 24.11 with OpenMP, once

The same way as the profiler installs (`Exec/Bubble-Drop/tests/README.md`, section 1): the saved settings with one more line changed, installed next to the current one.

```bash
module load gnu8/8.3.0 openmpi/4.0.5
cd <amrex-24.11 source folder>
grep -n "^AMREX_INSTALL_DIR\|^USE_OMP \|PROFILE = " GNUmakefile   # expect: the install you use now, USE_OMP = FALSE, both PROFILE lines TRUE
cp GNUmakefile GNUmakefile.before-omp
sed -i -e '/^AMREX_INSTALL_DIR = /s| *$|-omp|' -e 's|^USE_OMP = .*|USE_OMP = TRUE|' GNUmakefile
make -j 16 && make install
cp GNUmakefile.before-omp GNUmakefile                              # back to the settings of before
grep -c AMREX_USE_OMP <your install>-omp/include/AMReX_Config.H    # expect 1 or more
```

If the first `grep` shows another install or no `MEM_PROFILE` line, stop there and send me its output. hypre stays as it is, without OpenMP. Then point `AMREX_HOME` (or `build-local.sh`) at the `-omp` install and build both cases, `make deepclean` first. The new code has been compiled here with a newer GCC only, not with the cluster's 8.3; if it stops there, send the first error.

### 11.3 Cluster: seven runs on 2 nodes

**Replaced by section 13 (2026-12-31).** Kept for its reasoning.

All on the same 96 cores: 96 ranks × 1 thread, 48 × 2, 24 × 4. Since 0042 the `-medium` inputs set both switches to 1, like the small ones, and since 0047 also `ghost.cut_fit_cache = 3`; the two runs that must match your 0022 runs ask for 2. Each run took about 1.5 to 2 minutes at 0022.

```bash
cd Exec/Bubble-Drop
RUNS=1 sbatch tests/slurm_test.sh tests/inputs.drop-medium p0042-off ghost.bc_fill_beside_box=0 ghost.fallback_avg_fix=0 ghost.cut_fit_cache=2
RUNS=1 sbatch tests/slurm_test.sh tests/inputs.drop-medium p0042
RUNS=1 sbatch --exclusive --ntasks=48 --cpus-per-task=2 tests/slurm_test.sh tests/inputs.drop-medium p0042
RUNS=1 sbatch --exclusive --ntasks=24 --cpus-per-task=4 tests/slurm_test.sh tests/inputs.drop-medium p0042
cd ../Bubble-wall
RUNS=1 sbatch tests/slurm_test.sh tests/inputs.wall-medium p0042 ghost.cut_fit_cache=2
RUNS=1 sbatch --exclusive --ntasks=48 --cpus-per-task=2 tests/slurm_test.sh tests/inputs.wall-medium p0042
RUNS=1 sbatch --exclusive --ntasks=24 --cpus-per-task=4 tests/slurm_test.sh tests/inputs.wall-medium p0042
```

**Look at the first threaded job before the others count:** its `job.<id>.out` prints where the first two ranks were bound. With 2 threads each should have 2 cores (`core 0`, `core 1`), not 1 core with 2 hardware threads. If `mpiexec` refuses the binding or it looks different, send me those lines.

**Then the compares** (put your 0022 folders' names in):

| compare | with | expected |
|---|---|---|
| `medium-np96-p0042-off-a` | your 0022 `drop-medium` run, `compare_runs.sh` | IDENTICAL (closes the open np = 96 checks of R1-1b and R1-9) |
| `wall-medium-np96-p0042-a` | your 0022 `wall-medium` run, `compare_runs.sh` | IDENTICAL |
| the 48 × 2 and 24 × 4 runs | the 96 × 1 run of the same case, `chk_layout_diff.py` | round-off: another rank count changes the order of sums and hypre's path |

**What it decides.** Without hypre, threads do as well as ranks (section 10), and they remove part of the waiting for the ranks that hold the interface (about 15–17 s of a run at 96 ranks). hypre loses ranks: at 48 × 2 it runs on half as many cores. If its solve is limited by memory speed more than by cores, it loses little and 48 × 2 wins; if not, step 5 (hypre with OpenMP) comes before any mix is chosen.

**Send back** from each run folder `profile.txt`, `memlog` and `run_info.txt`, and the compare outputs.

## 12. Step 5: hypre with OpenMP (first local results and the Threadripper test, 2026-12-24)

Moved ahead of the cluster runs while the cluster is down for maintenance.

### 12.1 Building it: `-fopenmp` must be given by hand

With `CFLAGS` given on the command line, as in `build_deps.sh`, hypre 2.30.0's `./configure --with-openmp` sets `HYPRE_USING_OPENMP` but does not add `-fopenmp`. The library builds without a warning, holds no threaded loop, and still takes hypre's paths for several threads, one block after another: other results and no gain. So the flag goes into `CFLAGS`, next to your current install, which stays:

```bash
cd /data/mahesh/softwares              # the folder with hypre-2.30.0/
git clone --depth 1 --branch v2.30.0 https://github.com/hypre-space/hypre.git hypre-2.30.0-omp
cd hypre-2.30.0-omp/src
./configure CC=mpicc CXX=mpicxx --with-openmp --with-MPI --enable-shared=no CFLAGS="-O3 -fPIC -fopenmp -std=gnu17" CXXFLAGS="-O3 -fPIC -fopenmp"
make -j 16 && make install
nm hypre/lib/libHYPRE.a | grep -c _omp_fn      # the number of threaded loops: hundreds (528 here), not 0
```

**`-std=gnu17` is for GCC 15 and later** (your build of 2026-12-24 stopped without it: "'bool' cannot be defined via 'typedef'"). They compile C as C23 by default, where `bool` is a reserved word; hypre 2.30.0 defines its own in `distributed_ls/pilut/struct.h`. With GCC 13 the flag changes nothing, as it is the default there. Checked here with GCC 13: the same 11 files fail under its C23 mode, and with `-std=gnu17` the whole library builds, also with the old-style C that GCC 14 and later reject made an error. Not tested with GCC 15 itself. After a failed attempt, run `make distclean` before `./configure`.

**Which GCC built the hypre you use now?** If it was an older one, the 8 × 1 control of section 12.3 compares two compilers as well and may differ at round-off, with OpenMP having no part in it:

```bash
for v in hypre-2.30.0 hypre-2.30.0-omp; do echo $v; readelf -p .comment $v/src/hypre/lib/libHYPRE.a | grep -o "GCC: .*" | sort | uniq -c; done
```

### 12.2 What the local runs show

hypre 2.30.0 built both ways, AMReX 26.04 with OpenMP, the local drop (2 levels) and wall (5 levels), 4 steps, a machine with 2 cores:

| ranks × threads, hypre | drop: whole run | GMRES solve | iterations | wall: whole run | GMRES solve | iterations |
|---|---|---|---|---|---|---|
| 1 × 1, today's | 34.2 s | 5.0 s | 74 | 48.0 s | 25.8 s | 73 |
| 1 × 2, today's | 22.4 | 3.6 | 74 | 46.8 | 26.6 | 73 |
| 1 × 2, OpenMP | 19.9–20.7 | 2.3–2.4 | 80 | 33.5–34.3 | 16.4–17.0 | 73 |
| 2 × 1, today's | 20.6 | 2.4 | 80 | 37.9 | 17.8 | 74 |

- **At 1 thread it is today's hypre, bit for bit:** 1 × 1 and 2 × 1, drop and wall, checkpoints, `Data.dat` and modes files.
- **2 threads do as well as 2 ranks** in the solve, and better in the set-up of the wall (2.9 against 3.8 s).
- **Iterations grow with threads as they do with ranks:** drop 74, 80, 81, 85 at 1, 2, 4, 8 threads (74, 80, 84 at 1, 2, 4 ranks); wall 73, 73, 75, 77 (73, 74, 76). The largest single solve took 13 of the allowed 30 (`LinearSolver.max_iter`).
- **Results move as with another rank count:** at most 1.6e-10 (drop) and 2.0e-9 (wall) of a field's largest value, against 1.6e-10 and 1.5e-9 between 1 and 2 or 4 ranks.
- **With 4 threads two runs of the same executable differ in the last bits** (three runs of each case: the second and third both differ from the first, by at most 3e-12 of a field's largest value). At 2 threads two runs were identical. hypre sums its inner products by thread, and OpenMP does not fix the order in which the threads' sums are added, which matters from 3 threads on.

**What follows from the last point.** The compare that catches races (section 4) needs exact repeatability. So patches keep being tested with today's hypre, where any thread count must give identical results, and the OpenMP hypre is for timings and production, if it pays.

### 12.3 On the Threadripper

**What I expected (too little, see 12.4).** From 1 to 8 ranks your hypre solve got 3.0 (wall) to 3.5 (drop) times faster (p0041, p0042), not 8. That points to memory speed as part of the limit, so 4 more threads per rank will not give 4 times. The 32 × 1 run of section 11.1 shows the same thing from the other side: how much hypre gains there from 32 cores instead of 8.

After section 11.1 and the build above:

```bash
cd /data/Akhil/Improved-Code-Bubble && git pull
cd Exec
bash test_hypre_openmp_on_threadripper.sh --hypre-omp /data/mahesh/softwares/hypre-2.30.0-omp/src/hypre --dry-run
bash test_hypre_openmp_on_threadripper.sh --hypre-omp /data/mahesh/softwares/hypre-2.30.0-omp/src/hypre
```

The solver is not recompiled: the script links your last build's objects against the other hypre into `run-hypre-omp.exe` and leaves `run.exe` as it was. It first checks that the library really holds threaded loops. Then, for each case:

| run | what it answers |
|---|---|
| 8 × 1, OpenMP hypre | the control: must be IDENTICAL to p0042 if both hypres were built with the same GCC (section 12.1) |
| 8 × 4, today's hypre | the reference, in the same session as the others |
| 8 × 4, OpenMP hypre | the gain |
| 8 × 4, OpenMP hypre, each rank bound to its own 4 cores | whether binding matters for hypre |
| 16 × 2 and 4 × 8, OpenMP hypre | the best mix on 32 cores, next to 32 × 1 and 16 × 2 of section 11.1 |

The summary, profiles, memory logs and compares go to `Exec/results-hypre-omp/`; the command to commit and push them is printed at the end.

**What it decides.** If 8 × 4 or 16 × 2 with the OpenMP hypre beats 32 × 1, the cluster gets an OpenMP hypre too, and its runs of section 11.3 are repeated with it. If hypre gains little from threads, ranks stay the better use of cores for the Poisson solve. The cluster's nodes have two sockets, each with its own memory, so a small gain here does not settle it there.

### 12.4 Results on the Threadripper (2026-12-24)

Files: `Exec/results-hypre-omp/`, and the 32 × 1 and 16 × 2 runs of section 11.1 in `Exec/results-p0042/`. Both hypres were built with GCC 15.2. **The two controls (8 × 1) are IDENTICAL to p0042,** drop and wall. At several threads the largest difference from the first run is 4.7e-11 (drop) and 2.9e-9 (wall, pressure) of a field's largest value; GMRES iterations go from 162 to 166–170 (drop) and from 144 to 144–148 (wall).

Seconds, the slowest rank; all runs but the first use 32 cores:

| ranks × threads | hypre | bound | drop: whole run | hypre solve | without hypre | wall: whole run | hypre solve | without hypre |
|---|---|---|---|---|---|---|---|---|
| 8 × 1 | today's | | 38.3 | 9.2 | 28.2 | 32.8 | 14.2 | 16.0 |
| 8 × 4 | today's | no | 22.5 | 8.1 | 13.5 | 25.7 | 14.1 | 8.8 |
| 8 × 4 | OpenMP | no | 16.8 | 3.4 | 13.0 | 14.8 | 5.1 | 8.4 |
| **8 × 4** | **OpenMP** | **yes** | **14.1** | **3.1** | **10.6** | **11.8** | **4.4** | **6.4** |
| 16 × 2 | today's | no | 17.2 | 4.7 | 11.8 | 16.5 | 7.3 | 7.6 |
| 16 × 2 | OpenMP | no | 16.4 | 3.6 | 12.2 | 13.3 | 4.9 | 7.3 |
| 4 × 8 | OpenMP | no | 21.6 | 4.4 | 16.6 | 16.1 | 5.3 | 9.4 |
| 32 × 1 | today's | | 13.0 | 2.7 | 9.8 | 12.3 | 4.4 | 6.9 |

("Without hypre" here is the whole run less the solve and the set-up, as in the script's summary.)

- **hypre gains from threads as it does from ranks.** At 8 × 4 its solve is 2.3 (drop) and 2.7 times (wall) faster than with today's hypre, and 2.6 and 3.2 times with binding; 32 ranks give the same 4.4 s in the wall and 2.7 against 3.1 s in the drop. Memory speed limits it less than section 12.3 assumed.
- **8 × 4 is level with 32 × 1:** 8 % slower in the drop, 4 % faster in the wall. With today's hypre it was 1.7 and 2.1 times slower.
- **Binding each rank to its own 4 cores saves 17 % (drop) and 20 % (wall)** of the whole run, in our loops as well as in hypre. A likely reason: this processor's 32 cores form 4 groups of 8, each with its own cache, and unbound threads of one rank spread over the groups. One pair of runs each, so the size is indicative.
- **Memory: no saving yet.** The logs give the smallest and largest process peak, so the total over the ranks lies between 5.9 and 7.6 GB (drop) and 4.8 and 10.1 GB (wall) at 32 × 1, and between 6.0 and 6.2 GB and 4.8 and 6.1 GB at 8 × 4: no clear drop. As section 1 says, the ghost-cell saving comes from larger boxes, not from threads alone: that is the next run.

### 12.5 Next on the Threadripper: the other bound mixes, and larger boxes

No rebuild; about 3 minutes in all. The first call fills in binding at 16 × 2 and 4 × 8 (one rank per group of 8 cores) and repeats 32 × 1 in the same session. The second runs the bound mixes with 64³ boxes instead of 32³ (step 4; at 8 × 1 they made the drop 8 % faster and the wall 7 % slower, from balance: `docs/r3-max-grid-size.md`, section 10).

```bash
cd /data/Akhil/Improved-Code-Bubble && git pull
cd Exec
H=/data/mahesh/softwares/hypre-2.30.0-omp/src/hypre
bash test_hypre_openmp_on_threadripper.sh --hypre-omp $H --runs "32x1o 16x2b 4x8b"
bash test_hypre_openmp_on_threadripper.sh --hypre-omp $H --runs "16x2b 8x4b 4x8b" --set "amr.max_grid_size=64" --label m64
```

The 32 × 1 run must be IDENTICAL to p0042; the others agree to round-off (1e-10 in the drop, 1e-9 in the wall).

**Results (2026-12-24).** 32 × 1 is IDENTICAL to p0042 and as fast to within 0.03 s; the others differ by at most 4.7e-11 (drop) and 3.1e-9 (wall). All on 32 cores, seconds; memory is the process peak summed over the ranks, known only as a range (the logs give the smallest and the largest rank):

| ranks × threads, boxes | drop | total peak | AMReX's arrays | wall | total peak | AMReX's arrays |
|---|---|---|---|---|---|---|
| 32 × 1, 32³, today's hypre | 12.95 | 5.9–7.6 GB | 1.4–1.9 GB | 12.37 | 4.9–10.1 GB | 1.3–2.6 GB |
| 16 × 2, 32³ | 13.02 | 5.8–6.7 | 1.5–1.7 | 11.46 | 4.8–7.3 | 1.5–1.9 |
| 8 × 4, 32³ | 14.05 | 6.0–6.2 | 1.6 | 11.79 | 4.8–6.1 | 1.4–1.7 |
| 4 × 8, 32³ | 16.35 | 5.9 | 1.6 | 13.16 | 5.1–5.6 | 1.4–1.7 |
| **16 × 2, 64³** | **12.20** | 5.4–6.8 | 1.2–1.4 | **11.16** | 4.7–7.4 | 1.1–1.9 |
| 8 × 4, 64³ | 12.73 | 5.5–5.7 | 1.2–1.3 | 13.43 | 4.0–7.7 | 1.1–1.7 |
| 4 × 8, 64³ | 14.39 | 5.4–5.6 | 1.2–1.3 | 13.25 | 4.7–5.4 | 1.2–1.5 |

(Threaded rows: the OpenMP hypre, each rank bound to its cores.)

- **The best mix is 16 × 2 with 64³ boxes:** 6 % (drop) and 10 % (wall) faster than 32 ranks on the same cores.
- **Memory: a small saving in the drop, none that can be shown in the wall.** At 8 × 4 with 64³ boxes the drop's total is 4–28 % below 32 × 1. 64³ boxes cut AMReX's arrays by 18–25 % there, but the arrays are only about a quarter of a process; the rest (stored fits and factors, patterns, hypre) does not change with ranks, threads or boxes.
- **64³ boxes need enough ranks to balance:** at 8 × 4 they make the wall 14 % slower, at 16 × 2 3 % faster.

**Where the time goes at 16 × 2, 64³** (average over the ranks, seconds):

| | drop | share | wall | share |
|---|---|---|---|---|
| hypre: solve and set-up | 3.3 | 27 % | 5.3 | 48 % |
| cut-cell fits: computing | 2.9 | 24 % | 1.1 | 10 % |
| cut-cell fits: hand-over between ranks | 1.1 | 9 % | 0.4 | 4 % |
| ghost-cell fills, copies, waiting | 1.7 | 14 % | 2.2 | 20 % |
| outer-layer fits and patterns | 1.1 | 9 % | 0.5 | 4 % |
| matrix assembly and hand-over to hypre | 0.6 | 4 % | 0.8 | 7 % |
| level set | 0.6 | 5 % | 0.1 | 1 % |
| everything else | 1.1 | 9 % | 0.7 | 6 % |

**What follows.** Threads and ranks use the same 32 cores about equally well, so the next large gain has to come from doing less work, not from sharing it differently. The cut-cell fits are the first candidate, for time in the drop, for memory in both cases, and for the GPU: each cut cell now keeps its own factorization (26 unknowns) and solves with it in every pass, while a pass uses only the ghost velocity (3 numbers) and 4 numbers per intercept of the result. Storing the weights of those few outputs would make a pass a gather and a few dot products, the form a GPU wants (rule P2), with less to store. It changes results at round-off, so it was discussed beforehand (section 4); it is in 0045 as `ghost.cut_fit_cache = 3`, off by default, and went further than this: `docs/r3-cut-cell-poly.md`.

### 12.6 On the cluster, when it is back

**Since 0053 the toolkit builds all of this:** `Tools/build.sh omp-hypre prof` makes AMReX and hypre with OpenMP, hypre with 64-bit cell numbers, and `Tools/submit_test.sh --threads N` submits the runs. The commands below are no longer needed.

At 48 × 2 and 24 × 4 today's hypre would lose cores just as it did here, so the threaded runs of section 11.3 are better made with an OpenMP hypre from the start. The order: AMReX with OpenMP (section 11.2); the three 96 × 1 runs with today's hypre, which close the open checks; an OpenMP build of hypre 2.32.0 next to the current one; then the threaded runs with it (`EXE=$PWD/run-hypre-omp.exe` in front of `sbatch`; `slurm_test.sh` already binds the ranks). The runs that test the balance of the reduced cut-cell fits come with them: `docs/r3-cut-cell-poly.md`, section 9.5.

**For the hypre build, first send me** the line that configured the current one:

```bash
grep '^  \$ ' /scratch/mecpra/softwares/hypre-2.32.0/src/config.log
```

The new build needs the same options for a fair compare, and if that line has a `--prefix`, repeating it unchanged would overwrite the hypre you use now.

## 13. The last OpenMP runs before the GPU port (2026-12-31)

Your plan: check that OpenMP works and what it gains, sweep `amr.max_grid_size` on 2 nodes until the time clearly rises, then move to the GPU. Five lists in `Tools/lists/`, each one job (`Tools/submit_list.sh`):

| | list | question | runs | time, about |
|---|---|---|---|---|
| 1 | `openmp-1-check.txt` | does it work: are results independent of the threads? | 8 | done, 15 min |
| 1b | `openmp-1b-cells.txt` | the same, cell by cell (missing in 1, see its results below) | 8 | done, 7 min |
| 2 | `openmp-2-mixes.txt` | does it pay: 96 cores as 96 × 1, 48 × 2, 24 × 4, 16 × 6, 8 × 12, 4 × 24 | 14 | done, 20 min |
| 3 | `boxes-1-drop.txt` | box sizes 32 to 256, drop | 12 | done, 15 min |
| 4 | `boxes-2-wall.txt` | box sizes 32 to 256, wall | 14 | done, 25 min |
| 5 | `openmp-3-more-nodes.txt` | optional, 8 nodes: do threads pay when there are many ranks? | 4 | 10 min |

The times are estimates from the runs of list 1.

### The box size cannot be swept alone

AMReX cuts boxes smaller again when a level has fewer boxes than ranks. So a larger value only takes effect with few ranks. `drop-medium` has 128³ cells and 256³ on the fine level. Boxes on its fine level, for each value and rank count (computed with AMReX's rules):

| ranks × threads | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| 96 × 1 | 512 of 32³ | 128 of 64×64×32 | same as 64 | same as 64 |
| 48 × 2 | 512 of 32³ | 64 of 64³ | same as 64 | same as 64 |
| 24 × 4 | 512 of 32³ | 64 of 64³ | 32 of 128×64×64 | same as 128 |
| 16 × 6 | 512 of 32³ | 64 of 64³ | 16 of 128×128×64 | same as 128 |
| 8 × 12 | 512 of 32³ | 64 of 64³ | 8 of 128³ | same as 128 |
| 4 × 24 | 512 of 32³ | 64 of 64³ | 8 of 128³ | 4 of 256×128×128 |

- **256 is the end for this case:** a larger value gives the same boxes. The lists leave out every run whose boxes an earlier run already has.
- **The wall's refined regions are thinner.** With 128 and 256 AMReX makes nearly the same boxes there (97 and 95 on the finest level in my count), so 256 runs once.

### Where the time should rise

The share of the cores that has work, from the cells per rank (average over busiest, all levels; computed, not measured):

| ranks × threads | drop: 32 | 64 | 128 | 256 | wall: 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|
| 96 × 1 | 0.86 | 0.67 | | | 0.82 | 0.63 | **0.16** | |
| 48 × 2 | 0.92 | 0.67 | | | 0.91 | 0.70 | **0.30** | |
| 24 × 4 | 0.96 | 0.86 | 0.67 | | 0.95 | 0.75 | 0.51 | |
| 16 × 6 | 1.00 | 1.00 | 1.00 | | 0.95 | 0.86 | 0.73 | |
| 8 × 12 | 1.00 | 1.00 | 1.00 | | 0.98 | 0.89 | 0.63 | |
| 4 × 24 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.95 | 0.81 | 0.78 |

- **The wall at 128 with many ranks should fall off clearly;** the drop should not, as its boxes divide evenly.
- **Against that,** large boxes save ghost cells: 2.26 cells stored per valid cell at 32, 1.55–1.8 at 64, 1.3–1.5 at 128, 1.23 at 256 (drop).
- **The wall's numbers are approximate:** a single spherical bubble in the grids of `wall-medium`. The table of each list shows the real number of boxes per level.
- **For the GPU:** 2 nodes with 2 GPUs each are 4 ranks. The 4 × 24 runs therefore show the balance that the GPU version will have at each box size.

### How to read the results

- **Works:** every `identical` line in `compare.txt` says IDENTICAL, and the `roundoff` ones stay below about 1e-7 relative to the field (first written as 1e-8, too tight for the wall's 8 levels; see the results).
- **Pays:** the best mix beats MPI only by more than the two MPI-only runs (`first`, `last`) differ. On the Threadripper it was 6 % (drop) and 10 % (wall), section 12.5. A gain of this size is what I expect on 2 nodes, not a large one.
- **A run with `omp-hypre` at 3 or more threads** is not repeatable to the last bit (section 12.2). Only the lists' `omp` runs are compared for identity.

### Placement of the ranks

`Tools/` now asks Open MPI for `--map-by ppr:<ranks per socket>:socket:PE=<threads>`. Neighbouring ranks sit side by side on one socket, each with its own cores. Checked on simulated nodes with 2 × 24 cores, with Open MPI 4.1.6 and 5.0.10. The older `--map-by socket:PE=<threads>` does the same in 5, but in 4 (Param Pravega) it deals neighbouring ranks to the two sockets in turn.

### Results of list 1 (Param Pravega, 2026-12-31)

`Exec/results-openmp-1-check-parampravega/`; 12 steps, 2 nodes, GCC 8.3, AMReX 24.11, hypre 2.32.0 with 64-bit numbers. Seconds, whole run and AMReX's timers averaged over the ranks:

| | drop: run | hypre | the rest | memory, GB | wall: run | hypre | the rest | memory, GB |
|---|---|---|---|---|---|---|---|---|
| 96 × 1, MPI only | 56.1 | 21.6 | 34.5 | 31–46 | 77.7 | 32.4 | 45.3 | 47–67 |
| 96 × 1, OpenMP build | 57.0 | 22.4 | 34.6 | 31–45 | 77.6 | 32.5 | 45.1 | 47–67 |
| 24 × 1, hypre without threads | 118.4 | 55.9 | 62.5 | 23–31 | 166.8 | 79.3 | 87.5 | 37–43 |
| 24 × 4, hypre without threads | 93.1 | 55.7 | 37.4 | 24–32 | 131.7 | 79.2 | 52.5 | 38–45 |

- **The build with OpenMP costs nothing at 1 thread** (within 2 %).
- **4 threads make our code 1.67 times faster** in both cases (the rest: 62.5 → 37.4 s and 87.5 → 52.5 s). The interface fits gain most (cut cells 3.2–3.3 times, outer layers 2.3–2.4), ghost-cell fills and copies 1.3–1.8 times.
- **On the same 96 cores the rest is still 8 % (drop) and 16 % (wall) slower with 24 × 4 than with 96 × 1.** Threads replace ranks almost, not fully.
- **hypre decides.** Without threads it runs on 24 of the 96 cores and takes 60 % of the 24 × 4 runs. If its threads did as well as ranks, 24 × 4 would take about 59 s (drop) and 85 s (wall), a little more than MPI only. List 2 measures this.
- **24 ranks need about a quarter less memory** than 96.

**The same results with 4 threads as with 1, as far as this run can show.** `Data.dat` (17 digits, every step) and the modes files are identical in all four pairs: 24 × 4 against 24 × 1, and the OpenMP build against the MPI-only one, in both cases. A difference of 1e-11 in the pressure would change most columns of `Data.dat` (section 12.2). **The checkpoints were not compared:** the cluster's Python has no numpy, so `compare_runs.sh` compared the raw files, whose boxes AMReX writes in varying order, and called them different; the list then deleted them. List 1b repeats it with a comparison that needs no Python.

### Results of lists 1b, 2, 3 and 4 (Param Pravega, 2026-12-31)

`Exec/results-…-parampravega-2026-12-31/`. All four jobs ran on the same two nodes. 12 steps; seconds without writing files.

**OpenMP works.** Every value of the checkpoints, ghost cells included, is identical with 4 threads and with 1 (hypre without threads), and with the OpenMP build and the MPI-only build at 1 thread; drop and wall.

**Other rank counts and boxes change results at round-off:** at most 1.5e-10 of the field's largest value in the drop and 5.4e-8 in the wall. The wall's largest differences are in the velocities of the finest level; its pressure differs by 2e-9 on all levels. This comes from hypre, which stops at `LinearSolver.rel_tol = 1e-10` on another path for each rank count, not from the threads.

**Time.** Bold: the fastest of each case. Empty: the same boxes as a smaller value.

| ranks × threads | drop: 32 | 64 | 128 | 256 | wall: 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|
| 96 × 1, MPI only | 53.1 | 57.3 | | | 72.0 | **68.1** | 138.7 | |
| 48 × 2 | 55.0 | 53.5 | | | 74.5 | 69.1 | 89.9 | |
| 24 × 4 | 56.5 | 51.6 | 61.8 | | 81.9 | 72.8 | 81.8 | |
| 16 × 6 | 54.9 | **50.1** | 53.7 | | 87.3 | 80.8 | 81.4 | |
| 8 × 12 | 65.4 | 58.7 | 57.3 | | 99.7 | 97.9 | 98.5 | |
| 4 × 24 | 94.2 | 80.1 | 76.7 | 79.1 | 136.0 | 130.1 | 128.2 | 130.7 |

The two MPI-only runs of each case at 32 differ by 0.1 s (drop) and 0.4 s (wall); values measured twice are averaged.

- **OpenMP pays a little in the drop and not in the wall.** Drop: 16 × 6 with boxes of 64 is 6 % faster than the best MPI-only run. Wall: MPI only with boxes of 64 is the fastest; 48 × 2 comes within 1.5 %.
- **Boxes of 64 help the wall now, without OpenMP:** 5 % less time than with 32 on 96 ranks. The drop on 96 ranks should stay at 32 (64 is 8 % slower: 64 boxes on the fine level cannot serve 96 ranks and are cut to 128 uneven shares). Both hold for these cases on 96 ranks.
- **The clear fall:** the wall at 128 with 96 ranks takes 1.9 times as long as at 32, as the balance of 0.16 predicted. With 4 ranks nothing falls, up to 256.
- **Memory:** with 4 ranks the drop needs about 20 GB instead of 26–43, the wall about 30 instead of 42–61.

**Where the time goes** (list 2, boxes of 32, average over the ranks):

| | drop: 96 × 1 | 16 × 6 | 4 × 24 | wall: 96 × 1 | 16 × 6 | 4 × 24 |
|---|---|---|---|---|---|---|
| hypre | 21.6 | 21.1 | 27.4 | 31.7 | 37.8 | 46.2 |
| ghost cells and copies, with waiting | 16.6 | 12.5 | 14.8 | 22.6 | 22.1 | 25.9 |
| threaded work | 13.0 | 13.6 | 20.7 | 14.9 | 17.7 | 28.5 |
| work with no or little threading | 2.6 | 8.1 | 31.4 | 3.4 | 10.2 | 35.5 |

**The last row is what slows few ranks down.** It is 5 % of a run with 96 ranks and a third (drop) and a quarter (wall) of one with 4. The class holds every region that takes at least 6 times as long with 4 ranks as with 96 (24 times would be no threading at all).

**For the GPU port this row is the list of work.** Two nodes with two GPUs each are 4 ranks too, so whatever stays on one core will take these times there. Seconds at 4 × 24:

| Region | drop | wall |
|---|---|---|
| `MLPoisson::solve()_assemble`: the matrix rows | 4.5 | 14.0 |
| `GCI_intercepts`, `GCI_label_work`: cut cells and layers | 6.1 | 5.1 |
| `CollocatedVelBoundaryConditions` | 3.6 | |
| `SpH_local_qr`: modal analysis | 3.3 | |
| `WriteDataFile`, `ComputeBubbleDetails`, `ComputeVolume`: sums over all cells | 3.9 | 4.5 |
| `InterfaceAdvect::TubeIdentification` | 2.9 | 1.6 |
| `Interface::PhaseFieldBC` | 2.0 | |
| `FaceDivFree::interp`, `MLPoisson::fillBoundaryFine`: between levels | | 3.4 |

- **The first two rows are done** (0057, `docs/r3-gpu-scan.md`), which also sorts all regions by how ready they are for the GPU. Measured again below.
- **Box sizes for the GPU:** at 4 ranks 64, 128 and 256 take the same time within 5 %, so the choice there is free.
- **hypre's setup** hardly gains from threads in the wall (7.2 s with 96 ranks, 11–17 s with threads).

**Conclusion:** correct, a small gain in one case, none in the other. No further OpenMP-only work, as you decided; the 8-node list 5 is only worth running if threads are wanted for large MPI jobs.

### After 0057: the matrix rows and the cut-cell search (Param Pravega, 2026-12-31)

`Exec/results-openmp-4-after-0057-parampravega-2026-12-31/`: 12 runs, 2 nodes, the same settings as before. The program is that of 0057: **0058 to 0061 are not in it.** Seconds without writing files, before → after:

| ranks × threads, box | drop | wall |
|---|---|---|
| 96 × 1, 32 | 53.1 → 52.8 | 72.0 → 73.7 |
| 24 × 4, 32 | 56.4 → 54.6 | 81.8 → 79.4 |
| 4 × 24, 32 | 94.2 → **85.5** | 136.0 → **126.2** |
| 96 × 1, 64 | 57.3 → 56.5 | 68.1 → **68.9** |
| 16 × 6, 64 | 50.1 → **48.2** | 80.8 → 77.9 |
| 4 × 24, 64 | 80.1 → 74.6 | 130.1 → 126.5 |

- **Results as expected:** 4 × 24 against 96 × 1 differs by at most 1.0 × 10⁻¹⁰ (drop) and 4.7 × 10⁻⁸ (wall) of the field's largest value, as before.
- **With few ranks the gain is clear** (9 % and 7 % at 4 × 24, box 32). With 96 ranks there is none: these loops were 1 to 2 s there. The wall's 1 to 2 % more is in hypre's solve and in waiting, which 0057 does not touch; the two runs were on different nodes.
- **The fastest runs stay the same:** drop 16 × 6 with boxes of 64, now 9 % faster than the best MPI-only run; wall MPI only with boxes of 64.

**The two rewritten loops** (average over the ranks, box 32):

| | drop: 96 × 1 | 4 × 24 before | after | wall: 96 × 1 | 4 × 24 before | after |
|---|---|---|---|---|---|---|
| matrix rows | 0.6 | 4.5 | **1.8** | 1.5 | 14.0 | **9.0** |
| cut cells and layers | 0.3 | 6.1 | **0.5** | 0.3 | 5.0 | **0.4** |

The cut-cell search is done. The wall's matrix rows were not: section 9.3 tells why, and 0061 changes it.

**Where the time goes now,** box 32, average over the ranks:

| | drop: 96 × 1 | 4 × 24 before | after | wall: 96 × 1 | 4 × 24 before | after |
|---|---|---|---|---|---|---|
| hypre | 21.5 | 27.4 | 27.5 | 32.5 | 46.2 | 45.7 |
| ghost cells and copies, with waiting | 17.0 | 15.8 | 15.8 | 23.8 | 27.1 | 27.5 |
| threaded work | 13.2 | 19.1 | 20.6 | 16.5 | 26.6 | 35.1 |
| work with no or little threading | 1.5 | 32.1 | **21.6** | 1.4 | 36.1 | **17.9** |
| files | 1.2 | 1.2 | 1.2 | 1.9 | 1.8 | 1.8 |

The last but one row holds every region that takes at least 6 times as long with 4 ranks as with 96. The wall's matrix rows take 5.99 times as long, so they moved to "threaded work" by a hair.

**Which loops still need threads.** Of the row's 21.6 s (drop) and 17.9 s (wall), 0058 has given threads to all but these:

| left | drop | wall | |
|---|---|---|---|
| `SpH_local_qr` (modal analysis) | 3.3 | | one large QR factorisation per rank: step 6 of the GPU plan |
| `FaceDivFree::interp` | | 1.8 | AMReX: velocities of new fine ghost cells, one small box after the other. On a GPU it is a kernel |
| `FabArrayBase::CPC::define` | | 1.6 | AMReX: who sends what to whom, after every regrid |
| `AmrMesh::MakeNewGrids` and smaller ones | 0.3 | 1.5 | AMReX and hypre: new grids, set-up |

- **Besides these,** two regions have threads and still scale badly at 4 × 24: the hand-over of the matrix to hypre (`assembleSystem`: 4.6 and 9.5 s, against 1.3 and 2.2 with 96 ranks), which 0061 changes, and hypre's set-up in the wall (15.5 against 7.1 s), which is hypre's own.
- **Measured next:** `Tools/lists/profile-after-0061.txt`, 6 runs, about 10 minutes on 2 nodes.

**Memory: the table shows more, but it is the nodes, not the code.** With 96 ranks each process starts about 48 MB larger than in the runs before (4 to 5 GB in all). The program of before shows the same on other nodes: list 1 on cn[174-175] had 31–46 GB (drop) and 47–67 GB (wall), lists 1b and 2 on cn[364-365] 26–43 and 42–61 GB, the new runs on cn[001-002] 31–48 and 46–66 GB. So memory can be compared only between runs on the same nodes. With 4 ranks the peak is at most 0.2 GB per rank higher (4 %), part of it from the nodes.
