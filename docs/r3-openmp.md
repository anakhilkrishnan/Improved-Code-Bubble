# Round 3, part 1: the OpenMP build

Status: 2026-12-22. Your decision of that day: the OpenMP build is now the top priority, then the GPU build; the cluster runs of R1-1b and R1-9 wait. Each step below is a commit to `main` and a run of `Exec/test_this_patch_on_threadripper.sh` on your side. Step 1 is done (0031, section 7), and confirmed on your Threadripper (p0033); the rule of section 4 is decided. What the other libraries need: section 8 (0032). What a larger `max_grid_size` does, per level, and a dependence of the drop's results on the boxes found with it: `docs/r3-max-grid-size.md` (0033).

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
- **A new box layout changes results at round-off** (hypre's matrix is numbered by box, and the GMRES path changes with it). That is within the bar you set for Round 3. The wall case does so; the drop case does not yet (`docs/r3-max-grid-size.md`, section 5).

**Memory that each rank holds for itself goes down with fewer ranks.** In your runs most memory lies outside AMReX's arrays (`wall-medium`, np = 96: peaks of 649–862 MB per rank against 169–232 MB of arrays). Part of it is per rank whatever the work: the MPI library and its buffers, hypre's setup, AMReX's communication caches, and the outer-layer pattern dictionary, which holds a copy of the same patterns on every rank that meets them. Fewer ranks hold fewer such copies. How much this saves will be measured (step 4), not guessed.

**Time goes down only for code that runs in threaded loops.** Today almost nothing does: 4 of the 124 box loops are tiled, and 5 regions have an OpenMP directive. If a node ran 8 ranks × 12 threads before the heavy loops were threaded, everything else would run on one core in twelve, and the run would get slower. So the heavy loops are threaded first, in the order of the profiles, and the mix of ranks and threads changes only after that.

**A gain you get for free:** at np = 96, 20–22 % of the run is waiting for the few ranks that hold the interface. Threads give those ranks more cores for exactly that work.

**hypre is the open question.** It takes 30–48 % of the Bubble-wall runs. The cluster's hypre has no OpenMP, so in a threaded build it would run on one thread per rank: with fewer ranks it would get slower. hypre can be built with OpenMP, but its threaded AMG often scales less well than its MPI version, and its threads change results with the thread count (section 8). This is measured in step 5 before a final mix of ranks and threads is chosen. The other libraries need no OpenMP build of their own (section 8).

## 2. Where the code stands (current `main`)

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
- **Steps 4 and 5 are measured together.** With fewer ranks and no threads in hypre, hypre gets fewer cores: at 8 ranks × 6 threads per node instead of 48 ranks, hypre would run on 8 cores of 48. A second hypre, built with `--with-openmp` beside the current one, is measured there: whether it gives identical results at 1 thread (expected, since one thread takes the same path; to be run), how far results and iteration counts move at several threads, and its time against ranks.
- **Taking hypre's threads would be one of the commits discussed beforehand** (section 4), your call then. If its iteration counts grow with the thread count, the smoother is the setting to look at, again your call.

**For the GPU build,** your AMG settings (PMIS coarsening 8, extended+e interpolation 18, smoother 6, lexicographic order) are all on hypre's list of options that run on GPUs (hypre's manual, "GPU-supported Options"). The GPU smoother does different arithmetic from the CPU one, so results change there too (R3-15).
