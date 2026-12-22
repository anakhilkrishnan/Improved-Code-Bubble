# Round 3, part 1: the OpenMP build

Status: plan, 2026-12-22. Your decision of that day: the OpenMP build is now the top priority, then the GPU build; the cluster runs of R1-1b and R1-9 wait. Each step below is a commit to `main` and a run of `Exec/test_this_patch_on_threadripper.sh` on your side.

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
- **A new box layout changes results at round-off** (hypre's matrix is numbered by box, and the GMRES path changes with it). That is within the bar you set for Round 3.

**Memory that each rank holds for itself goes down with fewer ranks.** In your runs most memory lies outside AMReX's arrays (`wall-medium`, np = 96: peaks of 649–862 MB per rank against 169–232 MB of arrays). Part of it is per rank whatever the work: the MPI library and its buffers, hypre's setup, AMReX's communication caches, and the outer-layer pattern dictionary, which holds a copy of the same patterns on every rank that meets them. Fewer ranks hold fewer such copies. How much this saves will be measured (step 4), not guessed.

**Time goes down only for code that runs in threaded loops.** Today almost nothing does: 4 of the 124 box loops are tiled, and 5 regions have an OpenMP directive. If a node ran 8 ranks × 12 threads before the heavy loops were threaded, everything else would run on one core in twelve, and the run would get slower. So the heavy loops are threaded first, in the order of the profiles, and the mix of ranks and threads changes only after that.

**A gain you get for free:** at np = 96, 20–22 % of the run is waiting for the few ranks that hold the interface. Threads give those ranks more cores for exactly that work.

**hypre is the open question.** It takes 30–48 % of the Bubble-wall runs. The cluster's hypre has no OpenMP, so in a threaded build it would run on one thread per rank: with fewer ranks it would get slower. hypre can be built with OpenMP, but its threaded AMG often scales less well than its MPI version. This is measured in step 5 before a final mix of ranks and threads is chosen.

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
4. **The mix of ranks and threads, and larger boxes:** for example 48 × 1, 8 × 6, 4 × 12 and 2 × 24 per node, with `max_grid_size` 32 and 64. Memory and halo traffic are measured here.
5. **hypre with OpenMP,** against hypre on one thread per rank.

The GPU build follows. The kernels of steps 2–3 are the GPU kernels; the fits go through the pattern dictionary and batched solves (rule P2), and hypre gets its CUDA build (R3-15).

## 4. Results with threads: a proposal (your call)

The bar you set for Round 3 allows round-off wherever threads change the order of operations. I propose a stricter working rule while threading:

- **The thread count must not change results,** except at sums named in the commit that changes them. Most loops compute each cell on its own, so they give the same bits on any number of threads; lists and caches are filled in a fixed order.
- **Why:** a race between threads shows up as results that change from run to run. If any thread count must reproduce the 1-thread run, every race is caught by the compare, at the commit that brings it. If round-off is allowed everywhere, a race hides among the expected differences.
- **Cheap sums stay in order** where they matter, as the bubble volumes do (0027). Expensive ones may be split by thread; their commit names them.
- **The larger boxes of step 4 change results at round-off,** within your bar; from then on the new layout is the reference.

## 5. Building AMReX with OpenMP

On the Threadripper, from your AMReX 26.04 source folder (the one with the `configure` script), keeping your current install untouched:

```bash
cd /data/mahesh/softwares/amrex-26.04
grep -n "AMREX_INSTALL_DIR\|USE_OMP\|PROFILE" GNUmakefile   # expect: .../build3d-memprof, USE_OMP = FALSE, TINY_PROFILE = TRUE, MEM_PROFILE = TRUE
cp GNUmakefile GNUmakefile.build3d-memprof                  # untouched copy of the current settings
sed -i -e 's|^AMREX_INSTALL_DIR = .*|AMREX_INSTALL_DIR = /data/mahesh/softwares/amrex-26.04/build3d-memprof-omp|' \
       -e 's|^USE_OMP = .*|USE_OMP = TRUE|' GNUmakefile
grep -n "AMREX_INSTALL_DIR\|USE_OMP\|PROFILE" GNUmakefile   # expect: .../build3d-memprof-omp, USE_OMP = TRUE, the two profilers as before
make -j 16 && make install
grep -c AMREX_USE_OMP build3d-memprof-omp/include/AMReX_Config.H   # expect 2 or more; 0 means OpenMP is off
grep -c fopenmp build3d-memprof-omp/lib/pkgconfig/amrex.pc          # expect 1 or more
```

- **If the first `grep` shows other settings,** send me its output before building.
- **The objects of the OpenMP build go to their own folder** (`tmp_build_dir/o/...OMP...`), so `build3d-memprof` is not touched.
- **hypre stays as it is for now:** without OpenMP, called by one thread per rank. Its OpenMP build is step 5.
- **On the cluster** the same, from the AMReX 24.11 source folder, with `build3d-tp-mem` → `build3d-tp-mem-omp`. Not needed before the cluster runs.

To build the solver against it, point the `AMREX` line of your `build-local.sh` at `build3d-memprof-omp`. Until step 1 is confirmed, keep a copy of the old line to switch back.

## 6. Running with threads

- **`OMP_NUM_THREADS`** sets the threads per rank. `run_test.sh` forces 1 today; step 1 changes that.
- **Core binding matters more than usual.** OpenMPI binds a run of 1 or 2 ranks to one core by default, so all its threads would share that core. With threads, each rank needs as many cores as threads: `mpirun --map-by ppr:R:socket:pe=T --bind-to core` for R ranks per socket with T threads each, and `OMP_PLACES=cores OMP_PROC_BIND=close`. The test script will set this.
- **Hyperthreads:** the CPU nodes have 96 hardware threads on 48 cores. Whether the second thread per core helps is measured in step 4, as it was for your MPI runs.
