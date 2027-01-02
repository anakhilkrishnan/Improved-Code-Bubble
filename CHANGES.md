# Change record

Every change made in this optimization effort gets an entry here, in the order the patches are applied. The list of what is planned and what is done lives in `PROGRESS.md`. The optimizations that were already in the code when the effort started are described in `docs/baseline-optimizations.md`.

Each entry gives:
- **Patch:** the patch file, to apply with `git am` (up to 0028); since 0029, **Commit:** the commit on `main`, by its first line;
- **Item:** the matching item in `PROGRESS.md`;
- **Files:** what changed;
- **What and why:** in plain words;
- **Effect on results:** "none" (no solver code touched), "bitwise identical" (solver code changed, results must match the baseline byte for byte), or anything weaker, with the reason;
- **Checked by:** how the entry was verified, and by whom.

## Baseline

- **Commit:** `384edbf`, on top of `e3a4742` "Baseline snapshot" (bundle of 2026-12-09).
- **Contents:** the incFSI solver after an earlier optimization pass. That pass's features are on by default and are part of the reference; see `docs/baseline-optimizations.md`.
- **Build:** GCC 8.3.0 and OpenMPI 4.0.5 (modules `gnu8/8.3.0`, `openmpi/4.0.5`), with `-O3 -std=c++17 -g -Wall` and no `-march`. AMReX 24.11 (3D, MPI, no OpenMP, no CUDA, built with `./configure`), hypre 2.32.0, Eigen, Algoim, Boost 1.79.

### Environment changes (outside the repository)

| date | change | why |
|---|---|---|
| 2026-12-09 | Second AMReX 24.11 install at `/scratch/mecpra/softwares/amrex/24.11/build3d-tp`. Same `./configure` settings as `build3d`, except `TINY_PROFILE = TRUE` and the install folder. | TinyProfiler is compiled into the AMReX library. From now on this is the single reference build for every baseline and patched run, because a different AMReX build can change the last bits of results by itself. |

## 0001: Add Bubble-Drop regression and profiling test cases (2026-12-09)

- **Patch:** `0001-Add-Bubble-Drop-regression-and-profiling-test-cases.patch`
- **Item:** Setup, "Regression and profiling test cases"
- **Files:** new `Exec/Bubble-Drop/tests/` with `inputs.drop-small`, `inputs.drop-medium`, `run_test.sh`, `compare_runs.sh`, `README.md`; `.gitignore` gets `Exec/*/runs/`.
- **What and why:**
  - **Two cases derived from the production inputs `Exec/Bubble-Drop/inputs`.** Physics, solver, level-set and AMR settings are unchanged. Only these differ:

    | setting | production | `drop-small` | `drop-medium` | reason |
    |---|---|---|---|---|
    | `amr.n_cell` | 512³ | 64³ | 128³ | short runs; powers of two keep cell offsets exact |
    | `MaxIter` | -1 | 8 | 12 | regrids at steps 4, 8 (and 12) are included |
    | `PlotInt`, `ChkInt` | 1000, 100 | 8 | 12 | write the plotfile and checkpoint inside the loop at the last step; the end-of-run fallback reads `last_plt`/`last_chk`, which are never initialized |
    | `PlotInt_I` | 200 | 100000 | 100000 | no separate interface files |
    | `fab.format` | `NATIVE_32` | `NATIVE` | `NATIVE` | double-precision plotfiles, so `fcompare` is meaningful |
    | `lb.memory_order` | (default 1) | 0 | 0 | the same box-to-rank layout on every run |
    | `tiny_profiler.output_file` | — | `profile.txt` | `profile.txt` | profile in a file of its own |

  - **`run_test.sh <inputs> <nprocs> <name>`** runs one case in `runs/<name>/`: it copies the inputs, writes `run_info.txt` (date, host, ranks, commit, count of locally changed files, wall time), sets `OMP_NUM_THREADS=1`, and refuses to overwrite an existing run.
  - **`compare_runs.sh <runA> <runB>`** compares the two checkpoints (`InputR` at step 5, `Input` at the last step) byte for byte, then `Data.dat`, and optionally runs `fcompare` on the plotfiles. Checkpoints are always written in double precision (`incFSI_io.cpp:832`), so identical files mean identical state. Exit code 0 = identical, 1 = different, 2 = missing.
- **Effect on results:** none (no solver code touched).
- **Checked by:** Claude. The patch applies to the bundle; the scripts were tested with a stand-in solver for the identical, different and existing-folder cases. The real runs are pending (`PROGRESS.md`, Setup).

## 0002: tests/README: build the profiling AMReX with ./configure, not CMake (2026-12-09)

- **Patch:** `0002-tests-README-build-profiling-AMReX-with-configure.patch`
- **Item:** Setup, "Profiling AMReX build"
- **Files:** `Exec/Bubble-Drop/tests/README.md`
- **What and why:** 0001 described a CMake build, which was wrong for this setup. `build3d` was built with AMReX's own `./configure`, `make`, `make install` route: its `lib/pkgconfig/amrex.pc` is written only by that route, and the solver's `GNUmakefile` reads its compile and link flags from that file. The README now says to copy the `GNUmakefile` that `./configure` left in the AMReX source folder, set `AMREX_INSTALL_DIR` and `TINY_PROFILE = TRUE`, then run `make` and `make install`. It also explains how to build `fcompare` (`Tools/Plotfile`, `programs=fcompare`) and why the solver's makefile needs no edits.
- **Effect on results:** none.
- **Checked by:** Claude. The two-line edit and the separate object folder (`tmp_build_dir/o/3d.gnu.TPROF...`) were tested on a copy of AMReX 24.11. The user then built `build3d-tp` and confirmed that its `AMReX_Config.H` defines `AMREX_TINY_PROFILING`.

## 0003: tests: SLURM job script for the cluster runs (2026-12-09)

- **Patch:** `0003-tests-SLURM-job-script-for-the-cluster-runs.patch`
- **Item:** Setup, "Regression and profiling test cases"
- **Files:** new `Exec/Bubble-Drop/tests/slurm_test.sh`; `run_test.sh`, `README.md`, `.gitignore`.
- **What and why:**
  - **`slurm_test.sh <inputs> [tag]`** is a batch script with the same modules and environment as the cluster's debug job script (`OMPI_MCA_btl_openib_*`, `ulimit -s unlimited`, `OMP_NUM_THREADS=1`). It runs one case twice through `run_test.sh` with `mpiexec -n $SLURM_NTASKS` and compares the pair, saving the result as `runs/<name>-compare.txt`. Run names follow the case and rank count (`medium-np64-a`, `-b`), with an optional tag. Both runs share one allocation, so they run on the same nodes.
  - **`run_test.sh`** also records the launch command, the CPU model, and the SLURM job, partition and nodes in `run_info.txt`.
  - **`.gitignore`** now skips build outputs (`Src/obj/`, `Exec/*/obj/`, `Exec/*/run.exe`) and SLURM logs (`Exec/*/job.*`), so "local changes" in `run_info.txt` counts only source edits.
  - **The README** describes the cluster job and adds a note: compare runs from the same kind of machine, because the same executable can round some math library functions differently on another CPU model. It also corrects the profiler check: `grep -c AMREX_TINY_PROFILING` prints 2, not 1, because `AMReX_Config.H` writes each setting as `#ifndef` / `#define` / `#endif`.
- **Effect on results:** none.
- **Checked by:** Claude, with a stand-in solver, `mpiexec` and SLURM environment: the default and tagged names, the refusal to overwrite with the compare skipped, a different result, and the usage message. Patches 0001 to 0003 apply in order to a fresh clone of the bundle.

## 0004: tests: cluster job defaults to 2 nodes / 96 ranks (2026-12-09)

- **Patch:** in `0004-0005-cluster-defaults-and-change-records.patch` (holds two commits, 0004 and 0005)
- **Item:** Setup, "Regression and profiling test cases"
- **Files:** `Exec/Bubble-Drop/tests/slurm_test.sh`, `Exec/Bubble-Drop/tests/README.md`
- **What and why:** The cluster's debug partition requires at least 2 nodes and 96 CPUs. The `#SBATCH` defaults are now `--nodes=2 --ntasks=96`, so the run names become `medium-np96-a` and `-b`. The examples point other rank counts to other partitions.
- **Effect on results:** none.
- **Checked by:** Claude (`bash -n`, usage output).

## 0005: Change records and notes on the existing optimizations (2026-12-09)

- **Patch:** in `0004-0005-cluster-defaults-and-change-records.patch`
- **Item:** Setup, "Record of the optimizations already in the baseline"
- **Files:** new `CHANGES.md` (this file), `PROGRESS.md`, `docs/baseline-optimizations.md`.
- **What and why:**
  - **`CHANGES.md`** is the record of every change: this file.
  - **`PROGRESS.md`** is the list of items to tackle, ticked and struck through as they are done. It starts from the Round 0 study (top 15 avenues), the Round 0.5 conventions, the possible bugs found so far, and setup and documentation tasks.
  - **`docs/baseline-optimizations.md`** describes, from the code, what the earlier optimization pass does. The README lists five inputs for that pass: AMG hierarchy reuse, the cut-cell fit cache, `lb.memory_order` and `lb.verbose`. The note covers each of them with its mechanism, code locations and effect on results. It also covers the roughly 20 other inputs of the same pass that the README does not list, and the places where the README and the code disagree.
- **Effect on results:** none.
- **Checked by:** Claude. Every statement in the note was read from the code at `384edbf`; the round-off figures are quoted from code comments, not measured again.

## 0006: Compare checkpoints by data; record the baseline profiles (2026-12-09)

- **Patch:** `0006-tests-compare-checkpoints-by-data-record-baseline-profiles.patch`
- **Item:** Setup, "Compare by data, not by file bytes" and "Review the baseline profiles"
- **Files:** new `Exec/Bubble-Drop/tests/chk_diff.py` and `docs/baseline-profiles.md`; `Exec/Bubble-Drop/tests/compare_runs.sh`, `Exec/Bubble-Drop/tests/README.md`, `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **Results of the first baseline runs.** `drop-small` at np = 1: both checkpoints identical, `Data.dat` different. `drop-medium` at np = 96: all fields identical except the level-0 level-set files of both interfaces, and `Data.dat` identical. The byte comparison of 0001 cannot tell whether those level-set files hold different data. With `N_out_files = 4`, 24 ranks share each data file and write in the order they become ready, so the files can differ while every value is the same.
  - **`chk_diff.py <checkpoint A> <checkpoint B>`** reads every MultiFab of two checkpoints, matches FABs by their index in the header (not their position in the file), and compares the values bit for bit. It reports valid cells and ghost cells separately, and ghost cells inside and outside the domain. Exit code 0 = identical data, 1 = valid cells differ, 3 = only ghost cells differ. It needs Python 3 and numpy.
  - **`compare_runs.sh`** calls `chk_diff.py` whenever checkpoint files differ, and falls back to the byte comparison without numpy. When `Data.dat` differs it lists the columns that differ. The old message claimed `Data.dat` has 7 significant digits; it has 17 (`precision(16)`, scientific). New exit code 3 = valid data identical, but ghost cells or `Data.dat` differ.
  - **`docs/baseline-profiles.md`** records the profiles. The first pass of the fits after each interface move is 70 % of the single-rank run (outer layers 49.6 %, cut cells 17 %, pressure 3.2 %). At np = 96, the spherical-harmonic modal analysis keeps one rank busy for about 100 s while 95 ranks wait, about a third of the wall time. Round 1 is reordered accordingly in `PROGRESS.md`.
- **Effect on results:** none (test tools and records only).
- **Checked by:** Claude. `chk_diff.py` was tested against checkpoints written by AMReX 24.11's `VisMF` (built here without MPI), cell-centred and face-centred, in four cases: identical, one ghost cell changed, one valid value changed by one unit in the last place, and FABs reordered in the data file. `compare_runs.sh` was tested on the same files with and without numpy. The profile figures were read from the `profile.txt` and `log` files of the four runs.

(An earlier patch 0007, which moved library paths into an untracked `GNUmakefile.local`, was sent and withdrawn on 2026-12-09 before it was applied. The library paths are instead set for each build and `GNUmakefile` is restored afterwards. Its other parts are in the entry below.)

## 0007: Profiler regions for the end-of-step work; counting mode for outer-layer stencil patterns (2026-12-09)

- **Patch:** `0007-profiler-regions-and-outer-fit-pattern-counting.patch`
- **Item:** R1-1 (first step: measurement), R1-10 (profiler region only), records of the baseline results
- **Files:** `Src/incFSI/incFSI.cpp`, `Src/incFSI/incFSI.H`, `Src/incFSI/incFSI_interface.cpp`, `Src/ghostValueComputation/ghostVelocity.H`, `Src/ghostValueComputation/ghostVelocity.cpp`, `Exec/Bubble-Drop/tests/run_test.sh`, `PROGRESS.md`, `docs/baseline-profiles.md`, `CHANGES.md`.
- **What and why:**
  - **Profiler regions** `incFSI::SpHModalAnalysis()`, `incFSI::ErrorFile()` and `incFSI::Program()_step_time_reduce` (around the per-step `ReduceRealMax` of the step timer, where rank 0 waits for the slowest rank). Until now this time appeared as unexplained exclusive time of `incFSI::Program()`, and the other ranks' waiting showed up under unrelated region names.
  - **Counting mode `ghost.outer_fit_pattern_stats = 1`** (default 0), the first step of R1-1. The fit matrix of an outer-layer cell depends only on which neighbours in its stencil box it uses: the offsets and the weights are functions of the offsets, which are exact integers on these grids. When the outer-fit cache starts a new geometry, `incFSI::OuterFitPatternStats` builds each layer cell's pattern from the masks. It writes one line to `log`: cells, cells whose pattern this rank has seen in earlier geometries, distinct patterns, new patterns, and dictionary size (sums over ranks). It reads masks only. Cost when on: about 1–2 s per geometry at 48³.
  - **`ghostVelocity::inOuterLayerStencil(layer, pmask value)`** holds the stencil rule of `setOuterLayerData` (layer 0: pmask 1–20; layer L > 0: pmask 1–(99 + L)). `setOuterLayerData` and the counting mode both use it, so they cannot drift apart. The conditions and the order of the stencil cells are unchanged.
  - **`run_test.sh`** also records the executable's MD5 checksum (`exe md5`) and the compiler named in its `.comment` section (`built by`). With the library paths set only for the build, the checksum is what ties a run to its build.
  - **Records of the baseline results.** Both baselines are bitwise repeatable in their solution data. The np = 96 level-set files differed only in the order of the FABs, and `Data.dat` of the np = 1 pair differs only in the ErrorCheck columns of the first row (bug B9).
- **Effect on results:** bitwise identical (no arithmetic changed; the counting mode reads masks only).
- **Checked by:** Claude, with a local build (GCC 13.3, OpenMPI 4.1.6, AMReX 24.11 with TinyProfiler, hypre 2.32.0, Eigen 3.4.0, Boost 1.83, Algoim). Both the baseline (`0006`) and this patch compile. `drop-small` needs more memory than the 6.3 GB available here, so a 48³ variant was run (blocking factor 16, 2 steps, np = 1) three times: baseline, this patch, and this patch with counting on. Both checkpoints were byte-identical in all three runs. `Data.dat` differed only in the ErrorCheck columns of the first row (B9). Counts at 48³: 125,056 outer-layer cells per geometry with 28,040 distinct patterns; geometries 2–4 brought no new pattern, geometry 5 brought 520. The reference check is your `drop-small` runs (np = 1 and 8) and `drop-medium` (np = 96) against the baselines.

## 0008: ErrorCheck values start at zero (B9); option A for np = 1; design note for R1-1 (2026-12-10)

- **Patch:** `0008-B9-zero-start-option-A-inputs-R1-1-design-note.patch`
- **Item:** bug B9; R1-1 (decision and design); Setup (np = 8 baseline recorded)
- **Files:** `Src/incFSI/incFSI.H`, `Exec/Bubble-Drop/tests/inputs.drop-small`, new `docs/r1-1-outer-fit-pattern-reuse.md`, `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **B9.** The ErrorCheck values written to `Data.dat` (columns 36–46: `PB`, `R_i`, `R_o` and the max and L2 errors of P, U, V, W) are now initialized to zero where they are declared. `Data.dat` is written before `ErrorFile` computes them, so the first row printed uninitialized memory, which differed from run to run. It now prints zeros. Every later row still shows the previous step's values, as you chose. `ErrorFile` assigns these members before it reads them, so nothing else changes.
  - **Option A for np = 1.** `tests/inputs.drop-small` sets `ghost.outer_fit_distribute = 1`. With one rank, the first pass after each interface move then applies the outer-fit weights, as runs with more than one rank already do by default. This lets R1-1's pattern reuse be bitwise identical at np = 1 too. The setting has no effect at np > 1. The np = 1 results change at round-off level, so np = 1 needs a new baseline pair, made with this patch.
  - **`docs/r1-1-outer-fit-pattern-reuse.md`** explains what the outer-layer fits are, what today's cache stores and recomputes, what options A and B would store and recompute, why reuse by pattern is bitwise, and what is still open for the implementation.
  - **np = 8 baseline recorded:** 177 s per run; data identical; `Data.dat` differed only in the B9 columns.
- **Effect on results:** the solution is unchanged at any rank count with the same inputs. `Data.dat` changes in columns 36–46 of the first row (zeros instead of uninitialized memory). At np = 1, the new input changes results at round-off level, by design.
- **Checked by:** Claude, local 48³ variant (blocking factor 16), 2 steps, np = 1.
  - **This patch against 0007, default inputs:** checkpoints byte-identical; `Data.dat` differs only in the first row, columns 36–46, which now hold zeros.
  - **Option A, two runs:** checkpoints and `Data.dat` fully identical (with B9 fixed, `compare_runs.sh` now exits with 0).
  - **Option A against the default, last checkpoint:** largest difference 4.4e-16 in absolute terms (about 1e-12 relative for velocities near 1e-4), as expected from round-off.
  - **Per-step time:** option A 41 s against 47 s for the default first pass, in the same session here. Timing on this machine varies by about 10 % between sessions.

## 0009: R1-1, reuse of outer-layer fits by stencil pattern (2026-12-10)

- **Patch:** `0009-R1-1-outer-fit-pattern-reuse.patch`
- **Item:** R1-1
- **Files:** `Src/incFSI/incFSI.H`, `Src/incFSI/incFSI_interface.cpp`, `Src/ghostValueComputation/ghostVelocity.H`, `Src/ghostValueComputation/ghostVelocity.cpp`, `Exec/Bubble-Drop/tests/run_test.sh`, `docs/r1-1-outer-fit-pattern-reuse.md`, `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **New input `ghost.outer_fit_patterns`** (default 1). On every level where the stencil offsets are exact integers (`incFSI::outerFitOffsetsExact`: dx a power of two, prob_lo a multiple of dx/2), the outer-layer fits are reused by stencil pattern.
    - When the A4 cache starts a new geometry, `incFSI::assignOuterFitPatterns` builds each layer cell's pattern from the masks and looks it up in a per-rank dictionary, kept for the whole run.
    - A new pattern gets its 9N weights computed once, by the same code and on the same input a helper rank of `distributeOuterFitWeights` uses.
    - Every pass, the first included, applies the weights with `ghostVelocity::applyCachedFitOffsets`: the same products in the same order as `applyCachedFit` and the remote evaluation.
    - The distribution and the remote evaluation of the outer fits are skipped when patterns are on.
    - `ghost.outer_fit_patterns = 0`, or a grid whose offsets are not exact, takes the old path unchanged.
  - **The counting mode** also reports the fits computed by the new path and its dictionary size.
  - **`run_test.sh`** records the machine's load average at the start and end of each run. The np = 1 timing changed between baseline and re-check (877 s against 469 s, identical results), so this shows whether a run had the machine to itself.
- **Effect on results:**
  - **np > 1:** bitwise identical. The weights come from the same computation on the same numbers, and they are applied with the same arithmetic.
  - **np = 1 with the option A inputs** (`ghost.outer_fit_distribute = 1`, in `tests/inputs.drop-small`): bitwise identical.
  - **np = 1 with the default inputs:** the first pass after each interface move now uses the weights, as option A does. That is the round-off change agreed in option A.
- **Checked by:** Claude, local build, 32³ variant (dx = 1/2 and 1/4, offsets exact), 4 steps with a regrid at step 4, against the 0008 binary.
  - **np = 1, option A inputs:** checkpoints and `Data.dat` identical; per step 22.4 s → 10.3 s; total 101 s → 49 s; peak memory 2.56 GB → 2.07 GB.
  - **np = 2, default inputs:** identical; per step 12.8 s → 6.1 s.
  - **Fallback:** at 48³, where the offsets are not exact, the new binary keeps the old path and gives results identical to 0008.
  - **The counting mode** on or off gives identical results. At 32³ there are 20,780 fits over 9 geometries, against 488,000 without the dictionary.
- **Checked by you** (Threadripper, 2026-12-11):
  - **np = 1** (`small-np1-p0009`) against `small-np1-A-a`: both checkpoints and `Data.dat` identical byte for byte.
  - **np = 8** (`small-np8-p0009`) against `post0708np8_temp`: data identical in both checkpoints (the FABs were written in a different order), `Data.dat` identical.
  - **Time:** np = 1 496 s; np = 8 113.8 s, against 177 s for the np = 8 baseline. The outer-layer first pass fell from 435 s to 10.3 s at np = 1. See section 6 of `docs/r1-1-outer-fit-pattern-reuse.md`, including why the np = 1 total is not comparable with the 515 s option A run.
  - **np = 96** (cluster, 2026-12-13, with 0014 and `ghost.cut_fit_cache=1`, which covers 0009–0014): identical to `medium-np96-a`, `Data.dat` included.

## 0010: Record the checks and profiles of 0009 (2026-12-11)

- **Patch:** `0010-record-0009-checks-and-profiles.patch`
- **Item:** R1-1 (records only)
- **Files:** `docs/r1-1-outer-fit-pattern-reuse.md`, `PROGRESS.md`, `CHANGES.md`.
- **What and why:** your np = 1 and np = 8 checks of 0009 and the two profiles, written into the R1-1 design note (new section 6) and the 0009 entry above. `PROGRESS.md` gets the new shares for R1-3 and R1-10, an open item for the two timing states seen on the Threadripper, and the proposed memory log.
- **Effect on results:** none (no solver code touched).
- **Checked by:** Claude, `git am` on a fresh clone.

## 0011: Memory report per step with AMReX's memory profiler (2026-12-11)

- **Patch:** `0011-memory-report-per-step.patch`
- **Item:** memory log (your choice, 2026-12-11: AMReX's own memory profiler, min and max over the ranks; detailed per-rank profiling later)
- **Files:** `Src/incFSI/incFSI.cpp`, `Exec/Bubble-Drop/tests/memlog_to_csv.py` (new), `Exec/Bubble-Drop/tests/README.md`, `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **AMReX built with `MEM_PROFILE = TRUE`** (a library setting, like `TINY_PROFILE`; it defines `AMREX_MEM_PROFILING` in `AMReX_Config.H`) has a memory profiler, `amrex::MemProfiler`. On its own, AMReX calls its report only once, at the end of the run.
  - **`incFSI::Program()`** now calls the report after the initialisation and then every `prof.mem_report_int` steps (default 1; 0 switches it off), after the step timer so the step time does not include it. Each report appends a table to `memlog` in the run folder: the memory AMReX tracks, by category (now and high-water mark), the process memory from `/proc` (`VmRSS`, `VmHWM`, `VmSize`, `VmPeak`) and the node's memory, each as `min ... max` over the ranks. The call has its own profiler region, `incFSI::memReport()`.
  - **With an AMReX built without `MEM_PROFILE`** the new code does nothing; if `prof.mem_report_int` is set it prints one line saying the input is ignored.
  - **`tests/memlog_to_csv.py`** turns `memlog` into a CSV, one row per report, values in MiB.
  - **`tests/README.md`**, new section 1b: how to build the third AMReX install `build3d-tpmp` (the `build3d-tp` settings plus one line), rebuild the solver against it, and read the log.
- **Effect on results:** bitwise identical; no arithmetic is touched, with either AMReX build.
- **Checked by:** Claude, local build. AMReX 24.11 rebuilt with the same settings as the local profiling build plus `MEM_PROFILE = TRUE`; solver built against it.
  - **32³ variant, 4 steps with a regrid, np = 1 (option A inputs) and np = 2:** checkpoints and `Data.dat` identical to the 0009 runs. The same check with the normal profiling build: identical.
  - **The log** has 6 reports (initialisation, 4 steps, final), and `memlog_to_csv.py` reads them all. The reports cost 0.35 s in total at np = 2.
  - **First readings at 32³, np = 1:** `VmRSS` 1,803 MiB after the initialisation and 2,018 MiB from step 2 on, flat afterwards; AMReX's `Fab` memory is 289 MiB of it. At np = 2: 1,031 MiB per rank, `Fab` 144 MiB, both ranks equal. So most of the memory is outside AMReX's arrays, in the fit caches and the libraries.

## 0012: R1-3 part a, cut-cell fits without overheads (2026-12-11)

- **Patch:** `0012-R1-3a-cut-cell-fits.patch`
- **Item:** R1-3 (part a; part b waits for your decision, see the design note)
- **Files:** `Src/Header/ProfileCells.H` (new), `Src/ghostValueComputation/ghostVelocity.H`, `ghostVelocity.cpp`, `ghostPressure.cpp`, `constraintLeastSquares.H`, `constraintLeastSquares.cpp`, `leastSquares.cpp`, `lsqReduce.H`, `docs/r1-3-cut-cell-fits.md` (new), `Exec/Bubble-Drop/tests/README.md`, `PROGRESS.md`, `CHANGES.md`.
- **What and why:** the first pass of the cut-cell fits after each interface move was the largest item after R1-1 (36 % of the single-rank run, 37 % at np = 8). Design note: `docs/r1-3-cut-cell-fits.md`.
  - **Profiler regions inside the per-cell functions are off by default.** They now use `INCFSI_CELL_PROFILE` (`Src/Header/ProfileCells.H`), empty unless `INCFSI_PROFILE_CELLS` is 1. Each region cost about 1 µs per call and ran about 20 million times in your np = 1 run: about 8 % of the run. The regions around whole passes stay. Your profiles will no longer list `shearFree_Vel_Third_Order`, `factor`, `coeffWeightsAll`, `setInterfaceData` and the other per-cell rows unless you build with the setting.
  - **Row weights:** with the constant `exp_ = 0` the weight `1 / pow(d² + 1, exp_)` is exactly 1; it is now set to 1 without the square root and the `pow` call (velocity and pressure fits).
  - **u/v reduction** (`lsqReduce.H`): the cut-cell velocity fit skips the structure check (its assembly guarantees the structure; debug builds still check), and V is factored directly into the caller's QR object instead of being copied afterwards.
  - **Velocity cache weights:** new `constraintLeastSquares::coeffWeights`, the arithmetic of `coeffWeightsAll` without the unused constraint part and without copying the result out; Q_V is applied to the u and v blocks in place in the stored weights.
  - **Pressure cache weights:** one copy instead of two.
  - **`tests/README.md`:** a note on the analysis build with per-cell regions; corrected the reason given in section 1b for `make deepclean` after switching AMReX installs.
- **Effect on results:** bitwise identical. Same operations on the same numbers in the same order; only profiler regions, copies, an unused result and a check are dropped. The argument holds for builds without `-march` (SSE2), like yours; the design note gives the details.
- **Checked by:** Claude, local build, against the 0011 build:
  - **32³, 4 steps with a regrid:** np = 1 (option A inputs) and np = 2 (default inputs): checkpoints and `Data.dat` identical. Times, back to back: np = 1 42.7 s → 38.0 s; np = 2 26.7 s → 23.8 s (both −11 %). Cut-cell velocity fits at np = 1 −17 %, pressure fits −35 %.
  - **32³, 2 steps with `ghost.cut_fit_cache = 0`** (the path without the cache): identical.
  - **48³, 2 steps, np = 1, option A inputs:** identical to the 0009 run.
- **Checked by you** (Threadripper, 2026-12-11, together with 0013): np = 1 and np = 8 identical to `small-np1-p0009` and `small-np8-p0009`. At np = 8, 67.5 s → 65.3 s against the 0011 run; cut-cell pressure fits −23 %. See section 8 of `docs/r1-3-cut-cell-fits.md`.

## 0013: R1-1c, limit on the outer-fit pattern dictionary; memory findings (2026-12-11)

- **Patch:** `0013-R1-1c-pattern-dictionary-limit.patch`
- **Item:** R1-1c (new, found with the memory log of 0011)
- **Files:** `Src/incFSI/incFSI.H`, `Src/incFSI/incFSI_interface.cpp`, `docs/r1-1-outer-fit-pattern-reuse.md` (section 7), `docs/r1-3-cut-cell-fits.md` (section 5), `docs/memory-profiles.md` (new), `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **The R1-1 dictionary grew without limit.** In a 60-step local run it went from 20,724 to 53,804 patterns (each geometry uses about 21,000), and `VmRSS` from 2,012 to 2,524 MB. The interface keeps producing new patterns as it crosses the grid, in jumps of thousands.
  - **New input `ghost.outer_fit_pattern_keep`** (default 8): a pattern not used in the latest 8 assignments (one per interface move and level) is dropped; it is computed again if it returns. 0 keeps every pattern, as before.
  - **The counting mode** also reports the number of patterns dropped.
  - **Memory findings** written up in `docs/memory-profiles.md`: your np = 8 log (about 0.9 GB per rank, only 181 MB of it AMReX's arrays), and a local measurement showing that the cut-cell weight cache holds more than half of the process memory (2,032 MB with it, 893 MB without it, at the same speed). Added to the R1-3 part b decision.
- **Effect on results:** bitwise identical: a dropped pattern's weights are recomputed by the same code from the same numbers.
- **Checked by:** Claude, local build, 32³:
  - **4 steps:** np = 1 (option A inputs) and np = 2 (default inputs) identical to the 0011 runs.
  - **60 steps, np = 1, option A inputs:** with the default limit and with `ghost.outer_fit_pattern_keep = 1`, identical to the 0011 run without a limit. Dictionary at the end: 21,980 (largest 40,500) against 53,804. Extra fits: about 20,000, about 2 s over the 60 steps. `VmRSS` after 60 steps: 2,318 MB against 2,524 MB.
- **Checked by you** (Threadripper, 2026-12-11, together with 0012): np = 1 and np = 8 identical to the 0009 runs.

## 0014: R1-3 part b, factorization cache for the cut-cell fits (2026-12-11)

- **Patch:** `0014-R1-3b-cut-cell-factor-cache.patch`
- **Item:** R1-3 part b (your decision, 2026-12-11)
- **Files:** `Src/ghostValueComputation/cutFitFactors.H` (new), `constraintLeastSquares.H`, `constraintLeastSquares.cpp`, `ghostVelocity.H`, `ghostVelocity.cpp`, `ghostPressure.H`, `ghostPressure.cpp`, `Src/Interface/InterceptData.H`, `Src/incFSI/incFSI.H`, `Src/incFSI/incFSI_interface.cpp`, `Exec/Bubble-Drop/tests/run_test.sh`, `slurm_test.sh`, `tests/README.md`, `README.md`, `docs/r1-3-cut-cell-fits.md` (section 7), `docs/memory-profiles.md`, `docs/baseline-optimizations.md`, `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **`ghost.cut_fit_cache` has a new setting 2, now the default:** the first pass after an interface move keeps the factorizations of the velocity and pressure fits of every cut cell; later passes repeat only the solve with them. Setting 1 (the weights, the old default) and 0 (no cache) are unchanged.
  - **At np > 1** helper ranks keep the factors and solve each pass's right-hand side (the existing distribution and remote evaluation, with factors in place of weights).
  - **`run_test.sh` and `slurm_test.sh`** accept extra `name=value` settings for a run (appended to its inputs copy); `RUNS=1` makes `slurm_test.sh` run once.
- **Effect on results:** **changes results at round-off level against the old default** (setting 1), as agreed: they are now bitwise identical to `ghost.cut_fit_cache = 0`. `ghost.cut_fit_cache = 1` reproduces the old default bit for bit. **Runs from 0014 on are the new baselines.**
- **Checked by:** Claude, local build, against the 0013 build:
  - **Setting 2 against 0013 with `ghost.cut_fit_cache = 0`:** identical at 32³ np = 1 (option A inputs) and np = 2 (default inputs, distributed and remote), and at 48³ np = 1.
  - **Setting 0 against 0013 setting 0** (np = 1), and **setting 1 against 0013's default** (np = 1 and 2): identical.
  - **Setting 2 against setting 1:** different at round-off (pressure 4.4e-16), as expected.
  - **Time, 32³, 4 steps, back to back:** np = 1 38.6 s → 31.6 s (−18 %; cut-cell velocity fits −42 %); np = 2 22.9 s → 21.3 s (−7 %).
  - **Memory, 32³, 2 steps, np = 1:** 2,032 MB → 1,652 MB (setting 0: 893 MB).
- **Checked by you** (Threadripper, 2026-12-13), at np = 1 and np = 8:
  - **Default against `ghost.cut_fit_cache=0`** (`p0014` against `p0014-c0`): identical.
  - **`ghost.cut_fit_cache=1` against 0013** (`p0014-c1` against `p0013`): identical.
  - **Time:** np = 1 230.3 s → 193.0 s (−16 %); np = 8 65.25 s → 58.76 s (−10 %).
  - **Memory after step 8:** np = 1 6,651 → 5,373 MB; np = 8 920–938 → 709–771 MB per rank.
  - **np = 96** (cluster, 2026-12-13): default against `ghost.cut_fit_cache=0` identical; `ghost.cut_fit_cache=1` against the baseline `medium-np96-a` identical. Run 232.6 s (setting 1) → 221.6 s (setting 2); 276 s for the baseline.
  - **Details:** section 8 of `docs/r1-3-cut-cell-fits.md`.

## 0015: Record the checks and profiles of 0012–0014; results so far (2026-12-13)

- **Patch:** `0015-record-0012-0014-checks-and-results.patch`
- **Item:** R1-3 (records only)
- **Files:** `docs/round1-results.md` (new), `docs/r1-3-cut-cell-fits.md` (section 8), `docs/memory-profiles.md` (section 3), `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **Your checks of 0012–0014** at np = 1 and 8, your profiles and your memory logs, written into the R1-3 design note (new section 8), the memory note (new section 3) and the entries above.
  - **The open np = 8 question of 0014 is answered:** the solves with the kept factors cost less than the weighted sums they replace. At 8 ranks the weighted sums were limited by memory bandwidth.
  - **New page `docs/round1-results.md`:** what Round 1 has gained so far against the start, for time and memory, at np = 1 and 8. It also says how runs from different days on the shared Threadripper are compared (a yardstick of regions no patch has touched), and where the time goes now. Records patches will keep it up to date.
  - **A same-sitting comparison on Claude's machine** (32³, 4 steps, np = 1, each build twice, alternating): the 0008 build (the baseline's arithmetic) 101.8 / 100.3 s and 2,559 MB peak; 0014 37.6 / 35.9 s and 1,714 MB. The repeat runs of each build were identical. The two builds differ at round-off, up to 8e-15 in the velocities, from the 0014 decision.
- **Effect on results:** none (no solver code touched).
- **Checked by:** Claude, `git am` on a fresh clone.

## 0016: Record the np = 96 checks of 0014; R1-10 design note (2026-12-13)

- **Patch:** `0016-np96-records-R1-10-design-note.patch`
- **Item:** R1-3 and R1-1 (records), R1-10 (design note)
- **Files:** `docs/r1-10-modal-analysis.md` (new), `docs/figures/r1-10-*.png` (new, 4 figures), `docs/round1-results.md`, `docs/r1-3-cut-cell-fits.md` (section 8), `docs/memory-profiles.md` (section 4), `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **Your np = 96 checks of 0014 on the cluster** (`drop-medium`), both identical:
    - the default against `ghost.cut_fit_cache=0`;
    - `ghost.cut_fit_cache=1` against the baseline `medium-np96-a`, which covers 0009–0014.
  - **Your np = 96 profiles and memory logs** of the three settings are recorded in the R1-3 note, the memory note and the results page:
    - the run went from 276 s (baseline) to 221.6 s;
    - the interface fits went from 82 s to 29 s per rank;
    - setting 2 is the fastest of the three.
  - **R1-1 and R1-3 are closed.**
  - **R1-10 is taken up** (your decision, 2026-12-13). At np = 96 the modal analysis takes 133 s on one rank while the other 95 wait, 60 % of the wall time.
  - **New design note `docs/r1-10-modal-analysis.md`** (rewritten on 2026-12-14 at your request):
    - **Part 1, the analysis itself:** why it is there, what it computes, and how the serial version runs, step by step. With figures of the cut points, the mode shapes and the per-rank time at np = 96, and two flow diagrams.
    - **Part 2, cost:** filling the matrix with Boost's harmonics is 81 % of a call, the QR 18 %. The memory on the analysis rank is about 1.6 KB per cut point, whatever the number of nodes.
    - **Part 3, options and a proposal:** a distributed QR with the mean radius subtracted. Measured on the drop's real matrices against a long-double solve:
      - the 15 real modes print exactly as today at 1 to 9,600 blocks;
      - the small values become about 1,000 times more accurate than today's.
    - **Ready:** a bitwise-identical way to fill the matrix 6.5 times faster. A check program compared it with Boost on 220 million entries: no differences.
- **Effect on results:** none (no solver code touched).
- **Checked by:** Claude, `git am` on a fresh clone.

## 0017: R1-10, the modal analysis with a distributed least squares (2026-12-15)

- **Patch:** `0017-R1-10-distributed-modal-analysis.patch`
- **Item:** R1-10 (with R2-13)
- **Your decision (2026-12-15):**
  - the distributed QR with the mean radius subtracted, with the faster harmonics;
  - a switch back to the serial method;
  - `write_modes_i` up to the user (1 in the test inputs).
- **Files:**
  - `Src/incFSI/SphHarmonicRows.H`, `Src/incFSI/sphModalFit.H`, `Src/incFSI/sphModalFit.cpp` (new);
  - `Src/incFSI/incFSI_interface.cpp` (`SpHModalAnalysis`), `Src/incFSI/incFSI.H`, `Src/incFSI/incFSI.cpp`;
  - `Exec/Bubble-Drop/tests/sph_check.cc`, `Exec/Bubble-Drop/tests/build_sph_check.sh` (new), `Exec/Bubble-Drop/tests/compare_runs.sh`, `Exec/Bubble-Drop/tests/README.md`;
  - `.gitignore`, `README.md`, `docs/r1-10-modal-analysis.md` (status, section 3 heading, section 8 decision, new section 10), `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **The analysis was serial.** Each interface's points went to one rank, which built the whole matrix with Boost and solved it with a pivoted QR while the other ranks waited: 60 % of the wall time at np = 96.
  - **`sph_method = distributed` (new default):**
    - every rank builds the rows of its own points and subtracts the mean radius (the same value on every rank, added up in rank order);
    - it factors its rows, and the 101 × 101 triangles are combined pairwise in a binary tree up to the interface's rank (`sphTreeLeastSquares`), which solves and writes;
    - no rank holds more than its own rows, whatever the resolution.
  - **`sph_method = serial`:** the method before 0017.
  - **The edge case:** a fit that the distributed method cannot determine (fewer points than coefficients, or a pivot near zero) uses the serial method for that call.
  - **Both methods build the rows with `SphHarmonicRows`.** It gives the same numbers as `boost::math::spherical_harmonic`, bit for bit, about 6.5 times faster.
  - **`sph_dump_points = 1`** writes each call's points for the check program `tests/sph_check`. The program checks the rows against Boost and each line of the modes file against a long-double solve (`--serial`: against the serial method, character for character).
  - **`compare_runs.sh`** now also compares the modes files.
  - **New profiler regions:** `SpH_collect`, `SpH_rows`, `SpH_local_qr`, `SpH_tree`, `SpH_write`, `SpH_serial`.
- **Effect on results:**
  - **The flow** (checkpoints, `Data.dat`): none, bit for bit. The analysis feeds nothing back.
  - **The modes files with the default:** the real modes print as before. The small values change, and are about 1,000 times more accurate than before against a long-double solve.
  - **With `sph_method = serial`:** the modes files are identical to those before 0017, byte for byte.
- **Checked by Claude** (32³ variant, 4 steps with a regrid, against the 0014 build):
  - **np = 1 and np = 2:**
    - checkpoints and `Data.dat` identical with both methods;
    - with `serial` both modes files identical byte for byte;
    - with the default, `sph_check` passes on every call: errors 1e-19 to 9e-18 against the long-double solve (the serial method's up to 1.3e-14), and every real mode prints as the long-double solve does.
  - **`N_modes = 20` (400 coefficients), np = 2:** the bubble (144–312 points) fell back to the serial method, with its file identical to a serial run's. The drop passed the check.
  - **`drop-small`, 2 steps, np = 2:** the analysis per call took 1.68 s on one rank with 0014, 0.55 s with `serial`, and 0.24 s on each rank with the default.
  - **The patch series applies with `git am` on a fresh clone.**

## 0018: Record the checks of 0017; correct the reference of `sph_check`; test tools for the cluster's git and GCC (2026-12-15)

- **Patch:** `0018-R1-10-records-sph-check-reference-cluster-tools.patch`
- **Item:** R1-10 (records and check), Setup (cluster tools, Bubble-wall test cases), B10 (new)
- **Files:**
  - `Exec/Bubble-Drop/tests/sph_check.cc`, `Exec/Bubble-Drop/tests/run_test.sh`, `Exec/Bubble-Drop/tests/README.md`;
  - `docs/r1-10-modal-analysis.md` (status and correction; sections 7, 8 and 10; new Part 5, sections 11–13), `docs/figures/r1-10-coefficients.png` (redrawn);
  - `docs/round1-results.md`, `docs/memory-profiles.md` (section 5), `docs/bubble-wall.md` (new), `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **Your checks of 0017** (Threadripper `drop-small` np = 1 and 8, cluster `drop-medium` np = 96): the flow output is identical to the 0014 runs; with `sph_method = serial` the modes files are identical too. The run times: 193 → 178.9 s (np = 1), 58.8 → 41.9 s (np = 8), 221.6 → 90.6 s (np = 96); the modal analysis on its slowest rank: 17.1 → 3.2 s, 17.0 → 0.45 s, 132.8 → 1.3 s. At np = 96 the worst rank's peak memory dropped by 137 MB. Recorded in the R1-10 note (section 11), the results page and the memory page.
  - **`sph_check` failed at t = 0 for the drop, on both machines; the fault was the check's.** Its long-double reference solved the fit on the radii as they are (about 7), and its own rounding moved the small coefficients by up to 7e-18. At t = 0 the drop is a sphere up to the cut points' error, so the limit (1e-10 times the deviation from a sphere) was below that. The reference now subtracts the mean radius first and adds it back to c₀: the same fit, accurate to about 1e-26.
  - **The accuracy figures of the R1-10 note used the same reference.** Measured again: the distributed method's errors are 1e-23 to 4e-20, not about 1e-18 (10⁵ to 10⁶ times more accurate than the serial method, not 1,000 times). The serial method's figures and all conclusions stand. Sections 7, 8 and 10 and Figure 4 are corrected; section 12 explains.
  - **`sph_check` lists its folder with POSIX `opendir`/`readdir`** instead of `std::filesystem`, which GCC 8 (the cluster's 8.3) keeps in a separate library: the check failed to link there.
  - **`run_test.sh` no longer uses `git -C`,** which git 1.8.3 (the cluster's) lacks: the cluster's `run_info.txt` said `commit: unknown` and `local changes: 0 files`. Each git call now changes directory in a subshell, and writes "unknown" when git fails.
  - **The questions after 0017** are recorded in section 13 of the R1-10 note: why a fast spherical harmonic transform gains nothing at `N_modes = 10`; what interpolating to a few directions would do (measured: the t = 0 modes are the cut points' own error, and the real drop has as much shape beyond degree 9 as within it, so the degree 0–9 values depend on the method by a few to tens of per cent).
  - **B10 (new, not touched):** `dist_TOL = dx[0]` (a length) is compared with intercept fractions (in cells).
  - **`docs/bubble-wall.md`:** how Bubble-wall differs from Bubble-Drop, before its test cases and profiles.
  - **The R1-10 note no longer ends in an empty line** (the whitespace warning of `git am` on 0017).
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:**
  - **The failure, reproduced and fixed:** `drop-small`, one step at np = 2 with the 0017 build. The 0017 check fails the drop at t = 0 (7.0e-18 against 1.8e-18); the 0018 check passes it (3.5e-23). Two different subtracted values give references 1e-26 apart.
  - **The 0018 check on every local 0017 run** (32³ variant, np = 1 and 2, `N_modes` = 10 and 20, and `drop-small` np = 2): every call passes, `--serial` included. It also works with a bare name (`sph_check drop` inside the folder) and gives exit 2 for a missing file.
  - **`run_test.sh` with a stand-in git that refuses `-C`:** records the commit and the 2 changed files; the 0017 script under the same git gives `commit: unknown` and `0 files`, as on the cluster.
  - **The patch series applies with `git am` on a fresh clone,** with no whitespace warnings.

## 0019: Bubble-wall test cases; the 0018 checks recorded (2026-12-15)

- **Patch:** `0019-Bubble-wall-test-cases.patch`
- **Item:** Setup (Bubble-wall test cases), R1-10 (records)
- **Files:**
  - `Exec/Bubble-wall/tests/inputs.wall-small`, `inputs.wall-medium`, `README.md` (new); `run_test.sh`, `compare_runs.sh`, `chk_diff.py`, `memlog_to_csv.py`, `slurm_test.sh` (new, links to the scripts in `Exec/Bubble-Drop/tests`);
  - `docs/bubble-wall.md` (your regular runs, the test cases, the first local check), `docs/r1-10-modal-analysis.md` (section 11), `Exec/Bubble-Drop/tests/README.md` (a pointer), `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **Two Bubble-wall test cases from your regular inputs** (sent 2026-12-15: one bubble, `P_interface0 = 100`, 8 levels): `wall-small` with 6 levels for the Threadripper (np = 1 and 8, 8 steps) and `wall-medium` with your 8 levels for the cluster (np = 96, 12 steps). Both start fresh and switch the region tagging off. Your runs tag the region only at the initialisation, and `tag_region_max_level` is not read by the code, so a fresh start would refine the whole region to level 7 (about 134 million cells) until the first regrid. Every other change is listed at the top of each file, as for the drop cases.
  - **The scripts are links,** so Bubble-wall runs with exactly the same tools, from `Exec/Bubble-wall`; `EXE=` selects another build, such as a 0008 build for the first check.
  - **The 0018 `sph_check` passed every call on both machines:** recorded in the R1-10 note (section 11) and `PROGRESS.md`; R1-10 is closed.
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:**
  - **Bubble-wall built at 0008 and at the current code;** `wall-small` with `max_level = 4` (5 levels; 6 need more memory than this machine has) and 4 steps with the regrid at step 4, at np = 1 and 2: 0008 against the current code with `ghost.cut_fit_cache = 1` identical, the default against `ghost.cut_fit_cache = 0` identical, a repeat run identical (checkpoints and `Data.dat`, with `tests/compare_runs.sh` through the links).
  - **The inputs files differ from yours only in the lines listed in their headers** (checked with `diff`), apart from trailing spaces, which are removed.
  - **The patch applies with `git am` on a fresh clone,** with no whitespace warnings.

## 0020: The Bubble-wall runs of 0019 recorded; the pressure solve and hypre written up; status (2026-12-16)

- **Patch:** `0020-Bubble-wall-records-hypre-note-status.patch`
- **Item:** Setup (Bubble-wall runs); R1-8 (write-up, re-rated); R1-1, R1-1b, R1-1c (Bubble-wall findings); R2-11, R2-11b (new); R3-15 (the cluster's hypre); B11, B12 (new)
- **Files:**
  - `docs/poisson-hypre.md` (new);
  - `docs/bubble-wall.md` (status, section 3 item 5, new sections 5–7);
  - `docs/round1-results.md` (Bubble-wall in sections 1, 3 and 5; a correction in section 4; new section 7);
  - `docs/memory-profiles.md` (section 6), `docs/r1-1-outer-fit-pattern-reuse.md` (status, section 8);
  - `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **Your Bubble-wall runs of 0019.**
    - Threadripper, `wall-small`: at np = 1 and 8, 0008 is identical to 0019 with `ghost.cut_fit_cache=1`, and the default is identical to `ghost.cut_fit_cache=0`. Times 206.4 → 121.0 s (np = 1) and 45.5 → 34.9 s (np = 8).
    - Cluster, `wall-medium`, np = 96: 182.4 → 121.0 s. Different from 0008 at round-off level (pressure up to 2.4e-7, velocities up to 4.8e-10): the agreed R1-3b exception, amplified to the pressure solve's tolerance.
    - Peak memory 0.5 GB lower at np = 1, and 125–170 MB lower per rank at np = 96.
  - **Where the time goes in both cases, and what Round 1 can still reach** (`docs/round1-results.md`, section 7).
    - hypre's solver takes 30–48 % of Bubble-wall and 20–27 % of Bubble-Drop. The bitwise rule keeps it out of Round 1.
    - The cut-cell and new-pattern fits are down to the arithmetic of their factorizations.
    - Proposed next, both helping both cases: R1-8 (our Poisson code around hypre, now 7–11 % of Bubble-wall), then R1-1b.
  - **The pressure solve written up** (your request; `docs/poisson-hypre.md`):
    - what is solved, row by row, with counts for both test cases;
    - how the unknowns are numbered, and one solve step by step with times;
    - every hypre setting and where it comes from, and the AMG hierarchy hypre builds;
    - the reuse of that hierarchy;
    - what to know before working around it, and what Round 1 can change.
    - The cluster's hypre 2.32.0 is CPU-only, with 32-bit integers, optimised, and has no FMA or fast-math.
  - **Bubble-wall's outer-layer patterns hardly repeat** (`docs/r1-1-outer-fit-pattern-reuse.md`, section 8).
    - The bubble grows, so 15,000–19,000 of about 19,000 patterns are new at every step.
    - The new fits are 88 % of the pattern step, and about 12 % of each fit could go: an unused solve and scratch boxes. This is added to R1-1b.
    - A dictionary limit of 2 instead of 8 holds 0.25 GB less at np = 1, with identical output. The default stays 8: your call.
    - The new fits land on the ranks that hold the interface, which raises the waiting at np = 96. Spreading them again keeps results bitwise identical: R2-11b.
  - **Corrections to what I said in the chat, now right in the docs:**
    - The coarse/fine stencils of the Poisson assembly are cached between regrids; what recurs every solve is the coarse/fine fill after the solve.
    - The outer-layer neighbourhoods are 7 × 7 × 7 (`stencil = 3`), not 9 × 9 × 9.
    - `round1-results.md` section 4 had counted the pattern assignment (5.8 s in 0017) under "everything else".
  - **B11 and B12 (new, not touched):**
    - B11: `LinearSolver.abs_tol` is read but never passed to hypre; every inputs file sets 0, hypre's default.
    - B12: a pressure solve that has not converged after 30 iterations is accepted without a warning.
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:**
  - **Matrix and AMG statistics, the reuse pattern, the split of hypre's setup and of the hand-over:** scratch builds of the 0019 code that only add printing and timers (not in the repository); `wall-small` with 2 and 4 steps and `drop-small` with 2 steps, np = 1.
  - **Pattern counts and the cost of one new fit:** `wall-small` with the counting mode at np = 2, and a scratch build with the per-cell timers on.
  - **Dictionary limit 2 against 8:** `wall-small` at np = 1, memory sampled every 2 s; the outputs are identical (`tests/compare_runs.sh`).
  - **The cluster's hypre build:** your output of its `HYPRE_config.h` and of `objdump`/`nm` on `libHYPRE.a`, read against the local `-O2` build.
  - **The patch series applies with `git am` on a fresh clone,** with no whitespace warnings.

## 0021: The Round 0 study and the Round 0.5 conventions in `docs/`; an index of the notes (2026-12-16)

- **Patch:** `0021-Round-0-and-0.5-notes-in-docs-index.patch`
- **Item:** Setup (Round 0 study, Round 0.5 conventions); Documentation
- **Files:**
  - `docs/first-pass-optimization-study.md`, `docs/round-0.5-portability-conventions.md`, `docs/README.md` (new);
  - `docs/baseline-optimizations.md` (section 7, item 4);
  - `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **The two notes that set out the rounds were only project docs** (your note, 2026-12-16).
    - The Round 0 study defines every item, R1-1 … R3-15, and the bugs B1–B7.
    - The Round 0.5 conventions are what Round 1's hygiene item applies.
    - Both are now in `docs/`, with their text unchanged. Each starts with a status note: what has been done since, what the profiles measured differently, and which parts are out of date. In the conventions, the study's path is the only change.
  - **`docs/README.md`** lists every note with one line on what it holds.
  - **The notes cited by code comments of the earlier pass:** nine are not in the repository, against the three named before. `PROGRESS.md` now lists all nine, with the files that cite them.
  - **Checked against the project:** the other nine notes match their project copies, except that the project copy of `baseline-optimizations.md` lacked the line 0014 added; the project copy is now updated.
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:** every `docs/…` path cited in the repository exists, except the nine above; every figure the notes link to exists; the patch series applies with `git am` on a fresh clone, with no whitespace warnings.

## 0022: R1-8, our code around hypre: rows built in place, grid-only data kept until regrid; a guide to coupling AMReX and hypre (2026-12-21)

- **Patch:** `0022-R1-8-Poisson-assembly-in-place-AMReX-hypre-guide.patch`
- **Item:** R1-8 (your go-ahead, 2026-12-21)
- **Files:**
  - `Src/LinearSolver/IJRowBuffer.H` (new);
  - `Src/LinearSolver/HypreIJ.H`, `HypreIJ.cpp`, `LinearSolver.H`;
  - `Src/MLPoisson/MLPoisson.H`, `MLPoisson.cpp`, `MLPoisson_solve.cpp`;
  - `docs/r1-8-amrex-hypre-guide.md` (new), `docs/poisson-hypre.md` (status note, section 9), `docs/README.md`;
  - `PROGRESS.md`, `CHANGES.md`.
- **What and why** (details: `docs/r1-8-amrex-hypre-guide.md`, Part B):
  - **Rows built in place.**
    - Before, every matrix row was built in a heap-allocated `Stencil`, then copied into the hand-over arrays.
    - Every coarse/fine ghost stencil was copied out of its cache at each use.
    - The coarse rows next to a finer level made nine more temporary `Stencil`s per face.
    - Now each row is built directly in the arrays handed to hypre (`IJRowBuffer`). Entries are merged by the old rule, with a hash lookup once a row has more than 16 entries. Cached ghost stencils are used by reference.
  - **The six faces of a cell** are one loop over a table, in the old order (W, S, F, E, N, B), with every arithmetic step as before.
  - **The counting pass before `HYPRE_IJMatrixSetDiagOffdSizes` is gone:** each row is counted while it is built. Room for the entries is reserved from the previous solve plus an eighth.
  - **Kept until the next regrid:** the coarse/fine masks of the solve, and the list of ghost cells `fillBoundaryFine` fills (with pointers to their cached weights).
  - **After a regrid, the coarse/fine interpolation weights** test grid membership against the few boxes near each ghost cell (one `intersections` call), not with up to 14 `BoxArray::contains` calls. The weights are computed exactly as before.
  - **`HypreIJ`'s `set_A_Val`/`set_A_Row`, `set_x_Val`, `set_b_Val`** still work; they fill the same buffer.
  - **Hygiene in the touched functions:**
    - the four input checks (`LinearSolver.hypre_inputs_check`) end with `amrex::Abort` instead of `exit(1)` (C16);
    - the profiler regions `MLPoisson::getGhostStencil()` and `MLPoisson::computeCoarseWts()`, called once per coarse/fine ghost cell, are off by default (C17, `INCFSI_CELL_PROFILE`). Their time now shows in `MLPoisson::solve()_assemble`.
    - New region: `MLPoisson::fbfCells()_build`, once per regrid.
  - **`docs/r1-8-amrex-hypre-guide.md`** (your request): how to couple AMReX to hypre well, written for anyone doing it, with every claim about either library checked in its source (hypre 2.32.0, AMReX 24.11). Then what R1-8 changed, gained and how it was checked, and what you need to run.
- **Effect on results:** none. hypre receives the same arrays, bit for bit, in every solve.
- **Checked by Claude:**
  - **Matrix checksums**, in scratch builds of the 0021 code and of 0022, of everything handed to hypre (rows, column counts, columns, values, x, b, diag and offd sizes), for every solve on every rank. All identical:
    - `wall-small` (5 levels, 4 steps with a regrid) at np = 1 and 2;
    - the 32³ drop at np = 1 and 2;
    - `wall-small` (4 levels) at np = 2 with `poisson.index_cache = 0` and with `hypre.amg_reuse = 0`.
  - **Output:** identical in all of these, with `hypre.diag_offd_sizes = 0` as well (checkpoints, `Data.dat`, modes files).
  - **Time, local, np = 1, back-to-back pairs:**
    - `wall-small`: our code around hypre 7.8 → 3.7 s, the Poisson step 37.9 → 33.6 s (−11 %), the run 57.4 → 53.0 s (−8 %);
    - drop: the Poisson step 6.5 → 5.1 s (−22 %).
  - **Peak memory, `wall-small` at np = 1:** 2,124 → 2,168 MB.
    - Traced: it is freed heap memory kept by the C library, which depends on the order of allocations. R1-8 itself keeps about 6 MB more (masks, fill list).
    - With `malloc_trim` after the hand-over both peak at 2,078–2,082 MB; proposed as a separate item, your call.
  - **The patch series** applies with `git am` on a fresh clone, with no whitespace warnings from 0022.

## 0023: Records of your 0022 runs (R1-8) (2026-12-22)

- **Patch:** `0023-Records-of-the-0022-runs.patch`
- **Item:** R1-8, "Your runs of 0022"
- **Files:** `docs/r1-8-amrex-hypre-guide.md` (status, B4, B5, B6, new B7, Part C), `docs/round1-results.md`, `docs/memory-profiles.md` (new section 7), `docs/bubble-wall.md` (new section 8), `docs/poisson-hypre.md`, `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **Your runs of 0022:** Threadripper `wall-small` and `drop-small` at np = 1 and 8, cluster `wall-medium` and `drop-medium` at np = 96, against your 0019 and 0017 runs. All identical; the drop's modes files too.
  - **Time:** our code around hypre −22 to −34 % on the slowest rank. Whole runs: wall −2.2 % at np = 1 and −4.5 % at np = 96, drop −2.0 % and −1.1 %; noise at np = 8. At np = 96 hypre's setup also shrank, because every rank waits there for the slowest one's assembly.
  - **A correction:** the guide's section B4 expected the wall run at np = 1 to shorten by 5–6 %; it shortened by 2.2 %. The lookups R1-8 removed take about 1 µs on your machine against 6 µs on mine. B4 now says so.
  - **Memory:** the masks R1-8 keeps until the regrid add 1–14 MB to AMReX's arrays; peaks moved by −15 to +23 MB. The `malloc_trim` item is not worth a program-wide change; I suggest dropping it (your call).
  - **Weighed and not pursued** (guide, B6): building hypre's matrix arrays directly, and keeping the row buffers between solves.
- **Effect on results:** none (no solver code touched).
- **Checked by:** Claude, from your profiles, memlogs and `compare_runs.sh` outputs.

## 0024: R1-1b, the outer-layer weighted sums in one pass; new-pattern fits without unused work (2026-12-22)

- **Patch:** `0024-R1-1b-outer-layer-weighted-sums-new-pattern-fits.patch`, sent together with 0023 (your request, 2026-12-22)
- **Item:** R1-1b
- **Files:**
  - `Src/ghostValueComputation/ghostVelocity.H`, `ghostVelocity.cpp`, `lsqReduce.H`;
  - `Src/incFSI/incFSI.H`, `incFSI_interface.cpp`;
  - `docs/r1-1-outer-fit-pattern-reuse.md` (section 9);
  - `PROGRESS.md`, `CHANGES.md`.
- **What and why** (details: `docs/r1-1-outer-fit-pattern-reuse.md`, section 9):
  - **The weighted sums of the outer layers** (`FIVC_layer_work`, 9 % of `drop-small` and 4 % of `wall-small` at np = 1 in your 0022 runs):
    - one pass over the stencil gives all three outputs, instead of three passes;
    - a stencil cell's address is one lookup in a per-box table of the 343 block offsets, instead of an `IntVect` sum and the `Array4` index arithmetic;
    - each pattern keeps its weights point by point and its stencil cells as 16-bit block indices (74N instead of 84N bytes per pattern);
    - the next cell's weights are requested from memory while the current cell is summed (a prefetch hint).
  - **The fit of a new pattern** (most of `assignOuterFitPatterns`) computes only its weights: no label and velocity boxes, no right-hand side, no solve, no ghost value written into a scratch box. All of these were thrown away before.
  - **Reading the patterns** from the masks goes row by row, without a branch per cell.
- **Effect on results:** bitwise identical. Each output is the same products added in the same order; the weights never depended on the parts that are skipped.
- **Checked by Claude** (local, against 0022):
  - **Output identical** (checkpoints, `Data.dat`, modes files): the 32³ drop at np = 1 and 2; `wall-small` with 5 levels at np = 1 and 2; the drop at np = 1 with `ghost.outer_fit_pattern_keep = 1`; the drop at np = 1 and 2 with `ghost.outer_fit_patterns = 0`.
  - **Time, np = 1, two back-to-back pairs:** weighted sums −33 % in both cases, pattern step −15 %; the drop run −6 %, the wall run −3 %.
  - **Peak memory:** drop 1,645 → 1,616 MB, wall 2,170 → 2,144 MB.
  - **Compiler:** no new warnings, also with `AMREX_DEBUG`.

## 0025: R1-1b builds with newer AMReX; your Round 3 decisions recorded (2026-12-22)

- **Patch:** `0025-R1-1b-build-fix-for-newer-AMReX-Round-3-decisions.patch`
- **Item:** R1-1b (build fix); Round 3 (decisions); the `malloc_trim` item (dropped)
- **Files:** `Src/ghostValueComputation/ghostVelocity.H`, `ghostVelocity.cpp`, `Src/incFSI/incFSI_interface.cpp`; `docs/r1-1-outer-fit-pattern-reuse.md` (section 9.4); `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **0024 did not compile on your machine.** Its AMReX is 26.02 or later, where `Array4` became `ArrayND` and lost the `jstride`, `kstride` and `nstride` members that 0024 read. The strides are now read from element addresses with `ptr()`, which every AMReX version has: `outerFitOffsetTable` takes a cell of the box and measures the y and z strides there, and the layer loop measures the component stride once per box.
  - **Your decisions of 2026-12-22,** in `PROGRESS.md`:
    - the `malloc_trim` item is dropped;
    - Round 3 needs agreement to round-off with the CPU code where threads or GPUs change the order of operations; the single-thread CPU path stays bitwise identical;
    - the target machines: CPU nodes with 2 × 24 cores and 96 hardware threads (MPI + OpenMP), GPU nodes with 2 A100 80 GB and 2 ranks per node (CUDA).
- **Effect on results:** bitwise identical (the offsets are the same numbers).
- **Checked by Claude:**
  - every source file compiles against AMReX 24.11 and passes a syntax check against AMReX 26.04 with `-std=c++17` (0024's two errors reproduce there, at the lines you reported);
  - output identical to 0022 for the 32³ drop at np = 1 and `wall-small` (5 levels) at np = 2.

## 0026: R1-9, the level-set code in kernel form; records of your 0025 runs (2026-12-22)

- **Patch:** `0026-R1-9-level-set-kernels-records-of-the-0025-runs.patch` (one patch for both, your request, 2026-12-22)
- **Items:** R1-9; R1-1b (your runs)
- **Files:**
  - `Src/Interface/LevelSetKernels.H` (new), `Interface.H`, `Interface.cpp`, `LSReinit.cpp`, `InterfaceAdvect.H`, `InterfaceAdvect.cpp`, `AdvectLS_helper.cpp`;
  - `docs/r1-9-level-set.md` (new); `docs/r1-1-outer-fit-pattern-reuse.md` (section 9.7), `docs/round1-results.md`, `docs/memory-profiles.md` (section 8), `docs/bubble-wall.md` (section 9), `docs/round-0.5-portability-conventions.md` (one line), `docs/README.md`;
  - `PROGRESS.md`, `CHANGES.md`.
- **What and why** (details: `docs/r1-9-level-set.md`):
  - **The per-cell arithmetic** of the level set (WENO5, HOUC5/3, first order, the reinitialisation's right-hand side and start values, the transport source, the volume fraction) is in one header of forced-inline kernels, each defined once. The right-hand side no longer calls WENO5 and `Maximum2`/`Minimum2` out of line for every cell.
  - **The right-hand side is one pass** over the tube cells; `LSCIdentification` and `LSSum`, two more passes that wrote two whole-level fields, are folded into it.
  - **The reinitialisation keeps its working values per tube cell** (five numbers and a 6-bit mask, 44 bytes) instead of six whole-level fields on every level (84 bytes per cell of every level and interface, about 380 MB in `drop-small` at np = 1). Its start values are computed for the tube cells only. Each stage is one pass; the residual and the next start are folded into the last stage.
  - **The tube identification** finds the outer layer with three separable maximum filters (9 reads per cell instead of 27 box-iterator steps with a domain test each), writes the mask in one pass and keeps the lists' capacity.
  - **Round 3 form:** `[=]` kernels over boxes and lists, `dx` as `GpuArray`, `ReduceOps` for the residual and the volume sums, the lists and per-cell values as device vectors. On GPU builds the lists are built by count and scan in the same order (tested on the CPU with `-DINCFSI_LIST_SCAN`). The two `exit(1)` mask checks in per-cell loops are debug assertions (the lists hold masks 1–3 only).
  - **Your 0025 runs** (Threadripper, np = 1 and 8, both cases): recorded in the R1-1 note (section 9.7), the results page, the memory page and the Bubble-wall page.
- **Effect on results:** bitwise identical. Every per-cell value is the same expression on the same numbers; the removed fields were only read at tube cells; the cells of each pass are independent and the lists keep their order; the residual is a maximum taken with the same comparison; the volume sums add the same terms in the same order.
- **Checked by Claude** (local, against 0025):
  - **Output identical:** the 32³ drop at np = 1 and 2; `wall-small` with 5 levels at np = 1 and 2; the drop at np = 2 with `LS_Reinit.split_box = 16`; the drop at np = 1 with `HOUC = true`; the scan-built lists (`-DINCFSI_LIST_SCAN`) at np = 2, also with `split_box = 16`.
  - **Time, np = 1, two alternating pairs:** the level-set step −32 % (drop) and −56 % (wall); tube identification −85 to −89 %; right-hand side −18 to −26 %.
  - **Peak memory:** drop 1,616 → 1,577 MB, wall 2,144 → 2,094 MB.
  - **Compilers:** both solvers build against AMReX 24.11 with no new warnings, also with `AMREX_DEBUG`; all 35 source files pass a syntax check against AMReX 26.04.
- **Your 0025 runs, in short:** all identical to 0022. np = 1: 175.3 → 166.8 s (drop, −4.8 %) and 118.3 → 112.9 s (wall, −4.6 %); np = 8: 41.75 → 41.07 s and 34.77 → 33.40 s. The weighted sums −45 to −48 % at np = 1. Peaks −50 MB (drop) and −76 MB (wall) at np = 1.

## 0027: R1-9 fix: the volume sums in the old order on every AMReX version (2026-12-22)

- **Patch:** `0027-R1-9-volume-sums-in-the-old-order-on-AMReX-26.patch`
- **Item:** R1-9
- **Files:** `Src/Interface/Interface.cpp`; `docs/r1-9-level-set.md` (status, sections 3–6, new section 9), `docs/round-0.5-portability-conventions.md` (rule C6); `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **Your runs of 0026 differed from 0025 at round-off** on the Threadripper (np = 1 and 8, both cases). The cause: 0026 moved the bubble-volume sums (`Interface::ComputeVolume`) into `ReduceOps`. On the CPU, AMReX 24.11 adds each cell into one running total there, the old order, but AMReX 26.04 sums each box into a subtotal of its own first. Your build uses 26.04, mine and the cluster's 24.11. The bubble's pressure follows from its volume, so the last-bit change reached the whole flow.
  - **The fix:** on the CPU both volume sums are plain loops again, one running sum in the old order; GPU builds keep `ReduceOps`. Nothing else in 0026 depends on the order of a sum.
  - **Rule C6** of the conventions note said that the box form of `ReduceOps` keeps the order of a sum; that holds for AMReX 24.11 only. It now says that sums whose order is part of the result stay explicit loops on the CPU.
- **Effect on results:** with 0026 + 0027 the output is bitwise identical to 0025's, on AMReX 24.11 and 26.04.
- **Checked by Claude:** a local AMReX 26.04, built with `./configure` and the same flags as yours (`-O3 -finline-limit=43210`, no `-march`):
  - **0026 as sent differs from 0025** on 26.04 (32³ drop, np = 1): your result reproduced.
  - **With 0027, identical to 0025** on 26.04: the 32³ drop at np = 1 and 2, `wall-small` (5 levels) at np = 1 and 2, the drop at np = 2 with `LS_Reinit.split_box = 16`, the drop at np = 1 with `HOUC = true`.
  - **With 0027, identical to 0025** on 24.11: the 32³ drop and `wall-small` at np = 1 and 2.
  - Every patch from now on is run against both AMReX versions, not only compiled against 26.04.

## 0028: One command for the Threadripper check after each patch (2026-12-22)

- **Patch:** `0028-Threadripper-check-after-each-patch-in-one-command.patch`
- **Item:** Setup, "One command for the Threadripper check after each patch"
- **Files:** new `Exec/test_this_patch_on_threadripper.sh`; `Exec/Bubble-Drop/tests/README.md` (new section 5), `Exec/Bubble-wall/tests/README.md` (one line); `.gitignore` (`Exec/results-p*/`); `PROGRESS.md`, `CHANGES.md`.
- **What and why:** your workflow after each patch, in one script (your request, 2026-12-22). For Bubble-Drop, then Bubble-wall, one step after the other:
  - **build:** `build-local.sh deepclean && build-local.sh`;
  - **run:** the small case at np = 1, then np = 8, as `runs/<drop|wall>-small-np<np>-p<N>`;
  - **rename:** `profile.txt` and `memlog` get `<drop|wall>-np<np>-p<N>` appended, as in the files you send;
  - **compare:** with the newest earlier run of the same case and rank count, saved as `compare-<drop|wall>-np<np>-p<N>-vs-p<M>.txt` in the run folder.

  At the end it prints a summary and copies the files to send back into `Exec/results-p<N>/`. N is the newest entry of `CHANGES.md`. A failed build or run stops the script; a compare that finds differences does not. `--dry-run` shows the plan without building; `--patch`, `--ref`, `--np` and `--case` change the defaults.
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:** in a copy of `Exec/` with a stub `build-local.sh` and a stub solver, through the real `run_test.sh` and `compare_runs.sh`:
  - the plan, the run names, the renamed files, the compare files and the summary;
  - the choice of the earlier run: runs with extra settings, with another inputs file or that failed are skipped; of two runs of the same patch the later one is taken; `--ref` picks a patch;
  - the stops: a failed build, a build that writes no new `run.exe`, a run folder that exists already, bad options;
  - `shellcheck` finds nothing.
- **Follow-up, same day:** the build script is `build-local.sh`, the name of your file (your commit `6a339e8` for the script; the notes since the next commit). From this point on, changes reach you as commits pushed to `main` instead of patch files.
- **Follow-up, same day:** `Exec/results-p<N>/` is tracked by git now (it was ignored like `runs/`, which holds gigabytes of checkpoints; a results folder is about 300 kB of text). You commit and push it after a test; the script prints the command at the end.

## 0029: Records of the R1-9 runs (2026-12-22)

- **Commit:** "Records of the R1-9 runs (0026, 0027)", on `main`
- **Item:** R1-9
- **Files:** `docs/r1-9-level-set.md` (status, section 8, new section 10), `docs/round1-results.md` (status, sections 1, 3, 5, 7), `docs/memory-profiles.md` (new section 9), `docs/bubble-wall.md` (status, new section 10); new `Exec/results-p0025/` and `Exec/results-p0026/` (your profiles and memory logs of those runs, as you sent them); `PROGRESS.md`, `CHANGES.md`.
- **What and why:** records your Threadripper runs of R1-9: 0026 at np = 1 and 8 for the timings, and 0027 at np = 8 for the identity check (the test script's first use, `Exec/results-p0027/`). Two corrections: `Interface::LSReinitStart()` has no row of its own in the profiles (it falls under `Other`), and the `PROGRESS.md` line on the volume sums now says plain loops on the CPU.
- **Your runs, in short:**
  - **0027 identical to 0025** at np = 8 in both cases.
  - **Drop, 0025 → 0026:** np = 1 166.8 → 156.4 s (−6.2 %), the level-set step 25.85 → 15.32 s; np = 8 41.07 → 39.26 s.
  - **Wall, 0025 → 0026:** np = 1 112.9 → 113.4 s (the level-set step −1.9 s; untouched parts +2.4 s, the machine); np = 8 33.40 → 32.99 s.
  - **Memory at np = 1:** peaks −364 MB (drop) and −112 MB (wall); AMReX's arrays −378 MB in the drop, the size of the removed fields.
  - **Against the start of Round 1:** the drop at np = 1 is now 3.3 times faster (515 → 156.4 s).
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:** the times and memory figures were read from your files by script (the profile rows and the memory-log lines), not copied by hand.

## 0030: Round 3 first: the OpenMP plan (2026-12-22)

- **Commit:** "Round 3 first: the OpenMP plan", on `main`
- **Item:** Round 3, "The OpenMP build"
- **Files:** new `docs/r3-openmp.md`; `docs/README.md` (one row); `PROGRESS.md` (the priority, the OpenMP steps); `CHANGES.md`.
- **What and why:** your decision of 2026-12-22: the OpenMP build, then the GPU build, before the rest of Round 1 and the cluster runs. The note says what threads will and will not change:
  - **Ghost cells belong to boxes, not ranks.** With `Nghost = 5` a 32³ box stores 2.26 cells per valid cell, a 64³ box 1.55. The saving comes with larger boxes, which threads make affordable.
  - **Per-rank memory goes down with fewer ranks** (MPI, hypre's setup, AMReX's caches, the pattern dictionary's copies).
  - **Time goes down only for threaded loops.** Today 4 of 124 box loops are tiled, so the heavy loops are threaded first, in profile order, and the ranks × threads mix changes after that.
  - **hypre** (30–48 % of the wall runs) has no OpenMP in your builds: measured in step 5.

  It also gives the steps, a proposed working rule for results with threads (your call), how to build AMReX with OpenMP on the Threadripper, and how to bind cores.
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:** the counts were read from the source by script; an OpenMP AMReX's `amrex.pc` carries `-fopenmp` (AMReX's `Make.rules` writes `CXXFLAGS` into it, and `USE_OMP = TRUE` adds `-fopenmp` there), so the `GNUmakefile` needs no change.

## 0031: OpenMP step 1: the code builds and runs with threads, results unchanged (2026-12-22)

- **Commit:** "OpenMP step 1: builds and runs with threads, results unchanged", on `main`
- **Item:** Round 3, the OpenMP build, step 1
- **Files:** `Src/incFSI/incFSI_AMR.cpp` (three directives); new `Src/Header/EigenConfig.H`, and the seven headers that included Eigen now include it (`constraintLeastSquares.H`, `cutFitFactors.H`, `ghostPressure.H`, `ghostVelocity.H`, `leastSquares.H`, `lsqReduce.H`, `sphModalFit.H`); `Exec/Bubble-Drop/tests/run_test.sh`, `compare_runs.sh`, `README.md` (section 5); `Exec/test_this_patch_on_threadripper.sh`; `docs/r3-openmp.md` (status, sections 4 and 6, new section 7); `PROGRESS.md`, `CHANGES.md`.
- **What and why:**
  - **The code did not compile with OpenMP:** the tagging loops' directive `#pragma omp parallel if (Gpu::notInLaunchRegion())` lacked `amrex::`. Only an OpenMP build compiles it.
  - **Eigen's own threading is off** (`EIGEN_DONT_PARALLELIZE`, set in one header that every Eigen user now includes): in an OpenMP build Eigen splits large products by the thread count, which can change the last bits. It has no effect without OpenMP.
  - **The test tools take a thread count:** `run_test.sh` reads `OMP_NUM_THREADS` (default 1, it forced 1 before) and records it and whether the executable has OpenMP; `compare_runs.sh` notes different thread counts; the test script has `--threads`, compares each threaded run with the 1-thread run of the same patch, takes only 1-thread runs as earlier references, stops if threads are asked of a build without OpenMP, and uses `mpirun --bind-to none` for threaded runs unless `MPIRUN` is set.
  - **Your working rule for threads** (2026-12-22): results stay identical, except in commits discussed beforehand where a change is expected. Recorded in the note, section 4.
- **Effect on results:** bitwise identical, with and without OpenMP, at any thread count tried.
- **Checked by Claude** (local AMReX 24.11 and 26.04, each with and without OpenMP; against 0025's runs, which equal 0027's):
  - **OpenMP, 1 thread:** drop and wall at np = 1 and 2 (24.11), drop np = 1 (26.04): identical.
  - **OpenMP, 2 threads per rank:** drop np = 1 and 2, wall np = 1, on 24.11 and on 26.04: identical.
  - **Without OpenMP:** both solvers build on both versions; drop np = 1 (24.11) and wall np = 2 (26.04) identical.
  - **The scripts:** `shellcheck` clean; the threaded path, the stops and the choice of references tested with a stand-in solver linked with and without OpenMP.

## 0032: Notes: what the other libraries need for OpenMP and GPU (2026-12-22)

- **Commit:** "Notes: what the other libraries need for OpenMP and GPU", on `main`
- **Item:** Round 3, the OpenMP build (your question, 2026-12-22: do the other libraries need OpenMP versions?)
- **Files:** `docs/r3-openmp.md` (status, sections 1, 3 and 5 point to the new section 8); `PROGRESS.md` (step 5); `CHANGES.md`.
- **What and why:**
  - **Only AMReX and hypre need builds of their own.** Eigen, Boost.Math and Algoim are header-only: they run on threads when the solver's loop around them does, and need only be safe to call from several threads. Eigen 3.3 and later is; Boost.Math's spherical harmonics keep no shared state; the Algoim reinitialisation keeps only constant tables and is not called in your runs (`LS_Reinit.use_FMM = false`). MPI needs no rebuild: only the main thread calls it, outside threaded loops.
  - **hypre's threads change results with the thread count:** smoother 6 splits each rank's rows into one block per thread, with Jacobi between blocks (`parcsr_ls/par_relax.c`), and GMRES's inner products are summed by thread (`seq_mv/vector.c`). So steps 2–3 keep your current hypre, without OpenMP, and its threaded build is measured with step 4; taking it would be a change discussed beforehand.
  - **For the GPU:** Eigen's dynamic-size matrices cannot run in GPU kernels (the fits need fixed-size matrices or our own small solves, R3-14); Boost.Math runs only when a level is made and in the modal analysis, so it can stay on the CPU; your AMG settings are all on hypre's list of GPU options.
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:** in the sources: hypre 2.32.0 (`par_relax.c`, `vector.c`, `par_amg.c` for the default smoothing order, the manual's GPU options), Algoim (`hocp.hpp` and what it includes), AMReX 24.11 and 26.04 (`AMReX_ParallelDescriptor.cpp`: `MPI_Init` unless built for `MPI_THREAD_MULTIPLE`), and the solver's inputs (`hypre.bamg_*`, `LS_Reinit.use_FMM`) and calls.

## 0033: Round 3: what a larger max_grid_size does; a box-independent checkpoint compare (2026-12-23)

- **Commit:** "Round 3: what a larger max_grid_size does; a box-independent checkpoint compare", on `main`
- **Item:** Round 3, the OpenMP build, before step 4 (your question, 2026-12-23: the effect of a larger `max_grid_size`, and how it works across levels)
- **Files:** new `docs/r3-max-grid-size.md`; new `Exec/Bubble-Drop/tests/chk_layout_diff.py` and its link in `Exec/Bubble-wall/tests`; `Exec/Bubble-Drop/tests/README.md` (section 3), `Exec/Bubble-wall/tests/README.md` (the list of scripts); `docs/r3-openmp.md` (status, step 4); `docs/README.md` (one row); `PROGRESS.md`; `CHANGES.md`.
- **What and why:**
  - **How AMReX applies it:** one value per level (the last one repeats) and per direction, a multiple of the level's blocking factor; it cuts each level's region into boxes without changing the region; when a level has fewer boxes than ranks AMReX cuts again, down to the blocking factor. So at 48–96 ranks a larger value hardly changes anything in our test cases, and it pays off with few ranks, which threads bring.
  - **Measured:** the full-size grids of `drop-small` and `wall-small` at 32, 64 and 128 (cells stored per valid cell, ghost copies, balance at 8, 48 and 96 ranks), and local runs of both cases at several sizes (time, memory, GMRES iterations, results).
  - **Found:** the drop's results depend on how boxes are cut, beyond round-off: velocities in the ghost-fluid band outside the drop near the domain walls, from the first step, reaching the liquid through the level set. The wall's results do not. Recorded as an item to fix before step 4.
  - **`chk_layout_diff.py`:** `compare_runs.sh` and `chk_diff.py` need the same boxes in both runs; this script compares two checkpoints cell by cell, whatever the boxes, for fluid and non-fluid cells separately.
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:** the runs at the inputs' own sizes give checkpoints and `Data.dat` identical to the earlier reference runs; `chk_layout_diff.py` reports a run against itself as identical (exit 0), runs on 1 and 2 ranks as round-off, and a missing run with exit 2; it runs through the wall folder's link. The note's numbers were read from the profiles, memory logs, solver logs and checkpoints by script.

## 0034: Notes: building AMReX with OpenMP on the Threadripper with build_deps.sh (2026-12-23)

- **Commit:** "Notes: building AMReX with OpenMP on the Threadripper with build_deps.sh", on `main`
- **Item:** Round 3, the OpenMP build, step 1 (your side)
- **Files:** `docs/r3-openmp.md` (section 5 rewritten), `PROGRESS.md` (step 1), `CHANGES.md`. Not in the repository: your `build_deps.sh`, updated and sent in the conversation.
- **What and why:** section 5 assumed an AMReX folder with a `GNUmakefile` to edit. On the Threadripper AMReX 26.04 was built by `build_deps.sh`, which runs `./configure` in a scratch copy of the sources for each variant and keeps only the installs, so those commands would not have worked there. The updated `build_deps.sh` adds the variant `build3d-memprof-omp`: `build3d-memprof` (TinyProfiler, memory profiler, no EB) plus `--with-omp=yes`, and a check after the install that OpenMP went in. The other variants keep `--with-omp=no`; installed variants are skipped, so only the new one is built.
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:** the updated script run for real on AMReX 26.04 (the other four variants present and skipped; the new one built and installed with OpenMP, TinyProfiler and the memory profiler); both solvers built against it; the local drop at 1 and 2 threads and the wall at 2 threads identical to the earlier runs (checkpoints, `Data.dat`; the drop's modes files against the earlier AMReX 26.04 run); with a stand-in for `make`, a plain variant still configured without OpenMP.

## 0035: Records of the Threadripper runs of 0033: threads, and max_grid_size 64 (2026-12-23)

- **Commit:** "Records of the Threadripper runs of 0033: threads, and max_grid_size 64", on `main`
- **Item:** Round 3, the OpenMP build: step 1 on your side, and your runs for `docs/r3-max-grid-size.md` (section 8)
- **Files:** `Exec/results-p0033/`: your six files of the size-64 runs, byte for byte, renamed `profile-<case>-np8-m64-p0033.txt`, `memlog-<case>-np8-m64-p0033`, `layout-diff-<case>-np8-m64-p0033.txt` (the test script's files of p0033 you committed in `acf209d`); `docs/r3-max-grid-size.md` (status, new section 10); `docs/r3-openmp.md` (status, section 7); `PROGRESS.md`; `CHANGES.md`.
- **What and why:**
  - **Step 1 confirmed:** with AMReX 26.04 built with OpenMP, both cases at 1 and 8 ranks, each at 1, 2 and 4 threads per rank, identical to p0025 and to the 1-thread runs. 1.5–5 % less time at 4 threads, from AMReX's own threaded loops.
  - **Size 64 at 8 ranks:** the drop 8 % faster, its arrays 18–25 % lower at their peak; the wall 7 % slower, its busiest rank's arrays and process peak higher, the waiting in ghost-cell fills nearly doubled: the balance loss with MPI only predicted in the note's section 3. Results at round-off in both; the drop's box dependence (note, section 5) does not show at this layout.
- **Effect on results:** none (no solver code touched).
- **Checked by Claude:** the six files equal your uploads byte for byte; the note's numbers were read from the profiles and memory logs by script.

## 0036: The drop's dependence on the boxes: the cause, and a fix behind ghost.bc_fill_beside_box (2026-12-23)

- **Commit:** "Box-independent wall fills behind ghost.bc_fill_beside_box (default off)", on `main`
- **Item:** Round 3, before step 4 (`docs/r3-max-grid-size.md`, sections 5 and 11)
- **Files:** `Src/incFSI/incFSI_BCs.cpp` (`PMaskBC`, `CollocatedVelBoundaryConditions`, the input); `docs/r3-max-grid-size.md` (sections 1, 5, 6, new 11); `PROGRESS.md`; `CHANGES.md`.
- **What and why:**
  - **The cause:** the outer-layer ghost-fluid fits take every qualifying cell within 4 cells, cells outside the domain included. Outside a wall, `PMaskBC` (the fluid mask) and `CollocatedVelBoundaryConditions` (the first ghost layer of `U`) filled only the cells straight beyond the box's own face. The cells outside the wall but beside the box were filled by neither (`FillBoundary` does not fill outside the domain) and kept older values; layer cells within 2 cells of a wall and of a box edge read them. So the drop's non-fluid band near the walls, and through the level set the liquid, depended on where box edges fall.
  - **The fix:** `ghost.bc_fill_beside_box = 1` widens the sideways range of both fills to the ghost cells beside the box that lie inside the domain (the ghost width just exchanged, clipped to the domain). Every layout then fills the cells a single box covering the domain fills today, with the same values.
  - **Default 0:** exactly the loops of before (the widened range is then the box's own), so this commit changes no result. Making it the default is your decision (PROGRESS).
- **Effect on results:** none with the default. With the switch on: the drop as a one-box run gives it today (locally after 4 steps up to 6.3e-5 of the largest velocity in the liquid and 2.2e-3 in the non-fluid band); round-off between box sizes and rank counts; the wall case and one-box runs identical.
- **Checked by Claude:** switch off identical to the earlier runs (drop and wall on AMReX 24.11, drop on AMReX 26.04 with OpenMP); switch on: the drop at sizes 16, 32, 64 and at 2 ranks round-off, `drop-small` at 32 against 128 round-off, one-box runs and the wall identical to the switch off, 1 against 2 threads identical; the switch-on runs identical to the local test build that found the cause.

## 0037: OpenMP step 2: the ghost-fluid fits on threads (2026-12-23)

- **Commit:** "OpenMP step 2: the cut-cell and outer-layer fits on threads, results unchanged", on `main`
- **Item:** Round 3, the OpenMP build, step 2 (`docs/r3-openmp.md`, section 9.1)
- **Files:** `Src/incFSI/incFSI_interface.cpp` (`FillInGhost`, `FillInVelocityComponents`, `assignOuterFitPatterns`, new `prepareFitThreads` and `gatherFitThreadCounters`), `Src/incFSI/incFSI.H` (per-thread fit objects), `Src/ghostValueComputation/ghostVelocity.H`/`.cpp` and `ghostPressure.H`/`.cpp` (setting getters, the fallback counter and `ghost.fallback_avg_fix`); `docs/r3-openmp.md` (status, new section 9); `PROGRESS.md`; `CHANGES.md`.
- **What and why:** the fits are 45 % of `drop-small` and 30 % of `wall-small` at 1 rank (p0033). They now run on all of a rank's threads:
  - **cut-cell fits** of velocity and pressure: each interface's cut cells on all boxes form one list, shared among the threads;
  - **outer-layer fits:** layer by layer; each layer's cells on all boxes form one list;
  - **new stencil patterns:** keys and lookups threaded, the new patterns picked in the old order, their fits threaded, inserted in the old order;
  - **one fit object per thread:** copies of `ghost_U` and `ghost_P`, whose counters are added up after each pass.
  Each item writes only its own outputs and reads nothing another item of the loop writes, so any thread count gives the same bits. MPI stays outside threaded regions.
- **Found:** the plain-average fallback of a cut-cell fit (`computeWeightedAvg`) averages the whole scratch vectors of its fit object, entries left by earlier fits and uninitialised memory included. With threads its value would depend on the schedule. No test case uses it. A threaded run now says when it happens; `ghost.fallback_avg_fix = 1` averages the fit's own points (default 0: unchanged).
- **Effect on results:** none (any thread count, and without OpenMP).
- **Checked by Claude:** identical to 0036's runs: drop at 1, 2, 3 and 4 threads, at 2 ranks × 2 threads, wall at 2 threads (AMReX 24.11 with OpenMP); drop at 1 and 2 threads (AMReX 26.04 with OpenMP); drop without OpenMP; 2 threads against 1 with `ghost.outer_fit_patterns = 0`, `ghost.outer_fit_cache = 0`, `ghost.cut_fit_cache = 1`, and the two verify modes. Time here, drop at 1 rank: 34.6 s at 1 thread, 25.5 s at 2 (the fits 21.2 → 12.8 s).

## 0038: OpenMP step 2: the level set on threads (2026-12-23)

- **Commit:** "OpenMP step 2: the level-set tube loops on threads, results unchanged", on `main`
- **Item:** Round 3, the OpenMP build, step 2 (`docs/r3-openmp.md`, section 9.2)
- **Files:** `Src/Utility/ThreadFor.H` (new), `Src/Interface/LSReinit.cpp`, `Src/Interface/InterfaceAdvect.cpp`; `docs/r3-openmp.md` (section 9.2); `PROGRESS.md`; `CHANGES.md`.
- **What and why:** the level set is about 9 % of `drop-small` at 1 rank (p0033), nearly all of it in loops over the tube cells of a box. These cells lie in the one or two boxes the interface passes through, so the loops share each box's list among the threads (`threadFor`, new in `ThreadFor.H`): the start of the reinitialisation, the right-hand side, the three Runge-Kutta stages, and the advection's source and update. The residual is a maximum (`threadForMax`), the same in any order. GPU builds and builds without OpenMP run `amrex::ParallelFor`, as before; GPU builds keep `ReduceOps` for the residual.
- **Effect on results:** none (any thread count, and without OpenMP).
- **Checked by Claude:** identical to 0036's runs: drop at 1, 2 and 4 threads, at 2 ranks × 2 threads, wall at 2 threads (AMReX 24.11 with OpenMP); drop at 2 threads (AMReX 26.04 with OpenMP); drop without OpenMP. Time here, drop at 1 rank: the right-hand side 2.06 → 1.33 s at 2 threads.

## 0039: OpenMP step 2: the Poisson assembly on threads (2026-12-23)

- **Commit:** "OpenMP step 2: the Poisson assembly on threads, results unchanged", on `main`
- **Item:** Round 3, the OpenMP build, step 2 (`docs/r3-openmp.md`, section 9.3)
- **Files:** `Src/MLPoisson/MLPoisson_solve.cpp` (the assembly, the coarse/fine stencil lookup), `Src/LinearSolver/IJRowBuffer.H` (chunks); `docs/r3-openmp.md` (section 9.3); `PROGRESS.md`; `CHANGES.md`.
- **What and why:** the assembly is 3 % of `drop-small` and 6 % of `wall-small` at 1 rank (p0033).
  - **Rows on threads:** each box's rows are built plane by plane, each plane by one thread into its own chunk, and the chunks are appended in plane order. hypre gets the arrays of the one loop.
  - **The stencil cache:** the coarse/fine ghost stencils come from a cache filled on first use. Until a whole assembly of a level has filled it, it is filled inside a critical section. After that, lookups take no lock; a cell new to the matrix since then computes its stencil on the side, and it joins the cache after the box.
  - **What stays on one thread:** the pinned-row count is an integer sum; the per-box set-up and hypre's own assembly and solve are not threaded.
- **Effect on results:** none (any thread count, and without OpenMP).
- **Checked by Claude:** identical to 0036's runs: drop at 1, 2 and 4 threads, wall at 2 and 4 threads, drop at 2 ranks × 2 threads (AMReX 24.11 with OpenMP); drop at 2 threads (AMReX 26.04 with OpenMP); drop without OpenMP; `poisson.index_cache = 0` at 2 threads against 1. Time here: the drop's assembly 0.74 → 0.63 s at 2 threads, the wall's 3.06 → 2.81 s.

## 0040: OpenMP step 2: velocity steps, intercepts and modal rows on threads; where step 2 stands (2026-12-23)

- **Commit:** "OpenMP step 2: velocity steps, intercepts and modal rows on threads, results unchanged", on `main`
- **Item:** Round 3, the OpenMP build, step 2 (`docs/r3-openmp.md`, sections 9.4 and 9.5)
- **Files:** `Src/Utility/ThreadFor.H` (`threadBoxFor`), `Src/incFSI/incFSI_PredictVel.cpp`, `Src/incFSI/incFSI_CorrectVel.cpp`, `Src/incFSI/incFSI_interface.cpp` (`GhostCellIdentification`, `SpHModalAnalysis`); `docs/r3-openmp.md` (sections 9.4, 9.5, status); `PROGRESS.md`; `CHANGES.md`.
- **What and why:** the next loops of the profiles, each 0.1–1.6 % of a run:
  - **the velocity steps** (predictor, corrector, cell/face averages, the pressure equation's right-hand side), by slabs of planes per thread (`threadBoxFor`);
  - **the intercepts,** plane by plane with lists appended in order;
  - **the modal-analysis rows;**
  - **variables made per cell:** two loops used variables shared by all cells (written, then read, in each cell); they are now each cell's own.
  Freeing the previous step's intercept records, the larger part of the intercept region, stays on one thread: done on threads it was 3 times slower (allocator locks).
- **Notes:** section 9.5 says where step 2 stands, what the Threadripper run should be, and what to send back. In p0033 at 1 rank our threaded loops cover about 62 % of `drop-small` and 40 % of `wall-small`; hypre (24 % and 48 %) is the limit until step 5.
- **Effect on results:** none (any thread count, and without OpenMP).
- **Checked by Claude:** identical to 0036's runs: drop at 1, 2 and 4 threads, at 2 ranks × 2 threads, wall at 2 threads (AMReX 24.11 with OpenMP); drop and wall at 2 threads (AMReX 26.04 with OpenMP); drop without OpenMP. 2 threads against 1: drop at `max_grid_size` 32, `drop-small` on one level at 64 (the threaded intercept path).

## 0041: The original code's runs recorded; both switches on in the small test inputs (2026-12-23)

- **Commit:** "The original code against today's; both ghost switches on in the small test inputs", on `main`
- **Item:** records; Round 3, the Threadripper run of step 2
- **Files:** `Exec/results-oldcode/` (new: your profiles, memory logs and compares of the original code), `docs/original-code.md` (new), `docs/README.md`; `Exec/Bubble-Drop/tests/inputs.drop-small`, `Exec/Bubble-wall/tests/inputs.wall-small`; `docs/r3-openmp.md` (section 9.5); `PROGRESS.md`; `CHANGES.md`. No change in `Src/`.
- **The original code** (`wall-small`, Threadripper): 645.5 → 112.6 s at 1 rank and 165.6 → 33.65 s at 8 ranks (p0033); process peak 3,461 → 4,773 MB and, on the busiest of 8 ranks, 493 → 747 MB; results the same within the solver's tolerance. Local runs with each kind of stored data switched off put about a quarter of the time saved down to memory (an estimate).
- **The test setting (your decision):** `ghost.bc_fill_beside_box = 1` and `ghost.fallback_avg_fix = 1` in the two small inputs files. The code's defaults stay 0; the `-medium` inputs are unchanged.
- **Effect on results:** none in the code. The `drop-small` runs change, as recorded in 0036, so their first compare with p0033 is DIFFERENT on purpose; `wall-small` does not change.
- **Checked by Claude:** with both on, AMReX 24.11 with OpenMP, 4 steps: the local drop at 1, 2 and 4 threads and 2 ranks × 1 and 2 threads, `wall-small` (5 levels) and `drop-small` at 1 and 2 threads, all identical across thread counts; the wall identical to before the threading.

## 0042: OpenMP step 2: the cut-cell fits at more than one rank; threads in the SLURM script; the cluster plan (2026-12-23)

- **Commit:** "OpenMP step 2: the distributed cut-cell fits on threads, results unchanged", on `main`
- **Item:** Round 3, the OpenMP build, step 2 (`docs/r3-openmp.md`, sections 9.6, 10 and 11)
- **Files:** `Src/incFSI/incFSI_interface.cpp` (`distributeCutFitWeights`, `remoteEvalCutFits`); `Exec/Bubble-Drop/tests/slurm_test.sh`, `README.md`; `inputs.drop-medium`, `inputs.wall-medium`; `docs/r3-openmp.md`; `PROGRESS.md`; `CHANGES.md`.
- **What and why:** your p0041 profiles showed that at 8 ranks threads gave only 12–19 %. With more than one rank the cut-cell fits are spread over all ranks by routines that 0037 had not threaded (13.9 of the drop's 39.4 s, 5.1 of the wall's 33.2 s), and the note wrongly said that only exchanges were left. Their four loops (stencil search and task description, the helper's fits, the right-hand sides, the helper's solves) now run on threads. Every item's place in the MPI buffers is set before the loop, so the buffers are those of the one loop; MPI stays outside threaded loops.
- **`slurm_test.sh`:** `--cpus-per-task` sets the threads per rank, each rank bound to its own cores. One thread per rank is launched exactly as before.
- **The `-medium` inputs** set `ghost.bc_fill_beside_box = 1` and `ghost.fallback_avg_fix = 1`, like the small ones since 0041. The code's defaults stay 0.
- **Effect on results:** none in the code. `drop-medium` changes through its inputs.
- **Checked by Claude:** identical to 0036's code: drop at 2 ranks × 1, 2, 3 threads, wall at 2 ranks × 1, 2 threads, the other modes of these routines, both switches on, AMReX 26.04 with OpenMP at 2 × 2, and without OpenMP. The SLURM script with a stand-in job on one machine; not on a cluster, and the code not with GCC 8.3.

## 0043: OpenMP step 5: a test of hypre built with OpenMP, for the Threadripper (2026-12-24)

- **Commit:** "Step 5: a script to test hypre with OpenMP on the Threadripper", on `main`
- **Item:** Round 3, the OpenMP build, step 5 (`docs/r3-openmp.md`, section 12)
- **Files:** `Exec/test_hypre_openmp_on_threadripper.sh` (new); `.gitignore`; `docs/r3-openmp.md`; `PROGRESS.md`; `CHANGES.md`. Nothing in `Src/`: an executable built from 0042 is current.
- **What and why:** the cluster is down for some days, so step 5 starts on the Threadripper. The script links the last build's objects against a second hypre, runs a set of ranks × threads with it, and collects times, GMRES iterations and compares. `run.exe` is left as it was.
- **Found on the way:** hypre's `--with-openmp` builds a library without threads, and without a warning, when `CFLAGS` is given without `-fopenmp`. The note has the working configure line; the script refuses such a library.
- **Effect on results:** none; today's hypre stays the one that patches are tested with. The OpenMP hypre is identical at 1 thread, moves results like another rank count at several, and from 3 threads on is not repeatable to the last bit.
- **Checked by Claude:** the script end to end in a copy with small inputs (2 cores: 2 × 1, 1 × 2 with both hypres, 1 × 2 bound), and its stops: a hypre without threads, a `build-local.sh` that ignores `HYPRE_DIR`, a failed link. `run.exe` unchanged each time. Not tested: 32 cores, and your `build-local.sh`.

## 0044: OpenMP step 5: your Threadripper results with hypre on threads; bound runs and larger boxes in the script (2026-12-24)

- **Commit:** "Step 5: Threadripper results; binding and larger boxes next", on `main`
- **Item:** Round 3, the OpenMP build, steps 4 and 5 (`docs/r3-openmp.md`, sections 12.4 to 12.6)
- **Files:** `Exec/test_hypre_openmp_on_threadripper.sh`; `docs/r3-openmp.md`; `PROGRESS.md`; `CHANGES.md`. Nothing in `Src/`: an executable built from 0042 is current.
- **Results:** with the OpenMP hypre and binding, 8 ranks × 4 threads take 14.1 s (drop) and 11.8 s (wall), against 22.5 and 25.7 s with today's hypre and 13.0 and 12.3 s for 32 ranks. The controls at 1 thread are identical.
- **The script:** `--set "name=value"` with `--label` for runs with other inputs (larger boxes); the summary is added to instead of overwritten; runs are compared with the 8 × 1 run of p0042 instead of the call's first run.
- **Effect on results:** none in the code.
- **Checked by Claude:** the new options end to end in a copy with small inputs, 2 cores.

## 0045: The cut-cell fits in reduced form, behind a switch (2026-12-24)

- **Commit:** "The cut-cell fits in reduced form, ghost.cut_fit_cache = 3 (off by default)", on `main`
- **Item:** Round 3, R3-14 (GPU-friendly fits) and the time and memory of the cut-cell fits; design note `docs/r3-cut-cell-poly.md`
- **Files:** `Src/ghostValueComputation/cutFitPoly.H` (new); `Src/Interface/InterceptData.H`; `Src/incFSI/incFSI_interface.cpp` (`cutFitCacheParams`, `FillInGhost`, `FillInVelocityComponents`, four new helpers); `docs/r3-cut-cell-poly.md` (new), `docs/r3-openmp.md` (section 12.5), `docs/README.md`; `PROGRESS.md`; `CHANGES.md`.
- **What and why:** at 16 ranks × 2 threads the cut-cell fits are a third of the drop's time, and at 1 rank their stored factorizations are about half of its memory. `ghost.cut_fit_cache = 3` solves the same least-squares problems in another order: the fluid cells of the stencil enter only through 35 exact integer sums, all matrices have a small fixed size, and a cut cell keeps 2–3 KB instead of about 70 KB. Every rank does its own cells, without the exchange of fits. The code works on plain arrays of fixed size, as a GPU kernel needs.
- **Effect on results:** none by default: `ghost.cut_fit_cache = 2` runs the same code as before. With 3, round-off (you agreed to this change beforehand): at most 1e-10 of a field's largest value in the test cases, with the same GMRES iterations. The columns `Max_P_Comp` and `Max_Vel_Comp` of `Data.dat` become 0.
- **Local gains** (1 rank × 2 threads, 4 steps, full size): all cut-cell fits 26.0 → 2.9 s (`drop-small`) and 10.2 → 1.0 s (`wall-small`); whole run 94.1 → 71.7 s and 98.7 → 88.1 s; process peak 5,483 → 2,877 MB and 4,796 → 3,855 MB.
- **Checked by Claude:** the default against the code of 0042, at 1 and 2 ranks, both cases, and settings 0 and 1: identical. With 3: identical at every thread count (1 and 2 ranks, AMReX 24.11 and 26.04, with and without OpenMP); against quad precision on 5,448 recorded fits; 40 steps. 1, 2 and 4 ranks agree to round-off, as today. Not tested: more than 4 ranks, and GCC 8.3.
- **Found on the way:** with a film one or two cells thick, some fits are not determined by their cells, and today's code returns amplified round-off there (note, section 6). Not touched.

## 0046: The reduced cut-cell fits on the Threadripper, and a test of their balance (2026-12-24)

- **Commit:** "Reduced cut-cell fits as the Threadripper setting; a test of their balance over the ranks", on `main`
- **Item:** Round 3; your decision of 2026-12-24 on `ghost.cut_fit_cache = 3` (0045): the setting for the Threadripper runs, the code's default only after the load balance is tested thoroughly.
- **Files:** `Exec/Bubble-Drop/tests/inputs.drop-small`, `Exec/Bubble-wall/tests/inputs.wall-small`; `Exec/test_cut_fit_balance.sh` (new); `Exec/test_this_patch_on_threadripper.sh`; `Exec/test_hypre_openmp_on_threadripper.sh`; `docs/r3-cut-cell-poly.md` (sections 7 and 9), `docs/r3-openmp.md` (section 12.6), `docs/README.md`; `PROGRESS.md`; `CHANGES.md`. No change in `Src/`.
- **What and why:**
  - The `-small` inputs set `ghost.cut_fit_cache = 3`. The code's default and the `-medium` inputs stay at 2.
  - `test_this_patch_on_threadripper.sh` compares a run only with an earlier run of the same `ghost.cut_fit_cache`; at 8 and 32 ranks the first such run is yours of 0045 (`...-t1-hypre-today-poly`). `test_hypre_openmp_on_threadripper.sh` compares with those runs by default.
  - `test_cut_fit_balance.sh` runs pairs with 2 and 3 and reports the work and the waiting per rank; `--report A B` does so for any two runs, the cluster's too.
- **Effect on results:** none in the code. The `-small` runs differ from p0042 at round-off (0045).
- **Findings** (note, sections 7 and 9): your runs on 32 cores are 31–35 % (drop) and 13–14 % (wall) faster. At 32 ranks the imbalance of the reduced fits costs 0.9 % and 1.5 % of the run. The rank that holds a cut cell does about half of what it does today, whatever the number of ranks. From your 0022 profiles I expect about 2.6 s (wall) and 2.4 s (drop) on the busiest of 96 ranks, against 26.8 and 21.1 s on every rank today.
- **Checked by Claude:** the balance test run for real on two small cases at 1 and 2 ranks, and its report on your 32-rank profiles; the choice of the earlier run in the patch test by dry runs with made-up run folders. Not tested: more ranks than cores, and the `-medium` cases.

## 0047: The newest versions in all inputs files; how to roll each one back (2026-12-24)

- **Commit:** "Newest versions in all inputs files, SETTINGS.md, README", on `main`
- **Item:** your decision of 2026-12-24 for the copy that goes to the original authors: all inputs set the newest versions, with a note on what to roll back for a separate test; MPI-only runs recommended to them.
- **Files:** `Exec/Bubble-Drop/inputs`, `Exec/Bubble-wall/inputs-Actual`, the four `tests/inputs.*`; `SETTINGS.md` (new); `README.md`; `docs/README.md`, `docs/r3-cut-cell-poly.md` (sections 7 and 9.5), `docs/r3-openmp.md` (sections 9.5 and 11.3); `PROGRESS.md`; `CHANGES.md`. No change in `Src/`.
- **What and why:**
  - All six inputs files set `ghost.cut_fit_cache = 3`, `ghost.bc_fill_beside_box = 1` and `ghost.fallback_avg_fix = 1`. New in the two production files (all three) and in the `-medium` ones (the first). The code's own defaults stay 2, 0 and 0, so another inputs file runs as before.
  - `README.md` described folders that are not in this repository, named AMReX 24.05 and left out Boost. It now matches the repository.
- **AMReX must be 24.08 or later:** 24.05, which the README named, has an error in `FaceDivFree` (y and z velocities between levels; AMReX's change 4048). Local wall case, 2 ranks, 4 steps: velocities differ from those with 24.11 by up to 2.2e-4 of the largest. With that one header of 24.11 put into 24.05: identical. The drop case does not show it. Your builds (24.11, 26.04) have the fix.
- **Effect on results:** the production inputs change at round-off through the cut-cell fits, and near domain boundaries through the ghost cells (`SETTINGS.md`). The `-small` cases do not change.
- **Checked by Claude** (local, 2 ranks, 4 steps, drop and wall): each roll-back of `SETTINGS.md` alone against the newest versions; all of them together against the code of 0008: identical, on 1 rank for the drop too. Both cases built from a fresh copy, and both production inputs run on a coarser grid.
- **Results recorded:** p0045, the balance runs and their repeats (`docs/r3-cut-cell-poly.md`, sections 7 and 9.5): with MPI only on 32 ranks, `drop-medium` takes 108.9 s instead of 133.8 s.

## 0048: The accuracy of the reduced cut-cell fits measured again (2026-12-25)

- **Commit:** "Measure Max_P_Comp and Max_Vel_Comp again with the reduced cut-cell fits", on `main`
- **Item:** your request of 2026-12-25, and your rule from the same day: no measured value is removed to save time unless you ask for it (`PROGRESS.md`, at the top).
- **Files:** `Exec/test_cut_fit_balance.sh`; `Src/ghostValueComputation/cutFitPoly.H` (`velocityCoefficients`, `pressureCoefficients`); `Src/incFSI/incFSI_interface.cpp` (`measureCutFits`, called by `ErrorInterface` and `WriteInterface`), `Src/incFSI/incFSI.H`; `Src/Interface/InterceptData.H`; `SETTINGS.md`; `docs/r3-cut-cell-poly.md` (sections 2, 4 and 5), `docs/r3-openmp.md` (section 9.1); `PROGRESS.md`; `CHANGES.md`.
- **What was wrong:** since 0045, `ghost.cut_fit_cache = 3` stored the exact values that the fits should give at the interface instead of evaluating the fits. `Max_P_Comp` and `Max_Vel_Comp` in `Data.dat`, the log line "Errors, max and L2 in enforcing constraint" and the fifth column of `Output/Interface-*.dat` were 0, whatever the fits did.
- **What it does now:** the passes keep the sums they work with (40 numbers and the interface pressures per cut cell). Once per step the coefficients of both polynomials are solved for from them, and the polynomials are evaluated at the crossings, as the older settings do. The time shows as `incFSI::measureCutFits()` in the profile.
- **Effect on results:** none on the solution. With setting 3 these outputs hold the measured values, so `compare_runs.sh` reports `Data.dat` as different in these two columns against runs of 0045 to 0047 with setting 3. Settings 0 to 2: unchanged.
- **Also corrected:** `docs/r3-openmp.md`, section 9.1, said that a singular cut-cell fit ends in the plain average. It does not: the flag that would step it down, `Sing_`, is never set, in the first version of the code either.
- **The other outputs were checked too:** every print statement and output file of the first version is still in the code, and no other column of `Data.dat` became zero in either case. Two error checks of the level-set loops ("Trouble in defining mask for tube T") work only in debug builds of AMReX since 0026; they could no longer trigger, because the list of cells is made from that mask.
- **The cost:** 1.0 s of 75 s in `drop-small` (1.4 %) and 0.2 s of 95 s in `wall-small` (0.3 %), 1 rank × 2 threads, 4 steps, two runs each. About 0.35 KB per cut cell.
- **`Exec/test_cut_fit_balance.sh`** counts the new region as cut-cell work in its report.
- **Checked by Claude** (local, drop and wall, 4 steps):
  - Solution, modes files and every other column identical to 0047 with setting 3 at 2 ranks × 1 and 2 threads, and at 1 rank × 1 and 2 threads with AMReX 26.04; setting 2 identical in everything.
  - The measured values are the same at 1, 2 and 3 threads, with and without OpenMP; at 2 ranks × 2 threads and with 26.04 they are there as well.
  - They are at the level of setting 2 and of the code of 0008 (table in the note, section 5). The measured polynomials are the ones the solver uses, and an error of one millionth of the distance in where they are evaluated raises `Max_P_Comp` to 4e-7 and 5e-6.
  - Not tested: more than 2 ranks, and GCC 8.3.

## 0049: A Slurm test script for the Rudra cluster (2026-12-29)

- **Commit:** "slurm_test_rudra.sh: the test pair on the Rudra cluster", on `main`
- **Item:** your request of 2026-12-26 and 2026-12-29.
- **Files:** new `Exec/Bubble-Drop/tests/slurm_test_rudra.sh` (and a link to it in `Exec/Bubble-wall/tests/`); `Exec/Bubble-Drop/tests/README.md`; `PROGRESS.md`; `CHANGES.md`.
- **What it does:** the same as `slurm_test.sh` (a pair of runs and their compare, or one run with `RUNS=1`, extra settings after the tag), with the job settings and environment of your job script on that cluster: partition `terai`, 2 nodes × 48 ranks by default, `--mem=184320M`, 1 h; hypre 3.1.0, Eigen and Boost from spack, `HYPRE_DIR/lib64` on `LD_LIBRARY_PATH`; `mpirun -n`. It runs `./run-0048.exe` unless `EXE` names another executable. A failed `spack load` stops the job before any run.
- **Effect on results:** none (no change in `Src/`). `slurm_test.sh` for the old cluster is unchanged.
- **Checked by Claude:** syntax; locally with the spack lines replaced by stand-ins: a pair at 2 ranks (identical), one run with `EXE` set, the usage text, a missing executable, and threads with a build without OpenMP (stops with its message). Not tried: the spack lines themselves, and threads on that cluster (they use Open MPI's options).

## 0050: Cut-cell fits that cannot be solved step down to a lower order, behind `ghost.singular_check` (2026-12-29)

- **Commit:** "Cut-cell fits that cannot be solved take a lower order, behind ghost.singular_check", on `main`
- **Item:** your go-ahead and your four decisions of 2026-12-29 (plan: project doc `claude/fix-plan-singular-fits-and-64bit.md`). **A change of results where the liquid is one or two cells thick,** discussed beforehand; none elsewhere.
- **Files:** new `Src/ghostValueComputation/fitLadder.H`, `Src/incFSI/incFSI_orderDrops.cpp`, `docs/singular-fits.md`, `Exec/Bubble-Drop/tests/inputs.drop-film`; `Src/ghostValueComputation/` (`ghostVelocity`, `ghostPressure`, `leastSquares.H`, `constraintLeastSquares.H`, `cutFitPoly.H`); `Src/Interface/InterceptData.H`; `Src/incFSI/incFSI_interface.cpp`, `incFSI.H`; all inputs files; `SETTINGS.md`; `docs/README.md`, `docs/r3-openmp.md`; `Exec/Bubble-Drop/tests/README.md`; `PROGRESS.md`; `CHANGES.md`.
- **What was wrong:** the fits step down to a lower order `if (Sing_)`, but no fit ever set `Sing_`, in any version of the code. A fit that its cells do not determine was kept, as NaN or as amplified rounding noise.
- **`ghost.singular_check = 1`:** every fit reports whether it can be solved (smallest relative pivot above 1e-8); one commented loop goes down from the first choice to the plain average. Cells fitted without the interface conditions add no viscous stress to the interface pressure; that value was never set there, so memory contents went in.
- **`recursive_order_drop.dat`:** every cut cell whose fit has an order below `PORDER`, one line per cell, field and set of cut cells, with a line of totals after them. `ghost.singular_check_list = 0` writes the totals only.
- **Default 0:** the old nested ifs, unchanged, with a comment that they are dead. All inputs files set 1.
- **Also:** the flag of `fillOuterLayerVelocity` starts at false (it was read uninitialised). The outer layers' fits are unchanged; those that do not determine a quadratic are counted in the same file.
- **Effect on results:** with 0, none. With 1, none unless a cell drops.
- **Checked by Claude** (local; details in the note, section 5):
  - 0 against 0049: identical, drop at 1 and 2 ranks, wall at 2 ranks, also with `cut_fit_cache = 2`. 1 against 0: identical in the same runs and with AMReX 26.04; nothing listed.
  - 20,529 made-up cut cells: the 1,672 velocity and 1,965 pressure fits that cannot be solved drop, no NaN is left.
  - `inputs.drop-film`, a film less than one cell thick: 0 stops with `inf/nan in ghost vel`, 1 runs and lists 336 of 6,720 cut cells per field. The list is the same at 1 and 2 ranks, 1 and 2 threads and with `cut_fit_cache` 0 to 3; results agree within 1e-9.
  - Not tested: more than 4 ranks (4: `drop-film` only, with 0051), GCC 8.3, a real run that goes through a needle.

## 0051: Global cell numbers in hypre's own type: grids of more than 2^31 cells (2026-12-29)

- **Commit:** "Global cell numbers in hypre's own type, for more than 2^31 cells", on `main`
- **Item:** your go-ahead of 2026-12-29 (plan: project doc `claude/fix-plan-singular-fits-and-64bit.md`).
- **Files:** new `Src/Header/CellNumber.H`, `docs/64-bit-cell-numbers.md`; `Src/MLTraverseIndex/`, `Src/MLPoisson/`, `Src/LinearSolver/`, `Src/Stencil/`; `Src/incFSI/incFSI.H`, `incFSI_interface.cpp` (the counts of `ErrorFile`); `README.md`; `docs/README.md`, `docs/r1-8-amrex-hypre-guide.md`; `PROGRESS.md`; `CHANGES.md`.
- **What was wrong:** the numbers of the pressure system's rows were 32-bit integers, as in the original. Above 2,147,483,647 cells they wrapped round; the run stopped with "negative column index".
- **What it does now:** they are `HYPRE_BigInt` everywhere: 32-bit with the usual hypre, 64-bit with a hypre built with `--enable-mixedint`. A system that does not fit stops with its size and what to do.
- **Building against another hypre needs `deepclean`:** make does not notice the change.
- **Also fixed, in the original too:** `last_plt` and `last_chk` had no starting value, so a run could end without its final checkpoint or plot file, without a message. It showed in 3-step runs with AMReX 26.04. They start at -1 now.
- **New test setting:** `hypre.first_row` (default 0), the number of the first row. With 3000000000 a small grid tests the 64-bit numbers.
- **Effect on results:** none.
- **Checked by Claude** (local, AMReX 24.11, hypre 2.32.0; note, section 5): `drop-small`, `wall-small` (6 levels) and `drop-film` at 2 ranks identical to 0050 with the usual hypre, with a 64-bit hypre, and with that hypre and rows from 3,000,000,000; `drop-film` also at 4 ranks. AMReX 26.04 with the usual hypre: `drop-small` and `drop-film` identical to 0050. Not tested: a real grid beyond 2^31 cells, hypre 3.1.0, more than 4 ranks, singular systems without a pin point.

## 0052: Build toolkit: `Tools/build.sh` and the header libraries in `External/` (2026-12-31)

- **Commit:** "Build toolkit: Tools/ and External/", on `main`
- **Item:** your request and decisions of 2026-12-30 and 2026-12-31 (project doc `claude/build-toolkit-plan.md`).
- **Files, all new:** `Tools/` (start with `Tools/README.md`), `External/` (`External/README.md`), `Exec/.gitignore`, `.gitattributes`. Of the existing files only `PROGRESS.md` and `CHANGES.md` changed. Plain `make` and the `GNUmakefile`s are as before.
- **`Tools/build.sh [prof] [omp]`:** loads the machine's compiler and MPI, looks for AMReX and hypre in broad folders, builds a missing one in `<softwares>/bubble-deps`, and calls the usual `GNUmakefile` of both cases with these paths. Programs: `Exec/<case>/run-<flavour>-<commit>.exe`, each with a record beside it.
- **Nothing is run.** Compiling and linking the main program is the check. `--test-run` starts a short test afterwards, as a job where there is Slurm; off by default.
- **`Tools/check.sh`** shows every install that was found, which one is used, and why the others do not fit. It changes nothing.
- **`Tools/submit_test.sh`:** one command for test jobs on every machine, with threads too. The scripts in `tests/` stay as they are and are used by it.
- **Machine files** for Param Pravega (AMReX 24.11, hypre 2.32.0), Rudra (26.09, 3.1.0) and the Threadripper (26.04, 2.30.0). They write account-wise: `/scratch/$USER/softwares` first, then `$HOME/softwares`; on the Threadripper `/data/mahesh/softwares` first.
- **`External/`:** Eigen 3.4.0 (your archive; its checksum is that of the official release), Boost.Math 1.79.0, Algoim `da1d814`. Unchanged headers with licences and checksums; no submodules.
- **Effect on results:** none (no change in `Src/`).
- **Checked by Claude** (local, GCC 13.3, Open MPI 4.1.6, 2 cores):
  - Against plain `make` with the same AMReX and hypre, Ubuntu's Eigen 3.4.0 and the full Boost: `drop-small`, `drop-film` and `wall-small` at 2 ranks identical.
  - The version pairs of all three machines build, hypre with 64-bit numbers built by the toolkit each time. `omp prof` (26.04 and 2.30.0): `drop-small` identical at 1 and 2 threads. `drop-film` identical with 24.11 / 2.32.0 and 26.09 / 3.1.0.
  - From a fresh clone and from a tar copy without git.
  - Refused with the right reason: installs with another MPI, another GCC, no static library, 32-bit numbers, debug, missing files, unfinished, or configured again after they were built; a changed file in `External/`; a download with the wrong commit.
  - A changed library file, header or compiler flag recompiles; an interrupted build leaves no lock.
  - The job route with a stand-in for `sbatch`.
- **Not tested:** the real clusters and the Threadripper: their modules, the search in their folders, GCC 8.3, 11.5 and 15.2, bash 4.2 and git 1.8.3, real Slurm jobs.

## 0053: Build toolkit: a flavour with threads in hypre too, `omp-hypre` (2026-12-31)

- **Commit:** "Build toolkit: flavour omp-hypre", on `main`
- **Item:** your decision of 2026-12-31.
- **Files:** `Tools/` (`needs.sh`, `common.sh`, `build.sh`, `check.sh`, `job_test.sh`, `README.md`); `docs/r3-openmp.md` (section 12.6); `PROGRESS.md`; `CHANGES.md`.
- **`Tools/build.sh omp-hypre`** (with or without `prof`): OpenMP in our code, AMReX and hypre. **hypre keeps its 64-bit cell numbers.** The program is `run-omp-hypre-….exe`, the library folder ends in `_64bit_omp`. The other flavours are unchanged.
- **The check looks into the library:** a hypre configured with OpenMP but compiled without `-fopenmp` has no threaded loop and gives no warning (`docs/r3-openmp.md`, 12.1). It is refused now.
- **`Tools/submit_test.sh`** says so when it compares two runs of such a program at more than 2 threads: they differ in the last digits.
- **Effect on results:** none for the other flavours. With this one, results change at round-off with the number of threads, and from 3 threads on from run to run, as noted in `docs/r3-openmp.md`, 12.2.
- **Checked by Claude** (local, 2 cores, 1 rank unless noted):
  - All three version pairs build: 24.11 / 2.32.0, 26.04 / 2.30.0, 26.09 / 3.1.0.
  - `drop-small` at 1 thread: identical to a build with hypre without OpenMP, all three pairs.
  - `drop-small`, 2 threads against 1 (26.04 and 26.09): at most 4e-11 in the pressure. `wall-small` (26.04), both hypres at 2 threads: at most 4e-7 in pressures of about 100.
  - 64-bit numbers with threads (26.04): rows from 3,000,000,000 (`hypre.first_row`) and from 0 identical at 2 threads.
  - 2 ranks (24.11 / 2.32.0), `drop-small`: identical at 1 thread; 2 × 2 against 2 × 1 at most 4e-11 in the pressure; 2 × 2 with rows from 3,000,000,000 and from 0 identical.
- **Not tested:** the clusters and the Threadripper; more than 2 ranks with this hypre; speed (no change expected against the OpenMP hypre you built by hand).

## 0054: Many test runs in one job, and the lists for the last OpenMP runs (2026-12-31)

- **Commit:** "Tools: lists of test runs in one job", on `main`
- **Item:** your request of 2026-12-31: the full list of OpenMP runs, and a sweep of `amr.max_grid_size` on 2 nodes, before the GPU port.
- **Files:** new `Tools/submit_list.sh`, `job_list.sh`, `run_table.sh`, `Tools/lists/` (6 lists); `Tools/common.sh`, `job_test.sh`, `machines/*.sh`, `README.md`; `Exec/.gitignore`; `docs/r3-openmp.md` (new section 13); `PROGRESS.md`; `CHANGES.md`.
- **`Tools/submit_list.sh <list>`** runs all tests of a list in one job on the same nodes, compares them as the list says, and collects tables, logs and comparisons in `Exec/results-<list>-<machine>/`. Submitted again, it skips finished runs. The programs are fixed when it is submitted. A line `delete-fields` removes the checkpoints of a case once all its runs are finished and compared (3 to 5 GB each).
- **`Tools/run_table.sh`** prints time, hypre, ghost cells, fits, memory and the real number of boxes per level for any runs.
- **Placement of threaded runs changed,** also in `submit_test.sh`: `--map-by ppr:<n>:socket:PE=<threads>`, so that neighbouring ranks share a socket with Open MPI 4 too. Ranks were bound to the right number of cores before as well.
- **Effect on results:** none (no change in `Src/`).
- **Checked by Claude** (local, 2 cores): lists with both cases, a failing run, a second submission, the clean-up; all five cluster lists with `--dry-run` for Param Pravega and Rudra; the placement of every shape in the lists on simulated nodes of 2 × 24 cores (Open MPI 4.1.6 and 5.0.10).
- **Not tested:** a real Slurm job; the run times of the lists are estimates.

## 0055: Compare checkpoints without Python; results of the first OpenMP list (2026-12-31)

- **Commit:** "Tools: compare checkpoints without Python", on `main`
- **Item:** your results of `openmp-1-check.txt` on Param Pravega (`docs/r3-openmp.md`, section 13).
- **Files:** new `Tools/compare_checkpoints.cpp`, `Tools/lists/openmp-1b-cells.txt`, `Exec/results-openmp-1-check-parampravega/`; `Tools/common.sh`, `submit_list.sh`, `job_list.sh`, `submit_test.sh`, `job_test.sh`, `README.md`, `lists/`; `docs/r3-openmp.md`; `PROGRESS.md`; `CHANGES.md`.
- **What was wrong with 0054:** the lists compared checkpoints with the scripts in `tests/`, which need numpy. Without it they compare raw files and report DIFFERENT even for equal data, and the list then deleted the checkpoints.
- **`compare_checkpoints <run A> <run B>`** needs only the compiler. Same boxes: bit for bit, ghost cells included. Other boxes: every valid cell with the one at the same place. It is compiled at submission, so a problem shows before the job runs.
- **Checkpoints are deleted only when every run of the case finished and every comparison worked.** `verdicts.txt` has one line per comparison.
- **The scripts in `tests/` are unchanged.**
- **Effect on results:** none (no change in `Src/`).
- **Checked by Claude** (local): the same numbers as `chk_diff.py` (same boxes) and `chk_layout_diff.py` (other boxes, 6 levels); a single flipped bit in a valid cell and in a ghost cell, a shortened file and missing checkpoints are reported as such; a list with all outcomes, submitted twice.
- **Not tested:** GCC 8.3, checkpoints of the `-medium` size.

## 0056: `ErrorFile` continues its Rayleigh–Plesset solve instead of starting at t = 0 in every step (2026-12-31)

- **Commit:** "ErrorFile: continue the Rayleigh-Plesset solve", on `main`
- **Item:** your request of 2026-12-31; part of R1-6.
- **Files:** `Src/incFSI/incFSI_interface.cpp` (`ErrorFile`), `Src/incFSI/incFSI.H`; `PROGRESS.md`; `CHANGES.md`.
- **Before:** every call solved the equation from t = 0 to the present time with steps of 1e-5, on every rank. At t = 2.45 that is 245,000 steps of seven stages, of which about 12 are new.
- **Now:** four variables of the class (`RP_t`, `RP_R`, `RP_y`, `RP_R_outer`) keep where the last call stopped, for as long as the run lives. The first call starts at t = 0, later ones continue. They are not in the checkpoints: a restarted run solves from t = 0 once.
- **`do ... while` became `while`:** the last call may already have passed the present time (time steps shorter than 1e-5). The old loop would then take one step too many. `RP_R_outer` is kept because the lines after the loop use its last value.
- **Nothing else changed:** the coefficients, the step of 1e-5, where the solve stops, and when `Data.dat` is written.
- **Effect on results:** none, bit for bit. The steps are the same ones, each done once.
- **Expected gain:** `ErrorFile` was 87 s of 2,853 s (3 %) in case 1 from t = 2.44 to 2.47, equal on all 768 ranks. Its share grew with the simulated time; now it does not.
- **Checked by Claude:**
  - The solve alone, old and new code cut from the source files, 5 parameter sets (those of the tests, of two of your input files, an oscillating pressure), 33,000 calls with time steps from 1e-8 to 1e-2, also starting late as after a restart: all eight values identical in every call. With `do ... while` kept, 2,903 of 3,000 calls with short steps would differ.
  - The solver (2 ranks, AMReX 24.11): `drop-small`; `drop-small` restarted at step 5; `drop-film` with 30 time steps below 1e-5. Checkpoints with ghost cells, `Data.dat` and modes identical to the version before.
  - Time of one solve at t = 2.456: 0.13 s before, 8e-7 s now.
- **Not tested:** a long production run; the total gain there is an expectation.

## 0057: The matrix assembly and the cut-cell search in the form that threads and GPUs need; what is ready for the GPU (2026-12-31)

- **Commit:** "Matrix assembly and cut-cell search: mark, count, fill; GPU scan", on `main`
- **Item:** your request of 2026-12-31; R3-13, R3-14, R3-15.
- **Files:** `Src/MLPoisson/MLPoisson_solve.cpp`, `Src/LinearSolver/IJRowBuffer.H`, `Src/LinearSolver/HypreIJ.cpp`, `Src/incFSI/incFSI_interface.cpp` (`GhostCellIdentification`), `Src/Interface/InterceptData.H`, `Src/Utility/ThreadFor.H`; `docs/r3-gpu-scan.md` (new), `docs/README.md`, `docs/r3-openmp.md`; `Tools/lists/openmp-4-after-0057.txt` (new); `PROGRESS.md`; `CHANGES.md`.
- **Why:** with 4 ranks × 24 threads these two loops took 10.6 s (drop) and 19.0 s (wall) of a run, against 1.1 and 1.9 s with 96 ranks. Threads built pieces and then took turns to append them; some parts ran on one thread.
- **Now, "mark, count, fill":** every cell decides for itself whether it is in the list, a running sum gives each entry its place, and all entries are written at once, in any order. The lists and the matrix come out in the order of the plain loop, for any number of threads. The note explains it (section 4).
  - **Matrix:** the usual rows (seven entries) are written straight to their place. Rows next to a cut cell, another level or the domain's edge are built as before, each thread in a buffer of its own, then copied to their place.
  - **Cut cells and layers:** `cellLists` in `ThreadFor.H` finds them; the crossings of all cut cells of a rank are then computed as one list.
- **Cut-cell records are reused.** Every step gave back several small arrays per cut cell and asked for them again, and threads waited for each other there. Now a record is emptied and keeps its memory (`InterceptData::renew`).
- **`LinearSolver.hypre_inputs_check = true`** (your inputs) works as before: a row with a bad value takes the old path, which reports it and stops.
- **Effect on results:** none, bit for bit. One difference that no test shows: with `ghost.singular_check = 0` a new record starts with zeros instead of what the memory held before.
- **Time, one core, MPI only** (3 steps, old and new in turn, twice): assembly 3.0 → 2.9 s (drop) and 5.8 → 5.0 s (wall); cut-cell search 0.70 → 0.33 s and 0.30 → 0.12 s; layers unchanged. The gain with many threads is not measured yet: that needs the cluster (`Tools/lists/openmp-4-after-0057.txt`).
- **The scan** (`docs/r3-gpu-scan.md`): every region sorted by how ready it is for the GPU, with its time, the limits this sets, the loops that still need threads, and an order of work.
- **Checked by Claude,** all against `fae452a`, checkpoints with ghost cells, `Data.dat` and modes identical:
  - `drop-small` and `wall-small`, MPI only, 1 and 2 ranks (AMReX 24.11, hypre 2.32.0).
  - The same with OpenMP: 1 rank × 2 threads against the old code on 1 thread; `drop-small` 2 ranks × 2 threads against 2 × 1 (AMReX 26.04, hypre 2.30.0).
  - `drop-film` with `ghost.cut_fit_cache` 0, 1, 2 and 3, and with the fits shared among ranks (`cut_fit_distribute`, `cut_fit_remote`), both builds.
  - Both small cases with `ghost.singular_check = 0`, 2 steps.
- **Not tested:** more than 2 cores; a run on a GPU (there is none here).

## 0058: GPU port, steps 1 and 2: the ready loops, boundary conditions, coarse/fine ghost cells, solution and cell numbers as kernels (2027-01-01)

- **Commit:** "GPU port, steps 1 and 2: loops, boundary conditions and cell numbers as kernels", on `main`
- **Item:** your request of 2026-12-31, steps 1 and 2 of `docs/r3-gpu-scan.md`, section 8; R3-13, R3-14.
- **Read first:** `docs/r3-gpu-port.md`. It explains every change below, the rules for a kernel, and the checks.
- **Files, new:** `Src/Utility/KernelTools.H`, `Src/PhysBCFill/BoundaryTable.H`, `Src/PhysBCFill/HostBndryFuncFab.H`, `docs/r3-gpu-port.md`.
- **Files, changed:** `Src/Utility/` (`ThreadFor.H`, `FineCover.H`, `CFMask.cpp`, `Utility.cpp`, `amr_utility.cpp`), `Src/PhysBCFill/PhysicalBCFill.H`, `Src/Interface/` (`Interface.H`, `Interface.cpp`, `InterfaceAdvect.cpp`, `LevelSetKernels.H`, `Bubble.cpp`, `Sphere.cpp`, `Cylinder.cpp`, `Foil.cpp`), `Src/incFSI/` (`incFSI.H`, `incFSI.cpp`, `incFSI_AMR.cpp`, `incFSI_BCs.cpp`, `incFSI_CorrectVel.cpp`, `incFSI_PredictVel.cpp`, `incFSI_interface.cpp`, `incFSI_io.cpp`), `Src/MLPoisson/` (`MLPoisson.H`, `MLPoisson.cpp`), `Src/MLTraverseIndex/MLTraverseIndex.cpp`, `Src/LinearSolver/` (`LinearSolver.H`, `LinearSolver.cpp`, `HypreIJ.H`, `HypreIJ.cpp`); `docs/README.md`; `PROGRESS.md`; `CHANGES.md`.
- **Step 1, loops that were nearly ready.** The formulas are untouched. Each kernel now gets copies of the numbers it needs instead of reaching into the solver object on the CPU; stops inside a loop became flags that the CPU checks after it; maxima and sums became reductions. Most of these loops had no threads and have them now. Sums are added in the order of the plain loop, so they do not depend on the number of threads (`orderedReduce`).
- **Step 2, loops that needed another form:**
  - **Boundary conditions:** the six hand-written loops per field are one function for all fields and faces. The boundary functions of `main.cpp`, which a GPU cannot call, are evaluated on the CPU and kept in a table. `incFSI_BCs.cpp` shrinks from 1,325 to about 150 lines.
  - **Ghost cells between levels** (`fillBoundaryFine`): one loop over a flat list, instead of three tiny loops per ghost cell.
  - **The solution** (`getSolution`): one call to hypre for all rows; each cell takes its own by its row number.
  - **The cell numbers** (`MLTraverseIndex`): mark, count, fill.
  - **Ghost cells outside the domain while a fine level is filled** from a coarser one: in a GPU build, on the CPU for now.
- **hypre on GPUs:** `HypreIJ.cpp` hands the rows over in GPU memory if hypre was built for GPUs, and gives hypre a pool of GPU memory of its own. Not part of a CPU build.
- **Effect on results:** none on the CPU, bit for bit. One message was corrected: a missing y neighbour in the collocated velocity was reported as "z component".
- **On a GPU:** agreement with the CPU to round-off, tested without a GPU (next point).
- **Checked by Claude:**
  - Against `fae452a`, byte by byte (checkpoints with ghost cells, plot files, `Data.dat`, modes): `drop-film`, `drop-small` and `wall-small`; MPI only with 2 ranks (AMReX 24.11, hypre 2.32.0) and OpenMP with 2 ranks × 2 threads (AMReX 26.04, hypre 2.30.0). All identical.
  - **The GPU version of the code, run on a CPU** through AMReX's backend for Intel GPUs: the same three cases, `drop-small` also with 2 ranks. The largest difference from the CPU version is 2 × 10⁻¹² of the field's largest value in both small cases and 2 × 10⁻⁹ in `drop-film`; two CPU runs with 1 and 2 ranks differ by 3 × 10⁻¹¹, 9 × 10⁻¹⁰ and 2 × 10⁻⁹.
  - nvcc 12.9 compiles all files for the A100 with AMReX's strict checks; every variable that a kernel takes along was listed by type.
  - Time with one core, MPI only: no region slower than before.
- **Not tested:** a real GPU; more than 2 cores.
- **Noticed, left as it is** (note, section 8): the z faces' mask in `ComputeMasks` looks at the cell below in y; the cell volume in the kinetic energy; `queryMinMax`; the second ghost layer in `PhysicalBCFill`.

## 0059: GPU port, step 4, first part: the passes of the fits near the interface as kernels over flat arrays (2027-01-01)

- **Commit:** "GPU port, step 4, first part: the fits near the interface as flat arrays, their passes as kernels", on `main`
- **Item:** your request of 2026-12-31, step 4 of `docs/r3-gpu-scan.md`, section 8; R3-14.
- **Read first:** `docs/r3-gpu-port.md`, section 7.
- **Files:** `Src/ghostValueComputation/FitStore.H` (new), `Src/ghostValueComputation/ghostVelocity.H`, `ghostVelocity.cpp`, `Src/incFSI/incFSI.H`, `Src/incFSI/incFSI_interface.cpp`, `Src/Interface/InterceptData.H`, `Src/MLPoisson/MLPoisson_solve.cpp`, `Src/Utility/ThreadFor.H`; `docs/r3-gpu-port.md`; `PROGRESS.md`; `CHANGES.md`.
- **Why:** each step makes several passes over velocity and pressure in which every cut cell and every cell of the 15 outer layers gets a weighted sum of its neighbours. These loops read and write the fields. On the CPU they would pull the fields near the interface off the GPU in every pass.
- **What:**
  - **Flat arrays:** the numbers of the fits lie in one array per quantity for all cells (`CutFits`, `LayerFits`), no longer in small arrays inside each cell's record. The record keeps a pointer to its pressure weights, for the matrix.
  - **Kernels:** the velocity pass, the pressure pass, the outer layers, and reading the stencils off the masks (as bits). Computing the fits from these bits stays on the CPU, with threads.
  - `threadForDynamic`, `cpuForDynamic` in `ThreadFor.H`: loops whose items cost unevenly; threads take a few items at a time, as these loops did before.
- **Corrects 0058:** `gridCover` became a kernel in 0058 after my last check with the CUDA compiler, inside a private function. That does not compile for CUDA (the CPU builds are not affected). Such functions are public now.
- **Effect on results:** none, bit for bit, for every setting of `ghost.cut_fit_cache` and of the outer-layer fits. In a GPU build round-off.
- **Checked by Claude:**
  - CPU, against `fae452a`, byte by byte: `drop-film`, `drop-small`, `wall-small`, MPI only (2 ranks) and OpenMP (2 ranks × 2 threads). `drop-film` also with `ghost.cut_fit_cache` 0, 1 and 2, `ghost.grid_cover = 0`, `ghost.outer_fit_patterns = 0`, `ghost.outer_fit_cache = 0` and `ghost.outer_fit_cache_verify = 1`.
  - The GPU version, run on a CPU as in 0058: the same three cases, 1 rank. Largest difference from the CPU version 1.9 × 10⁻⁹ (film), 1.6 × 10⁻¹² (drop), 1.8 × 10⁻¹² (wall), as before this change.
  - nvcc 12.9 for the A100: all files compile, and now also link into a program (0060).
  - GCC 8.5 with AMReX 24.11 accepts all changed files.
- **Time, one core, MPI only:** cut-cell fits 5.6 → 4.8 s in the drop's 4 steps and 1.9 → 1.6 s in the wall's; outer layers and their patterns unchanged.
- **Not tested:** a real GPU; more than 2 cores.

## 0060: GPU port, step 3: the flavours gpu and gpu-omp of the toolkit (2027-01-01)

- **Commit:** "Toolkit: flavours gpu and gpu-omp for Param Pravega and Rudra", on `main`
- **Item:** your request of 2026-12-31, step 3 of `docs/r3-gpu-scan.md`, section 8; R3-15.
- **Read first:** `docs/r3-gpu-port.md`, section 6, and `Tools/README.md`.
- **Files:** `Tools/nvcc_as_cxx.sh`, `Tools/lists/gpu-0-reference.txt`, `Tools/lists/gpu-1-first.txt` (new); `Tools/needs.sh`, `common.sh`, `build.sh`, `check.sh`, `submit_test.sh`, `submit_list.sh`, `job_test.sh`, `job_list.sh`, `README.md`; `Tools/machines/parampravega.sh`, `rudra.sh`, `threadripper.sh`, `generic.sh`; `docs/r3-gpu-port.md`; `PROGRESS.md`; `CHANGES.md`.
- **What:**
  - `Tools/build.sh gpu` and `gpu-omp` (each also with `prof`) build AMReX 26.12, hypre 3.1.0 and our code with CUDA. The modules are those of your files `env-pravega.sh` and `env-rudra.sh`.
  - Programs named `run-gpu*` run on the GPU nodes, one rank per GPU, with the settings that a GPU run needs.
  - A comparison in a list may name a finished run of an earlier list. So the GPU runs can be compared with CPU runs from another job.
  - Two lists for the first tests: 4 CPU runs whose checkpoints are kept, then 8 GPU runs compared with them.
- **Unchanged:** plain `make`, the `GNUmakefile`s, and what the CPU flavours build.
- **Effect on results:** none (no solver code).
- **Checked by Claude,** with CUDA 12.9 and GCC 13.3 on a machine without a GPU:
  - The toolkit downloaded and built hypre 3.1.0 and AMReX 26.12 with CUDA, and linked both cases with `gpu prof` and with `gpu-omp prof`.
  - The program starts, finds all its libraries, and stops with AMReX's message that there is no CUDA driver. That is as far as it can get here.
  - `submit_test.sh --dry-run` and `submit_list.sh --dry-run` with both clusters' machine files; the `sbatch` line of a CPU program is the same as before.
  - A small list from start to end with 1 and 2 ranks, with the GPU version that runs on a CPU (0058) in place of the CUDA program: runs, settings, table and comparison work.
- **Not tested:** the modules and paths on the two clusters; a job on a GPU node; hypre on a GPU. **Please check in the machine files:** `GPU_PARTITION=gpu`, `GPU_JOB_OPTIONS`, `GPU_CORES_PER_NODE`. I do not know these for your clusters. `Tools/check.sh gpu` prints what Slurm says about the GPU nodes.

## 0061: Matrix assembly without locks after a regrid; hypre takes the rows with threads; profile after 0057 (2027-01-01)

- **Commit:** "Matrix assembly: no locks after a regrid; hypre takes the rows with threads", on `main`
- **Item:** your results of `openmp-4-after-0057` (`Exec/results-openmp-4-after-0057-parampravega-2026-12-31/`); R3-13, R3-15.
- **Read first:** `docs/r3-openmp.md`, section 9.3 (the change) and the end of section 13 (the results).
- **Files:** `Src/MLPoisson/MLPoisson_solve.cpp`, `MLPoisson.cpp`, `MLPoisson.H`, `Src/LinearSolver/HypreIJ.cpp`; `Tools/lists/profile-after-0061.txt` (new); `docs/r3-openmp.md`, `docs/r3-gpu-scan.md`, `docs/r3-gpu-port.md`; `PROGRESS.md`; `CHANGES.md`.
- **Why:** with 4 ranks × 24 threads the wall's assembly still took 9.0 s, 6 times as long as with 96 ranks. The drop's took 1.8 s. The difference: the wall has boundaries between coarse and fine grids. Each row there needs a stencil of 2 fine and 9 coarse cells. The stencils are kept until the grids change, so only the first assembly after such a change computes them. It happened 3 times in the 25 solves of this run, and the profile shows what it costs: the first assembly alone took 2.1 s, an ordinary one 0.13 s. With 96 ranks these are 0.13 and 0.05 s.
- **What:**
  - **No lock.** In these assemblies one thread at a time computed the stencils while the others waited. Now every thread computes what it needs into a list of its own; after each level the lists are moved into the common table.
  - **No small AMReX arrays.** The nine weights of a stencil were three `FArrayBox` objects. In a build with the profiler, AMReX counts every such allocation behind a lock of its own, so removing our lock alone gained nothing. Now they are plain numbers (`MLPoisson::CoarseWts`), which is also what a GPU needs.
  - **hypre copies the rows with threads.** `HYPRE_IJMatrixSetValues` uses one thread unless told otherwise, even in a hypre built with threads. `HYPRE_IJMatrixSetOMPFlag` tells it, in OpenMP builds only. This copy is the largest part of `LinearSolver::assembleSystem()` (here about 60 %), which took 4.6 s (drop) and 9.5 s (wall) at 4 × 24, against 1.3 and 2.2 s with 96 ranks.
- **Effect on results:** none, bit for bit, for any number of threads.
- **Time here, `wall-small`, 5 solves:** the assembly 2.5 → 2.2 s on one core. The marking stage of the one assembly that computes the stencils: 0.81 → 0.48 s on one core, 0.72 → 0.29 s with 2 threads; before, the second thread gained almost nothing. hypre's copy of the rows with 2 threads: 0.50 → 0.28 s (drop) and 0.90 → 0.51 s (wall), 9 solves. With 24 threads I expect most of about 6 s (3 × 2.1 s) to go; for the cluster to show (`Tools/lists/profile-after-0061.txt`, 6 runs, about 10 minutes on 2 nodes).
- **Checked by Claude,** checkpoints with ghost cells, `Data.dat` and modes, every value identical:
  - `drop-film`, `drop-small`, `wall-small` against `fae452a`: MPI only with 2 ranks (AMReX 24.11, hypre 2.32.0), OpenMP with 2 ranks × 2 threads (AMReX 26.04, hypre 2.30.0).
  - `wall-small`: 4 threads against 1; `poisson.index_cache = 0` (no table of stencils), MPI only and with threads; `hypre.diag_offd_sizes = 0` with threads.
  - hypre built with threads, 2 threads: its threaded copy on against off, `drop-small` and `wall-small`.
  - nvcc 12.9 for the A100 and GCC 8.5 accept the changed files.
- **Not tested:** more than 2 cores; a GPU.

## 0062: GPU jobs on Rudra: partition, limits and first steps; Pravega compiles for the V100 (2027-01-01)

- **Commit:** "Toolkit: Rudra's GPU partitions, Pravega's V100", on `main`
- **Item:** your message of 2027-01-01 (Rudra first; `sinfo`, `scontrol`; Pravega has V100); R3-15.
- **Read first:** `docs/r3-gpu-port.md`, section 6.1: the first runs on Rudra, step by step.
- **Files:** `Tools/machines/rudra.sh`, `Tools/machines/parampravega.sh`, `Tools/common.sh`, `Tools/job_list.sh`, `Tools/README.md`; `docs/r3-gpu-port.md`, `docs/r3-gpu-scan.md`; `PROGRESS.md`; `CHANGES.md`.
- **What:**
  - **Rudra:** GPU jobs go to `gpu-debug` (1 to 4 GPUs, 1 hour), not to my guess `gpu`, which does not exist there. Two GPUs, all 48 cores and 180 GB of memory per node. The limits of the other partitions stand in the machine file as a comment.
  - **Param Pravega:** code for the V100 only (`GPU_ARCH=70`), which halves nvcc's work. The partition `gpu` and 40 cores per node are still my guess there.
  - **NVIDIA's HPC SDK** (Rudra's `nvhpc-hpcx-cuda13/25.11`) has an `nvcc` in `compilers/bin` as well. If that one names `compilers/` as its home, the toolkit is now taken from `cuda/<version>` beside it.
  - A list on GPU nodes also records which cores are near which GPU (`nvidia-smi topo -m`, in `gpus.txt`).
- **Effect on results:** none (no solver code).
- **Checked by Claude:**
  - The toolkit built hypre 3.1.0, AMReX 26.12 and both cases with CUDA 13.0 (`gpu-omp prof`, GCC 13.3). So far I had tested CUDA 12.9 only. The program starts and stops at the missing CUDA driver.
  - The `sbatch` commands for Rudra, by `--dry-run`: both GPU lists, one small run, and 5 nodes in `gpu-small`.
  - Both ways in which the SDK's `nvcc` may name its folder, with a mock-up of the SDK's folders.
- **Not tested:** anything on Rudra itself; a GPU.

## 0063: Rudra's `gpu-debug` takes up to 8 GPUs (2027-01-01)

- **Commit:** "Toolkit: gpu-debug on Rudra takes up to 4 nodes", on `main`
- **Item:** your table of the real limits, 2027-01-01; corrects 0062; R3-15.
- **Files:** `Tools/machines/rudra.sh` (comment only), `Tools/README.md`, `docs/r3-gpu-port.md` (section 6.1); `PROGRESS.md`; `CHANGES.md`.
- **What:** 0062 had 4 GPUs (2 nodes) as the most for `gpu-debug`, from the text shown at login. It is 8 GPUs, 4 nodes. So runs on 1 to 4 nodes all go there, and 0062's remark that 3 or 4 nodes fit no partition was wrong. The other partitions' limits stay.
- **Effect on results:** none. The scripts do as before; they never enforced these limits.

## 0064: The ghost cells outside the domain as kernels (2027-01-01)

- **Commit:** "Ghost cells outside the domain, during fills between levels, as kernels", on `main`
- **Item:** your first GPU runs, 2027-01-01 (`Exec/results-gpu-1-first-rudra-2027-01-01`); R3-15.
- **Read first:** `docs/r3-gpu-port.md`, sections 4.5 and 8.
- **Files:** new `Src/PhysBCFill/DomainGhostFill.H`; `Src/PhysBCFill/BoundaryTable.H`, `Src/PhysBCFill/PhysicalBCFill.H`, `Src/Utility/amr_utility.cpp`; removed `Src/PhysBCFill/PhysicalBCFill.cpp` and `Src/PhysBCFill/HostBndryFuncFab.H`.
- **Why:** when AMReX fills a fine level from a coarser one, our `PhysicalBCFill` set the ghost cells outside the domain, one cell after the other, on the CPU. In the first GPU run of `drop-medium` this took 105.7 of 307 s: the cells are few, but the fields had to travel to the CPU and back for them, 531 times.
- **What:**
  - **`DomainGhostFill`** sets these cells with kernels, in CPU and GPU builds alike. It goes through the same regions in the same order as before (6 faces, 12 edges, 8 corners), and within a region along lines at right angles to a face, because the outer ghost layers are computed from the inner ones. So every cell gets the number it got before.
  - **`BoundaryTable`** (0058) can now also serve boxes that reach out of the domain in several directions. It calls the boundary functions of `main.cpp` on the CPU, with threads, and hands their values to the GPU in one piece.
  - `PhysicalBCFill` only holds the kinds of boundary conditions, the boundary functions and the tables now. Its 720 lines of cell-by-cell code are gone.
- **Effect on results:** bitwise identical on the CPU.
- **Checked by Claude:**
  - **Old and new code side by side** in a small test program: random fields, boxes, ghost layers (1 to 3), boundary conditions and periodic directions, for all three velocity components and cell-centred fields. 4,000 cases, 42 million values: all bits equal, with 1 thread and with 3.
  - **The three test cases against the program before 0057** (`fae452a`): `drop-film`, `drop-small` and `wall-small` (3 steps), MPI only with 2 ranks and OpenMP with 2 × 2: checkpoints with ghost cells, plot files, `Data.dat` and modes identical.
- **Not tested:** a real GPU (the GPU version ran here on a CPU, see 0066).

## 0065: Cut cells, outer layers and fits: the fields stay on the GPU (2027-01-01)

- **Commit:** "Cut cells and layers as kernels; the fits' arrays no longer move between CPU and GPU", on `main`
- **Item:** your first GPU runs, 2027-01-01; R3-15, rest of step 4 except for computing the fits on the GPU.
- **Read first:** `docs/r3-gpu-port.md`, sections 8.1 to 8.6.
- **Files:** new `Src/Utility/HostDevice.H`, `Src/incFSI/CutCellKernels.H`; `Src/Utility/ThreadFor.H`, `Src/ghostValueComputation/FitStore.H`, `Src/incFSI/incFSI.H`, `Src/incFSI/incFSI_interface.cpp`; `Src/Utility/Utility.cpp` (a comment).
- **Why:** in the first GPU runs of the medium cases, finding the cut cells and labelling the layers took 59 s (drop) and 52 s (wall), computing the fits 27 and 50 s; on 96 cores all of it takes 3 to 4 s. These loops ran on the CPU and read fields in managed memory, so the fields moved to the CPU and back every time.
- **What:**
  - **Finding the cut cells and labelling the 15 layers** are kernels in a GPU build. The tests are the old ones, now in two small structs that CPU and GPU builds share (`CutCellMark`, `LayerMark`). In a GPU build one kernel goes over all boxes and appends the marked cells to a list; the CPU sorts it into the order of the old loop (`cellLists`, `ThreadFor.H`).
  - **The crossings in the cut cells** are still computed on the CPU, by the same code. In a GPU build a kernel first collects the level set around each cut cell (`PsiBlocks`), so the CPU never touches the field.
  - **The arrays of the fits** (`FitStore.H`) no longer lie in managed memory. Each one is either kept twice, with one copy per geometry (`Mirrored`), or lies in CPU memory that kernels can reach (`Pinned`), depending on who reads it how often (`HostDevice.H`).
  - **The patterns of the outer layers:** about 220,000 patterns per rank in the medium drop, with two small managed arrays each. Now ordinary CPU arrays, and a GPU copy to which each geometry adds its new patterns in one piece (`PatternStore`).
- **Effect on results:** bitwise identical on the CPU.
- **Checked by Claude:** together with 0066, see there.

## 0066: The matrix rows are built on the GPU (2027-01-01)

- **Commit:** "Matrix rows on the GPU, except those next to the interface or another level", on `main`
- **Item:** your first GPU runs, 2027-01-01; R3-15, step 5.
- **Read first:** `docs/r3-gpu-port.md`, sections 8.7 to 8.9.
- **Files:** new `Src/LinearSolver/DeviceRows.H`; `Src/LinearSolver/HypreIJ.cpp`, `HypreIJ.H`, `LinearSolver.H`, `IJRowBuffer.H`, `Src/MLPoisson/MLPoisson_solve.cpp`; new list `Tools/lists/gpu-2-after-0067.txt`; `docs/r3-gpu-port.md`, `docs/r3-gpu-scan.md`, `docs/README.md`, `PROGRESS.md`, `CHANGES.md`.
- **Why:** the rows were built on the CPU from the fields and then copied to the GPU, 0.8 GB (drop) and 1.7 GB (wall) per GPU and solve: 26 s (drop) and 46 s (wall) in the medium GPU runs, against 2 and 4 s on 96 cores.
- **What:**
  - **Kernels** find out each cell's kind of row and write the regular and identity rows straight into the arrays that hypre takes, in GPU memory. Each row's place follows from its number, and its first entry from a prefix sum.
  - **The CPU's threads** still build the special rows, next to a cut cell, another level or the domain's boundary, with the same code as before. They read copies of the masks and cell numbers in CPU memory; those that depend on the grids only are copied once per grid.
  - **The test for the kind of row** (`RowKind`) is one struct for CPU and GPU builds. The CPU build works as before otherwise.
  - **A new list of runs,** `Tools/lists/gpu-2-after-0067.txt`: the medium cases with this program, and with three other smoothers of hypre (note, section 8.9).
- **Effect on results:** bitwise identical on the CPU. On a GPU the rows are the same; hypre gets them in another order and sorts them, as before.
- **Checked by Claude** (0065 and 0066 together):
  - **The three test cases against the program before 0057** (`fae452a`), 3 steps, MPI only with 2 ranks and OpenMP with 2 × 2: checkpoints with ghost cells, plot files, `Data.dat` and modes bitwise identical.
  - **`drop-film` with eight other settings** (`ghost.cut_fit_cache` 0, 1, 2; `poisson.grid_cover = 0`; `poisson.index_cache = 0`; `ghost.outer_fit_patterns = 0`; `ghost.outer_fit_cache = 0`; `ghost.outer_fit_cache_verify = 1`), both builds: bitwise identical.
  - **The GPU version, run on a CPU** (note, section 10.2): agrees with the CPU version as closely as before (note, section 10.2, has the numbers).
  - **CUDA:** the toolkit builds and links both cases with CUDA 13.0 and the strict checks (`gpu-omp prof`).
  - **Time on one core,** MPI only: unchanged (note, section 10.4).
- **Not tested:** a real GPU, so neither the gain nor a crash that only a separate GPU memory can show.

## 0067: A kept AMG hierarchy also works with other smoothers of hypre (2027-01-01)

- **Commit:** "hypre: today's row norms for smoothers that store them, when the hierarchy is kept", on `main`
- **Item:** preparation for the question which smoother suits a GPU; R3-15.
- **Read first:** `docs/r3-gpu-port.md`, section 8.9.
- **Files:** `Src/LinearSolver/HypreIJ.cpp`; `CHANGES.md`.
- **Why:** the hierarchy of coarse grids is kept for up to 8 solves (`hypre.amg_reuse`). hypre's smoothers 7, 8, 11 to 14 and 18 divide each row by a number that is stored with the hierarchy, for instance the row's diagonal entry. A cell that the interface has uncovered since then had an identity row and now has a fluid row, so its stored number is far off and of the wrong sign. With smoother 18 (l1-Jacobi) such solves did not converge in 30 iterations, and the program had to make a new hierarchy and start again.
- **What:** when a hierarchy is used again, these numbers are computed again for the finest level, from today's matrix (`refreshSmootherNorms`). The coarser levels keep their matrices, so their numbers stay right.
- **Effect on results:** none with the smoother of the inputs files (6): it stores nothing, and the function returns at once.
- **Checked by Claude:**
  - Iterations with smoother 18, 3 steps, 2 ranks: `drop-small` 13 14 18 16 **41** 16 → 13 14 18 16 **19** 16; `wall-small` 11 12 11 **38 37 32** → 11 12 11 **17 17 15**.
  - Smoother 6: the three test cases are bitwise identical to before (see 0066).
  - Smoothers 11 and 12 use the stored numbers only on a GPU, so their gain shows there only. The numbers of iterations on the CPU are in the note.

## 0068: Kernels no longer reach into CPU memory; less work for a single thread (2027-01-02)

- **Commit:** "GPU: data changes sides in one piece; special rows in order; pattern search shared among threads", on `main`
- **Item:** your second GPU runs, 2027-01-02 (`Exec/results-gpu-2-after-0067-rudra-2027-01-02`); R3-15.
- **Read first:** `docs/r3-gpu-port.md`, sections 8.8, 8.10 and 8.11.
- **Files:** `Src/Utility/HostDevice.H`, `Src/ghostValueComputation/FitStore.H`, `Src/incFSI/CutCellKernels.H`, `Src/incFSI/incFSI_interface.cpp`, `Src/LinearSolver/DeviceRows.H`, `Src/MLPoisson/MLPoisson_solve.cpp`.
- **Why:** in the second GPU runs, building the matrix rows and computing the fits took 12 s (drop) and 25 s (wall), twice what 32 threads should need. In 0065 and 0066 kernels read and wrote some arrays in CPU memory, number by number over the bus. And some loops in front of the threads' work ran on one thread.
- **What:**
  - **Kernels use GPU memory only.** The arrays that change sides (`Mirrored`) now go over in one piece in both directions: the special rows of the matrix, the level set around the cut cells, the bits of the stencils, the interface pressure, the normal stresses, the moments.
  - **The special rows come in the order of the rows.** All levels are marked first, and a prefix sum gives each special cell its place. Before, the CPU got them in the order in which the GPU found them.
  - **Kept from solve to solve, in GPU builds:** the CPU's arrays that depend on the grids only, and the threads' buffers.
  - **`assignOuterFitPatterns`:** threads share the loops over all cells of the outer layers that one thread did, and a cell no longer asks for memory for its key. In all builds.
  - **The profile shows the parts of the assembly** in GPU builds: `MLPoisson::solve()_mark`, `_copyMask`, `_special`, `_place`.
- **Effect on results:** bitwise identical on the CPU.
- **Checked by Claude:** together with 0069 and 0070, see 0070.

## 0069: The modal analysis can share its QR among the threads (2027-01-02)

- **Commit:** "Modal analysis: QR in blocks of rows, shared among threads (default in GPU builds)", on `main`
- **Item:** your second GPU runs, 2027-01-02; R3-15, step 6.
- **Read first:** `docs/r3-gpu-port.md`, section 8.12.
- **Files:** `Src/incFSI/sphModalFit.H`, `Src/incFSI/sphModalFit.cpp`, `Src/incFSI/incFSI.H`, `Src/incFSI/incFSI.cpp`, `Src/incFSI/incFSI_interface.cpp`; `docs/r1-10-modal-analysis.md`.
- **Why:** each rank reduces its rows on one thread. With 2 ranks that took 9 of the drop's 56 s.
- **What:** new input `sph_qr_block`. With a number above 0, each rank cuts its rows into blocks of about that many, the threads reduce the blocks, and the triangles are combined pairwise. **Default: 1024 in GPU builds, 0 (as before) in CPU builds.**
- **Effect on results:** none in CPU builds. With blocks the coefficients change by round-off (at most 4.5e-20 in the files of `drop-small`, where the largest coefficient is 7). They are output only.
- **Checked by Claude:**
  - `drop-small`, 2 steps, 1, 2 and 3 threads with blocks of 1,024: the same files `Output/modes`, byte for byte.
  - The step takes 0.44 instead of 0.74 s on one core, and 0.34 s with two threads.

## 0070: hypre keeps its transposes on GPUs; the third list of GPU runs (2027-01-02)

- **Commit:** "hypre on GPUs: keep the transposes of the interpolation; list gpu-3", on `main`
- **Item:** your second GPU runs, 2027-01-02; R3-15.
- **Read first:** `docs/r3-gpu-port.md`, sections 8.13 to 8.15, and 8.9 for the smoother.
- **Files:** `Src/LinearSolver/HypreIJ.cpp`; new list `Tools/lists/gpu-3-after-0070.txt`; `docs/r3-gpu-port.md`, `PROGRESS.md`, `CHANGES.md`.
- **What:**
  - In GPU builds hypre keeps the transposes of its interpolation matrices, as its manual advises (`hypre.bamg_keep_transpose`, default 1 there). CPU builds are as before.
  - **The third list of GPU runs:** the medium cases with this program and smoother 18, with boxes of up to 32³, 64³ and 128³, and two runs that switch 0069 and 0070 off.
- **Effect on results:** none in CPU builds; round-off on GPUs.
- **Checked by Claude** (0068 to 0070 together):
  - **The three test cases against the program before 0057** (`fae452a`), 3 steps, MPI only with 2 ranks and OpenMP with 2 × 2: checkpoints with ghost cells, plot files, `Data.dat` and modes bitwise identical.
  - **`drop-film` with six other settings** (`ghost.cut_fit_cache` 0 and 2; `poisson.grid_cover = 0`; `poisson.index_cache = 0`; `ghost.outer_fit_patterns = 0`; `ghost.outer_fit_cache_verify = 1`), both builds: bitwise identical.
  - **The GPU version, run on a CPU:** it agrees with the CPU version as closely as before (`drop-film` 1.9e-9, `drop-small` 1.6e-12 on 1 rank and 7.1e-13 on 2, `wall-small` 1.8e-12).
  - **CUDA:** the toolkit builds and links both cases with CUDA 13.0 and the strict checks (`gpu-omp prof`).
  - **Time on one core,** MPI only: no slower (note, section 10.4).
- **Not tested:** a real GPU, so the gain is still to be measured.

## 0071: The modal analysis in blocks is the default in OpenMP builds too; hypre's iterations in the results table (2027-01-02)

- **Commit:** "Modal analysis in blocks: default in OpenMP builds too; results table with hypre's iterations", on `main`
- **Item:** your decisions of 2027-01-02 on the questions of 0067 and 0069; your third GPU runs (`Exec/results-gpu-3-after-0070-rudra-2027-01-02`).
- **Read first:** `docs/r3-gpu-port.md`, sections 8.9, 8.12, 8.16 and 8.17.
- **Files:** `Src/incFSI/incFSI.H`; `Tools/run_table.sh`, `Tools/lists/openmp-1-check.txt`, `Tools/lists/openmp-1b-cells.txt`; `SETTINGS.md`, `docs/r3-gpu-port.md`, `docs/r1-10-modal-analysis.md`, `PROGRESS.md`.
- **What:**
  - **`sph_qr_block` is 1024 by default in OpenMP builds,** as it already was in GPU builds. MPI-only builds keep 0, the old way. The default goes by the build, not by the number of threads, so the result does not depend on the threads.
  - **hypre's smoother: no change in the code.** `hypre.bamg_smoother` stays an input with 6 as the default, in the code and in all inputs files, as received. The note says so now.
  - **Two lists compare an OpenMP build with an MPI-only build byte by byte.** They set `sph_qr_block = 0` for the OpenMP run now, or the modes files would differ.
  - **The results table has a new column `iters`:** hypre's iterations in all solves together, from the log. A long solve can then be told from a solve with many iterations.
  - **`PROGRESS.md` begins with a short list of what is pending.** Items that later work had settled are ticked.
- **Effect on results:** none in MPI-only builds. In OpenMP builds the modes files change by round-off; the flow does not use them.
- **Checked by Claude:**
  - MPI only, 2 ranks, against the program before 0057: `drop-film` and `drop-small` bitwise identical, modes files included.
  - OpenMP, 2 ranks x 2 threads: checkpoints with ghost cells and `Data.dat` bitwise identical; the modes differ by at most 6e-20 (largest coefficient 7). With `sph_qr_block = 0` they are identical too.
  - OpenMP, 2 ranks with 1 and with 3 threads: the same modes files, byte for byte.
  - The table was tried on a run with and without a log.
- **Not run again:** the wall, which has no modal analysis; the GPU build, for which nothing changes.

## 0072: The fits near the interface are computed on the GPU; the outer layers need no dictionary of patterns there (2027-01-02)

- **Commit:** "GPU: the fits and the special matrix rows as kernels", on `main` (one commit with 0073, which reads the arrays made here)
- **Item:** your go-ahead of 2027-01-02 for items 1 and 2 of the pending list; R3-14.
- **Read first:** `docs/r3-gpu-port.md`, section 8.18.
- **Files:** `Src/ghostValueComputation/FitStore.H`, `Src/incFSI/incFSI_interface.cpp`, `Src/incFSI/incFSI.H`, `Src/Utility/HostDevice.H`; `SETTINGS.md`, `docs/r3-gpu-port.md`, `docs/r3-cut-cell-poly.md`.
- **Why:** computing the fits took 4.3 s of the drop's 33 s and 9.6 s of the wall's 58 s in the third GPU runs, all on the CPU.
- **What:**
  - **Cut cells:** `cutFits` and `measureCutFits` are kernels: stencils, places in the arrays, fits, and the measured accuracy (`Max_P_Comp`, `Max_Vel_Comp`). The functions are the same as before, with the same operations. Cells whose stencil does not determine a quadratic keep the direct fit on the CPU.
  - **Outer layers:** new input `ghost.outer_fit_reduced`. With 1, every cell computes its own fit in reduced form, 90 numbers, and the dictionary of stencil patterns is not used. The same least-squares problem as before (`docs/r3-cut-cell-poly.md`, section 8, had proposed it). **Default: 1 in GPU builds, 0 in CPU builds.**
  - **`KernelArray`** (`HostDevice.H`): an array that only kernels use lies in GPU memory only. Before, each had a second copy in CPU memory.
- **Effect on results:** none in CPU builds with the defaults. With `ghost.outer_fit_reduced = 1`, round-off (1.7e-13 of a field's largest value, `drop-small` and `wall-small`, 3 steps).
- **On the CPU the new form pays in the wall:** whole run 71.4 → 66.3 s and peak memory 4,001 → 3,383 MB (1 core, MPI only); the drop 58.2 → 57.7 s and 2,839 → 2,602 MB. **Whether CPU builds use it is your decision.**
- **Checked by Claude:** together with 0073, see there.

## 0073: The special rows of the pressure matrix are made on the GPU (2027-01-02)

- **Commit:** as 0072
- **Item:** your go-ahead of 2027-01-02; R3-15.
- **Read first:** `docs/r3-gpu-port.md`, sections 8.19 and 8.20.
- **Files:** new `Src/MLPoisson/SpecialRows.H`; `Src/MLPoisson/MLPoisson_solve.cpp`, `MLPoisson.H`, `Src/LinearSolver/DeviceRows.H`, `Src/incFSI/incFSI_CorrectVel.cpp`; new list `Tools/lists/gpu-4-after-0073.txt`; `Tools/job_list.sh`; `docs/r3-gpu-port.md`, `PROGRESS.md`.
- **Why:** the rows next to the interface, to another level or to the domain's edge are few, but they hold many entries. The CPU built them from the cut cells' records and sent them over. Together with handing the matrix to hypre this took 6.9 s (drop) and 12.2 s (wall).
- **What, in GPU builds:**
  - Kernels make these rows, face by face, and add up entries of the same column in the CPU's order.
  - What a coarse/fine face adds follows from the grids alone. The CPU makes it once after each change of the grids, and it stays on the GPU.
  - **New input `poisson.special_rows`:** 1 (default) kernels, 0 the CPU as before, 2 both, with the largest difference printed.
  - The CPU still makes the rows if something that the kernels need is missing (`poisson.index_cache = 0`, `ghost.cut_fit_cache` not 3), and if a value is infinite or undefined: then it finds the cell and writes the usual message.
  - In CPU builds nothing changes, except that the flux through a coarse/fine face is a function now that both use.
- **Effect on results:** none in CPU builds; none expected beyond round-off on GPUs.
- **Checked by Claude** (0072 and 0073 together):
  - **CPU, against the program before 0057:** `drop-film`, `drop-small`, `wall-small` with MPI only (2 ranks) and OpenMP (2 x 2): checkpoints with ghost cells and `Data.dat` bitwise identical; modes files identical with MPI only (OpenMP builds differ there since 0071). `drop-film` with seven other settings of the fits, both builds: bitwise identical.
  - **The GPU version, run on a CPU:** the special rows made by kernels are **the same, bit for bit**, as the CPU's, in every solve of `drop-film` (1 and 2 ranks), `drop-small` (1 and 2), `wall-small` (also with a change of the grids), a system with a pinned row (1 and 2), and with row numbers from 3,000,000,000 on.
  - Its results agree with the CPU version as closely as before: `drop-film` 2.6e-9, `drop-small` 1.6e-12, `wall-small` 1.8e-12. hypre takes the same number of iterations.
  - **CUDA:** the toolkit builds and links both cases with CUDA 13.0 and the strict checks (`gpu-omp prof`).
  - **Time on one core,** MPI only: 77.2 → 77.6 s (drop) and 86.5 → 86.3 s (wall), which is noise.
- **Not tested:** a real GPU, so the gain is still to be measured.
