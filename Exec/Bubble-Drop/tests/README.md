# Regression and profiling tests (Bubble-Drop)

Two short runs of the production Bubble-Drop setup on coarser grids. Physics, solver, level-set and AMR settings are unchanged; each inputs file lists exactly what differs at the top.

| Case | Grid (base, max_level 1) | Steps | Where | Ranks |
|---|---|---|---|---|
| `inputs.drop-small`  | 64³  | 8  | Threadripper | 1 and 8 |
| `inputs.drop-film` | 48³ (one level) | 3 | anywhere, a few seconds; tests `ghost.singular_check` (`docs/singular-fits.md`) | 1 or 2 |
| `inputs.drop-medium` | 128³ | 12 | cluster (or Threadripper) | 96 on the debug partition (32–64 elsewhere) |

Both keep powers of two in the grid spacing (as the production 512³ does), so grid coordinates are exact in floating point.

Bubble-wall has test cases of its own, run with the same scripts: `Exec/Bubble-wall/tests/README.md`.

## 1. Build against an AMReX that has the profiler

TinyProfiler is compiled into the AMReX library, not into the solver, so the solver build alone cannot switch it on. Check your current install:

```bash
grep -c AMREX_TINY_PROFILING /scratch/mecpra/softwares/amrex/24.11/build3d/include/AMReX_Config.H
```

If that prints `0`, build a second AMReX 24.11 next to the first, with the same settings plus the profiler. No compiler flags are needed: it is one setting, `TINY_PROFILE = TRUE`.

Build it the same way `build3d` was built: with AMReX's own `./configure`, `make`, `make install`, not CMake. Only that route writes `lib/pkgconfig/amrex.pc`, and the solver's GNUmakefile reads its compile and link flags from that file. A CMake install has no `amrex.pc`, so the solver would not link against it.

`./configure` saved the original settings as plain `NAME = VALUE` lines at the top of the `GNUmakefile` in the AMReX source folder (the folder that contains the `configure` script). Keep a copy, change two lines, build:

```bash
module load gnu8/8.3.0 openmpi/4.0.5
cd <amrex-24.11 source folder>
head -2 GNUmakefile                  # expect: AMREX_INSTALL_DIR = .../build3d  and  DIM = 3
cp GNUmakefile GNUmakefile.build3d   # untouched copy of the original settings
sed -i -e 's|^AMREX_INSTALL_DIR = .*|AMREX_INSTALL_DIR = /scratch/mecpra/softwares/amrex/24.11/build3d-tp|' \
       -e 's|^TINY_PROFILE = .*|TINY_PROFILE = TRUE|' GNUmakefile
make -j 16
make install
grep -c AMREX_TINY_PROFILING /scratch/mecpra/softwares/amrex/24.11/build3d-tp/include/AMReX_Config.H   # expect 2 (#ifndef + #define lines); 0 means off
```

The profiled objects go to their own folder (`tmp_build_dir/o/3d.gnu.TPROF...`), so `build3d` and its objects are not touched. If the `GNUmakefile` is missing, or its first line names a different install, send the output of `grep '#define' /scratch/mecpra/softwares/amrex/24.11/build3d/include/AMReX_Config.H` and the exact `./configure` line can be rebuilt from it.

Optional, for `tests/compare_runs.sh`: `cd Tools/Plotfile && make -j 8 programs=fcompare` in the same source folder builds `fcompare` (a serial tool, file name `fcompare.*.ex`). Point `FCOMPARE` at it.

Then rebuild the solver against it. The solver's GNUmakefile needs no edits: `AMREX_HOME=` on the command line replaces the path at its top, and the profiler switch reaches the solver code through `AMReX_Config.H`, which every AMReX header includes. The object files are shared between builds, so clean first:

```bash
cd Exec/Bubble-Drop
make deepclean
make -j 16 AMREX_HOME=/scratch/mecpra/softwares/amrex/24.11/build3d-tp
```

**Use this one build for every baseline and every patched run from now on.** A different AMReX build can change the last bits of results by itself.

### 1b. Optional: an AMReX that also reports memory

AMReX's memory profiler is a second library setting, `MEM_PROFILE = TRUE`. It has no `./configure` option, so it is added to the saved settings by hand. Build it as a third install next to `build3d-tp`, starting from the `build3d-tp` settings:

```bash
module load gnu8/8.3.0 openmpi/4.0.5
cd <amrex-24.11 source folder>
head -1 GNUmakefile                  # expect: AMREX_INSTALL_DIR = .../build3d-tp
grep -n PROFILE GNUmakefile          # expect: TINY_PROFILE = TRUE, and no MEM_PROFILE line yet
cp GNUmakefile GNUmakefile.build3d-tp
sed -i -e 's|^AMREX_INSTALL_DIR = .*|AMREX_INSTALL_DIR = /scratch/mecpra/softwares/amrex/24.11/build3d-tpmp|' \
       -e '/^TINY_PROFILE = /a MEM_PROFILE = TRUE' GNUmakefile
grep -n PROFILE GNUmakefile          # expect: TINY_PROFILE = TRUE, then MEM_PROFILE = TRUE
make -j 16
make install
grep -c AMREX_MEM_PROFILING /scratch/mecpra/softwares/amrex/24.11/build3d-tpmp/include/AMReX_Config.H   # expect 2
```

The objects go to `tmp_build_dir/o/3d.gnu.TPROF.MPROF...`, so the other two installs are not touched. Rebuild the solver against it, cleaning first. Switching back to `build3d-tp` later needs `make deepclean` again: the solver's dependency files list the headers of the AMReX install they were made with, so a switch to another install does not trigger a rebuild by itself.

```bash
cd Exec/Bubble-Drop
make deepclean
make -j 16 AMREX_HOME=/scratch/mecpra/softwares/amrex/24.11/build3d-tpmp
```

**From scratch, for example on Rudra** (AMReX 26.09; tried with these lines on 2026-12-30). Load the MPI of your job script first (there: `spack load hypre@3.1.0/hpmoz2j`), then:

```bash
cd <amrex source folder>
cp GNUmakefile GNUmakefile.before    # if there is one: the settings of the present install
./configure --dim 3 --prefix $PWD/26.09/build3d-tp-mem --enable-tiny-profile yes --with-fortran no --enable-fortran-api no
sed -i '/^TINY_PROFILE = /a MEM_PROFILE = TRUE' GNUmakefile
grep PROFILE GNUmakefile             # expect: TINY_PROFILE = TRUE, then MEM_PROFILE = TRUE
make -j 8 && make install
grep "define AMREX_.*PROFILING" $PWD/26.09/build3d-tp-mem/include/AMReX_Config.H   # expect 2 lines
```

**What the run writes.** With this build the solver calls AMReX's memory report once after the initialisation and then after every step (`prof.mem_report_int`, default 1; 0 switches it off; the input is ignored with the other builds). Each report is appended to `memlog` in the run folder. It holds, each as `min ... max` over the ranks:
- the memory AMReX tracks, by category, now and its high-water mark so far: `Fab` (the data of all MultiFabs and FABs), communication caches, `BoxArray`, …;
- the process memory from `/proc`: `VmRSS` (resident now), `VmHWM` (resident peak so far), `VmSize`, `VmPeak`;
- the node's total and free memory.

`VmRSS` counts everything the process holds: the fit caches, the outer-fit pattern dictionary, Eigen, hypre and MPI buffers, which AMReX's own categories do not see. `VmRSS` minus `Fab` is therefore roughly the memory outside AMReX's arrays. `tests/memlog_to_csv.py runs/<run>/memlog runs/<run>/memlog.csv` turns the log into one row per report, with all values in MiB, ready to plot against `Iter`.

**Results stay bitwise identical** (checked on Claude's build at 32³, np = 1 and 2, against 0009). The report costs a fraction of a second per step.

## 2. Run

From `Exec/Bubble-Drop`:

```bash
# local: each case twice, to confirm a repeat run is bitwise identical
tests/run_test.sh tests/inputs.drop-small 1 small-np1-a
tests/run_test.sh tests/inputs.drop-small 1 small-np1-b
tests/run_test.sh tests/inputs.drop-small 8 small-np8-a
tests/run_test.sh tests/inputs.drop-small 8 small-np8-b

```

**Extra settings** for one run go after the run name as `name=value`; they are appended to the run's copy of the inputs file and listed in `run_info.txt`. For example, the reference run without the cut-cell cache:

```bash
tests/run_test.sh tests/inputs.drop-small 1 small-np1-c0 ghost.cut_fit_cache=0
```

On the cluster, submit the pair as one job. `tests/slurm_test.sh` loads the same modules and settings as your debug job script, runs the case twice with `mpiexec -n`, and compares the two runs:

```bash
sbatch tests/slurm_test.sh tests/inputs.drop-medium     # 96 ranks on 2 nodes, debug partition, 1 h
```

Extra settings work the same way after the tag (`sbatch tests/slurm_test.sh tests/inputs.drop-medium c0 ghost.cut_fit_cache=0`), and `RUNS=1 sbatch ...` makes one run instead of a pair. Options given to `sbatch` override the defaults at the top of the script, e.g. `sbatch --partition=<name> --nodes=1 --ntasks=32 tests/slurm_test.sh tests/inputs.drop-medium`. The debug partition needs at least 2 nodes / 96 CPUs. Its log goes to `job.<id>.out` and `job.<id>.err`; the compare result is also saved in `runs/medium-np96-compare.txt`.

On the Rudra cluster (partition `terai`, 48 cores per node, libraries from spack), submit `tests/slurm_test_rudra.sh` instead (since 0049). It loads the spack libraries of your job script there, runs `run-0048.exe` by default (`EXE=...` for another) with `mpirun -n`, and takes the same arguments: `sbatch tests/slurm_test_rudra.sh tests/inputs.drop-medium new` runs 96 ranks on 2 nodes for at most 1 h. Options given to `sbatch` override its defaults, e.g. `--nodes=1 --ntasks-per-node=32`.

With a build that has OpenMP, `--cpus-per-task` sets the threads per rank (since 0042): `RUNS=1 sbatch --exclusive --ntasks=48 --cpus-per-task=2 tests/slurm_test.sh tests/inputs.drop-medium new` runs 48 ranks × 2 threads on the same 96 cores into `runs/medium-np48-t2-new-a`, each rank bound to its own cores.

Each run gets its own folder under `runs/` with the inputs, `run_info.txt` (commit, ranks, CPU model, SLURM job and nodes, wall time), `stdout.txt`, `profile.txt`, `log`, `Data.dat`, the two checkpoints and the final plotfile.

## 3. Compare

```bash
tests/compare_runs.sh runs/small-np1-a runs/small-np1-b
tests/compare_runs.sh runs/small-np8-a runs/small-np8-b
```

(The cluster job runs its own compare.)

Expected: `IDENTICAL` for `InputR` (step 5), `Input` (last step), `Data.dat` and the modes files `modes/bubble.dat`, `modes/drop.dat`. Only compare runs with the same case and the same rank count. Against runs of patches before 0017 the modes files are `DIFFERENT` unless the new run uses `sph_method=serial` (section 3b).

How the comparison works:
- **Checkpoints** are always written in double precision. If their files differ, `compare_runs.sh` calls `tests/chk_diff.py` (needs Python 3 and numpy), which compares the data of every field FAB by FAB, bit for bit. Ranks that share a data file write in the order they become ready, so files can differ while the data are identical; that counts as identical. Valid cells and ghost cells are reported separately. You can also run it alone: `tests/chk_diff.py runs/<A>/Input runs/<B>/Input`.
- **`Data.dat`** is written with 17 significant digits. On a difference the script lists the columns that differ. For Bubble-Drop (2 interfaces, `ErrorCheck = true`) the columns are: 1 time; 2–14 and 15–27 per interface (volume, equivalent radius, interface pressure, initial volume, initial interface pressure, volume change, centroid x, y, z, mean radius, radius deviation, max radius, min radius); 28 Poisson iterations; 29 system size; 30–31 `Max_P_Comp`, `Max_Vel_Comp` (from `ErrorInterface`); 32 Poisson tolerance; 33–35 dt, dt_adv, dt_diff; 36–46 ErrorCheck values (PB, R_i, R_o, then max and L2 errors of P, U, V, W); 47 kinetic energy; 48–50 min P, max P, max |U|; 51–54 min and max P per interface.
- **Modes files** (`Output/modes/<name>.dat`, the modal analysis): compared byte for byte; on a difference the script counts the values that differ.
- **Exit code:** 0 identical, 1 valid data differ, 2 missing, 3 only ghost cells, `Data.dat` or the modes files differ. Because the modes files differ between the two modal-analysis methods (exit 3), run several compares one after another rather than chained with `&&`, which stops at the first non-zero exit.
- **Runs with different boxes** (another `amr.max_grid_size`, or a rank count at which AMReX cuts boxes smaller): `compare_runs.sh` and `chk_diff.py` match FABs by index and cannot compare them. `tests/chk_layout_diff.py runs/<A> runs/<B>` (since 0033) compares the last checkpoints cell by cell, whatever the boxes, and reports each field and level for all cells, for fluid cells (every level set negative) and for non-fluid cells (inside a bubble, outside a drop). `docs/r3-max-grid-size.md`, section 5, says what to expect.

### 3b. The modal analysis (R1-10, since 0017)

The default method (`sph_method = distributed`) prints the real modes as before but the small values differently, more accurately. Its files are checked against a long-double solve of the same points instead of byte for byte. The long-double solve subtracts the mean radius first (since 0018; without it the reference itself was off by up to 7e-18, and the nearly spherical drop at t = 0 failed the check):

```bash
tests/build_sph_check.sh        # once; on the Threadripper: EIGEN_DIR=... BOOST_DIR=... tests/build_sph_check.sh
                                # (load the same compiler modules as for the solver; since 0018 no extra library is needed with GCC 8)
tests/run_test.sh tests/inputs.drop-small 8 small-np8-p0017-dump sph_dump_points=1
tests/sph_check runs/small-np8-p0017-dump/Output/modes/drop
tests/sph_check runs/small-np8-p0017-dump/Output/modes/bubble
```

- **What `sph_check` reports for each call:**
  - whether the rows equal Boost's, bit for bit;
  - the largest error of the file's values against the long-double solve, beyond the rounding of the printed digits. It must be within 1e-10 times the shape's deviation from a sphere; locally it is 2e-23 to 1e-19 for the drop and up to 9e-18 for the bubble (a few hundred points);
  - the same error for the serial method, for comparison;
  - how many real modes print differently from the long-double solve (locally none).

  It ends with `ALL CHECKS PASSED` (exit 0) or `SOME CHECKS FAILED` (exit 1).
- **For a run with `sph_method=serial`,** add `--serial`: every line must then equal the serial method's line, character for character. Such a run's modes files also equal those of runs before 0017, byte for byte, so `compare_runs.sh` against an older run gives `IDENTICAL` everywhere.
- **Disk:** the dump writes 24 bytes per point per call (about 1.4 MB per call for the drop at `drop-small`, 5.4 MB at `drop-medium`).

## 4. What to send back

For each run: `profile.txt` and `run_info.txt`. Also the output of the two local compare commands and the cluster's `runs/medium-np96-compare.txt`. If a run fails or a compare says `DIFFERENT`, add the last 50 lines of that run's `stdout.txt` and `log`.

## 5. The Threadripper check after a patch, in one command (since 0028)

`Exec/test_this_patch_on_threadripper.sh` does sections 1–4 for both cases, after you have applied a patch with `git am`:

```bash
cd Exec
bash test_this_patch_on_threadripper.sh --dry-run    # the plan: patch number, run names, what each run is compared with
bash test_this_patch_on_threadripper.sh
```

For Bubble-Drop, then Bubble-wall, one step after the other:
1. **Build:** `build-local.sh deepclean && build-local.sh`, in the case folder. The output also goes to `runs/build-<drop|wall>-p<N>.log`.
2. **Run** the small case at np = 1, then at np = 8, as `runs/<drop|wall>-small-np<np>-p<N>`.
3. **Rename** each run's `profile.txt` to `profile-<drop|wall>-np<np>-p<N>.txt` and its `memlog` to `memlog-<drop|wall>-np<np>-p<N>`.
4. **Compare** each run with the newest earlier run of the same case and rank count. The result goes into the run folder as `compare-<drop|wall>-np<np>-p<N>-vs-p<M>.txt`.

At the end it prints a summary: the compare verdicts, the TinyProfiler totals, and hypre's solve as the speed check, each next to the earlier run's. It also copies everything to send back into `Exec/results-p<N>/`. That folder is tracked by git (about 300 kB of text per patch): commit and push it, and the results reach Claude through the repository. The script prints the command at the end.

How it decides:
- **N** is the newest entry of `CHANGES.md`, the patch just applied. `--patch NNNN` sets another.
- **The earlier run** is the newest one whose folder name ends in `-p<M>`, with M below N. It must have been made with `tests/run_test.sh`, with the plain `inputs.<drop|wall>-small` (no extra settings) and the same rank count, and it must have finished. `--ref NNNN` picks the runs of a given patch instead.
- **Stops:** a failed build, a build that writes no new `run.exe`, or a failed run stops the script, so nothing runs on top of a broken step. A compare that finds differences does not stop it. Before building, it also stops if a run folder for N exists already.
- **Fewer runs:** `--np 8` runs np = 8 only; `--case wall` runs Bubble-wall only.
- **Threads (since 0031):** `--threads "1 4"` runs each rank count at 1 and 4 threads per rank; a threaded run goes to `runs/<drop|wall>-small-np<np>-t<T>-p<N>` and is compared with the 1-thread run of the same patch, which it must equal (`docs/r3-openmp.md`, section 4). It needs a build with OpenMP (`build-local.sh` pointing at an AMReX built with `USE_OMP = TRUE`); the script stops otherwise. Threaded runs use `mpirun --bind-to none` unless `MPIRUN` is set, because OpenMPI binds a run of 1 or 2 ranks to one core. Earlier references are always 1-thread runs.
- **Needs** `build-local.sh` in each case folder (or in `Exec/`), passing its arguments on to `make`. `MPIRUN`, `EXE` and `NPFLAG` are passed on to `run_test.sh`.

## Notes

- **Profiler regions inside the per-cell fit functions are off by default** (since 0012): they cost about 1 µs per call, millions of times per run. The profiles show the regions around whole passes. For a breakdown inside the fits, build with `make ... CXXFLAGS="-O3 -std=c++17 -g -Wall -DFMM_ORDER=3 -DINCFSI_PROFILE_CELLS=1"` (results are the same either way; times are about 8 % longer).

- **Time estimates are unmeasured.** Watch `Iteration Run time` in `log` during the first steps, and stop if the small case at np = 1 looks far slower than about 2 min/step.
- **Coarser grids take larger time steps.** After the first step, `ComputeDt` sets the step from `cfl_adv` and `cfl_diff`; the `dt` input only sets the first step. If a run goes unstable early, tell me before changing anything.
- **Compare runs from the same kind of machine.** The same `run.exe` can round some library math functions differently on a different CPU model, and MPI can pick different reduction algorithms on different node layouts. Keep each baseline and its patched runs on the same machine or the same cluster partition; the `cpu:` line in `run_info.txt` shows what each run used.
- **Disk:** the small case writes tens of MB. The medium case writes two checkpoints and a plotfile of a few GB in total.
