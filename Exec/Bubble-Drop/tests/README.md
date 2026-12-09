# Regression and profiling tests (Bubble-Drop)

Two short runs of the production Bubble-Drop setup on coarser grids. Physics, solver, level-set and AMR settings are unchanged; each inputs file lists exactly what differs at the top.

| Case | Grid (base, max_level 1) | Steps | Where | Ranks |
|---|---|---|---|---|
| `inputs.drop-small`  | 64³  | 8  | Threadripper | 1 and 8 |
| `inputs.drop-medium` | 128³ | 12 | cluster (or Threadripper) | 32 or 64 |

Both keep powers of two in the grid spacing (as the production 512³ does), so grid coordinates are exact in floating point.

## 1. Build against an AMReX that has the profiler

TinyProfiler is compiled into the AMReX library, not into the solver, so the solver build alone cannot switch it on. Check your current install:

```bash
grep -c AMREX_TINY_PROFILING /scratch/mecpra/softwares/amrex/24.11/build3d/include/AMReX_Config.H
```

If that prints `0`, build a second AMReX 24.11 next to the first. Use the same modules and the same CMake options you used for `build3d`, plus two:

```bash
module load gnu8/8.3.0 openmpi/4.0.5
cmake -S <amrex-24.11-source> -B build3d-tp-build \
      <your original options, e.g. -DAMReX_SPACEDIM=3 -DAMReX_MPI=ON -DCMAKE_BUILD_TYPE=Release> \
      -DAMReX_TINY_PROFILE=ON \
      -DCMAKE_INSTALL_PREFIX=/scratch/mecpra/softwares/amrex/24.11/build3d-tp
cmake --build build3d-tp-build -j 16 && cmake --install build3d-tp-build
```

(If your old build directory still exists, its `CMakeCache.txt` lists the original options. Adding `-DAMReX_PLOTFILE_TOOLS=ON` also builds `fcompare`, which is useful but optional.)

Then rebuild the solver against it. The object files are shared between builds, so clean first:

```bash
cd Exec/Bubble-Drop
make deepclean
make -j 16 AMREX_HOME=/scratch/mecpra/softwares/amrex/24.11/build3d-tp
```

**Use this one build for every baseline and every patched run from now on.** A different AMReX build can change the last bits of results by itself.

## 2. Run

From `Exec/Bubble-Drop`:

```bash
# local: each case twice, to confirm a repeat run is bitwise identical
tests/run_test.sh tests/inputs.drop-small 1 small-np1-a
tests/run_test.sh tests/inputs.drop-small 1 small-np1-b
tests/run_test.sh tests/inputs.drop-small 8 small-np8-a
tests/run_test.sh tests/inputs.drop-small 8 small-np8-b

# cluster (inside your job script; for SLURM prefix with MPIRUN=srun NPFLAG=-n)
tests/run_test.sh tests/inputs.drop-medium 64 medium-np64-a
tests/run_test.sh tests/inputs.drop-medium 64 medium-np64-b
```

Each run gets its own folder under `runs/` with the inputs, `run_info.txt` (commit, ranks, wall time), `stdout.txt`, `profile.txt`, `log`, `Data.dat`, the two checkpoints and the final plotfile.

## 3. Compare

```bash
tests/compare_runs.sh runs/small-np1-a runs/small-np1-b
tests/compare_runs.sh runs/small-np8-a runs/small-np8-b
tests/compare_runs.sh runs/medium-np64-a runs/medium-np64-b
```

Expected: `IDENTICAL` for `InputR` (step 5) and `Input` (last step). The checkpoints are always written in double precision, so identical files mean identical state. Only compare runs with the same case and the same rank count.

## 4. What to send back

For each run: `profile.txt` and `run_info.txt`. Also the output of the three compare commands. If a run fails or a compare says `DIFFERENT`, add the last 50 lines of that run's `stdout.txt` and `log`.

## Notes

- **Time estimates are unmeasured.** Watch `Iteration Run time` in `log` during the first steps, and stop if the small case at np = 1 looks far slower than about 2 min/step.
- **Coarser grids take larger time steps.** After the first step, `ComputeDt` sets the step from `cfl_adv` and `cfl_diff`; the `dt` input only sets the first step. If a run goes unstable early, tell me before changing anything.
- **Disk:** the small case writes tens of MB. The medium case writes two checkpoints and a plotfile of a few GB in total.
