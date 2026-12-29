# Scratch test: does the surface roughening come from the level-set rebuild?

**Branch:** `scratch/reinit-frequency` (from `main` at `4519258`). A test only: not for `main`, and not for production runs.

## Why
In the authors' failed runs, bubble and drop roughen where the surface is parallel to a grid plane, faster with a smaller time step. The level set is rebuilt (`solid->Reinit()`) once per step whatever dt is, so an error it makes would grow with the number of steps.

## What the branch adds
Two settings, in `incFSI::MoveInterface` (`Src/incFSI/incFSI_interface.cpp`):

| setting | default | meaning |
|---|---|---|
| `test.reinit_every` | 1 | rebuild only every N steps |
| `test.reinit_times` | 1 | rebuild N times in a row |

With the defaults the code does what `main` does. The first lines of the log name the values used.

## Run it
```bash
git fetch && git checkout scratch/reinit-frequency
bash Exec/Bubble-Drop/scratch/reinit-frequency/run.sh        # NP=8 JOBS=4: 32 cores
git checkout main                                             # after it has finished building, or later
```
Seven runs of a small case (`inputs.poles`: bubble 0.3 and drop 0.55 in a 48³ box, dx = 1/32, to t = 0.2): the original code (`384edbf`) and this branch at `cfl_diff` 0.1 and 0.05, then rebuilding every 4 and every 16 steps, and 4 times per step. The script needs your `Exec/Bubble-Drop/build-local.sh`. It works in `tmp_build_dir/reinit-frequency` (ignored by git) and packs the results into `tmp_build_dir/reinit-frequency-results.tar.gz`.

## Results so far (Claude's machine, 1 rank, AMReX 24.11, 2026-12-29)
Scatter (standard deviation) of the drop's curvature within 20 degrees of a grid axis:

| t | `cfl_diff` 0.1, every step | 0.05, every step | 0.05, every 4 | 0.05, every 16 |
|---|---|---|---|---|
| 0.049 | 0.016 | 0.033 | 0.011 | 0.009 |
| 0.097 | 0.051 | 0.179 | 0.027 | 0.018 |
| 0.146 | 0.081 | **0.552** | **0.034** | **0.023** |

- **Early on, the bubble's shape error follows the number of rebuilds:** standard deviation of the radius at t = 0.02, `cfl_diff` 0.1: 1.6e-5 (every 4), 5.7e-5 (every step), 2.2e-4 (4 times per step).
- **It is not the only error:** the bubble's shape error at t = 0.147 is 2.4e-4 (every 4) and 2.9e-4 (every 16), so rebuilding even less often does not help further there.
- **`LS_Reinit.use_FMM = false`** (the other built-in rebuild) is worse: 6.8e-4 against 1.1e-4 at t = 0.02, `cfl_diff` 0.05.
- **Original code against this branch** (defaults): equal to round-off in the steps compared so far (5 and 8 steps on AMReX 26.04; 33 steps on 24.11, before the switches were added).
- **Not tested:** the authors' own cases, more than one level, long times.
