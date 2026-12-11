# Memory profiles

Memory reports from the AMReX memory profiler (`build3d-tpmp`, patch 0011; `tests/README.md` section 1b). Every value is `min ... max` over the ranks. `VmRSS` is the memory the process holds now, `VmHWM` its peak so far, `Fab` the data of AMReX's arrays. The C library keeps freed memory for reuse instead of returning it, so `VmRSS` rarely goes down.

## 1. `drop-small`, np = 8, Threadripper, 0011 (2026-12-11)

| report | `VmRSS` per rank | `VmHWM` per rank | `Fab` per rank (high-water) | outside AMReX's arrays |
|---|---|---|---|---|
| after initialisation | 788–794 MB | 829–879 MB | 181 MB (202) | about 600 MB |
| step 1 | 852–892 MB | 906–937 MB | 181 MB (202) | 663–703 MB |
| step 4 (regrid) | 905–922 MB | 954–991 MB | 181 MB (248) | 716–733 MB |
| step 8 | 925–942 MB | 967–991 MB | 181 MB (248) | 736–753 MB |

- **About 0.9 GB per rank, 7.5 GB for the 8 ranks.** AMReX's arrays are only 181 MB of each rank's memory; about 700 MB is elsewhere.
- **Balanced:** the ranks differ by 5 % at most.
- **The regrid** at step 4 raises the `Fab` high-water from 202 to 248 MB (old and new grids exist together for a moment).
- **Growth:** about 140 MB per rank over 8 steps, mostly in step 1 (the first-pass caches) and at the regrid.

## 2. Where the memory outside AMReX goes (local, 32³, np = 1)

| measurement | `VmRSS` |
|---|---|
| 2 steps, default | 2,032 MB |
| 2 steps, `ghost.cut_fit_cache = 0` (no cut-cell weights) | 893 MB |
| 2 steps, `ghost.cut_fit_cache = 2` (cut-cell factors, default since 0014) | 1,652 MB |
| 60 steps, 0011 (outer-fit dictionary without a limit) | 2,524 MB |
| 60 steps, 0013 (dictionary limited, default) | 2,318 MB |

- **The cut-cell weight cache** (A6 velocity, A5 pressure) holds more than half of the process memory: 1.14 GB of 2.03 GB at 32³. It is the main candidate for the 700 MB per rank at np = 8. Since 0014 the default keeps factorizations instead, about two thirds of the size (`docs/r1-3-cut-cell-fits.md`, section 7).
- **The outer-fit pattern dictionary** of R1-1 grew without limit in 0009–0012 (20,724 → 53,804 patterns in 60 steps, +0.5 GB at 32³). Patch 0013 limits it (`docs/r1-1-outer-fit-pattern-reuse.md`, section 7).
