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

## 3. `drop-small`, Threadripper: 0013 and 0014 (2026-12-11 and 2026-12-13)

| run | report | `VmRSS` per rank | `VmHWM` per rank | outside AMReX's arrays (`VmRSS` − `Fab`) |
|---|---|---|---|---|
| np = 1, 0013 | after initialisation | 5,822 MB | 6,334 MB | 4,373 MB |
| | step 1 | 6,334 MB | 6,792 MB | 4,885 MB |
| | step 8 | 6,651 MB | 7,156 MB | 5,202 MB |
| np = 1, 0014 | after initialisation | 4,542 MB | 5,055 MB | 3,093 MB |
| | step 1 | 5,054 MB | 5,520 MB | 3,605 MB |
| | step 8 | **5,373 MB** | **5,832 MB** | 3,924 MB |
| np = 8, 0013 | after initialisation | 788–789 MB | 830–874 MB | 607–608 MB |
| | step 1 | 852–900 MB | 906–942 MB | 671–719 MB |
| | step 8 | 920–938 MB | 957–1,007 MB | 739–757 MB |
| np = 8, 0014 | after initialisation | 630–636 MB | 672–716 MB | 449–455 MB |
| | step 1 | 694–741 MB | 762–784 MB | 513–560 MB |
| | step 8 | **709–771 MB** | **793–829 MB** | 528–590 MB |

`Fab` is the same in both builds: 1,449 MB at np = 1 (high-water 1,985 MB after the regrid) and 181 MB per rank at np = 8 (248 MB).

- **0014 saves 1.28 GB at np = 1 and about 190 MB per rank at np = 8** (about 1.5 GB for the 8 ranks). The saving is there from the first report on, because the first geometry, before the time loop, already fills the cut-cell cache.
- **Most memory is still outside AMReX's arrays:** 3.9 GB of 5.4 GB at np = 1. The candidates are the factor cache (now the largest single user), the outer-fit dictionary and the interface data. The detailed per-allocation profile you planned for later would split this up.
- **Balance at np = 8:** the ranks now differ by up to 8 % (2 % with 0013).
- **Against the start** (local 32³, 4 steps, np = 1, peak from `/usr/bin/time -v`, same sitting): the 0008 build (the baseline's arithmetic) 2,559 MB, 0014 1,714 MB (−33 %). There is no memory log of the baseline at `drop-small` size.

## 4. `drop-medium`, np = 96, cluster: 0014 with the three cut-cell cache settings (2026-12-13)

| setting | report | `VmRSS` per rank | `VmHWM` per rank | `Fab` per rank (high-water) |
|---|---|---|---|---|
| 2 (default) | after initialisation | 342–481 MB | 380–710 MB | 99–141 MB (157) |
| | step 12 | **428–607 MB** | **466–785 MB** | 99–141 MB (191) |
| 1 (weights) | after initialisation | 397–532 MB | 437–769 MB | same |
| | step 12 | 484–684 MB | 523–842 MB | same |
| 0 (no cache) | after initialisation | 235–348 MB | 272–602 MB | same |
| | step 12 | 315–495 MB | 352–675 MB | same |

- **The cut-cell cache per rank:** factors about 112 MB, weights about 170–190 MB (the difference to setting 0). Setting 2 saves 56–77 MB per rank, roughly 6 GB over the 96 ranks.
- **The ranks are less balanced than at np = 8:** the lightest and heaviest rank differ by 40 %, and AMReX's arrays alone by 42 % (99 against 141 MB).
- **The highest peak (785 MB, against 466 MB on the lightest rank) is probably the rank of the modal analysis.** It holds the analysis matrix and Eigen's copy of it, about 370 MB together, during each call (`docs/r1-10-modal-analysis.md`, section 5).
- **There is no memory log of the np = 96 baseline:** the memory report came with 0011.

## 5. 0017: the distributed modal analysis (2026-12-15)

| run | report | `VmRSS` per rank | `VmHWM` per rank | `Fab` per rank (high-water) |
|---|---|---|---|---|
| `drop-small`, np = 1 | step 8 | 5,373 MB | 5,832 MB | 1,449 MB (1,985) |
| `drop-small`, np = 8, default | step 8 | 710–772 MB | 793–817 MB | 181 MB (248) |
| `drop-small`, np = 8, `sph_method = serial` | step 8 | 710–772 MB | 798–828 MB | 181 MB (248) |
| `drop-medium`, np = 96, default | after initialisation | 343–481 MB | 380–523 MB | 99–141 MB (157) |
| | step 12 | **430–592 MB** | **466–648 MB** | 99–141 MB (191) |

- **At `drop-small` nothing changes beyond about 10 MB.** The matrices of the serial analysis (at most about 90 MB, on one rank) are freed before the run's peak, which comes at the regrid of step 4.
- **At np = 96 the worst rank's peak drops by 137 MB** (785 → 648 MB). That confirms the guess of section 4: the highest peak was the analysis rank, holding all the drop's points. With 0017 no rank holds more than its own points and a 101 × 101 triangle.
- **The ranks are still 40 % apart** (466 against 648 MB): AMReX's arrays alone differ by that much (99 against 141 MB), as with 0014.

## 6. Bubble-wall, 0019 (2026-12-16)

Your runs: `wall-small` on the Threadripper, `wall-medium` on the cluster. "c0" and "c1" are the 0019 build with `ghost.cut_fit_cache = 0` and `1`. The 0008 build reports only at the end, because the report after every step came with 0011.

| run | `VmRSS` after initialisation | `VmRSS` at the last step | peak `VmHWM` | `Fab` high-water |
|---|---|---|---|---|
| `wall-small`, np = 1, 0008 | | 4,269 MB (end) | 5,423 MB | 1,813 MB |
| `wall-small`, np = 1, 0019 | 3,323 MB | 4,065 MB | **4,931 MB** | 1,813 MB |
| `wall-small`, np = 1, c0 | 2,394 MB | 3,184 MB | 3,955 MB | 1,813 MB |
| `wall-small`, np = 1, c1 | 3,773 MB | 4,464 MB | 5,378 MB | 1,813 MB |
| `wall-small`, np = 8, 0008 | | 569–707 MB (end) | 704–809 MB | 200–247 MB |
| `wall-small`, np = 8, 0019 | 437–527 MB | 550–707 MB | **580–766 MB** | 200–247 MB |
| `wall-small`, np = 8, c0 | 325–412 MB | 430–614 MB | 456–638 MB | 200–247 MB |
| `wall-small`, np = 8, c1 | 494–583 MB | 621–752 MB | 644–820 MB | 200–247 MB |
| `wall-medium`, np = 96, 0008 | | 777–976 MB (end) | 825–994 MB | 168–231 MB |
| `wall-medium`, np = 96, 0019 | 498–667 MB | 625–836 MB | **655–870 MB** | 168–231 MB |

- **0019 against 0008:** 0.5 GB less at np = 1, and 125–170 MB less per rank at np = 96. AMReX's arrays are the same.
- **The cut-cell factorization cache** (R1-3b) holds about 0.9 GB at np = 1 (3,323 against 2,394 MB after initialisation) and about 110 MB per rank at np = 8. The old weights cache (c1) held about 1.4 GB at np = 1.
- **Memory outside AMReX's arrays grows by about 1.4 GB at np = 1 in the first steps, with every setting** (0019: `VmRSS` minus the arrays goes from 1.7 GB after initialisation to 3.1 GB). Part of it is the outer-layer pattern dictionary filling up to its limit: a limit of 2 instead of 8 holds about 0.25 GB less (`docs/r1-1-outer-fit-pattern-reuse.md`, section 8). The rest is not yet attributed; it belongs to the detailed memory profiling in `PROGRESS.md`.
- **`VmPeak` lies about 1.2 GB above `VmHWM` at np = 1** (6,135 against 4,931 MB). That is address space reserved but never touched. Most likely it is the GMRES vectors that hypre allocates at every solve: 62 vectors of the system's size, 1.3 GB at np = 1, of which only as many as the iterations are used (`docs/poisson-hypre.md`, section 8).

## 7. 0022: R1-8, our Poisson code around hypre (2026-12-22)

Your runs: `wall-small` and `drop-small` on the Threadripper, `wall-medium` and `drop-medium` on the cluster. Against 0019 (wall) and 0017 (drop), which changed no solver code since.

| run | `VmRSS` at the last step | peak `VmHWM` | `Fab` now (high-water) |
|---|---|---|---|
| `wall-small`, np = 1, 0019 → 0022 | 4,065 → 3,940 MB | 4,931 → 4,954 MB | 1,602 → 1,616 MB (1,813 → 1,827) |
| `wall-small`, np = 8, 0019 → 0022 | 550–707 → 507–722 MB | 580–766 → 567–785 MB | 177–219 → 179–221 MB (200–247 → 202–249) |
| `wall-medium`, np = 96, 0019 → 0022 | 625–836 → 620–830 MB | 655–870 → 649–862 MB | 88–153 → 89–154 MB (168–231 → 169–232) |
| `drop-small`, np = 1, 0017 → 0022 | 5,373 → 5,385 MB | 5,832 → 5,844 MB | 1,449 → 1,460 MB (1,985 → 1,996) |
| `drop-small`, np = 8, 0017 → 0022 | 710–772 → 710–773 MB | 793–817 → 796–819 MB | 181 → 182 MB (248 → 249) |
| `drop-medium`, np = 96, 0017 → 0022 | 430–592 → 430–590 MB | 466–648 → 467–633 MB | 99–141 → 100–142 MB (191 → 192) |

(`VmRSS` at step 8 for `-small`, step 12 for `-medium`.)

- **R1-8 keeps the coarse/fine masks of the pressure solve until the next regrid.** The masks are AMReX arrays, so they show in `Fab`: 11–14 MB at np = 1, 1–2 MB per rank at np = 8 and 96.
- **In the drop at np = 1 that is the whole change in the peak** (+12 MB). In the wall at np = 1 the peak rose by 23 MB: the masks plus about 9 MB of freed heap memory that the C library keeps, as found locally (`docs/r1-8-amrex-hypre-guide.md`, section B5).
- **At np = 96 the worst rank's peak went down** by 8 MB (wall) and 15 MB (drop).
- **Returning freed memory to the system after each hand-over** (`malloc_trim`) would win at most those few MB here; I suggest dropping that item (`PROGRESS.md`, your call).

## 8. 0025: R1-1b, the outer-layer weighted sums (2026-12-22)

Your runs: `wall-small` and `drop-small` on the Threadripper, against 0022.

| run | `VmRSS` at step 8 | peak `VmHWM` | `Fab` high-water |
|---|---|---|---|
| `wall-small`, np = 1, 0022 → 0025 | 3,940 → 3,921 MB | 4,954 → 4,878 MB | 1,827 MB (unchanged) |
| `wall-small`, np = 8, 0022 → 0025 | 507–722 → 534–690 MB | 567–785 → 564–765 MB | 202–249 MB (unchanged) |
| `drop-small`, np = 1, 0022 → 0025 | 5,385 → 5,335 MB | 5,844 → 5,794 MB | 1,996 MB (unchanged) |
| `drop-small`, np = 8, 0022 → 0025 | 710–773 → 705–766 MB | 796–819 → 786–811 MB | 249 MB (unchanged) |

- **AMReX's arrays did not change;** the saving is outside them, in the outer-fit patterns, which store 74N instead of 84N bytes since 0024 (`docs/r1-1-outer-fit-pattern-reuse.md`, section 9.2).
- **R1-9 (0026) removes AMReX arrays:** the reinitialisation's six whole-level fields (84 bytes per cell of every level and interface) give way to values per tube cell. Locally the peaks fell by 39 MB (32³ drop) and 50 MB (`wall-small`, 5 levels); in `drop-small` the fields take about 380 MB (`docs/r1-9-level-set.md`, sections 2 and 7).

## 9. 0026 and 0027: R1-9, the level-set code (2026-12-22)

Your runs: `drop-small` and `wall-small` on the Threadripper, against 0025. The 0027 runs (np = 8) are identical to 0025 in output.

| run | `VmRSS` at step 8 | peak `VmHWM` | `Fab` high-water |
|---|---|---|---|
| `drop-small`, np = 1, 0025 → 0026 | 5,335 → 4,916 MB | 5,794 → 5,430 MB | 1,996 → 1,618 MB |
| `drop-small`, np = 8, 0025 → 0026 | 705–766 → 663–726 MB | 786–811 → 754–773 MB | 249 → 202 MB |
| `drop-small`, np = 8, 0027 | 663–725 MB | 754–771 MB | 202 MB |
| `wall-small`, np = 1, 0025 → 0026 | 3,921 → 3,799 MB | 4,878 → 4,766 MB | 1,827 → 1,584 MB |
| `wall-small`, np = 8, 0025 → 0026 | 534–690 → 516–678 MB | 564–765 → 544–751 MB | 202–249 → 176–216 MB |
| `wall-small`, np = 8, 0027 | 484–680 MB | 546–750 MB | 176–216 MB |

- **AMReX's arrays fell, as expected:** the reinitialisation's six whole-level fields (84 bytes per cell of every level and interface) are gone. In the drop at np = 1 that is 378 MB, the size estimated in `docs/r1-9-level-set.md`, section 2 (about 380 MB); 47 MB per rank at np = 8.
- **The process peak fell by less in the wall** (112 MB, against 243 MB of `Fab`). There AMReX's arrays peak at the initialisation, but the process peaks at step 3, when other memory is held as well; at the initialisation `VmHWM` is the same as before (4,054 → 4,051 MB).
- **The values that replace the fields are kept per tube cell:** 44 bytes per tube cell, instead of 84 bytes per cell of every level.
