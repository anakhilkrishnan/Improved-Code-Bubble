# Notes of the optimization effort

These are the working notes of the effort, kept while it went on. "You" is Akhil, who ran the Threadripper and cluster tests; "I" and "Claude" is the AI assistant that wrote the changes and the notes. Files named `Exec/results-...` are raw test results.

What is planned and what is done: `PROGRESS.md`. Every patch: `CHANGES.md`. The versions of the routines and how to go back to an older one: `SETTINGS.md`. How to run the test cases: `Exec/Bubble-Drop/tests/README.md` and `Exec/Bubble-wall/tests/README.md`.

**The plan**

| note | what it holds |
|---|---|
| `first-pass-optimization-study.md` | Round 0: every subroutine rated for single rank, MPI and OpenMP/GPU, and the 15 avenues that are the items R1-1 … R3-15 of `PROGRESS.md` |
| `round-0.5-portability-conventions.md` | Round 0.5: the conventions C1–C18 and overrides P1–P4 that every patch keeps to |
| `baseline-optimizations.md` | The earlier optimization pass already in the code: its inputs, what each does, and its effect on results |
| `baseline-profiles.md` | The first profiles (2026-12-09), which set the order of Round 1 |

**Results**

| note | what it holds |
|---|---|
| `round1-results.md` | Round 1 against the start: time, memory, where the time goes now, what Round 1 can still reach |
| `original-code.md` | The original code (before the version this project started from) against today's: time, memory, results, and how much of the time saved was bought with memory |
| `memory-profiles.md` | Memory per step and per rank, from AMReX's memory profiler |
| `bubble-wall.md` | How Bubble-wall differs from Bubble-Drop, its test cases and your runs of them |

**Design notes, one per item**

| note | item |
|---|---|
| `r1-1-outer-fit-pattern-reuse.md` | R1-1, R1-1b, R1-1c: outer-layer fits reused by stencil pattern |
| `r1-3-cut-cell-fits.md` | R1-3: the cut-cell fit passes |
| `r1-10-modal-analysis.md` | R1-10: the spherical-harmonic modal analysis (figures in `figures/`) |
| `r1-9-level-set.md` | R1-9: the level-set code (tube, transport, reinitialisation) in kernel form, with its working values per tube cell |
| `poisson-hypre.md` | R1-8: the pressure solve, and what comes from hypre |
| `r1-8-amrex-hypre-guide.md` | R1-8: how to couple AMReX to hypre well (a guide for anyone doing it), and what R1-8 changed, gained and how it was checked |
| `r3-openmp.md` | Round 3, part 1: the OpenMP build. What threads will and will not change (ghost cells, memory, time, hypre), the steps, a rule for results with threads, how to build and run |
| `r3-gpu-scan.md` | Round 3, part 2: what is ready for the GPU and what is not, judged by a CUDA compiler and by reading; the time in each category, the limits, larger problems, the loops that still need threads, the order of work |
| `r3-gpu-port.md` | Round 3, part 3: the port itself. One source for CPU, threads and GPU; the rules for a kernel; what each step changed and why; how to build and run on GPUs; the first runs on Rudra, what they showed and what was done about it; hypre's smoothers; what still runs on the CPU; how it was checked |
| `r3-cut-cell-poly.md` | Round 3: the cut-cell fits in reduced form (`ghost.cut_fit_cache = 3`): the idea, accuracy, checks, your Threadripper runs, the balance over the ranks and its tests up to the size of the `-medium` cases |
| `64-bit-cell-numbers.md` | Grids of more than 2,147,483,647 cells: the global cell numbers in hypre's own type, how to build hypre for it, and a test on a small grid |
| `singular-fits.md` | Cut-cell fits that their cells do not determine (`ghost.singular_check`): the flag `Sing_` that nothing set, the steps down to a lower order, and the file `recursive_order_drop.dat` |
| `r3-max-grid-size.md` | Round 3: what a larger `amr.max_grid_size` does (memory, ghost cells, balance, time), how AMReX applies it per level, and the drop case's dependence on how boxes are cut |

Code comments of the earlier pass cite further notes that are not in the repository (`PROGRESS.md`, Documentation).
