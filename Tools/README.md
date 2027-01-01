# Building with `Tools/build.sh`

```
git clone <this repository>          (or unpack a copy)
cd Improved-Code-Bubble
Tools/check.sh                       optional: what is there, what fits, and why not
Tools/build.sh                       builds what is missing, then both cases
```

The programs are `Exec/<case>/run-<flavour>-<commit>.exe`. **Nothing is run**; the first job shows whether the program works.

Plain `make` in `Exec/<case>` works as before. `build.sh` calls the same `GNUmakefile`, only with other paths, and keeps its object files in `build/`.

## Flavours

| Command | Threads in our code and AMReX | Threads in hypre |
|---|---|---|
| `Tools/build.sh` | no | no |
| `Tools/build.sh omp` | yes | no |
| `Tools/build.sh omp-hypre` | yes | yes |
| `Tools/build.sh gpu` | no; NVIDIA GPUs | GPUs |
| `Tools/build.sh gpu-omp` | for the loops that are left on the CPU; NVIDIA GPUs | GPUs |

- **`omp` to test a change of the code:** results do not depend on the number of threads.
- **`omp-hypre` for timings, and for production where it pays:** results change at round-off with the number of threads, as with the number of ranks. From 3 threads on, two runs of the same program also differ in the last digits.
- **`gpu`, `gpu-omp`:** results agree with the CPU's to round-off. Use `gpu-omp` for now, because several loops still run on the CPU (`docs/r3-gpu-port.md`, section 6).
- **`prof`** can be added to each, for example `Tools/build.sh omp-hypre prof`. `profile.txt` and `memlog` need it.

`Tools/build.sh --help` lists the options.

## Test jobs

```
cd Exec/Bubble-Drop
../../Tools/submit_test.sh tests/inputs.drop-medium                      two runs, then compared
../../Tools/submit_test.sh --threads 4 --runs 1 tests/inputs.drop-medium one run with 4 threads per rank
```

The same command works on every machine: it submits a job where there is Slurm, and runs directly elsewhere. `--dry-run` shows the `sbatch` line. `Tools/build.sh --test-run` builds and then starts such a test; without that option it never does.

**Many runs in one job:** a list in `Tools/lists/` holds the runs and the comparisons.

```
Tools/submit_list.sh --dry-run Tools/lists/openmp-1-check.txt      check it first
Tools/submit_list.sh Tools/lists/openmp-1-check.txt
```

All runs use the same nodes, one after the other. Runs with `gpu` or `gpu-omp` go to the GPU nodes, so a list has only these or none; a comparison may name a finished run of an earlier list. The comparisons need no Python: `Tools/compare_checkpoints.cpp` is compiled when needed. By hand: `build/<machine>/compare_checkpoints <run A> <run B>`, in a job. After a time limit, submit the list again: finished runs are skipped. Tables, logs and comparisons end up in `Exec/results-<list>-<machine>/`. `Tools/run_table.sh <run folders>` prints the table for any runs.

## How it finds the libraries

1. The **machine file** in `Tools/machines/` is chosen by the cluster or host name. It loads the compiler and MPI, and names the top folders to search. It has no path to any library.
2. **Each AMReX and hypre install** in these folders is read, not run: version, options, compiler, MPI. The first one that fits is used. What must fit is in `Tools/needs.sh`.
3. **If none fits,** `build.sh` downloads that release from GitHub, checks its commit, and builds it in `<softwares>/bubble-deps/`. This happens once per version, compiler and MPI. Other folders are never written to.
4. **Eigen, Boost.Math and Algoim** come with the code, in `External/`.

| Machine | AMReX | hypre | Searches | Builds libraries in |
|---|---|---|---|---|
| Param Pravega | 24.11 | 2.32.0 | `/scratch/$USER/softwares`, `$HOME/softwares` | the first of these that is writable |
| Rudra | 26.09 | 3.1.0 | the same | the same |
| Threadripper | 26.04 | 2.30.0 | `/data/mahesh/softwares`, `$HOME/softwares` | the same |
| any other | 24.11 | 2.32.0 | `$HOME/softwares` | the same |

hypre always has 64-bit cell numbers, with and without threads.

**GPU nodes.** The machine file has a second part for them: `load_env_gpu` (modules), `GPU_ARCH` (the generation of the GPUs) and the job options. It is used for the flavours `gpu` and `gpu-omp`, and for jobs with a program `run-gpu*`; the CPU flavours do not see it. AMReX and hypre for GPUs are always built by `build.sh`, in `bubble-deps/`.

| Machine | CUDA, GCC | AMReX | hypre | GPUs |
|---|---|---|---|---|
| Param Pravega | 12.2 (HPC SDK 23.9), 11.2 | 26.12 | 3.1.0 | V100 |
| Rudra | 13 (HPC SDK 25.11), 13.4 | 26.12 | 3.1.0 | 2 × A100 per node; partition `gpu-debug` (at most 4 nodes, 1 hour) |
| Threadripper, with `nvcc` in the PATH | as found | 26.12 | 3.1.0 | RTX Ada (a guess) |
| any other with `nvcc` in the PATH | as found | as its machine file says | the same | A100, or `GPU_ARCH` in the machine file |

`Tools/check.sh gpu` shows what it finds, and beside our settings what Slurm says about the GPU nodes.

**A new machine:** copy `machines/generic.sh` to `machines/<name>.sh` and change what differs.

## Good to know

- **Records.** Beside each program is a `.build.txt`: commit, changed files, compiler, MPI, libraries and their folders. It is for people; no script reads it. `submit_test.sh` puts a copy in the folder of each run.
- **Names.** With local changes the name ends in `-changed`. An existing program is never overwritten; another one of the same name gets `-2`, `-3`, … Each is about 150 MB, so delete old ones.
- **Rebuilding.** `build.sh` compiles everything again when a library, the compiler or a compiler flag has changed. Plain `make` does not notice that.
- **Without internet:** clone the release elsewhere and copy it to the folder that the error message names.
- **Another folder for libraries:** `BUBBLE_DEPS=/some/folder/bubble-deps Tools/build.sh`.
- **Login nodes.** hypre's own `configure` starts a few tiny test programs, as it does when built by hand. Our program is not started.
- **A copy without git** (`git archive`): include `Tools` and `External`. The commit is written into the copy, so its programs are named `run-mpi-<commit>-copy.exe`.
