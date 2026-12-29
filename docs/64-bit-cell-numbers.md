# More than 2,147,483,647 cells: 64-bit cell numbers

Status (2026-12-29, entry 0051): done in the code. To use it, hypre must be built with 64-bit global numbers (section 3). With the usual hypre nothing changes, except a clear stop message.

## 1. The limit

Every unknown of the pressure system has one global number: its row in the matrix, counted over all ranks and levels (`MLTraverseIndex`). These numbers were 32-bit integers, in the original code too. Past 2,147,483,647 they wrap round to negative values, and the run stopped with "negative column index". Past about 4.3 billion they wrap to positive values again, so some ranks would not have noticed.

hypre has the same limit by default.

## 2. What changed

- **The numbers have hypre's own type,** `HYPRE_BigInt` (`Src/Header/CellNumber.H`: `CellNumber`, and `CellNumberFab` for one number per cell). It is 32-bit with the usual hypre and 64-bit with one built for it. There is nothing to set in this code.
- **Everything that holds a number follows:** the number arrays and their copies between levels, the sums over ranks, the rows and columns of the matrix, the kept coarse/fine stencils, the hand-over to hypre and back, the system size in `Data.dat`.
- **A clear stop.** The total is counted in 64 bits. If it does not fit into hypre's type, the run stops when the numbers are made:

```
The pressure system has 4600000000 unknowns. This hypre numbers rows with 32-bit integers (at most 2147483647).
Use a hypre built with --enable-mixedint (spack: hypre+mixedint) and compile this code against it, or a smaller grid
```

- **Also:** the cell counts behind the error norms of `ErrorFile` are 64-bit; they are sums over all cells.
- **Still 32-bit:** masks, and counts within one box or one rank.

## 3. Building with 64-bit numbers

**hypre:** the usual configure line plus `--enable-mixedint`, into a folder of its own. On the Threadripper, next to the current one:

```bash
cd /data/mahesh/softwares              # the folder with hypre-2.30.0/
git clone --depth 1 --branch v2.30.0 https://github.com/hypre-space/hypre.git hypre-2.30.0-mixedint
cd hypre-2.30.0-mixedint/src
./configure CC=mpicc CXX=mpicxx --enable-mixedint --with-MPI --enable-shared=no CFLAGS="-O3 -fPIC -std=gnu17" CXXFLAGS="-O3 -fPIC"
make -j 16 && make install
grep MIXEDINT hypre/include/HYPRE_config.h        # must read: #define HYPRE_MIXEDINT 1
```

With spack (Rudra) the variant should be `hypre+mixedint`; `spack info hypre` lists it. Not tried here.

**This code: remove all objects first.** make does not notice that hypre changed, and old objects with 32-bit numbers must not be linked with a 64-bit hypre:

```bash
bash build-local.sh deepclean
bash build-local.sh HYPRE_DIR=/data/mahesh/softwares/hypre-2.30.0-mixedint/src/hypre
```

The same holds when you go back to the usual hypre.

## 4. Testing it on a small grid

`hypre.first_row = 3000000000` starts the numbering there instead of at 0. A small grid then runs with numbers beyond 32 bits everywhere, and must give the same results. It is a test setting only: leave it out otherwise.

```bash
tests/run_test.sh tests/inputs.drop-small 8 small-np8-rows0
tests/run_test.sh tests/inputs.drop-small 8 small-np8-rows3e9 hypre.first_row=3000000000
tests/compare_runs.sh runs/small-np8-rows0 runs/small-np8-rows3e9
```

With the usual hypre, the second run stops with the message of section 2.

## 5. Checks

Local: AMReX 24.11, hypre 2.32.0 built both ways, 2 ranks unless noted. "Identical" is bit for bit.

| | `drop-small` (2 levels, 5 steps) | `wall-small` (6 levels, 5 steps) | `drop-film` (3 steps) |
|---|---|---|---|
| Usual hypre against 0050 | identical | identical | identical |
| 64-bit hypre against 0050 | identical | identical | identical |
| 64-bit hypre, rows from 3,000,000,000 | identical | identical | identical, also at 1 rank and with 2 threads |

- With rows from 3 billion, the film is also identical with `hypre.fixed_numbering = 0`, `hypre.diag_offd_sizes = 0` and `poisson.index_cache = 0`, each against the usual hypre with the same setting.
- The compiler's conversion warnings (`-Wconversion`, against the 64-bit hypre) show no place where a cell number is cut to 32 bits.
- The stop message was tried with the usual hypre and two first rows that do not fit.
- **4 ranks** (`drop-film`): the 64-bit hypre with rows from 3 billion is identical to the usual hypre.
- **AMReX 26.04** with the usual hypre: `drop-small` (3 steps) and `drop-film` identical to 0050.

**Not tested:** a real grid of more than 2^31 cells, hypre 3.1.0, more than 4 ranks, a 64-bit hypre with AMReX 26.04, and singular systems without a pin point (their pinned row is now the first row's number instead of 0).

### Found on the way: the last checkpoint could be missing

`last_plt` and `last_chk` (the steps of the last plot file and checkpoint, `incFSI.H`) had no starting value, in the original too. A run compares them with its last step to decide whether the final files are still to be written. If no such file had been written before and the leftover memory happened to hold the last step's number, the final one was skipped without a message. It showed here in 3-step runs with AMReX 26.04, because 0051 moves these members in memory. They now start at -1. valgrind found these two uses of unset memory and no others (`drop-film`, 1 step, 1 rank).

## 6. Cost

- **Usual hypre:** none.
- **64-bit hypre, an estimate:** about 6 bytes more per cell for the number arrays (32³ boxes, 2 ghost cells), and about 32 bytes per unknown while the matrix is handed over.

**A larger grid needs the memory as well.** This change removes the limit on the numbers only.
