# Libraries that come with the code

Headers only, unchanged from their authors. `Tools/build.sh` uses them; plain `make` uses the paths in the `GNUmakefile`.

| Folder | What | Licence |
|---|---|---|
| `eigen/` | Eigen, the folder `Eigen/` | MPL2; a few files BSD, LGPL, Apache or MINPACK (`COPYING.*`) |
| `boost-math/` | Boost.Math, the folder `include/`. Works without the rest of Boost with `-DBOOST_MATH_STANDALONE` | Boost (`LICENSE`) |
| `algoim/` | Algoim, the folder `algoim/` | BSD-3 (`LICENSE`) |

`VERSIONS` has the version, checksum and address of each download. `SHA256SUMS` has the checksum of every file; `build.sh` stops if one differs.

**Do not edit these files.** To change a version, use `Tools/update_external.sh`, compare results, and commit `External/` by itself.
