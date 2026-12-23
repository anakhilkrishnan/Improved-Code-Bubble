#!/usr/bin/env python3
"""Compare two incFSI checkpoints cell by cell, whatever their box layouts.

usage:  tests/chk_layout_diff.py <run-A> <run-B> [checkpoint]
  e.g.  tests/chk_layout_diff.py runs/drop-small-np8-p0033 runs/drop-small-np8-m64
        (checkpoint: Input, the last step (default), or InputR)

chk_diff.py (used by compare_runs.sh) matches FABs by their index, so it needs the
same boxes in both runs. This script is for runs whose boxes differ, for example a
different amr.max_grid_size: it gathers every valid cell of each MultiFab and
matches cells by their index on the level. Values on faces shared by two boxes
(u, v, w) are averaged first; the script says if the two copies ever disagree.

Each field and level is reported three ways:
  fluid      cells where every level set (<name>_Psi) is negative, the fluid side
  non-fluid  cells where some level set is positive (inside a bubble, outside a drop);
             their values are ghost-fluid extensions and set no physical result directly
  all        every cell; for face values, a face is fluid or non-fluid only when both
             cells beside it are, else it counts only under all
The level sets are taken from run A.

A difference in round-off (about 1e-10 relative to the field's largest value) is what a
change of box layout or rank count gives, through the order of sums and the hypre solve.

Exit code: 0 = identical, 1 = values differ, 2 = missing input, or the two runs do not
cover the same cells. Needs Python 3 and numpy (as chk_diff.py, which it reuses).
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from chk_diff import Header, read_fab, np  # noqa: E402

KEY_SHIFT = 1 << 20  # cell indices up to 2^20 per direction on a level


def cells_of(folder, name):
    """Sorted cell keys, values (ncell, ncomp), index type, and the largest disagreement of shared faces."""
    h = Header(os.path.join(folder, name + "_H"))
    files = {}
    keys, vals = [], []
    for i, (vlo, vhi, itype) in enumerate(h.boxes):
        lo, data = read_fab(folder, h, i, files)
        sl = tuple(slice(vlo[d] - lo[d], vhi[d] - lo[d] + 1) for d in (2, 1, 0))
        sub = data[(slice(None),) + sl]
        z, y, x = np.meshgrid(*[np.arange(vlo[d], vhi[d] + 1, dtype=np.int64) for d in (2, 1, 0)], indexing="ij")
        keys.append(((z * KEY_SHIFT + y) * KEY_SHIFT + x).ravel())
        vals.append(sub.reshape(sub.shape[0], -1).T)
    for f in files.values():
        f.close()
    k = np.concatenate(keys)
    v = np.concatenate(vals)
    itype = h.boxes[0][2]
    uk, inv = np.unique(k, return_inverse=True)
    if len(uk) == len(k):
        return uk, v[np.argsort(k)], itype, 0.0
    sums = np.zeros((len(uk), v.shape[1]))
    np.add.at(sums, inv, v)
    mean = sums / np.bincount(inv, minlength=len(uk))[:, None]
    return uk, mean, itype, float(np.abs(v - mean[inv]).max())


def split(key):
    x = key % KEY_SHIFT
    y = (key // KEY_SHIFT) % KEY_SHIFT
    z = key // (KEY_SHIFT * KEY_SHIFT)
    return x, y, z


def fluid_flags(folder):
    """Cell keys and a flag per cell: True where every level set is negative."""
    names = sorted(os.path.basename(p)[:-2] for p in glob.glob(os.path.join(folder, "*_Psi_H")))
    if not names:
        return None, None
    keys, side = None, None
    for nm in names:
        k, v, _, _ = cells_of(folder, nm)
        pos = v[:, 0] > 0
        keys, side = (k, pos) if keys is None else (keys, side | pos)
    return keys, ~side


def classify(keys, itype, ckeys, cfluid):
    """0 = non-fluid, 1 = fluid, 2 = mixed or unknown, for cells or faces given by keys."""
    def look(k):
        pos = np.searchsorted(ckeys, k)
        pos = np.clip(pos, 0, len(ckeys) - 1)
        found = ckeys[pos] == k
        return np.where(found, cfluid[pos].astype(int), -1)
    if sum(itype) == 0:
        f = look(keys)
        return np.where(f < 0, 2, f)
    d = itype.index(1)
    step = KEY_SHIFT ** d
    a, b = look(keys - step), look(keys)
    a = np.where(a < 0, b, a)
    b = np.where(b < 0, a, b)
    return np.where((a == b) & (a >= 0), a, 2)


def main():
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        return 2
    chk = sys.argv[3] if len(sys.argv) == 4 else "Input"
    roots = []
    for run in sys.argv[1:3]:
        cands = [os.path.join(run, chk, "chk"), os.path.join(run, chk), run]
        root = next((c for c in cands if os.path.isfile(os.path.join(c, "Header"))), None)
        if root is None:
            print(f"no checkpoint found in {run} (looked for {chk}/chk/Header)")
            return 2
        roots.append(root)
    a, b = roots
    print(f"A: {a}\nB: {b}")
    print(f"{'level':>5} {'field':<14} {'cells':>10}  {'all':>21}  {'fluid':>21}  {'non-fluid':>21}")
    print(f"{'':>5} {'':<14} {'':>10}  {'max |A-B|  rel. max':>21}  {'max |A-B|  rel. max':>21}  {'max |A-B|  rel. max':>21}")
    rc = 0
    for lvdir in sorted(glob.glob(os.path.join(a, "Level_*")), key=lambda p: int(p.rsplit("_", 1)[1])):
        lev = int(lvdir.rsplit("_", 1)[1])
        lvb = os.path.join(b, f"Level_{lev}")
        if not os.path.isdir(lvb):
            print(f"level {lev}: missing in B")
            return 2
        ckeys, cfluid = fluid_flags(lvdir)
        for hpath in sorted(glob.glob(os.path.join(lvdir, "*_H"))):
            name = os.path.basename(hpath)[:-2]
            if not os.path.isfile(os.path.join(lvb, name + "_H")):
                print(f"{lev:>5} {name:<14} missing in B")
                rc = 2
                continue
            ka, va, itype, sa = cells_of(lvdir, name)
            kb, vb, _, sb = cells_of(lvb, name)
            if not np.array_equal(ka, kb):
                print(f"{lev:>5} {name:<14} the runs cover different cells ({len(ka)} and {len(kb)})")
                rc = 2
                continue
            d = np.abs(va - vb).max(axis=1)
            scale = float(np.abs(va).max()) or 1.0
            cls = classify(ka, list(itype), ckeys, cfluid) if ckeys is not None else np.full(len(ka), 2)

            def col(mask):
                if not mask.any():
                    return f"{'-':>21}"
                m = float(d[mask].max())
                return f"{m:10.2e} {m / scale:10.2e}"
            line = f"{lev:>5} {name:<14} {len(ka):>10}  {col(np.ones(len(d), bool))}  {col(cls == 1)}  {col(cls == 0)}"
            if max(sa, sb) > 0:
                line += f"   (shared faces disagree by up to {max(sa, sb):.1e})"
            print(line)
            if d.max() > 0 and rc == 0:
                rc = 1
    print("IDENTICAL" if rc == 0 else ("DIFFERENT" if rc == 1 else "INCOMPLETE"))
    return rc


if __name__ == "__main__":
    sys.exit(main())
