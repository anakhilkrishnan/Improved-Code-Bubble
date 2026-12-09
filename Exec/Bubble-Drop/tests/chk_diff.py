#!/usr/bin/env python3
"""Compare the data of two incFSI checkpoints, value by value.

usage:  tests/chk_diff.py <checkpoint-A> <checkpoint-B>
  e.g.  tests/chk_diff.py runs/medium-np96-a/Input runs/medium-np96-b/Input

A checkpoint folder holds one MultiFab per field and level, written by AMReX's
VisMF: a text header <name>_H and data files <name>_D_00000, _00001, ...
This script reads every MultiFab of both checkpoints and compares them FAB by
FAB, matched by their index in the header. A different order of the FABs inside
the data files therefore does not count as a difference (AMReX lets the ranks
that share a data file write in the order they become ready). Values are
compared bit for bit. Valid cells and ghost cells are reported separately, and
ghost cells are split into those inside and outside the domain.

Exit code: 0 = all data identical, 1 = valid cells differ,
           3 = only ghost cells differ, 2 = missing or unreadable input.
Needs Python 3 and numpy. Assumes 8-byte little-endian reals (x86).
"""
import os
import re
import sys

try:
    import numpy as np
except ImportError:
    print("chk_diff.py needs numpy:  python3 -m pip install --user numpy")
    sys.exit(2)

BOX_RE = re.compile(r"\(\((-?\d+),(-?\d+),(-?\d+)\) \((-?\d+),(-?\d+),(-?\d+)\) \((\d),(\d),(\d)\)\)")
LITTLE_ENDIAN_DOUBLE = "(8 7 6 5 4 3 2 1)"


class Header:
    """The parts of a VisMF header (<name>_H) that the comparison needs."""

    def __init__(self, path):
        with open(path) as f:
            lines = f.read().split("\n")
        self.version = int(lines[0])
        self.ncomp = int(lines[2])
        ng = [int(x) for x in re.findall(r"-?\d+", lines[3])]
        self.ngrow = ng * 3 if len(ng) == 1 else ng
        self.boxes = []  # valid boxes: (lo, hi, index type)
        self.fods = []   # where each FAB is: (data file name, byte offset)
        for line in lines[4:]:
            if line.startswith("FabOnDisk:"):
                _, name, offset = line.split()
                self.fods.append((name, int(offset)))
            elif not self.fods:
                m = BOX_RE.fullmatch(line.strip())
                if m:
                    v = [int(x) for x in m.groups()]
                    self.boxes.append((tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:9])))
        if not self.boxes or len(self.boxes) != len(self.fods):
            raise ValueError(f"{path}: {len(self.boxes)} boxes but {len(self.fods)} FABs")


def read_fab(folder, header, i, files):
    """Return (lo, data) of FAB i; data has shape (ncomp, nz, ny, nx)."""
    name, offset = header.fods[i]
    f = files.get((folder, name))
    if f is None:
        f = open(os.path.join(folder, name), "rb")
        files[(folder, name)] = f
    f.seek(offset)
    if header.version == 1:  # each FAB starts with a one-line text header
        line = f.readline().decode("ascii", "replace")
        m = BOX_RE.search(line)
        if m is None or LITTLE_ENDIAN_DOUBLE not in line:
            raise ValueError(f"{name} at {offset}: unexpected FAB header {line.strip()!r}")
        v = [int(x) for x in m.groups()]
        lo, hi = v[0:3], v[3:6]
        ncomp = int(line.split()[-1])
    else:  # no FAB headers: the FAB is the valid box grown by ngrow
        vlo, vhi, _ = header.boxes[i]
        lo = [vlo[d] - header.ngrow[d] for d in range(3)]
        hi = [vhi[d] + header.ngrow[d] for d in range(3)]
        ncomp = header.ncomp
    n = [hi[d] - lo[d] + 1 for d in range(3)]
    count = n[0] * n[1] * n[2] * ncomp
    raw = f.read(8 * count)
    if len(raw) != 8 * count:
        raise ValueError(f"{name} at {offset}: file ends early")
    return lo, np.frombuffer(raw, dtype="<f8").reshape(ncomp, n[2], n[1], n[0])


def find_headers(root):
    found = set()
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith("_H"):
                found.add(os.path.relpath(os.path.join(dirpath, fn[:-2]), root))
    return found


def level_of(rel):
    m = re.search(r"Level_(\d+)", rel)
    return int(m.group(1)) if m else 0


def ref_ratio(checkpoint):
    """amr.ref_ratio from the run's inputs file next to the checkpoint (AMReX default: 2)."""
    for cand in (os.path.join(checkpoint, "..", "inputs"), os.path.join(checkpoint, "..", "..", "inputs")):
        if os.path.isfile(cand):
            with open(cand) as f:
                for line in f:
                    m = re.match(r"\s*amr\.ref_ratio\s*=\s*(\d+)", line)
                    if m:
                        return int(m.group(1))
            break
    return 2


def compare_multifab(root_a, root_b, rel, domain0, ratio, files):
    """Compare one MultiFab; return (status, text lines)."""
    folder_a = os.path.dirname(os.path.join(root_a, rel))
    folder_b = os.path.dirname(os.path.join(root_b, rel))
    ha = Header(os.path.join(root_a, rel + "_H"))
    hb = Header(os.path.join(root_b, rel + "_H"))
    if ha.boxes != hb.boxes or ha.ncomp != hb.ncomp or ha.ngrow != hb.ngrow:
        return "valid", ["different grids, number of components or ghost cells: values not compared"]

    lev = level_of(rel)
    scale = ratio ** lev
    n_valid = n_valid_diff = n_ghost_in = n_ghost_out = 0
    max_abs = 0.0
    first_valid = first_ghost = None
    for i, (vlo, vhi, itype) in enumerate(ha.boxes):
        lo, a = read_fab(folder_a, ha, i, files)
        lo_b, b = read_fab(folder_b, hb, i, files)
        if lo != lo_b or a.shape != b.shape:
            return "valid", [f"FAB {i} has a different size in the two runs: values not compared"]
        neq = a.view(np.uint64) != b.view(np.uint64)
        valid = np.zeros(a.shape[1:], dtype=bool)
        valid[vlo[2] - lo[2]:vhi[2] - lo[2] + 1,
              vlo[1] - lo[1]:vhi[1] - lo[1] + 1,
              vlo[0] - lo[0]:vhi[0] - lo[0] + 1] = True
        n_valid += int(valid.sum()) * a.shape[0]
        if not neq.any():
            continue
        # domain of this level for this index type
        dlo = [domain0[0][d] * scale for d in range(3)]
        dhi = [(domain0[1][d] + 1) * scale - 1 + itype[d] for d in range(3)]
        kk, jj, ii = np.meshgrid(*[np.arange(lo[d], lo[d] + a.shape[3 - d]) for d in (2, 1, 0)], indexing="ij")
        inside = ((ii >= dlo[0]) & (ii <= dhi[0]) & (jj >= dlo[1]) & (jj <= dhi[1])
                  & (kk >= dlo[2]) & (kk <= dhi[2]))
        for c in range(a.shape[0]):
            dv = neq[c] & valid
            dg = neq[c] & ~valid
            if dv.any():
                n_valid_diff += int(dv.sum())
                av, bv = a[c][dv], b[c][dv]
                fin = np.isfinite(av) & np.isfinite(bv)
                if fin.any():
                    max_abs = max(max_abs, float(np.max(np.abs(av[fin] - bv[fin]))))
                if first_valid is None:
                    z, y, x = [int(t[0]) for t in np.nonzero(dv)]
                    first_valid = (c, (x + lo[0], y + lo[1], z + lo[2]), a[c, z, y, x], b[c, z, y, x])
            if dg.any():
                n_ghost_in += int((dg & inside).sum())
                n_ghost_out += int((dg & ~inside).sum())
                if first_ghost is None:
                    z, y, x = [int(t[0]) for t in np.nonzero(dg)]
                    first_ghost = (c, (x + lo[0], y + lo[1], z + lo[2]), a[c, z, y, x], b[c, z, y, x])

    lines = []
    status = "identical"
    if n_valid_diff:
        status = "valid"
        c, cell, va, vb = first_valid
        lines.append(f"valid: {n_valid_diff} of {n_valid} values differ, max |A-B| = {max_abs:.3g}; "
                     f"first at component {c}, cell {cell}: A = {va:.17g}, B = {vb:.17g}")
    if n_ghost_in or n_ghost_out:
        if status == "identical":
            status = "ghost"
        c, cell, va, vb = first_ghost
        lines.append(f"ghost: {n_ghost_in + n_ghost_out} values differ ({n_ghost_in} inside the domain, "
                     f"{n_ghost_out} outside); first at component {c}, cell {cell}: A = {va:.17g}, B = {vb:.17g}")
    if status == "identical":
        layout = "" if ha.fods == hb.fods else " (FABs stored in a different order in the data files)"
        lines.append("identical" + layout)
    return status, lines


def main():
    if len(sys.argv) != 3:
        print(__doc__.split("\n\n")[1])
        return 2
    root_a, root_b = sys.argv[1], sys.argv[2]
    for r in (root_a, root_b):
        if not os.path.isdir(r):
            print(f"MISSING    {r}")
            return 2
    rels_a, rels_b = find_headers(root_a), find_headers(root_b)
    if not rels_a:
        print(f"no MultiFab headers (*_H) found under {root_a}")
        return 2
    rc = 0
    for rel in sorted(rels_a ^ rels_b):
        print(f"  {rel}: only in {'A' if rel in rels_a else 'B'}")
        rc = 2
    rels = sorted(rels_a & rels_b, key=lambda r: (level_of(r), r))

    # level-0 domain = bounding box of the level-0 valid boxes, made cell-centred
    lev0 = [r for r in rels if level_of(r) == 0]
    h0 = Header(os.path.join(root_a, lev0[0] + "_H"))
    lo0 = [min(b[0][d] for b in h0.boxes) for d in range(3)]
    hi0 = [max(b[1][d] for b in h0.boxes) - h0.boxes[0][2][d] for d in range(3)]
    ratio = ref_ratio(root_a)

    files = {}
    counts = {"identical": 0, "valid": 0, "ghost": 0}
    try:
        for rel in rels:
            status, lines = compare_multifab(root_a, root_b, rel, (lo0, hi0), ratio, files)
            counts[status] += 1
            print(f"  {rel:<28s} {lines[0]}")
            for extra in lines[1:]:
                print(f"  {'':<28s} {extra}")
    except (OSError, ValueError) as err:
        print(f"error: {err}")
        return 2
    finally:
        for f in files.values():
            f.close()

    if counts["valid"]:
        print(f"RESULT: valid data differ in {counts['valid']} of {len(rels)} fields")
        return 1
    if counts["ghost"]:
        print(f"RESULT: valid data identical; ghost cells differ in {counts['ghost']} of {len(rels)} fields")
        return 3
    print(f"RESULT: all data identical ({len(rels)} fields)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
