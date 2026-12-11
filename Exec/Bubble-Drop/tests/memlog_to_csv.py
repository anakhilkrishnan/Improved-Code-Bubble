#!/usr/bin/env python3
"""Turn AMReX's memory log ("memlog") into a CSV table, one row per report.

The solver writes the log when AMReX was built with MEM_PROFILE = TRUE (see
tests/README.md). Each report in the log is a set of tables, and every value in
them is a pair "min ... max" over the ranks. This script keeps, for every
report:

  label, Iter, Time                    from the report's heading
  <name>_cur_min/max, <name>_hwm_min/max   memory tracked by AMReX, per category
                                       ("cur" = now, "hwm" = high-water mark so far)
  total_cur_min/max                    sum of the AMReX categories
  VmPeak, VmSize, VmHWM, VmRSS _min/max   process memory from /proc:
                                       VmRSS = resident now, VmHWM = resident peak so far
  node_total, node_free, ... _min/max  memory of the node(s)

All memory values are in MiB. AMReX prints each pair in the unit chosen for the
smaller number (B, KB, MB or GB, rounded down), so values are exact to that
unit only.

usage:  tests/memlog_to_csv.py runs/<run>/memlog [out.csv]
        (without out.csv the table goes to the screen)
"""
import csv
import re
import sys

UNIT = {"B": 1.0, "KB": 1024.0, "MB": 1024.0**2, "GB": 1024.0**3}
PAIR = r"(\d+)\s*\.\.\.\s*(\d+)\s*(B|KB|MB|GB)"


def mib(n, unit):
    return float(n) * UNIT[unit] / 1024.0**2


def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_")


def parse(path):
    reports = []
    cur = None
    pending = None  # header line of a /proc or node row, values on the next line
    for line in open(path):
        head = re.match(r"^\[(\w+) Iter = (-?\d+), Time = ([^\]]+)\] Memory Profile Report", line)
        if head or line.startswith("Final Memory Profile Report") or (
                "Memory Profile Report Across Processes" in line and not head):
            label = head.group(1) if head else line.split(" Memory Profile")[0].strip() or "?"
            cur = {"label": label,
                   "Iter": head.group(2) if head else "",
                   "Time": head.group(3) if head else ""}
            reports.append(cur)
            pending = None
            continue
        if cur is None:
            continue
        if pending is not None:
            pairs = re.findall(r"\[\s*" + PAIR + r"\s*\]", line)
            for name, (mn, mx, unit) in zip(pending, pairs):
                cur[name + "_min"] = round(mib(mn, unit), 3)
                cur[name + "_max"] = round(mib(mx, unit), 3)
            pending = None
            continue
        if line.lstrip().startswith("* Proc VmPeak"):
            pending = ["VmPeak", "VmSize", "VmHWM", "VmRSS"]
            continue
        if line.lstrip().startswith("* Node total"):
            pending = ["node_total", "node_free", "node_free_buffers_cached", "node_shared"]
            continue
        row = re.match(r"^\s*\|\s*(.+?)\s*\|\s*" + PAIR + r"\s*\|\s*(?:" + PAIR + r")?\s*\|", line)
        if row and "#" not in line:
            name = slug(row.group(1))
            if name == "Total":
                cur["total_cur_min"] = round(mib(row.group(2), row.group(4)), 3)
                cur["total_cur_max"] = round(mib(row.group(3), row.group(4)), 3)
            elif row.group(5) is not None:
                cur[name + "_cur_min"] = round(mib(row.group(2), row.group(4)), 3)
                cur[name + "_cur_max"] = round(mib(row.group(3), row.group(4)), 3)
                cur[name + "_hwm_min"] = round(mib(row.group(5), row.group(7)), 3)
                cur[name + "_hwm_max"] = round(mib(row.group(6), row.group(7)), 3)
    return reports


def main():
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        return 2
    reports = parse(sys.argv[1])
    if not reports:
        print("no memory reports found in", sys.argv[1])
        return 1
    first = ["label", "Iter", "Time"]
    proc = [f"{n}_{m}" for n in ("VmRSS", "VmHWM", "VmPeak", "VmSize") for m in ("min", "max")]
    seen = {}  # every column once, in the order it first appears in the log
    for r in reports:
        for k in r:
            seen.setdefault(k, None)
    rest = [k for k in seen if k not in first and k not in proc]
    cols = first + [c for c in proc if c in seen] + rest
    out = open(sys.argv[2], "w", newline="") if len(sys.argv) == 3 else sys.stdout
    w = csv.DictWriter(out, fieldnames=cols)
    w.writeheader()
    for r in reports:
        w.writerow(r)
    if out is not sys.stdout:
        out.close()
        print(f"{len(reports)} reports, {len(cols)} columns -> {sys.argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
