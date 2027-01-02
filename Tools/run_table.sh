#!/usr/bin/env bash
# A table of runs made with tests/run_test.sh, from their run_info.txt, inputs, profile.txt and memlog.
#
#   Tools/run_table.sh Exec/Bubble-Drop/runs/medium-*
#
# box: amr.max_grid_size as asked for. boxes: how many each level really has (AMReX cuts them smaller when a
# level has fewer boxes than ranks). Seconds are AMReX's own timers (exclusive), on the slowest rank: write =
# checkpoints and plot files, compute = the whole run without that, solve and setup = hypre, fills = ghost cells
# and copies with their waiting, cutcells and layers = the interface fits. iters: hypre's iterations in all solves
# of the steps that are logged, together. Memory: the peak of all processes
# together, known only as a range (ranks x smallest, ranks x largest).

. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
f='%-12s %-28s %-14s %7s %5s %-24s %8s %7s %7s %6s %7s %7s %8s %7s  %s\n'
printf "$f" case run flavour ranks box boxes compute write solve iters setup fills cutcells layers "memory GB"
for r in "$@"; do
    [ -f "$r/run_info.txt" ] || continue
    np=$(awk '/^nprocs:/ {print $2}' "$r/run_info.txt")
    th=$(awk '/^threads:/ {print $2}' "$r/run_info.txt")
    exe=$(sed -n 's/^exe: *//p' "$r/run_info.txt")
    fl=$(basename "$exe" | sed -E 's/^run-//; s/-([0-9a-f]{7}|copy).*//; s/\.exe$//')
    # the last setting in the inputs file counts
    box=$(sed 's/#.*//' "$r/inputs" | awk -F= '$1 ~ /^ *amr.max_grid_size *$/ {v = $2} END {gsub(/^ +| +$/, "", v); gsub(/ +/, ",", v); print v}')
    case=$(basename "$(dirname "$(dirname "$r")")")
    if ! grep -q '^exit: *0$' "$r/run_info.txt"; then
        printf "$f" "$case" "$(basename "$r")" "$fl" "$np x $th" "$box" "FAILED or not finished"; continue
    fi
    if [ -f "$r/boxes.txt" ]; then boxes=$(cat "$r/boxes.txt"); else boxes=$(boxes_of "$r"); fi
    mem=$(tr '\r' '\n' < "$r/memlog" 2>/dev/null | awk -v np="$np" '
        /VmHWM/ {getline; n = split($0, p, "["); split(p[4], q, /[ ]+/)          # third pair: VmHWM
                 lo = q[2]; hi = q[4]; u = q[5]; f = (u ~ /^GB/) ? 1 : (u ~ /^MB/) ? 1/1024 : 1/1048576}
        END {if (hi != "") printf "%.1f - %.1f", lo * f * np, hi * f * np}')
    it=$(cat "$r"/log.0 "$r"/log 2>/dev/null | awk '/GMRES Iterations/ {s += $(NF-1)} END {if (s) print s}')
    # the first table of profile.txt: name, calls, exclusive min, avg, max
    [ -f "$r/profile.txt" ] || { printf "$f" "$case" "$(basename "$r")" "$fl" "$np x $th" "$box" "$boxes" "no profile.txt (build with: prof)"; continue; }
    awk -v c="$case" -v r="$(basename "$r")" -v fl="$fl" -v nt="$np x $th" -v box="$box" -v boxes="$boxes" -v mem="$mem" -v it="$it" -v f="$f" '
        /^TinyProfiler total time/ {total = $(NF)}
        /Excl. Min/ {t = 1; next}
        /Incl. Min/ {exit}
        t && NF >= 6 && $NF ~ /%$/ {
            name = $1; for (i = 2; i <= NF - 5; i++) name = name " " $i
            x = $(NF-1)
            if (name ~ /VisMF::|WriteCheckpointFile|WriteMultiLevel|incFSI::WriteFile|incFSI::ChkFile/) write += x
            else if (name ~ /GMRES_solve/) solve += x
            else if (name ~ /GMRES_setup/) setup += x
            else if (name ~ /FillBoundary|ParallelCopy|FillPatch|PhysBCFunct/) fills += x
            else if (name ~ /cutcells|[cC]utFit/) cut += x
            else if (name ~ /FIVC_layer|OuterFit/) layer += x
        }
        END {
            if (total == "") printf f, c, r, fl, nt, box, boxes, "no profile.txt", "", "", "", "", "", "", "", ""
            else printf f, c, r, fl, nt, box, boxes, d(total - write), d(write), d(solve), it, d(setup), d(fills), d(cut), d(layer), mem
        }
        function d(x) {return sprintf("%.1f", x)}' "$r/profile.txt"
done
