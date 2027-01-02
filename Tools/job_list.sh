#!/bin/bash
# The job that submit_list.sh starts; not to be called by hand.
# Arguments: folder of the code, machine, nodes, list, programs

set -o pipefail
. "$1/Tools/common.sh" || exit 2        # Slurm runs a copy of this file, so the folder has to be given
MACHINE=$2; nodes=$3 list=$4
shift 4
programs=("$@")
load_machine
if gpu_program "${programs[0]}"; then use_gpu_nodes; fi
load_env || die "load_env of $machine failed"
run_env
export NPFLAG=-n OMP_PLACES=cores OMP_PROC_BIND=close

listname=$(basename "$list" .txt)
results=$top/Exec/results-$listname-$machine
mkdir -p "$results" || die "cannot make $results"
cp "$list" "$results/list.txt"
touch "$results/compare.txt"
if [ $want_gpu = yes ]; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$results/gpus.txt"
    nvidia-smi topo -m >> "$results/gpus.txt"       # which cores are near which GPU
fi
rows=() caseruns=()
summary() { "$top/Tools/run_table.sh" "${rows[@]}" > "$results/summary.txt"; }

failed=0
while read -r word a b c d e rest; do
    case $word in
        ''|'#'*|nodes) continue ;;
        case)
            dir=$top/Exec/$a inputs=$b settings="$c $d $e $rest" short=${a#Bubble-}-$(case_name "$b")
            caseruns=() uncompared=no
            cd "$dir" || exit 2 ;;
        run)
            name=$(case_name "$inputs")-$(run_name "$b" "$d" "$e")-a run=runs/$(case_name "$inputs")-$(run_name "$b" "$d" "$e")-a
            if finished "$run"; then
                echo "$short $name: done before"
            else
                if [ -e "$run" ]; then          # the time limit or a failure ended it: keep it out of the way
                    i=1; while [ -e "$run.unfinished-$i" ]; do i=$((i + 1)); done
                    mv "$run" "$run.unfinished-$i"
                fi
                EXE=$(printf '%s\n' "${programs[@]}" | grep -F "$dir/" | grep -E "$(program_pattern "$a")") OMP_NUM_THREADS=$d
                MPIRUN="$LAUNCHER $(placement "$b" "$d" "$nodes")"
                export EXE OMP_NUM_THREADS MPIRUN
                gpu=""; [ $want_gpu = no ] || gpu=$(gpu_settings "$a")
                # stdin: mpirun must not read the rest of the list
                # shellcheck disable=SC2086
                tests/run_test.sh "$inputs" "$b" "$name" $gpu $settings $rest < /dev/null || {
                    failed=$((failed + 1)); tail -5 "$run/stdout.txt" 2>/dev/null; }
                cp "${EXE%.exe}.build.txt" "$run/" 2>/dev/null
            fi
            cp "$run"/run-*.build.txt "$results/" 2>/dev/null
            for f in profile.txt memlog run_info.txt inputs; do
                [ -f "$run/$f" ] && cp "$run/$f" "$results/${f%.txt}-$short-${name#*-}$([[ $f == *.txt ]] && echo .txt)"
            done
            grep -h 'bound to\|binding' "$run/stdout.txt" 2>/dev/null | sort -t' ' -k4n | head -4 >> "$results/run_info-$short-${name#*-}.txt"
            grep -h 'poisson.special_rows = 2' "$run/stdout.txt" 2>/dev/null >> "$results/run_info-$short-${name#*-}.txt"
            [ -f "$run/boxes.txt" ] || boxes_of "$run" > "$run/boxes.txt"
            rows+=("$dir/$run") caseruns+=("$dir/$run")
            summary ;;
        identical|roundoff)
            pre=runs/$(case_name "$inputs") title="== $short: $a against $b, expected: $word"
            grep -qxF "$title" "$results/compare.txt" && continue       # done before
            if ! finished "$pre-$a-a" || ! finished "$pre-$b-a"; then
                echo "$title: not both finished"; uncompared=yes; continue
            fi
            if program=$(comparison_program); then
                text=$("$program" "$pre-$a-a" "$pre-$b-a" 2>&1 < /dev/null); status=$?
            else text="no comparison program" status=2; fi
            case $status:$word in
                0:*)          verdict="IDENTICAL" ;;
                3:identical)  verdict="NOT AS EXPECTED: ghost cells or text files differ" ;;
                1:identical)  verdict="NOT AS EXPECTED: results differ" ;;
                [13]:*)       verdict=$(echo "$text" | sed -n 's/^Input.*DIFFERENT, //p' | tail -1); verdict="differs, ${verdict:-in ghost cells or text files only}" ;;
                *)            verdict="COULD NOT BE COMPARED"; uncompared=yes; title="$title, failed" ;;
            esac
            { echo "$title"; echo "$verdict"; echo "$text"; echo; } >> "$results/compare.txt" ;;
        delete-fields)      # not while a comparison is missing: it needs these
            all=yes
            [ $uncompared = no ] || all=no
            for run in ${caseruns[@]+"${caseruns[@]}"}; do finished "$run" || all=no; done
            [ $all = yes ] || { echo "$short: a run or a comparison is missing, so all checkpoints are kept"; continue; }
            for run in ${caseruns[@]+"${caseruns[@]}"}; do
                rm -rf "${run:?}/Input" "${run:?}/InputR" "${run:?}"/Output/plt*
            done ;;
    esac
done < "$list"

cat "$results/summary.txt"
echo
# title and verdict of every comparison, also those of earlier submissions
awk '/^== / {t = substr($0, 4); getline; print t " -> " $0}' "$results/compare.txt" | tee "$results/verdicts.txt"
echo
echo "$failed run(s) failed. Everything to send back is in Exec/$(basename "$results")/"
