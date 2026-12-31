#!/usr/bin/env bash
# Run a whole list of tests, one after the other, in one job on the same nodes.
#
#   Tools/submit_list.sh Tools/lists/openmp-1-check.txt
#
# Submit the same list again to go on after a time limit: finished runs are kept and skipped.
# At the end the small files of all runs, a table and the comparisons are in Exec/results-<list>-<machine>/.
#
# Options, before the list:
#   --time H:MM:SS   --partition NAME   --nodes N (default: the 'nodes' line of the list)
#   --dry-run        only check the list and show the command
#
# A list has these lines (see Tools/lists/):
#   nodes 2
#   case Bubble-Drop tests/inputs.drop-medium PlotInt=-100000     folder in Exec/, inputs file, settings for all its runs
#   run omp-prof 24 x 4 tag [name=value ...]                      flavour, ranks x threads -> runs/medium-np24-t4-tag-a
#   identical np24-t4-tag np24-tag                                compare two runs of the case: must be bitwise equal
#   roundoff np24-t4-tag np96-tag                                 ... largest difference, for other ranks or boxes
#                                                                 (either may also be a finished run of an earlier list)
#   delete-fields                                                 remove checkpoints and plot files of the case's runs above
#                                                                 (3 to 5 GB each for a medium case; logs and tables stay).
#                                                                 Not done if a run failed or could not be compared
# Runs with the flavours gpu and gpu-omp use the GPU nodes, so a list has only these or none of them.
# The program of a flavour is the newest Exec/<case>/run-<flavour>-<commit>.exe at the time of this command;
# programs built while the job waits do not matter.

. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

time="" partition="" nodes="" dry=no
while [[ ${1:-} == -* ]]; do
    case $1 in
        -h|--help) sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 0 ;;
        --dry-run) dry=yes; shift; continue ;;
        --time|--partition|--nodes) [ -n "${2:-}" ] || die "$1 needs a value" ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
    eval "${1#--}=\$2"
    shift 2
done
[ $# = 1 ] || { "$0" --help; exit 2; }
[ -f "$1" ] || die "no list $1"
list=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
load_machine
flavours=$(awk '$1 == "run" {print $2}' "$list" | sort -u)
if grep -q '^gpu' <<< "$flavours"; then
    ! grep -qv '^gpu' <<< "$flavours" || die "a list has runs for GPU nodes or for CPU nodes, not both ($(echo $flavours))"
    use_gpu_nodes
fi
nodes=${nodes:-$(awk '$1 == "nodes" {print $2}' "$list")}
nodes=${nodes:-$JOB_NODES}
[[ $nodes =~ ^[1-9][0-9]*$ ]] || die "--nodes $nodes is not a number"
[ $SCHEDULER = slurm ] || [ "$nodes" = 1 ] || die "$machine has one node; this list is for $nodes"

# check every line now, not after hours in the queue
n=0 names=" " programs=()
while read -r word a b c d e rest; do
    case $word in
        ''|'#'*|nodes|delete-fields) ;;
        case) dir=$top/Exec/$a; inputs=$b; names=" "
              [ -f "$dir/$inputs" ] || die "no Exec/$a/$inputs" ;;
        run)  [[ $b$d =~ ^[0-9]+$ ]] && [ "$c" = x ] && [ -n "$e" ] || die "not of the form 'run flavour ranks x threads tag': $word $a $b $c $d $e"
              [ -n "${dir:-}" ] || die "a 'case' line has to come first"
              exe=$(newest_program "$dir" "$a") || die "no program run-$a-<commit>.exe in ${dir#$top/}. Build it: Tools/build.sh $(build_words "$a")"
              placement "$b" "$d" "$nodes" > /dev/null || die "$b ranks x $d threads do not fit $nodes node(s) with $SOCKETS_PER_NODE x $((CORES_PER_NODE / SOCKETS_PER_NODE)) cores"
              name=$(run_name "$b" "$d" "$e"); names="$names$name "; n=$((n + 1))
              [[ " ${programs[*]} " == *" $exe "* ]] || programs+=("$exe")
              state=new; finished "$dir/runs/$(case_name "$inputs")-$name-a" && state="done, will be skipped"
              printf '%-12s %-18s %4s x %-3s %-22s %-34s %s\n' "$(basename "$dir")" "$a" "$b" "$d" "$name" "$rest" "$(basename "$exe"), $state" ;;
        identical|roundoff) for r in "$a" "$b"; do
                  [[ $names == *" $r "* ]] || finished "$dir/runs/$(case_name "$inputs")-$r-a" || die "'$word $a $b': no run $r before it in this case, and none from an earlier list"
              done ;;
        *) die "unknown line: $word $a $b" ;;
    esac
done < "$list"
say "$machine: $n runs on $nodes node(s)"
if grep -qE '^(identical|roundoff) ' "$list"; then
    ( load_env > /dev/null 2>&1; comparison_program > /dev/null ) || die "the runs could not be compared at the end; nothing was submitted"
fi

job=("$top/Tools/job_list.sh" "$top" "$machine" "$nodes" "$list" "${programs[@]}")
if [ $SCHEDULER = slurm ]; then
    # shellcheck disable=SC2206
    cmd=(sbatch --job-name=bubble-list --partition="${partition:-$JOB_PARTITION}" --time="${time:-$JOB_TIME}"
         --nodes="$nodes" --ntasks-per-node="$CORES_PER_NODE" --cpus-per-task=1 $JOB_OPTIONS
         --output="$top/Exec/job.%J.out" --error="$top/Exec/job.%J.err" "${job[@]}")
else
    cmd=(bash "${job[@]}")
fi
[ $dry = no ] || { printf '%q ' "${cmd[@]}"; echo; exit 0; }
exec "${cmd[@]}"
