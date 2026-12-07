#!/bin/bash
# task 1417: picks the first node of the list (lines: node partition minutes) that can take a CPU reference render now. Read-only.
#   pick1417.sh [LIST] [SKIP,SKIP...]
# A node is taken when Slurm shows it idle, no job that is not FastH3's own runs on it or waits for it, no other reference
# render of ours runs on it or asks for it, and the toolkit's own check (fh-submit.sh --check) calls it usable.
# bh-glx-120-b04u08 may also be busy (coordinator, 00:50 PST 12-07: queue behind on it with plain sbatch).
# prints "PICK node partition minutes" (exit 0), else one line per node with the reason (exit 1)
B=$(cd "$(dirname "$0")" && pwd); F=/data/smarton/fasth3; skip=",${2:-},"
sl() { "$@" 2> /dev/null | grep -vi topology; }
refs=$(sl squeue -h -u "${USER:-$(id -un)}" -o '%j|%T|%N|%n' | grep '^smarton-fasth3-ref-' | grep -v '^smarton-fasth3-ref-t1417')
while read -r n p m; do
  case "$n" in bh-glx-*) ;; *) continue ;; esac
  case "$skip" in *",$n,"*) echo "$n: left out (its pre-check for this task did not pass)"; continue ;; esac
  st=$(sl sinfo -h -N -n "$n" -o %T | sort -u | paste -sd,)
  case "$n:$st" in
    *:idle) ;;
    bh-glx-120-b04u08:mixed | bh-glx-120-b04u08:allocated) ;;
    *) echo "$n: Slurm state ${st:-unknown}"; continue ;;
  esac
  if [ "$n" = bh-glx-120-b04u08 ]; then o=; else o=$(bash "$B/others1417.sh" "$n" any | head -1); fi
  [ -z "$o" ] || { echo "$n: not FastH3's job there: $o"; continue; }
  r=$(echo "$refs" | grep -F "$n" | head -1)
  [ -z "$r" ] || { echo "$n: another reference render of ours: $r"; continue; }
  c=$(bash $F/bin/fh-submit.sh --check --mode cpu --ref-render --node "$n" --part "$p" --time "$m" --name t1417-pick 2>&1 | grep "^$n: " | head -1)
  case "$c" in "$n: usable now"*) ;; "$n: usable"*) [ "$n" = bh-glx-120-b04u08 ] || { echo "$c"; continue; } ;; *) echo "${c:-$n: the toolkit gave no line for it}"; continue ;; esac
  echo "PICK $n $p $m"; exit 0
done < "${1:-$B/nodes-allowed}"
exit 1
