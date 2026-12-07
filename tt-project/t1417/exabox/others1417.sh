#!/bin/bash
# task 1417: lists jobs that are not FastH3's own (another user's, or another project's under this account) and that hold or
# wait for a node. Read-only. Used on the login node before a submit and on the compute node before each forward.
#   others1417.sh NODE [pending|any]     pending: only jobs waiting for the node; any: also jobs running on it
# A waiting job counts when it asks for this node by name, or asks for no node and waits for resources in one of its partitions.
node=$1; mode=${2:-any}; me=${USER:-$(id -un)}
sl() { "$@" 2> /dev/null | grep -vi topology; }
ours() { [ "$1" = "$me" ] && case "$2" in smarton-fasth3-*) true ;; *) false ;; esac; }
parts=$(sl sinfo -h -N -n "$node" -o %P | tr -d '*' | sort -u | paste -sd'|')
if [ "$mode" = any ]; then
  sl squeue -h -t R,CG,S -w "$node" -o '%i|%u|%T|%M|%l|%j' | while IFS='|' read -r id u t m l name; do
    case "$id" in [0-9]*) ;; *) continue ;; esac
    ours "$u" "$name" || echo "running: $id $u $t $m of $l $name"
  done
fi
sl squeue -h -t PD -o '%i|%u|%P|%r|%n|%Y|%j' | while IFS='|' read -r id u p r req sched name; do
  case "$id" in [0-9]*) ;; *) continue ;; esac
  ours "$u" "$name" && continue
  case "$r" in JobHeldUser | JobHeldAdmin | Dependency | BeginTime) continue ;; esac
  hit=
  for l in "$req" "$sched"; do
    [ -n "$l" ] && [ "$l" != "(null)" ] || continue
    sl scontrol show hostnames "$l" | grep -qx "$node" && hit=1
  done
  if [ -z "$hit" ] && { [ -z "$req" ] || [ "$req" = "(null)" ]; } && [ -n "$parts" ]; then
    case "$r" in Resources | Priority) echo ",$p," | grep -qE ",($parts)," && hit=1 ;; esac
  fi
  [ -n "$hit" ] && echo "pending: $id $u $p $r $name"
done
exit 0
