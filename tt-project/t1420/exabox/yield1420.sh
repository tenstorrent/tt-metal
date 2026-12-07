#!/bin/bash
# task 1420 (exabox, read-only): does a job that is not FastH3's own wait for this node?   yield1420.sh [NODE]
#   exit 0: yes; prints "job <id> of <user> (<name>, <reason>)": the render keeps its forwards, ends with exit 75 and is
#           queued again behind that job      exit 1: no      exit 2: squeue or sinfo could not be read (the render goes on)
#   exit 0 as well, printing "node <node> is <state>", when the node is being drained or is in maintenance: its admins want it.
# Waiting = pending, not held, not waiting on a dependency, a start time or a partition's own state, and not waiting on
# nodes that are down or drained (reason "UnavailableNodes:..." or "Nodes required for job are DOWN..."), and either it asks
# for this node by name, or it names no node, sits in a partition this node is in and waits for Resources, Priority or
# "ReqNodeNotAvail, May be reserved for other job" (what this cluster shows for a job whose nodes are busy; queue read of
# 01:10 PST 12-07). When in doubt it counts: stepping aside costs one model load, not stepping aside costs the other job hours.
# FastH3's own jobs (name smarton-fasth3-*) are skipped: the toolkit orders those among themselves.
# Self-test without Slurm: YIELD_SQ=<file of 'id|user|name|asked nodes|partitions|reason' rows> YIELD_PARTS=p1,p2 yield1420.sh NODE
node=${1:-${SLURMD_NODENAME:-$(hostname -s)}}
if [ -n "${YIELD_SQ:-}" ]; then rows=$(cat "$YIELD_SQ") || exit 2; parts=${YIELD_PARTS:-}; state=${YIELD_STATE:-allocated}
else
  rows=$(timeout 30 "${SQUEUE:-squeue}" -h -t PD -o '%i|%u|%j|%n|%P|%r') || exit 2
  info=$(timeout 30 "${SINFO:-sinfo}" -h -N -n "$node" -o '%P|%T') || exit 2
  parts=$(cut -d'|' -f1 <<< "$info" | tr -d '*' | sort -u | paste -sd,); state=$(cut -d'|' -f2 <<< "$info" | head -1)
  [ -n "$parts" ] || exit 2
fi
case $state in drain*|maint*) echo "node $node is $state"; exit 0 ;; esac
expand() { case $1 in *'['*) timeout 20 "${SCONTROL:-scontrol}" show hostnames "$1" 2> /dev/null || echo "$1" ;; *) echo "$1" | tr , '\n' ;; esac; }
while IFS='|' read -r id user name req part reason; do
  [ -n "$id" ] || continue
  case $name in smarton-fasth3-*) continue ;; esac
  case $reason in JobHeld*|Dependency*|BeginTime*|Partition*|QOS*|Assoc*|JobArrayTaskLimit*|Licenses*|*UnavailableNodes:*|"Nodes required for job are DOWN"*) continue ;; esac
  if [ -n "$req" ]; then
    expand "$req" | grep -qx "$node" || continue
  else
    case $reason in Resources*|Priority*|"ReqNodeNotAvail, May be reserved"*) ;; *) continue ;; esac
    hit=0; for p in ${part//,/ }; do case ",$parts," in *",$p,"*) hit=1 ;; esac; done
    [ $hit = 1 ] || continue
  fi
  echo "job $id of $user ($name, $reason)"; exit 0
done <<< "$rows"
exit 1
