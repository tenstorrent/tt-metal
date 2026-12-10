#!/bin/bash
# statusref1678.sh: one line on task 1678's CPU reference job on yyz2-c31u02. Read-only.
# "<waiting-time|waiting-render|running block k|done|failed ...> | <last log line>"; k is the block under way.
T=$(cd "$(dirname "$0")/.." && pwd)
cd "$T" 2> /dev/null || { echo "failed (no folder) | "; exit 0; }
last=$(tail -n 1 jobref.log 2> /dev/null | cut -c1-200)
alive() {  # $1: a pid file, $2: a word its command line must hold
  local p c
  p=$( { tr -dc 0-9 < "$1"; } 2> /dev/null | cut -c1-9); [ -n "$p" ] && [ -r /proc/$p/cmdline ] || return 1
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"$2"*) return 0 ;; esac
  return 1
}
s=$(cat state 2> /dev/null)
if [ -e ref/DONE ]; then w=done
else
  case $s in
    "") w="waiting-time (the job has written no state yet)" ;;
    waiting-time|waiting-render) alive job.pid jobref1678 && w=$s || w="failed (the job is gone while $s)" ;;
    running)
      if alive ref/pid ref1678.py || alive job.pid jobref1678; then
        b=$(cat ref/status.txt 2> /dev/null); k=$(echo "$b" | sed -n 's/^forward 1, block \([0-9]*\) of.*/\1/p')
        if [ -n "$k" ]; then k=$((k + 1)); [ $k -gt 49 ] && k=49; w="running block $k"
        else w="running block 0 (${b:-loading the model})"; fi
      else w="failed (the job is gone mid-forward)"; fi ;;
    *) w=$s ;;
  esac
fi
echo "$w | $last"
