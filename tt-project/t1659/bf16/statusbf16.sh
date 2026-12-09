#!/bin/bash
# statusbf16.sh [detach dir]: one read of the bf16 forward's state on the box. Read-only.
T=$(cd "$(dirname "$0")/.." && pwd); O=$T/bf16-lxr-fl-s44; J=${1:-$T/detach}
fwd=$(ls "$O"/forward??.pt 2>/dev/null | wc -l)
done=0; [ -e "$O/DONE" ] && done=1; setup=0; [ -e "$T/setup.ok" ] && setup=1
echo "sig: fwd=$fwd done=$done node=$(cat "$O/node" 2>/dev/null) setup=$setup"
echo "job: $(cat "$J/bf16.rc" 2>/dev/null)"
alive=0
for p in /proc/[0-9]*; do
  c=$( { tr '\0' ' ' < $p/cmdline; } 2>/dev/null) || continue
  case $c in "bash "*bin/jobbf16.sh*|*"bin/python -I "*bin/bf16ref1542.py*) alive=1; break ;; esac
done
echo "alive: $alive"
echo "stop: $([ -e "$T/stop" ] && echo 1 || echo 0) $(tail -n 1 "$T/yield.txt" 2>/dev/null | cut -c1-200)"
echo "blk: $(tail -n 1 "$O/progress.jsonl" 2>/dev/null | cut -c1-200)"
grep -aE 'bf16 run|differs|Traceback|Error|Killed|stop file|STOP|peak' "$O/run.log" 2>/dev/null | tail -n 12 | cut -c1-260
echo "--- job log tail"; tail -n 20 "$J/bf16.log" 2>/dev/null | cut -c1-220
