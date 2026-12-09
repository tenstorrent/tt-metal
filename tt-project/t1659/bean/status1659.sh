#!/bin/bash
# status1659.sh [detach dir]: one read of the CPU reference render's state on the box. Read-only.
T=$(cd "$(dirname "$0")/.." && pwd); O=$T/ref-hfr-fl-s44; J=${1:-$T/detach}
fwd=$(ls "$O"/forward??.pt 2>/dev/null | wc -l); frames=$(ls "$O"/frames 2>/dev/null | wc -l)
done=0; [ -e "$O/DONE" ] && done=1; setup=0; [ -e "$T/setup.ok" ] && setup=1
echo "sig: fwd=$fwd done=$done frames=$frames node=$(cat "$O/node" 2>/dev/null) setup=$setup"
echo "job: $(cat "$J/bean-ref.rc" 2>/dev/null)"
alive=0; p=$(cat "$O/pid" 2>/dev/null); [ -n "$p" ] && [ -d "/proc/$p" ] && grep -qa -e ref1659.py -e job1659.sh "/proc/$p/cmdline" && alive=1
echo "alive: $alive"
echo "stop: $([ -e "$T/stop" ] && echo 1 || echo 0) $(tail -n 1 "$T/yield.txt" 2>/dev/null | cut -c1-200)"
echo "blk: $(tail -n 1 "$O/progress.jsonl" 2>/dev/null | cut -c1-200)"
grep -aE 'read back|computed again|differs|Traceback|Error|Killed|lossless frames|conditioning read|stop file|no clip written|STOP' "$O/run.log" 2>/dev/null | tail -n 12 | cut -c1-220
echo "--- job log tail"; tail -n 20 "$J/bean-ref.log" 2>/dev/null | cut -c1-220
