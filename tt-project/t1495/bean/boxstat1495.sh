#!/bin/bash
# Task 1495, on the box: the state of the render in a few lines (read-only), for watch1495.sh on blx04.
#   boxstat1495.sh ARM JOB
# sig:     p1, p2 = forwards saved of pass 1 (of 8) and pass 2 (of 3); last = seconds of the last forward logged;
#          p1dec = pass 1 decoded (frames-p1.json); frames = final frames; done = done.json; alive = job1495.sh runs;
#          job = its exit code (- while none); stop = 1 stop file, 2 stop-now file; avail = GB of memory available
# fwd:     one line a kept forward, from the job logs: "fwd: p1 1/8: 4165.2 s (p1-fwd-0.json)"
# stopwhy: the stop file's line | log: the job log's last line | run: the driver log's last line
# err:     the first error line of the job log, else of the driver log (only when the job ended with a code other than 0)
T=${T1495:-/mnt/raid/smarton/fasth3-t1495}; ARM=${1:?arm}; JOB=${2:?job}; O=$T/out-$ARM; L=$T/detach/$JOB.log
cnt() { ls "$O" 2> /dev/null | grep -c "^$1-fwd-[0-9][0-9]*\.json$"; }
fwds=$(grep -h '\] forward p[12] ' $T/detach/*.log 2> /dev/null | sed 's/.*\] forward /fwd: /' | awk '!seen[$0]++')
last=$(echo "$fwds" | tail -n 1 | sed -n 's/^fwd: p[12] [0-9]*\/[0-9]*: \([0-9.]*\) s.*/\1/p')
pid=$(head -n 1 "$O/pid" 2> /dev/null | tr -dc 0-9); alive=0
[ -n "$pid" ] && grep -q job1495.sh "/proc/$pid/cmdline" 2> /dev/null && alive=1
job=$(head -n 1 "$T/detach/$JOB.rc" 2> /dev/null | tr -dc 0-9 | cut -c1-3)
stop=0; [ -e $T/STOP ] && stop=1; [ -e $T/STOP-NOW ] && stop=2
echo "sig: p1=$(cnt p1) p2=$(cnt p2) last=${last:--} p1dec=$([ -e "$O/frames-p1.json" ] && echo 1 || echo 0)" \
  "frames=$(ls "$O/frames" 2> /dev/null | grep -c '\.png$') done=$([ -e "$O/done.json" ] && echo 1 || echo 0) alive=$alive" \
  "job=${job:--} stop=$stop avail=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo) node=$(hostname -s)"
[ -n "$fwds" ] && echo "$fwds"
[ -e $T/STOP ] && echo "stopwhy: $(head -c 150 $T/STOP | tr '\n' ' ')"
echo "log: $(tail -n 1 "$L" 2> /dev/null | cut -c1-250)"
echo "run: $(tail -n 1 "$O/run.log" 2> /dev/null | cut -c1-250)"
if [ -n "$job" ] && [ "$job" != 0 ]; then
  echo "err: $(grep -h -m 1 -E 'Traceback|Error|error|failed|WRONG|Killed|refus|not allowed|not started|differ|missing' "$L" "$O/run.log" 2> /dev/null | head -n 1 | cut -c1-300)"
fi
exit 0
