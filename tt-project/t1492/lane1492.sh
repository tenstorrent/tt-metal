#!/bin/bash
# lane1492.sh: task 1492's one lane. The P job, then the D job of the moving-camera text scene on seeds 45, 46, 47
# (seq1492.sh: one job of this task in blx04's line at a time, each 600 s and preemptable), then the CPU-only rows:
# qual1492.sh (raw exports, background rows, first pass, pulse, look files), rows1492.py (six-seed background line,
# fine detail) and post1492.py (seconds a clip). One line a step on stdout.
#   ttp detach lane1492 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1492/lane1492.sh
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1492
SHA=5335e68f5e7e52bb6e56464bd7038272416e010c
PLAN=wcams-n243-f6-t-s45,cams-n243-f6-t-s45,cams-n243-f6-t-s46,cams-n243-f6-t-s47
TIM=/home/smarton/fasth3/private/flash/timings
CPU=$T/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
echo $$ > $D/lane1492.pid.new && mv $D/lane1492.pid.new $D/lane1492.pid
bash $D/seq1492.sh lanea $SHA p45:flashp1:2:$PLAN d45:flashd1:2:$PLAN; echo "seq rc=$? $(now)"
if [ "$(cat $D/p45.done 2>/dev/null)" != 0 ] || [ "$(cat $D/d45.done 2>/dev/null)" != 0 ]; then
  echo "lane1492 stops: an arm did not end clean (p45 $(cat $D/p45.done 2>/dev/null || echo none), d45 $(cat $D/d45.done 2>/dev/null || echo none)) $(now)"; exit 1
fi
bash $D/qual1492.sh flashp1 flashd1 > /dev/null 2>&1; echo "qual rc=$? $(now)"
$CPU $PY -I $D/rows1492.py flashp1 flashd1 > /dev/null 2> $D/rows1492.err; echo "rows rc=$? $(now)"
$CPU python3 $D/post1492.py --out $TIM P=flashp1 D=flashd1 > /dev/null 2> $D/post1492.err; echo "post rc=$? $(now)"
echo "lane1492 done $(now)"
