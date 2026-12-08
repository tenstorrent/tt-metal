#!/bin/bash
# FastH3 task 1467: post `ROWS lane beanfield broker` (2 parts, each under 1,100 characters) once, after the first
# job of ours that ran through tt-buddy's broker on the box and ended by itself (rc 0 done, rc 7 stopped on its own
# time). Model-free; lane1467.sh calls it:   rows1467.sh BOX TAG RC DIR WHAT...
# It writes DIR/rows-1.txt and DIR/rows-2.txt, posts them with `ttp note` and leaves DIR/rows-posted when both went.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=${1:?box}; TAG=${2:?tag}; RC=${3:?rc}; D=${4:?dir}; shift 4; WHAT=${*:-a device job}
[ -e $D/rows-posted ] && { echo "rows1467: posted before"; exit 0; }
case $RC in
  0) HOW="done" ;;
  7) HOW="stopped on its own time, goes again" ;;
  *) echo "rows1467: rc $RC is no clean end: nothing posted"; exit 1 ;;
esac
ID=$(sed -n 's/.*run1467: broker job \([0-9]*\),.*/\1/p' $D/$TAG.log 2> /dev/null | tail -n 1)
[ -n "$ID" ] || { echo "rows1467: no broker job id in $D/$TAG.log: nothing posted"; exit 1; }
NOW=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
fill() { sed -e "s|@BOX@|$BOX|g" -e "s|@ID@|$ID|g" -e "s|@RC@|$RC|g" -e "s|@HOW@|$HOW|g" -e "s|@NOW@|$NOW|g" -e "s|@WHAT@|$WHAT|g"; }
fill > $D/rows-1.txt <<'EOF'
ROWS lane beanfield broker (1/2): FastH3 device jobs on @BOX@ run through tt-buddy's broker; our direct claim went back 17:34 PST 12-07. First job: @WHAT@, broker job @ID@, rc @RC@ (@HOW@).
Job line (worker run, project root on blx04):
BOX1467=@BOX@ bash tt-project/t1467/start1467.sh own TAG 570 FOLDER/SCRIPT
TAG: a-z0-9, new for each job. SCRIPT is on the box under /mnt/raid/smarton/fasth3-dev1452/tasks/, gets T1467_T, T1467_JOB, T1467_JOBDIR and T1467_DEADLINE and ends by itself before the deadline (example: tt-project/t1467/flashtask1467.sh). The call reads both owners' files, occupancy and chip holders, queues the job in the broker (-t 600) under the box lock and prints its retry_when. Exit 1: an owner says no; 4: chips held; 75: box held; 0: done; 7: stopped on its own time, send again with a new tag.
Fetch line (record and 5 picked frames, never the yuv):
BOX1467=@BOX@ ttp lock --shared @BOX@ -- bash tt-project/t1467/fetchflash1467.sh LABEL TOKEN [DIR] [pick]
[Authored by AI]
EOF
fill > $D/rows-2.txt <<'EOF'
ROWS lane beanfield broker (2/2): staged on @BOX@, T=/mnt/raid/smarton/fasth3-dev1452: built tree $T/tt-metal-74d30a3909cd (ltx-rt); the Flash port's Python $T/tree-ddc859a8060c (head of t1463-land, run on that build); $T/venv; $T/models/minimax-h3; Flash weights $T/models/flash/fl2va_bf16 (ref2va_bf16 once $T/DONE-flash-ref2va_bf16 is there); ErosMax v1t and the upscaler under $T/models; caches $T/cache/jit, $T/cache/dit; start pictures $T/in.
Environment: the `env -i` line of tt-project/t1467/flashtask1467.sh.
Not staged: the author's tree 4bf18ea1f153 (no source, no build); yyz2-d26u02 has the base folder only, no job of ours yet.
A task copies first: its script into $T/tasks/FOLDER/ and what it needs, by short calls under `ttp lock --shared @BOX@ --`, none in minutes ending in 7, 8 or 9.
Limits: device jobs only through the broker; 570 s a job at most; no reset, power or clock change; never 1200; files only under /mnt/raid/smarton; seconds read there never beside blx04 rows. Twin row against blx04 follows.
[Authored by AI]
EOF
for f in $D/rows-1.txt $D/rows-2.txt; do [ "$(wc -m < $f)" -lt 1100 ] || { echo "rows1467: $f is over 1,100 characters: nothing posted"; exit 1; }; done
ok=1
for f in $D/rows-1.txt $D/rows-2.txt; do
  [ -e $f.sent ] && continue
  if tt-project/harness/bin/ttp note "$(cat $f)" > $f.out 2>&1; then touch $f.sent; else ok=0; echo "rows1467: ttp note failed for $f: $(tail -n 1 $f.out | cut -c1-200)"; fi
done
[ $ok = 1 ] && { touch $D/rows-posted; echo "rows1467: both parts posted $NOW"; exit 0; }
exit 1
