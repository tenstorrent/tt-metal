#!/bin/bash
# t1100 CPU worker: everything of this task's four clips that runs on blx04's CPUs, as ONE process tree under
# fasth3-cpu (4 threads, nice 19, cores 16-23; one process at a time a task):
#   ttp detach cpu1100 --idle-ok "waits on device jobs" -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1100/cpu1100.sh
# Steps, each skipped when its file exists (a rerun resumes):
#   1  waits for the chain's end with the four second-pass clips (2p-{bic,tri}-fl-{c4-s42,ca-s6}.ok), then the
#      crc-checked lossless copy and the one export of each (t1094/export1094.py, unchanged: x264 veryfast crf 17
#      yuv420p, no sharpen, with the clip's sound)
#   2  the measures of AMENDMENT-plain-upscale.txt on those exports and on the six controls (m1100.py)
# Ends with its exit code in cpu1100.done (0: both steps done).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1100; D=$P/t1100
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; S12=${1:-ad0eadcc6592}
O=$R/out/$S12-v1tm025
CLIPS="2p-bic-fl-c4-s42 2p-tri-fl-c4-s42 2p-bic-fl-ca-s6 2p-tri-fl-ca-s6"
L=$D/cpu1100.status; M=$D/cpu1100.done; rm -f $M
mkdir -p $R/exports $R/tmp $R/measures
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') $*" >> $L; }
finish() { say "worker ends: $1 ($2)"; echo $1 > $M; exit 0; }
chain_failed() { [ -s $D/chain1100.done ] && [ "$(cat $D/chain1100.done)" != 0 ]; }
wait_for() {  # <file> <minutes>: 0 once it exists, 1 when the chain failed or the time is over
  local n=0
  until [ -e "$1" ]; do
    chain_failed && return 1
    n=$((n + 1)); [ $n -le $(($2 * 4)) ] || return 1
    sleep 15
  done
}
say "worker starts"
for c in $CLIPS; do
  wait_for $O/$c.ok 600 || finish 23 "no second-pass clip $c: chain $(cat $D/chain1100.done 2>/dev/null || echo still running)"
done
need=0; for c in $CLIPS; do [ -s $R/exports/v1tm025-$c.mp4 ] || need=1; done
if [ $need = 1 ]; then
  say "export starts"
  $PY -I $P/t1094/export1094.py $O $R/exports >> $D/cpu1100.log 2>&1 || finish 24 "export rc $?"
  for c in $CLIPS; do [ -s $R/exports/v1tm025-$c.mp4 ] || finish 24 "no export file of $c"; done
  say "export ended: $(tail -1 $R/exports/index.jsonl | cut -c1-300)"
fi
say "measures start"
$PY $D/m1100.py >> $D/cpu1100.log 2>&1 || finish 25 "measures rc $?"
say "measures ended: $(grep -E '^(bicubic|trilinear):' $R/measures/verdict.txt 2>/dev/null | tr '\n' ' ')"
ttp note "task #1100 plain upscale: measures ended $(now): $(grep -E '^(bicubic|trilinear):' $R/measures/verdict.txt 2>/dev/null | tr '\n' ' ') (words of AMENDMENT-plain-upscale.txt by the numbers alone; the look on stills is still to come)" >> $D/cpu1100.log 2>&1 || true
finish 0 "done"
