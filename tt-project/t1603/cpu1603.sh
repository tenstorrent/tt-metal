#!/bin/bash
# cpu1603.sh <ON label> <OFF label> <tok>...
# Task 1603's CPU work on yyz2-c31u02 instead of blx04 (spec: rule rows and other CPU work at nice 19, not on blx04).
# Stages the tools and the two labels' row clips of the tokens under /mnt/raid/smarton/fasth3-t1603 (FastH3's own
# folder there, change ledger of yyz2-c31u02), starts cpu/job1603.sh there with nohup (nice 19, 8 CPUs, one process at
# a time), waits for its last line, copies the results back and removes the staged frames of these tokens.
#   results -> /home/smarton/fasth3/private/flash/text-rung-shapes (CPU1603_DST replaces it): look-<tok>.txt, look/,
#   pair-<tok>.{mp4,txt,log}, stills/; the job's own logs go to look/log-1603/ (task 1584's look/log is not touched).
#   CPU1603_RES=<name>: the results folder on the host (res), for a run whose files must not mix (the parity pair).
#   CPU1603_KEEP=1: leave the staged frames there.
#   CPU1603_CROP2X=1: the job also writes stills/crop2x-<tok>-f<8|24|120>.png (2x crops, OFF left | ON right).
#   CPU1603_SRC=mp4: the link to the host passes about 0.6 MB a second (read 02:07 EST 12-09), so the 0.5 GB frame file
#     of a clip is not sent: the job decodes the clip's own mp4 (the driver's export) to frames there, in out-mp4/.
#     Rows read that way are on the exported clip, not on the frames before the encode: give them a folder of their own.
# Every ssh or rsync batch under `ttp lock --shared yyz2-c31u02`, at most 280 s; a dropped connection or a busy lock
# is tried again (the job on the host goes on and is found again by its log). Rerunnable. Last line: CPU1603 DONE rc=<n>.
#   ttp detach cpu1603-<name> --idle-ok "waits on the CPU host" -- bash tt-project/t1603/cpu1603.sh <ON> <OFF> <tok>...
set -u
[ $# -ge 3 ] || { echo "usage: cpu1603.sh <ON label> <OFF label> <tok>..."; exit 2; }
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1603
# one mp4-basis call at a time (they share out-mp4 and its look folder on the host)
[ "${CPU1603_SRC:-yuv}" = mp4 ] && { exec 9> $D/tmp/cpu1603-mp4.flock; flock 9; }
H=${CPU1603_HOST:-yyz2-c31u02}; RD=/mnt/raid/smarton/fasth3-t1603; RES=${CPU1603_RES:-res}
MODE=${CPU1603_SRC:-yuv}; OUTD=out; [ $MODE = mp4 ] && OUTD=out-mp4
SSH=$P/harness/bin/ssh; SRC=/home/smarton/fasth3/data/t1526/out
DST=${CPU1603_DST:-/home/smarton/fasth3/private/flash/text-rung-shapes}
ON=$1; OFF=$2; shift 2
TAG=$RES-$ON-$(echo "$*" | md5sum | cut -c1-6); RLOG=$RD/log/$TAG.log
say() { echo "[cpu1603] $(date -u '+%F %T') $*"; }
lk() { ttp lock --shared $H -- "$@"; }
rs() { lk timeout 280 nice -n 19 rsync -a --partial --rsync-path="nice -n 19 rsync" -e "$SSH -o BatchMode=yes -o ConnectTimeout=15" "$@"; }
rsh() { lk timeout 120 $SSH -n -o BatchMode=yes -o ConnectTimeout=15 $H "$@"; }
try() { local n=$1 i r; shift; for i in $(seq $n); do "$@" && return 0; r=$?; say "try $i of $n rc $r"; sleep 30; done; return 1; }

try 6 rsh "mkdir -p $RD/log $RD/frames $RD/chat-run/chili $RD/tt-project $RD/$OUTD/$ON/frames $RD/$OUTD/$OFF/frames $RD/$RES" || { say "host not reached"; echo "CPU1603 DONE rc=75"; exit 75; }
cd $P || exit 2
try 4 rs -R t1603/look1603.sh t1603/look1603.py t1603/pair1603.sh t1603/eye1603.py t1603/cpu/job1603.sh t1603/cpu/cpu19 \
    t1429/steps1429.py t1345/measure1345.py t1438/pulse1432.py t990/bgstab.py $H:$RD/tt-project/ || { say "tools not staged"; echo "CPU1603 DONE rc=3"; exit 3; }
try 4 rs /home/smarton/chat-run/cadence.py /home/smarton/chat-run/method.py /home/smarton/chat-run/bgkept.py $H:$RD/chat-run/ \
  && try 4 rs /home/smarton/chat-run/chili/ex4-first.jpg $H:$RD/chat-run/chili/ \
  && try 4 rs /home/smarton/fasth3/data/t1444/frames/ex4-first.png $H:$RD/frames/ || { say "chat tools not staged"; echo "CPU1603 DONE rc=3"; exit 3; }
for L in $ON $OFF; do
  for tok in "$@"; do
    b=$SRC/$L/$L-$tok
    y=$SRC/$L/frames/$L-$tok.yuv; [ $MODE = mp4 ] && y=$b.mp4
    [ -s $b.json ] && [ -s $y ] || { say "missing $b.json or $y"; echo "CPU1603 DONE rc=4"; exit 4; }
    y=$SRC/$L/frames/$L-$tok.yuv; [ $MODE = mp4 ] && y=
    try 4 rs $b.json $b.mp4 $b.rows.npy $H:$RD/$OUTD/$L/ || { say "clip files not staged: $L $tok"; echo "CPU1603 DONE rc=5"; exit 5; }
    try 12 rs $y $SRC/$L/frames/$L-$tok.audio.npy $H:$RD/$OUTD/$L/frames/ || { say "frames not staged: $L $tok"; echo "CPU1603 DONE rc=5"; exit 5; }
    say "staged $L $tok"
  done
done
# start the job unless its log already ends with rc=0 (a rerun after a dropped wait) or it still runs (its pid file);
# a log that ended with another rc is overwritten: the job runs again
st=$(try 6 rsh "if grep -q '^JOB1603 DONE rc=0' $RLOG 2>/dev/null; then echo done; elif [ -e $RLOG.pid ] && kill -0 \$(cat $RLOG.pid) 2>/dev/null; then echo runs; else RD=$RD RES=$RES OUTD=$OUTD CROP2X=${CPU1603_CROP2X:-0} nohup setsid bash $RD/tt-project/t1603/cpu/job1603.sh $ON $OFF $* > $RLOG 2>&1 < /dev/null & echo \$! > $RLOG.pid; echo started; fi" | tail -n 1)
say "job on $H: $st (log $RLOG)"
[ -n "$st" ] || { echo "CPU1603 DONE rc=75"; exit 75; }
t0=$SECONDS; line=
while [ $((SECONDS - t0)) -lt ${CPU1603_MAX:-5400} ]; do
  sleep 60
  line=$(timeout 60 $SSH -n -o BatchMode=yes -o ConnectTimeout=15 $H "grep '^JOB1603 DONE' $RLOG || { kill -0 \$(cat $RLOG.pid) 2>/dev/null && echo RUNS || echo GONE; }" 2>/dev/null | tail -n 1)
  case $line in JOB1603\ DONE*) break ;; GONE) say "job gone without its last line"; break ;; esac
done
say "job end: ${line:-no answer}"
mkdir -p $DST/look/log-1603
try 6 rs --exclude look/fr --exclude look/tmp --exclude look/log $H:$RD/$RES/ $DST/ || { say "results not copied"; echo "CPU1603 DONE rc=6"; exit 6; }
try 4 rs $H:$RD/$RES/look/log/ $DST/look/log-1603/$TAG/; try 4 rs $H:$RLOG $DST/look/log-1603/
if [ "${CPU1603_KEEP:-0}" != 1 ]; then
  case $line in JOB1603\ DONE\ rc=0*)
    f=; for L in $ON $OFF; do for tok in "$@"; do f="$f $RD/$OUTD/$L/frames/$L-$tok.yuv"; done; done
    try 4 rsh "rm -f $f" && say "staged frames removed" ;;
  esac
fi
case $line in JOB1603\ DONE\ rc=0*) rc=0 ;; JOB1603\ DONE*) rc=1 ;; *) rc=7 ;; esac
echo "CPU1603 DONE rc=$rc"; exit $rc
