#!/bin/bash
# cpu1624.sh
# Task 1624's measure on yyz2-c31u02 instead of blx04 (spec: the measure runs on yyz2-c31u02 or a device box's host
# CPUs, never on blx04's CPUs). Stages the tools and the author's-branch Flash clips of task 1445 (tree 4bf18ea1f153,
# 6 forwards of job 632, 4 forwards of jobs 644 and 654; seeds 44, 42, 43) under /mnt/raid/smarton/fasth3-t1624
# (FastH3's own folder there, change ledger of yyz2-c31u02), starts cpu/job1624.sh there with nohup (nice 19, CPUs
# 44-55), waits for its last line and copies the results back to /home/smarton/fasth3/data/t1624/post.
#   staged per clip: the raw export task 1445 made with task 1616's own export line (post/clips/*-raw.mp4: the one
#     encode of every clip compared), its json, rows.npy and audio.npy, and its frame-step record of task 1445 (read on
#     the lossless frames on blx04; the two keys against task 1445's S arm are dropped). The 376 MB frame files are not
#     sent (the link passed about 0.6 MB a second at 02:07 EST 12-09; two of the six are deleted anyway).
# Every ssh or rsync batch under `ttp lock --shared yyz2-c31u02`, at most 280 s; a dropped connection or a busy lock
# is tried again (the job on the host goes on and is found again by its log). Rerunnable. Last line: CPU1624 DONE rc=<n>.
#   ttp detach cpu1624 --idle-ok "waits on the CPU host" -- bash tt-project/t1624/cpu1624.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
H=yyz2-c31u02; RD=/mnt/raid/smarton/fasth3-t1624; RLOG=$RD/log/job1624.log
SSH=$P/harness/bin/ssh; SRC=/home/smarton/fasth3/data/t1445
ST=/home/smarton/fasth3/data/t1624/stage; DST=/home/smarton/fasth3/data/t1624/post
PYL=/home/smarton/fasth3/tt-metal/python_env/bin/python
say() { echo "[cpu1624] $(date -u '+%F %T') $*"; }
lk() { ttp lock --shared $H -- "$@"; }
rs() { lk timeout 280 nice -n 19 rsync -a --partial --rsync-path="nice -n 19 rsync" -e "$SSH -o BatchMode=yes -o ConnectTimeout=15" "$@"; }
rsh() { lk timeout 120 $SSH -n -o BatchMode=yes -o ConnectTimeout=15 $H "$@"; }
try() { local n=$1 i r; shift; for i in $(seq $n); do "$@" && return 0; r=$?; say "try $i of $n rc $r"; sleep 30; done; return 1; }

# the staging tree: links to the files as they are, under the names qual1624.sh reads (label flasha, arms a4 and a6)
rm -rf "$ST"
mkdir -p $ST/tt-project/{t1624/cpu,t1345,t1438,t1429,t1577,t990} $ST/chat-run/chili $ST/sharp-chili $ST/frames $ST/fonts \
    $ST/data/out/flasha/frames $ST/data/post/a4-vs-a6/{clips,steps} $ST/log $DST || exit 2
for f in t1624/qual1624.sh t1624/cpu/job1624.sh t1624/cpu/cpu19 t1345/measure1345.py t1438/pulse1432.py t1429/steps1429.py \
    t1577/sway.py t990/bgstab.py; do ln -s $P/$f $ST/tt-project/$f; done
for f in method cadence perframe bands dark bgkept; do ln -s /home/smarton/chat-run/$f.py $ST/chat-run/; done
ln -s /home/smarton/chat-run/chili/ex4-first.jpg $ST/chat-run/chili/
for f in crisp crops bands lines; do ln -s /home/smarton/fasth3/private/sharp-chili/$f.py $ST/sharp-chili/; done
ln -s /home/smarton/fasth3/data/t1444/frames/ex4-first.png /home/smarton/fasth3/data/t1444/frames/ex4-last.png $ST/frames/
ln -s /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf $ST/fonts/
for s in 44 42 43; do
  for n in 4 6; do
    c=flashA-ex4s-n243-f$n-e-s$s; b=
    for d in flasha1 flasha3 flasha4; do [ -s $SRC/out/$d/$c.json ] && b=$SRC/out/$d; done
    [ -n "$b" ] && [ -s $b/$c.rows.npy ] && [ -s $b/frames/$c.audio.npy ] && [ -s $SRC/post/clips/$c-raw.mp4 ] \
      && [ -s $SRC/post/steps/$c.json ] || { say "missing a file of $c"; echo "CPU1624 DONE rc=4"; exit 4; }
    o=flasha-ex4s-n243-f$n-e-s$s
    ln -s $b/$c.json $ST/data/out/flasha/$o.json; ln -s $b/$c.rows.npy $ST/data/out/flasha/$o.rows.npy
    ln -s $b/frames/$c.audio.npy $ST/data/out/flasha/frames/$o.audio.npy
    ln -s $SRC/post/clips/$c-raw.mp4 $ST/data/post/a4-vs-a6/clips/a$n-ex4s-n243-fx-e-s$s-raw.mp4
    $PYL -I -c '
import json, sys
s = json.load(open(sys.argv[1]))
for k in ("pcc_vs_S", "psnr_vs_S_mean"):
    s.pop(k, None)
s["source"] = "task 1445 record " + sys.argv[1] + " (steps1429.py on the lossless frames, blx04); the keys against task 1445 S arm dropped"
json.dump(s, open(sys.argv[2], "w"))' $SRC/post/steps/$c.json $ST/data/post/a4-vs-a6/steps/a$n-ex4s-n243-fx-e-s$s.json \
      || { say "steps record of $c not written"; echo "CPU1624 DONE rc=4"; exit 4; }
  done
done
say "staging tree: $(find -L $ST -type f | wc -l) files, $(du -sLm $ST | cut -f1) MB"

try 6 rsh "mkdir -p $RD/log" || { say "host not reached"; echo "CPU1624 DONE rc=75"; exit 75; }
# small files first (tools, exports, records), then the latents
try 6 rs -L --exclude '*.rows.npy' $ST/ $H:$RD/ || { say "tools and exports not staged"; echo "CPU1624 DONE rc=3"; exit 3; }
say "staged tools and exports"
try 16 rs -L $ST/ $H:$RD/ || { say "latents not staged"; echo "CPU1624 DONE rc=5"; exit 5; }
say "staged all"
# start the job unless its log already ends with rc=0 (a rerun after a dropped wait) or it still runs (its pid file)
st=$(try 6 rsh "if grep -q '^JOB1624 DONE rc=0' $RLOG 2>/dev/null; then echo done; elif [ -e $RLOG.pid ] && kill -0 \$(cat $RLOG.pid) 2>/dev/null; then echo runs; else nohup setsid bash $RD/tt-project/t1624/cpu/job1624.sh > $RLOG 2>&1 < /dev/null & echo \$! > $RLOG.pid; echo started; fi" | tail -n 1)
say "job on $H: $st (log $RLOG)"
[ -n "$st" ] || { echo "CPU1624 DONE rc=75"; exit 75; }
t0=$SECONDS; line=
while [ $((SECONDS - t0)) -lt ${CPU1624_MAX:-5400} ]; do
  sleep 60
  line=$(timeout 60 $SSH -n -o BatchMode=yes -o ConnectTimeout=15 $H "grep '^JOB1624 DONE' $RLOG || { kill -0 \$(cat $RLOG.pid) 2>/dev/null && echo RUNS || echo GONE; }" 2>/dev/null | tail -n 1)
  case $line in JOB1624\ DONE*) break ;; GONE) say "job gone without its last line"; break ;; esac
done
say "job end: ${line:-no answer}"
try 8 rs --exclude 'a4-vs-a6/fr' --exclude 'a4-vs-a6/tmp' --exclude 'a4-vs-a6/clips' --exclude '*-diff.mp4' $H:$RD/data/post/ $DST/ \
  || { say "results not copied"; echo "CPU1624 DONE rc=6"; exit 6; }
try 4 rs $H:$RD/log/ $DST/log-host/
case $line in JOB1624\ DONE\ rc=0*) rc=0 ;; JOB1624\ DONE*) rc=1 ;; *) rc=7 ;; esac
echo "CPU1624 DONE rc=$rc"; exit $rc
