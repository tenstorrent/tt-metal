#!/bin/bash
# all1447.sh: task 1447's three arms one after another, so at most one job of this task waits in blx04's line, then
# the CPU read (post1447.sh). One arm per job, one model load each: hfo first (the reference of every measure), then
# hfs, then hfa. Each arm is its own chain (chain1447.sh), which holds back while a HyperFlow Flash job waits.
#   ttp detach all1447 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1447/all1447.sh
# A rerun adopts what is recorded (chain state files) and submits nothing twice. Ends by writing all.done:
#   0 three arms rendered and the read ran; 20 the read failed (clips are there); else the arm that stopped it.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1447; R=/home/smarton/fasth3/data/t1447
PLAN=ex4s-n107-f8-a-s45,ex4s-n107-f8-a-s46,ex4s-n107-f8-a-s47,ex4s-n107-f8-a-s48,ex4s-n107-f8-a-s49
exec 9> $D/all.lock
flock -n 9 || { echo "all1447: another all1447.sh holds $D/all.lock"; exit 0; }
[ -e $D/all.done ] && mv -f $D/all.done $D/all.done.old
rc=0; why=""
for a in hfo hfs hfa; do
  if [ -e $D/$a.safety_stop ]; then rc=99; why="arm $a: safety stop"; break; fi
  bash $D/chain1447.sh $a $a $PLAN - 3 >> $D/all.log 2>&1
  r=$(cat $D/$a.done 2> /dev/null || echo none)
  if [ "$r" != 0 ]; then rc=1; why="arm $a: chain ended $r"; break; fi
  n=$(ls $R/out/$a/$a-ex4s-n107-f8-a-s4[5-9].yuv 2> /dev/null | wc -l)
  if [ "$n" != 5 ]; then rc=2; why="arm $a: $n of 5 clips"; break; fi
  echo "all1447: arm $a done at $(TZ=America/Los_Angeles date '+%H:%M PST')" >> $D/all.log
done
if [ $rc = 0 ]; then
  if [ -x $D/post1447.sh ]; then
    bash $D/post1447.sh > $R/post.log 2>&1 || { rc=20; why="post1447.sh failed: $(tail -n 2 $R/post.log | cut -c1-200)"; }
  else
    rc=20; why="no post1447.sh"
  fi
fi
echo "all1447: rc $rc $why" >> $D/all.log
echo "$rc $why" > $D/all.done.tmp && mv -f $D/all.done.tmp $D/all.done
