#!/bin/bash
# post1839.sh [put|run|fetch ...] (task 1839; from the project host): the CPU reads of the new text clips on yyz2-d30u08
# (update 21:10 PST 12-13, message id 5636: reads may use that box's CPUs at nice 19). put: the kit and the ten Console
# clips into our own folder there (file copies need no box lock); run: box1839.sh under `ttp lock --cpu`, and, as the
# update of 21:20 PST says, without the lock at nice 19 when it has waited 5 minutes behind tt-buddy's install;
# fetch: rows, logs, maps, sheets and crop videos to the data folder. No device use, nothing built or pushed.
P=/home/smarton/fasth3/tt-metal/tt-project; K=$P/t1839; D=/home/smarton/fasth3/data/flash-4step-twothirds
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; X=$T/t1839
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
put() {
  mkdir -p $D/console-flat
  for f in $D/console-text/clips/*/ttc-lx-st1s-t-s*.mp4 /home/smarton/fasth3/data/flash-still/console-text/clips/ttc-lx-st1s-t-s4[23]/ttc-lx-st1s-t-s4[23].mp4; do
    ln -sf $f $D/console-flat/$(basename $f); done
  $SSH $BOX "mkdir -p $X/post $X/console && cp -p $T/t1815/post/enc1781a.py $X/post/" || return 1
  rsync -a -e "$SSH" $K/read1839.py $K/box1839.sh $P/t1815/read1815.py $P/t990/bgstab.py $BOX:$X/post/ || return 1
  rsync -aL -e "$SSH" $D/console-flat/ $BOX:$X/console/ || return 1
  say "put: kit and $(ls $D/console-flat | wc -l) Console clips"
}
run() {
  $P/harness/bin/ttp lock --cpu --timeout 300 $BOX -- $SSH $BOX "[ ! -e $T/HOLD ] || exit 75; touch $X/post/STARTED; bash $X/post/box1839.sh"
  rc=$?; say "run under the lock: rc $rc"
  if ! $SSH $BOX "[ -e $X/post/STARTED ]"; then
    say "the lock was not free within 5 minutes: run without it at nice 19 (update 21:20 PST)"
    $SSH $BOX "[ ! -e $T/HOLD ] || exit 75; touch $X/post/STARTED; bash $X/post/box1839.sh"; rc=$?; say "run without the lock: rc $rc"
  fi
  return $rc
}
fetch() {
  mkdir -p $D/rows-box1839 $D/crops1839 $D/viz1839 $D/logs1839
  rsync -a -e "$SSH" $BOX:$X/rows/ $D/rows-box1839/; rsync -a -e "$SSH" $BOX:$X/logs/ $D/logs1839/
  rsync -a -e "$SSH" $BOX:$X/viz/ $D/viz1839/; rsync -a -e "$SSH" $BOX:$X/crops/ $D/crops1839/
  say "fetch: $(ls $D/rows-box1839 | wc -l) row files, $(ls $D/crops1839 | wc -l) crop files"
}
[ $# -gt 0 ] || set -- put run fetch
for s in "$@"; do $s || { say "$s failed"; echo "POST1839 FAILED $s"; exit 1; }; done
echo "POST1839 DONE $*"
