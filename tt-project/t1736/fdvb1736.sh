#!/usr/bin/env bash
# task 1736, project host: the scoring side of chain fd1736, so VBench of arm D does not wait for the all-6 tables.
# D text now; D first+last once FD1736_TABLE_D_FL is in fd1736's log; the all-6 arm's first+last once
# FD1736_TABLE_S_FL is. Only the scoring clips (-raw.mp4) come from the lane, under the shared lock. fasth3-score
# skips a row that is scored or that another list scores right now, so fd1736's own scoring step may overlap.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/flash-sol
BOX=yyz2-d35u02; RD=/mnt/raid/smarton/fasth3-d35u02/t1736; LOG=$P/state/runs/6841/fd1736.log
FL=ex4s-n243-f6-e; TX=mos-n243-f6-t
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') fdvb1736: $*"; }
cd /home/smarton/fasth3/tt-metal || exit 2
mkdir -p $D/post/vb $D/post/vbclips
rawget() {   # <arm> <mos|ex4s>
  local pair=fl1736-$1-vs-fl1736-stock i; mkdir -p $D/post/$pair/clips
  for i in 1 2 3 4 5 6 7 8; do
    $P/harness/bin/ttp lock --shared --timeout 600 $BOX -- timeout 280 nice -n 19 rsync -aL --partial-dir=.part --rsync-path="nice -n 19 rsync" \
      -e "ssh -o BatchMode=yes -o ConnectTimeout=15" --include="*-$2-n243-f?-?-s4[234]-raw.mp4" --exclude='*' \
      $BOX:$RD/data/post/$pair/clips/ $D/post/$pair/clips/ >> $D/post/fdvb-rawget.out 2>&1 && return 0
    sleep 15
  done; return 1
}
score() {    # <arm> <case> <list name>
  local arm=fl1736-$1 k pair sfx lab s src n L=$D/post/vb/vb-list-$3.txt
  k=$(echo "$2" | sed -E "s/-f[468]-/-fx-/"); pair=$arm-vs-fl1736-stock; sfx=; [ "$2" = $TX ] || sfx=-$2; : > $L
  for dim in fast ms; do for lab in $arm fl1736-stock; do for s in 44 42 43; do
    src=$D/post/$pair/clips/$lab-$k-s$s-raw.mp4
    [ -s "$src" ] || { say "no scoring clip for $lab $2 seed $s"; continue; }
    n=$(basename "$src"); cp -p "$src" "$D/post/vbclips/$n"
    [ $dim = fast ] && echo "$D/post/vbclips/$n $lab$sfx-s$s-fast subject_consistency,background_consistency,imaging_quality $D/post/vb/$lab$sfx-s$s-fast.log" >> $L
    [ $dim = ms ] && echo "$D/post/vbclips/$n $lab$sfx-s$s-ms motion_smoothness $D/post/vb/$lab$sfx-s$s-ms.log" >> $L
  done; done; done
  $P/harness/bin/fasth3-score --list $L > $D/post/fdvb-$3.out 2>&1
  say "FDVB1736_$4 rc=$?, logs with a VB line: $(grep -l '^VB ' $(awk '{print $4}' $L) 2> /dev/null | wc -l) of $(wc -l < $L)"
}
await() {    # <marker>: up to 85 min
  local i; for i in $(seq 1 170); do grep -q "$1" $LOG 2> /dev/null && return 0; grep -q FD1736_END $LOG 2> /dev/null && return 1; sleep 30; done; return 1
}
for s in 42 43 44; do    # stock's text scoring clips are the same files in every pair folder: no second copy over the wire
  mkdir -p $D/post/fl1736-sol5d1-vs-fl1736-stock/clips
  cp -pn $D/post/fl1736-sol6-vs-fl1736-stock/clips/fl1736-stock-mos-n243-fx-t-s$s-raw.mp4 $D/post/fl1736-sol5d1-vs-fl1736-stock/clips/ 2> /dev/null
done
rawget sol5d1 mos; say "rawget D text rc=$?"; score sol5d1 $TX fdvb-d-text D_TEXT
await FD1736_TABLE_D_FL; say "await D first+last table rc=$?"
rawget sol5d1 ex4s; say "rawget D first+last rc=$?"; score sol5d1 $FL fdvb-d-fl D_FL
for s in 42 43 44; do
  mkdir -p $D/post/fl1736-sol6-vs-fl1736-stock/clips
  cp -pn $D/post/fl1736-sol5d1-vs-fl1736-stock/clips/fl1736-stock-ex4s-n243-fx-e-s$s-raw.mp4 $D/post/fl1736-sol6-vs-fl1736-stock/clips/ 2> /dev/null
done
await FD1736_TABLE_S_FL; say "await all-6 first+last table rc=$?"
rawget sol6 ex4s; say "rawget S first+last rc=$?"; score sol6 $FL fdvb-s-fl S_FL
say "FDVB1736_END rc=0"
