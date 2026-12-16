#!/bin/bash
# after-fw.sh [arm ...]: the mechanical read of job j8 (web default forwards; default arms w62a w42a) against
# fl10 off, the 8 + 3 arm of job 067 (out/j1), same seeds, noise and pictures. Model-free; started with ttp detach.
# Per arm: pair file, CPU read + side-by-side sheet (8 + 3 left, arm right) and common-mask flicker on yyz2-c31u02,
# 2x crops here through fasth3-cpu; the device-backend VBench list of j8's clips runs beside them (one list process).
# Safe to rerun: an arm with rows is skipped, fasth3-score skips scored clips.
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1971
D=/home/smarton/fasth3/data/t1971
PY=$ROOT/python_env/bin/python
PIC=${T1971_PICTURE:-/home/smarton/fasth3/data/t1912/in/home.png}
SHEETS=/home/smarton/fasth3/private/web-default-forwards
M=$D/fw/merge
[ $# -gt 0 ] || set -- w62a w42a
# T1971_WAIT_RC=<chain .rc file>: first wait for j8's chain step to end (a step line with an exit other than 7) or the chain
if [ -n "${T1971_WAIT_RC:-}" ]; then
  while :; do
    grep -E " j8 try [0-9]+: job [^ ]+ exit " $D/chain-steps.log 2>/dev/null | grep -qv ' exit 7$' && break
    [ -e "$T1971_WAIT_RC" ] && break
    sleep 60
  done
fi
[ -s $D/out/j8/clips.jsonl ] || { echo "after-fw: no $D/out/j8/clips.jsonl"; exit 1; }
[ -f "$PIC" ] || { echo "after-fw: no picture $PIC"; exit 1; }
label() { case "$1" in w62a) echo "6 + 2 LCM";; w42a) echo "4 + 2 LCM";; *) echo "$1";; esac; }
rc=0
mkdir -p $M $D/score $SHEETS
chmod a+rx $SHEETS
ln -sf $D/out/j1/clip-fl10-off-s*.mp4 $D/out/j1/audio-fl10-off-s*.npy $M/
ln -sf $D/out/j8/clip-w*.mp4 $D/out/j8/audio-w*.npy $M/
cat $D/out/j1/clips.jsonl $D/out/j8/clips.jsonl > $M/clips.jsonl
LIST=$D/score/list-j8.txt
: > $LIST.new
for f in $D/out/j8/clip-*-s*.mp4; do
  n=$(basename $f .mp4); n=${n#clip-}
  echo "$f t1971-j8-$n - $D/score/j8-$n.log" >> $LIST.new
done
mv $LIST.new $LIST
( $ROOT/tt-project/harness/bin/fasth3-score --device --list $LIST; echo "after-fw: score exit $?" ) &
SP=$!
for arm in "$@"; do
  R=$D/read/$arm
  if [ -s $R/rows-$arm.jsonl ]; then echo "after-fw: $arm already read"; continue; fi
  mkdir -p $R $SHEETS/$arm
  $ROOT/tt-project/harness/bin/fasth3-cpu $PY $T/pairs1971.py $M fl10-off $arm $R --picture $PIC --name $arm \
    || { echo "after-fw: pairs failed for $arm"; rc=1; continue; }
  P=$R/pairs-fl10-off-$arm.tsv
  $ROOT/tt-project/harness/bin/ttp lock --cpu yyz2-c31u02 -- bash $T/stage-pic1971.sh $arm $P $R $SHEETS/$arm \
    l83 ${arm%a} "8 + 3 LCM" "$(label $arm)" || { echo "after-fw: read failed for $arm"; rc=1; }
  $ROOT/tt-project/harness/bin/ttp lock --cpu yyz2-c31u02 -- bash $T/stage-flk1971.sh $arm $P $R \
    || { echo "after-fw: flicker read failed for $arm"; rc=1; }
  $ROOT/tt-project/harness/bin/fasth3-cpu $PY $T/crop1971.py $P $SHEETS/$arm "8 + 3 LCM" "$(label $arm)" \
    || { echo "after-fw: crops failed for $arm"; rc=1; }
  chmod a+r $SHEETS/$arm/* 2>/dev/null
done
wait $SP
# the written lines applied mechanically (8 + 3 of job 067 left, the arm right) and the seconds table, as files
for arm in "$@"; do
  [ -s $D/read/$arm/rows-$arm.jsonl ] && python3 $T/judge1971.py $arm --forwards --vb-left "$D/score/fl10-off-s%s.log" \
    --vb-right "$D/score/j8-$arm*-s%s.log" > $D/read/$arm/judge-$arm.txt 2>&1
done
python3 $T/secs1971.py $D/out/j8/clips.jsonl > $D/read/secs-j8.txt 2>&1
echo "after-fw done rc=$rc"
exit $rc
