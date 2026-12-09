#!/bin/bash
# track1630.sh: the seed-43 tracking-shot pair of task 1603 (text 10 s 1536x672, rung 73728 on / 76800 off), frames
# 100-170, tracked on yyz2-c31u02 at nice 19 (track1630.py). Copies the two mp4 files and the script to
# /mnt/raid/smarton/fasth3-t1603/t1630-track there and brings the tracks, the sheets and the rows back to
# /home/smarton/fasth3/private/flash/text-rung-shapes/t1630-sc1/track/.
#   track1630.sh tracks            both arms
#   track1630.sh pick <on|off> <name> <id> <id> <id>
#   track1630.sh speeds <on|off> <name> <id>...
#   track1630.sh profile <on|off> <name> <fa> <fb>
#   track1630.sh strip <on|off> <name> <idA> <idB> <frame>...
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1630; H=yyz2-c31u02; RD=/mnt/raid/smarton/fasth3-t1603/t1630-track
R=/home/smarton/fasth3/data/t1526/out; OUT=/home/smarton/fasth3/private/flash/text-rung-shapes/t1630-sc1/track
TOK=mos-z1536x672-n243-f6-t-s43; S="$P/harness/bin/ssh -o BatchMode=yes -o ConnectTimeout=15"
PY=/mnt/raid/smarton/fasth3-checks/venv/bin/python
mkdir -p $OUT
case ${1:-tracks} in
tracks)
  ttp lock --shared $H -- $S $H "mkdir -p $RD" || exit 5
  ttp lock --shared $H -- rsync -a -e "$S" $D/track1630.py $R/flashon-t1603-x10/flashon-t1603-x10-$TOK.mp4 \
    $R/flashoff-t1603-x10/flashoff-t1603-x10-$TOK.mp4 $H:$RD/ || exit 5
  ttp lock --shared $H -- $S $H "cd $RD && for a in on off; do nice -n 19 taskset -c 0-7 $PY -I track1630.py tracks flash\$a-t1603-x10-$TOK.mp4 track-\$a-s43 100 170 > track-\$a-s43.txt 2>&1 || echo FAILED \$a; done"
  ttp lock --shared $H -- rsync -a -e "$S" "$H:$RD/track-*-s43.*" $OUT/ || exit 5 ;;
pick|speeds|profile)
  c=$1; arm=$2; name=$3; shift 3
  ttp lock --shared $H -- rsync -a -e "$S" $D/track1630.py $H:$RD/ || exit 5
  ttp lock --shared $H -- $S $H "cd $RD && nice -n 19 $PY -I track1630.py $c track-$arm-s43.npz $*" | tee $OUT/$c-$arm-$name-s43.txt ;;
strip)
  arm=$2; name=$3; shift 3
  ttp lock --shared $H -- rsync -a -e "$S" $D/track1630.py $H:$RD/ || exit 5
  ttp lock --shared $H -- $S $H "cd $RD && nice -n 19 $PY -I track1630.py strip flash$arm-t1603-x10-$TOK.mp4 track-$arm-s43.npz strip-$arm-$name-s43.jpg $*" || exit 6
  ttp lock --shared $H -- rsync -a -e "$S" $H:$RD/strip-$arm-$name-s43.jpg $OUT/ ;;
esac
