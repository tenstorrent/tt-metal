#!/bin/bash
# Task 1971, run 8173: model-free poster of the picker cells' sound rows of lane job j19 (order o1077, due 17:55 PST
# 12-16). The copy back from the lane box takes about 12 min a job, so a cell's row is posted when its job is back, not
# when the whole job list is done. After each new "j19 back" line in c21.state it runs sound1971.py on what is here and
# posts, once each, the ROWS line of st5p4s, st10p4s and tx10p4s when the cell is done (sound1971.py prints "(partial"
# until the cell's done marker is here). fl5p4s was posted by run 8173 itself, st5p4s too, without its picture keys.
# It writes no VERDICT line: that is a model run's, by the written lines.
# Every post goes to $D/posted-8173.txt as <cell> TAB <ttp note's exit code> TAB <time> TAB <text>: a later run posts
# again what has a non-zero code. Ends 0 when the three are posted; 3 when c21.state says j19 is all done and one more
# round has run; 4 after 3 h. T1971_POST_DRY=1: one round, prints instead of posting.
# Run: ttp detach t1971-postj19 --idle-ok "waits on the yyz2-c21u08 broker" -- bash tt-project/t1971/post-j19.sh
set -u
D=/home/smarton/fasth3/data/t1971
ROOT=/home/smarton/fasth3/tt-metal
cd $ROOT || exit 1
P=$D/posted-8173.txt
PY=$ROOT/python_env/bin/python
DRY=${T1971_POST_DRY:-0}
touch $P
seen() { grep -q "^$1	" $P; }
SECONDS=0
n0=-1
last=0
while :; do
  n=$(grep -c "PST j19 back" $D/c21.state)
  alld=$(grep -c "PST j19: all cells done" $D/c21.state)
  if [ "$n" != "$n0" ] || [ "$alld" -gt 0 ]; then
    n0=$n
    if [ "$alld" -gt 0 ] && [ -s $D/c21-j19.sound.txt ]; then
      rows=$(cat $D/c21-j19.sound.txt)
    elif [ -e $D/out/c21-j19/done ]; then
      rows="" # the last job is back: the chain reads the sound itself now (never two reads at once); its file next round
    else
      rows=$(tt-project/harness/bin/fasth3-cpu $PY tt-project/t1971/sound1971.py c21-j19 2> $D/post-j19.err)
    fi
    for c in st5p4s st10p4s tx10p4s; do
      seen $c && continue
      l=$(printf '%s\n' "$rows" | grep "^ROWS $c: seeds 42 43 44 45 46 47 48 49 50;" | head -1)
      [ -n "$l" ] || continue
      t="ROWS lcm cells sound on 4f60c90b109a (yyz2-c21u08), ${c%s} (picker 4 + 3 LCM, nine seeds, MINIMAX_H3_LCM_DEVICE_STEP=1 against =0 from the same noise; posted by script as its job came back, the VERDICT line follows from a model run): ${l#ROWS }"
      if [ "$DRY" = 1 ]; then printf 'DRY %s\n' "$t"; continue; fi
      tt-project/harness/bin/ttp note "$t" > /dev/null 2>&1
      printf '%s\t%s\t%s\t%s\n' "$c" "$?" "$(TZ=America/Los_Angeles date '+%H:%M PST')" "$t" >> $P
    done
  fi
  [ "$DRY" = 1 ] && exit 0
  left=0
  for c in st5p4s st10p4s tx10p4s; do seen $c || left=1; done
  [ $left = 1 ] || exit 0
  if [ "$alld" -gt 0 ]; then
    [ $last = 0 ] || exit 3
    last=1
  fi
  [ $SECONDS -lt 10800 ] || exit 4
  sleep 30
done
