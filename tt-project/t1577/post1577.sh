#!/bin/bash
# post1577.sh: the CPU-only reads of task 1577, started as `fasth3-cpu bash post1577.sh` (it waits on the task's
# fasth3-cpu lock behind the CPU forward; one process at a time, no background work).
# 1. per-block table, CPU float32 against the device dump  -> blocks-table.md, blocks-rows.json, cmp1577.log
# 2. the sign-crop measure (sway.py copy) on the served clips, to check the copy -> sway-served.txt
# 3. if the check job's clips exist: the measure on them -> sway-check.txt, the start-noise hashes -> noise-check.txt,
#    and the pairs (pairs1577.sh) -> /home/smarton/fasth3/private/flash/camera-hold/
D=/home/smarton/fasth3/tt-metal/tt-project/t1577; Q=/home/smarton/fasth3/data/t1577
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; S=/home/smarton/chat-run/flash1208
STEPS=${1:-cmp,served,check}
case ,$STEPS, in *,cmp,*)
  $PY $D/cmp1577.py --cpu $Q/f32-f0 --dev $Q/dev/flashorefp --out $D/blocks-table.md --json $D/blocks-rows.json > $D/cmp1577.log 2>&1
  echo "POST1577 cmp rc $?" ;;
esac
case ,$STEPS, in *,served,*)
  $PY $D/sway.py $S/h3-hyperflow-i2v-s44.mp4 $S/h3-hyperflow-i2v-s42.mp4 $S/h3-hyperflow-i2v-s43.mp4 \
    $S/h3-hyperflow-flash-i2v-s42.mp4 $S/h3-hyperflow-flash-i2v-s43.mp4 $S/h3-hyperflow-flash-i2v-s44.mp4 \
    $S/h3-hyperflow-flash-i2v-s45.mp4 $S/h3-hyperflow-flash-i2v-s46.mp4 $S/h3-hyperflow-flash-i2v-s47.mp4 > $D/sway-served.txt 2>&1
  echo "POST1577 served rc $?" ;;
esac
case ,$STEPS, in *,check,*)
  clips=$(ls $Q/clips/flashs10/*.mp4 $Q/clips/flasho10/*.mp4 2>/dev/null)
  if [ -n "$clips" ]; then
    $PY $D/sway.py $clips > $D/sway-check.txt 2>&1; echo "POST1577 check sway rc $?"
    grep -H -o '"noise_sha256": *"[0-9a-f]*"' $Q/clips/flashs10/*.json $Q/clips/flasho10/*.json > $D/noise-check.txt 2>&1
    bash $D/pairs1577.sh /home/smarton/fasth3/private/flash/camera-hold > $D/pairs1577.log 2>&1; echo "POST1577 pairs rc $?"
  else echo "POST1577 check: no clips yet"; fi ;;
esac
exit 0
