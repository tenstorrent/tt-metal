#!/bin/bash
# t1860 box job (from tt-project/t1842/job1842.sh), run by the broker kit's job.sh on yyz2-d30u08:
#   bash /mnt/raid/smarton/fasth3-d30u08/t1860/bin/job1860.sh
# One Flash reference voice process of drive1860.py on task 1847's staged tree of 33060df8d39f (read only).
# Codes for the kit: 0 all clips, 7 stopped on time, 75 nothing opened, 6 a failure.
# The two-thirds keys are NOT in this environment: the driver sets them per clip.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1860
S=/mnt/raid/smarton/fasth3-t1793
B=$T/build-a29b7b89691c
W=$T/t1847/tree-33060df8d39f
DRV=$Q/bin/drive1860.py
F=$S/flash
IN=$S/in/voice
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1860: not yyz2-d30u08; nothing opened"; exit 75; }
for f in $DRV $IN/voice.wav $IN/first.png $IN/last.png $IN/prompt.txt $F/ref2va_bf16/config.json $W/COMMIT $W/pytest.ini \
  $B/build_Release/lib $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "job1860: missing $f; nothing opened"; exit 75; }
done
SHA=$(cut -c1-12 $W/COMMIT)
[ "$SHA" = 33060df8d39f ] || { echo "job1860: tree is $SHA; nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c "^[0-9]")
[ "$N" = 32 ] || { echo "job1860: CHIPS $N of 32; nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1860: TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
  echo "device mask from the broker: set"
else
  MASK=
  echo "device mask from the broker: not set"
fi
NOW=$(date +%s)
DL=$((${BROKER_JOB_DEADLINE:-$((NOW + 540))} - 30))
left=$((DL - NOW))
[ $left -ge 200 ] || { echo "job1860: $left s left, not started; nothing opened"; exit 75; }
O=$Q/out/${BROKER_JOB_TAG:-run}
mkdir -p $O $Q/cwd $Q/home $T/tmp/job
rm -f $O/stop
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1860"
STOP=0
trap "STOP=1; touch $O/stop" TERM INT HUP
trap ":" PIPE
(cd $Q/cwd && exec env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_SOL_ATTN=0 \
  MINIMAX_H3_FLASH_PATH=$F T1860_FLASH=$F T1860_ROOT=$O T1860_IN=$IN T1860_DEADLINE=$DL T1860_SHA=$SHA T1860_JOB=${BROKER_JOB_TAG:-run} \
  nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1) &
PID=$!
wait $PID
rc=$?
if [ $STOP = 1 ]; then
  wait $PID
  rc=$?
fi
echo "--- first error lines"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
echo "--- rows"
grep -E "T1860 (ROW|ROWS|loaded|stops|FAILED)" $RUNLOG | cut -c1-1200 | head -n 12
echo "--- last 20 lines"
tail -n 20 $RUNLOG | cut -c1-300
echo "job1860 rc $rc after $(($(date +%s) - NOW)) s load $(cut -d" " -f1 /proc/loadavg)"
[ -e $O/done ] && exit 0
[ -e $O/failed ] && exit 6
{ [ $rc = 0 ] || [ -e $O/stopped ]; } && exit 7
exit 6
