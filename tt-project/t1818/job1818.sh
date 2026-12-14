#!/bin/bash
# t1818, box side (yyz2-d30u08; from tt-project/t1810/job1810.sh). One device job = one arm = one model load, on the
# tip's Python tree over build a29b7b89691c: LightX2V, reference sheet + anchored start picture as it is, seeds 42-44.
#   job1818.sh <arm e|w> <budget s 150..570>
#   e  ref2v 8-step adapter v1.0, strength 1.0, 8 forwards      w  ref2v 4-step adapter v1.0, strength 0.7, 4 forwards
# Both arms build their device weights on first load (a new file, a new strength), so one arm fills one job.
# The box goes to another project's 12 h run in the evening of 12-13: the job starts only if start + budget is not
# after 20:40 PST.
# Exit 0: all clips of the arm done (a run that raised counts as done: its row is the error). 7: stopped at a clip
# boundary or by the budget (send again). 9: too late to end by 20:40 PST, nothing started. 75: box not free. Else: failed.
set -uo pipefail
ARM=${1:?arm}; BUDGET=${2:?budget}
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1818; B=$T/build-a29b7b89691c; W=$T/tree-b5fe2096ada7; DRV=$Q/drive1818.py
AD=$T/models/lightx2v-h3-turbo
case $ARM in
e) ADF=$AD/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors ;;
w) ADF=$AD/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors ;;
*) echo "arm e or w"; exit 2 ;;
esac
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1818: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
END_BY=1797223200  # 2026-12-13 20:40:00 PST
[ $((START + BUDGET)) -le $END_BY ] || { echo "job1818: too late: start + budget $BUDGET s is after 20:40 PST; nothing started"; exit 9; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $Q/in/sheet.png $Q/in/first.png $Q/in/prompt.txt $ADF \
  $W/COMMIT $W/pytest.ini $B/build_Release/lib $T/models/minimax-h3/transformer_ref \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
[ "$(stat -c %s $ADF)" = 1383677808 ] || { echo "adapter size"; exit 3; }
[ "$(cut -c1-12 $W/COMMIT)" = b5fe2096ada7 ] || { echo "tree"; exit 3; }
mkdir -p $Q/cwd $Q/out $T/tmp/job $T/cache/jit $T/cache/dit $T/home
exec 9> $T/job.lock; flock -n 9 || { echo "another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30))
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1818"
echo "job1818 arm $ARM budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
O=$Q/out; S=$O/st-$ARM; mkdir -p $S; [ ! -e $O/stop ] || mv $O/stop $O/stop.old
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT HUP; trap ':' PIPE
{ [ -e $S/done ] || [ -e $S/failed ]; } && { echo "job1818: arm $ARM already $(ls $S | grep -E '^(done|failed)$' | head -1)"; exit 0; }
left=$((DL - $(date +%s)))
[ $left -ge 120 ] || { echo "job1818: $left s left, not started"; exit 7; }
RUNLOG=$O/run-$ARM-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
  T1818_ROOT=$O T1818_IN=$Q/in T1818_ADAPTERS=$AD T1818_DEADLINE=$DL T1818_ARM=$ARM T1818_REF_A=$T/t1810/out/a \
  T1818_SHA=b5fe2096ada7 T1818_BUILD=a29b7b89691c \
  nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; rc=$?
[ $STOP = 1 ] && { wait $PID; rc=$?; }
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T1818 (ROW|LEVEL|loaded|stops|FAILED|SHARP-A)|packed sequence|turbo adapter .*merged" $RUNLOG | cut -c1-900 | head -n 40
tail -n 20 $RUNLOG | cut -c1-300
echo "job1818 run rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg)"
{ [ -e $S/done ] || [ -e $S/failed ]; } && exit 0
{ [ $rc = 0 ] || [ -e $S/stopped ]; } && exit 7
exit 6
