#!/bin/bash
# t1802, box side (yyz2-d30u08; from tt-project/t1789/job1789.sh). One device job: LightX2V with a reference sheet and
# one anchored picture, each arm a model load of its own, on the tip's Python tree over build a29b7b89691c:
#   st8 (sheet + start picture, 8 forwards), last4 (sheet + last picture only, 4 forwards), then the extra lasttw (the
#   plain last-picture-only twin, fl2v adapter). st4 (the control) runs only when asked: task 1789's clips are reused.
#   job1802.sh "<arms>" <budget s 150..570>
# Exit 0: every arm done (an arm that raised counts as done: its row is the error; the extra lasttw may be left out
# when the budget is short). 7: stopped at a clip boundary or by the budget (send again). 75: box not free. Else: failed.
set -uo pipefail
ARMS=${1:?arms}; BUDGET=${2:?budget}
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1802; B=$T/build-a29b7b89691c; W=$T/tree-b5fe2096ada7; DRV=$Q/drive1802.py
AD=$T/models/lightx2v-h3-turbo
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1802: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
for A in $ARMS; do case $A in st4 | st8 | last4 | lasttw) ;; *) echo "arm st4|st8|last4|lasttw"; exit 2 ;; esac; done
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $Q/in/sheet.png $Q/in/first.png $Q/in/last.png $Q/in/prompt.txt \
  $AD/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors $AD/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  $W/COMMIT $W/pytest.ini $B/build_Release/lib $T/models/minimax-h3/transformer_ref $T/models/minimax-h3/transformer \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = b5fe2096ada7 ] || { echo "tree"; exit 3; }
mkdir -p $Q/cwd $Q/out $T/tmp/job $T/cache/jit $T/cache/dit $T/home
exec 9> $T/job.lock; flock -n 9 || { echo "another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30))
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1802"
echo "job1802 arms $ARMS budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
STOP=0; O=; trap 'STOP=1; [ -z "$O" ] || touch $O/stop' TERM INT HUP; trap ':' PIPE
for ARM in $ARMS; do
  O=$Q/out/$ARM; mkdir -p $O; [ ! -e $O/stop ] || mv $O/stop $O/stop.old
  { [ -e $O/done ] || [ -e $O/failed ]; } && { echo "job1802 $ARM: already $(ls $O | grep -E '^(done|failed)$' | head -1)"; continue; }
  left=$((DL - $(date +%s)))
  if [ $left -lt 120 ]; then
    echo "job1802 $ARM: $left s left, not started"
    [ $ARM = lasttw ] && { echo "job1802 lasttw: the extra twin is left out"; continue; }
    exit 7
  fi
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
    T1802_ROOT=$O T1802_IN=$Q/in T1802_ARM=$ARM T1802_ADAPTERS=$AD T1802_DEADLINE=$DL \
    T1802_SHA=b5fe2096ada7 T1802_BUILD=a29b7b89691c \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  grep -E "T1802 (ROW|loaded|stops|FAILED)|packed sequence" $RUNLOG | cut -c1-700 | head -n 24
  tail -n 20 $RUNLOG | cut -c1-300
  echo "job1802 $ARM rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg)"
  { [ -e $O/done ] || [ -e $O/failed ]; } && continue
  [ $ARM = lasttw ] && { echo "job1802 lasttw: the extra twin is not complete (rc $rc); left as it is"; continue; }
  { [ $rc = 0 ] || [ -e $O/stopped ]; } && exit 7
  exit 6
done
exit 0
