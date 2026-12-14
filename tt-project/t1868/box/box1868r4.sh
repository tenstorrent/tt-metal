#!/bin/bash
# box1868r4.sh (task 1868, re-time R4: task 1857 box1857.sh on the ltx-rt tip tree, rows under t1868/r4/out, with the quiet watcher) <cell: A-fl | B-start | B-fl> [arms, default "tw s7"]: task 1857's device command on yyz2-d30u08, run by the
# kit's job.sh inside one broker job (templates/broker-box/send.sh). One cell, the arms one after the other (one model
# load each), every arm resumable (a `done` file per arm and seed). No lock of its own, no reset, files only under the
# lane folder. Codes: 0 every arm done or failed with its error on record; 7 stopped on time (send again, it goes on);
# 75 nothing opened; 6 a run ended with no state; 2-5 a check failed before anything was opened.
CELL=${1:?cell}; ARMS=${2:-tw s7}
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1857; K=$T/t1868; B=$T/build-a29b7b89691c; W=$T/tree-bd5ff4ccf50e
AD=$T/models/lightx2v-h3-turbo; C=$T/cache/dit; DRV=$Q/drive1857.py; O=$K/r4/out/$CELL
case $CELL in A-fl) IN=$Q/in-A ;; B-start | B-fl) IN=$Q/in-B ;; *) echo "cell $CELL?"; exit 2 ;; esac
START=$(date +%s)
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "not yyz2-d30u08: $(hostname -s)"; exit 2; }
[ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "lane not READY or held; nothing opened"; exit 75; }
for f in $DRV $IN/first.png $IN/sheet.png $IN/prompt.txt $W/COMMIT $W/pytest.ini $B/build_Release/lib $T/venv/bin/python \
  $AD/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors $AD/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors \
  $T/models/minimax-h3/transformer_ref $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
case $CELL in *-fl) [ -e $IN/last.png ] || { echo "missing $IN/last.png"; exit 3; } ;; esac
[ "$(cut -c1-12 $W/COMMIT)" = bd5ff4ccf50e ] || { echo "tree is $(cut -c1-12 $W/COMMIT)"; exit 3; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
mkdir -p $K/cwd $O $T/tmp/job $T/cache/jit $C $T/home
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { echo "$N chips listed, 32 expected; nothing opened"; exit 4; }
DL=$((${BROKER_JOB_DEADLINE:-$((START + 540))} - 30))
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT HUP; trap ':' PIPE
[ ! -e $O/stop ] || mv $O/stop $O/stop.old
echo "start $(date -u +%FT%TZ) cell $CELL arms $ARMS: load1 $(cut -d' ' -f1 /proc/loadavg) of $(nproc) CPUs, clock MHz lowest highest: $(cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ')"
any7=0; any6=0
for ARM in $ARMS; do
  S=$O/st-$ARM
  left=$((DL - $(date +%s)))
  { [ $STOP = 0 ] && [ $left -ge 120 ]; } || { echo "arm $ARM not started: $left s left or stop asked"; any7=1; break; }
  [ ! -e $S/failed ] || mv $S/failed $S/failed.old-$(date +%s) # an earlier error stays on record in errors.jsonl
  RUNLOG=$O/run-$ARM-${BROKER_JOB_TAG:-x}-$(date +%s).log
  PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1857"
  ( cd $K/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$C $MASK \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
    T1857_ROOT=$O T1857_IN=$IN T1857_ADAPTERS=$AD T1857_DEADLINE=$DL T1857_ARM=$ARM T1857_CELL=$CELL \
    T1857_SHA=bd5ff4ccf50e T1857_BUILD=a29b7b89691c \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!
  bash $K/watch.sh $PID $RUNLOG 'T1857 ROW \{"kind": "warm"' 'T1857 (ROW|LEVEL) ' $O/marks-$ARM.txt &
  while kill -0 $PID 2> /dev/null; do # a line every 20 s: the broker reaps a job that is silent for 300 s
    sleep 20 > /dev/null 2>&1 < /dev/null &
    wait $!
    echo "hb $(($(date +%s) - START)) s arm $ARM load1 $(cut -d' ' -f1 /proc/loadavg): $(tail -n 1 $RUNLOG 2> /dev/null | cut -c1-120)"
  done
  wait $PID; rc=$?
  echo "arm $ARM: run ended rc $rc after $(($(date +%s) - START)) s of the job"
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  grep -E "T1857 (ROW|LEVEL|loaded|stops|FAILED)|turbo adapter .*merged|Cache does not exist|Writing cache" $RUNLOG | cut -c1-700 | head -n 24
  tail -n 20 $RUNLOG | cut -c1-300
  if [ -e $S/done ]; then echo "arm $ARM: done"
  elif [ -e $S/failed ]; then echo "arm $ARM: FAILED, on record: $(head -c 300 $S/error.txt 2> /dev/null | tr '\n' ' ')"
  elif [ $rc = 0 ] || [ -e $S/stopped ]; then echo "arm $ARM: stopped on time: $(cat $S/stopped 2> /dev/null)"; any7=1; break
  else echo "arm $ARM: run ended $rc with no state"; any6=1; break; fi
done
echo "end $(date -u +%FT%TZ): load1 $(cut -d' ' -f1 /proc/loadavg), clock MHz lowest highest: $(cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ')"
[ $any6 = 0 ] || exit 6
[ $any7 = 0 ] || exit 7
exit 0
