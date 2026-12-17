#!/bin/bash
# Task 2033 (kit of task 2019) on yyz2-c21u08 (body of a broker job sent with templates/broker-box/send.sh, BROKER_BOX_QUIET=1):
#   bash run2019-box.sh <budget s, 150..570> <label> <arm:scenes:seeds[:max clips[:noexport]]>...   arm: A | P | S | SP | S8 | SP8 (task 2033; RULE.md of task 2019)
# HyperFlow 8, 10 s 1344x768 start-picture clips with sound; one model load (one process) per stage; clips, luma keys and sound go to out/<arm>/.
# Exit: 0 all stages done, 7 a stage stopped or out of time (send again with the same tag), 6 a stage failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; shift 2
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2033; K=91b739f8f40b; B=$T/build-$K; W=$T/tree-4f60c90b109a; WS=$Q/tree-S
HF=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors; MP=$T/models/minimax-h3; PY=$T/venv/bin; DRV=$Q/job/drive2019.py
LEAF=$T/cache/dit/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "t2019: budget outside 150..570"; exit 2; }
[ $# -ge 1 ] || { echo "t2019: no stage"; exit 2; }
for st in "$@"; do case ${st%%:*} in A|P|S|SP|S8|SP8) ;; *) echo "t2019: unknown arm in $st (A, P, S, SP, S8, SP8)"; exit 2 ;; esac; done
for f in $DRV $Q/job/fasth3_ab.py $Q/in/ex4.png $Q/in/ex4.txt $Q/in/home.png $Q/in/home.txt $W/COMMIT $W/pytest.ini $B/build_Release/lib $PY/python $HF $MP $LEAF; do
  [ -e $f ] || { echo "t2019: missing $f"; exit 3; }
done
FREE=$(df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9) # /mnt/raid keeps 200 G free (message id 6345). A clip's files are about 25 MB;
# the job starts only with 201 GiB or more free, a stage starts only with 201 GiB free, and the files are pulled to blx04 and removed after the job.
[ "${FREE:-0}" -ge 205824 ] || { echo "t2019: /mnt/raid has ${FREE:-?} MiB free, under 201 GiB: nothing started"; exit 75; }
mkdir -p $Q/cwd $Q/tmp $Q/out
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "t2019: cwd holds a tree"; exit 3; }
aiclk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' '; }
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
echo "t2019 $L (c21u08): tree $(cut -c1-12 $W/COMMIT) build $K stages $* load1 $(cut -d' ' -f1 /proc/loadavg) aiclk $(aiclk)quiet ${QUIET_SH:+yes} $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
MMB="MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi"
MMC="MINIMAX_H3_FF_UP_MM_FIDELITY=lofi"; MMC2="MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_AGMM_MODE=balanced"
HFE="T2019_ADAPTER=$HF MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0 MINIMAX_H3_LOWRES_STEPS=0"
STOP=0; CUR=; PID=; RC=0
trap 'STOP=1; [ -z "$CUR" ] || touch $CUR/stop 2>/dev/null' TERM INT
for st in "$@"; do
  IFS=: read -r M SCENES SEEDS MAXC NOEXP <<< "$st"; MAXC=${MAXC:-0}; EXP=1; [ -z "${NOEXP:-}" ] || EXP=0
  O=$Q/out/$L/$M; mkdir -p $O; CUR=$O
  miss=0; for a in ${SCENES//,/ }; do for s in ${SEEDS//,/ }; do [ -e $O/done-$M-$a-s$s.json ] || miss=1; done; done
  [ $MAXC = 0 ] || [ $(ls $O/done-$M-*.json 2> /dev/null | wc -l) -lt $MAXC ] || miss=0
  [ $miss = 1 ] || { echo "t2019: $st: every clip is there"; continue; }
  rm -f $O/stop $O/failed $O/done $O/stopped
  left=$((JDL - $(date +%s)))
  free=$(df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9)
  if [ "${free:-0}" -lt 205824 ]; then echo "t2019: $st: not started, /mnt/raid has $free MiB free"; touch $O/stopped; [ $RC = 6 ] || RC=7; continue; fi
  if [ $STOP = 1 ] || [ $left -lt 120 ]; then echo "t2019: $st: not started, $left s left"; touch $O/stopped; [ $RC = 6 ] || RC=7; continue; fi
  case $M in
    A) extra="$HFE" ;;        # as served: none of the four switches (HiFi2 matmuls, accurate pins)
    P) extra="$HFE MINIMAX_H3_AGMM_MODE=balanced" ;; # balanced pins alone
    S) extra="$HFE MINIMAX_H3_MM_LOFI_FORWARDS=3,4,5,6,7,8" ;; # HiFi2 on forwards 1-2, LoFi SDPA + FF up on 3-8
    SP) extra="$HFE MINIMAX_H3_MM_LOFI_FORWARDS=3,4,5,6,7,8 MINIMAX_H3_AGMM_MODE=balanced" ;;
    S8) extra="$HFE MINIMAX_H3_MM_LOFI_FORWARDS=3,4,5,6,7" ;; # HiFi2 on forwards 1-2 and 8
    SP8) extra="$HFE MINIMAX_H3_MM_LOFI_FORWARDS=3,4,5,6,7 MINIMAX_H3_AGMM_MODE=balanced" ;;
  esac
  TREE=$W; case $M in S*) TREE=$WS; [ -e $WS/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_turbo.py ] || { echo "t2019: $st: no $WS"; exit 3; } ;; esac
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  echo "t2019: $st: start, $left s left, load1 $(cut -d' ' -f1 /proc/loadavg) aiclk $(aiclk)log $RUNLOG"
  ( cd $Q/cwd && exec timeout --foreground -k 10 $((left + 25)) env -i PATH=$PY:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$Q/tmp LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$TREE PYTHONPATH=$Q/job:$TREE:$B/ttnn:$B/tools:$B PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit MINIMAX_H3_MODEL_PATH=$MP MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
    MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_AUDIO_T_SHARD=0 TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 H3_SOL_ATTN=0 \
    $extra T2019_IN=$Q/in T2019_ROOT=$O T2019_DEADLINE=$JDL T2019_SCENES=$SCENES T2019_SEEDS=$SEEDS T2019_LABEL=$M T2019_MAX=$MAXC T2019_EXPORT=$EXP \
    QUIET_SH=${QUIET_SH:-} QUIET_DIR=${QUIET_DIR:-} QUIET_TAG=${QUIET_TAG:-} \
    $PY/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2019 \
    --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!
  i=0
  while kill -0 $PID 2> /dev/null; do # a line every 20 s: the broker reaps a job that is silent for 300 s
    sleep 5 &
    wait $!
    i=$((i + 1))
    [ $((i % 4)) -ne 0 ] || echo "hb $(($(date +%s) - START)) s load1 $(cut -d' ' -f1 /proc/loadavg): $(tail -n 1 $RUNLOG 2> /dev/null | tr -d '\r' | cut -c1-120)"
  done
  wait $PID; r=$?
  grep -a -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300; grep -a "t2019: clip" $RUNLOG | cut -c1-200; tail -n 4 $RUNLOG | cut -c1-300
  if [ -e $O/done ]; then echo "t2019: $st: done"; echo "$(cut -c1-12 $TREE/COMMIT) $L ${BROKER_JOB_ID:-}" > $O/tree-$M.txt
  elif [ -e $O/stopped ] || [ $STOP = 1 ]; then echo "t2019: $st: stopped (rc $r)"; [ $RC = 6 ] || RC=7
  else echo "t2019: $st: failed (rc $r)"; RC=6; fi
done
echo "t2019: /mnt/raid free $FREE MiB at start, $(df --output=avail -BM /mnt/raid | tail -n 1 | tr -dc 0-9) MiB at end; jit files newer than the start: $(find $T/cache/jit -type f -newermt "@$START" 2> /dev/null | wc -l)"
echo "t2019: job $L exit $RC after $(( $(date +%s) - START )) s load1 $(cut -d' ' -f1 /proc/loadavg) aiclk $(aiclk)"
exit $RC
