#!/bin/bash
# Task 1899 on yyz2-d30u08, inside a broker job (templates/broker-box/job.sh -> quiet.sh -> this): one worker process.
#   r1899.sh <job> <arm s|sa|m|mf> <plan file>   (sa: arm s with MINIMAX_H3_ADALN_PRECOMPUTE=0; mf: arm m with MINIMAX_H3_DYNAMIC_LENGTH=0, the fixed-length path)
# Arm s: our served LightX2V path, ltx-rt tip tree over build a29b7b89691c, served switches (traced, fixed length,
#   dense attention, adapter v1.3, 4 forwards). Arm m: tt-metal main ef845e9eb28a with Console's runner settings
#   (untraced, its own defaults, yuv420, linear topology), the same adapter file, its own kernel and leaf caches.
# Codes: 0 all clips; 7 stopped on time (rows so far are kept); 75 nothing opened.
set -u
T=/mnt/raid/smarton/fasth3-d30u08
K=$T/t1899 JOB=${1:?job name} ARM=${2:?s or m} PLAN=$T/t1899/${3:?plan file}
AD=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
JOB=${JOB//[!A-Za-z0-9._-]/}
case $ARM in
  s) W=$T/tree-c1386094baad B=$T/build-a29b7b89691c DRV=$K/drive1899s.py TEST=test_t1899 ;;
  m) W=$T/main-ef845e9eb28a B=$W DRV=$K/drive1899m.py TEST=test_t1899m ;;
  sa) W=$T/tree-c1386094baad B=$T/build-a29b7b89691c DRV=$K/drive1899s.py TEST=test_t1899 XENV=MINIMAX_H3_ADALN_PRECOMPUTE=0 ;; # ours, AdaLN projected on the device each step
  mf) W=$T/main-ef845e9eb28a B=$W DRV=$K/drive1899m.py TEST=test_t1899m XENV=MINIMAX_H3_DYNAMIC_LENGTH=0 ;; # main with the one switch
  *) echo "r1899: arm $ARM: s, sa, m or mf"; exit 75 ;;
esac
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "r1899: host $(hostname -s) is not yyz2-d30u08: nothing opened"; exit 75; }
for f in "$PLAN" $DRV $K/stage_marks.py $K/rows1899.py $W/COMMIT $W/pytest.ini $W/conftest.py $B/build_Release/lib $B/ttnn/ttnn/_ttnn.so $AD $T/in/cases.json $T/in/frames/ex4-first.png; do
  [ -e "$f" ] || { echo "r1899: $f is missing: nothing opened"; exit 75; }
done
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "r1899: the devices are hidden from this shell; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
now=$(date +%s)
left=$((${BROKER_JOB_DEADLINE:-$((now + 560))} - now - 8))
[ $left -le 560 ] || left=560
[ $left -ge 150 ] || { echo "r1899: $left s left of the budget: nothing opened"; exit 75; }
O=$K/out/$JOB RUNLOG=$K/jobs/$JOB.log SHA=$(cut -c1-12 $W/COMMIT)
mkdir -p $K/out $K/jobs $K/cwd $K/home $T/tmp/job || exit 75
[ -s $K/ex4-prompt.txt ] || $T/venv/bin/python -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["ex4"]["video_prompt"])' $T/in/cases.json > $K/ex4-prompt.txt || exit 75
[ ! -e $O ] || mv $O $O.old-$now
mkdir -p $O
echo "r1899 $JOB: arm $ARM tree $SHA build $(basename $B) plan $(basename $PLAN) left $left s load1 $(cut -d' ' -f1 /proc/loadavg) aiclk $(cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ')quiet ${QUIET_SH:+yes}"
cd $K/cwd || exit 75
if [ $ARM = s ] || [ $ARM = sa ]; then
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$K/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 T1809_FORWARDS=4 ${XENV:-} \
    T1893_ADAPTER=$AD MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1893_MODEL=lightx2v T1809_ROOT=$O T1809_MODE=fl T1809_ARM=$JOB T1893_PLAN=$PLAN \
    T1809_DEADLINE=$((now + left - 30)) T1809_SHA=$SHA T1809_JOB=${BROKER_JOB_TAG:-$JOB} \
    QUIET_SH=${QUIET_SH:-} QUIET_DIR=${QUIET_DIR:-} QUIET_TAG=${QUIET_TAG:-} \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest \
    -sv -p no:cacheprovider $DRV -k $TEST --timeout=$((left + 20)) > $RUNLOG 2>&1 &
else
  mkdir -p $T/cache/jit-main
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$K/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit-main TT_DIT_CACHE_DIR=$T/cache/dit-main $MASK \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_VAE_OUTPUT=yuv420 MINIMAX_H3_TOPOLOGY=linear ${XENV:-} \
    T1899_ADAPTER=$AD T1899_ROOT=$O T1899_PLAN=$PLAN T1899_DEADLINE=$((now + left - 30)) T1899_SHA=$SHA T1899_JOB=${BROKER_JOB_TAG:-$JOB} \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest \
    -sv -p no:cacheprovider $DRV -k $TEST --timeout=$((left + 20)) > $RUNLOG 2>&1 &
fi
CH=$!
trap 'echo "r1899: asked to end: SIGTERM to the run (pid $CH)"; kill -TERM $CH 2> /dev/null' TERM INT HUP
i=0
while kill -0 $CH 2> /dev/null; do # a line every 20 s: the broker reaps a job that is silent for 300 s
  sleep 5 &
  wait $!
  i=$((i + 1))
  [ $((i % 4)) -ne 0 ] || echo "hb $(($(date +%s) - now)) s load1 $(cut -d' ' -f1 /proc/loadavg): $(tail -n 1 $RUNLOG 2> /dev/null | tr -d '\r' | cut -c1-120)"
done
wait $CH
rc=$?
trap - TERM INT HUP
echo "r1899 $JOB: run ended rc $rc after $(($(date +%s) - now)) s; log $RUNLOG"
grep -a -E 'T1(893|899) (LOAD|STOP|FAILED|TRACE)' $RUNLOG | cut -c1-900 | tail -n 6
[ ! -s $O/results.jsonl ] || $T/venv/bin/python -I $K/rows1899.py $O/results.jsonl 2>&1 | cut -c1-260
if [ -e $O/done ]; then exit 0; fi
if [ -e $O/stopped ]; then echo "r1899: $(head -c 200 $O/stopped)"; exit 7; fi
tail -n 20 $RUNLOG | cut -c1-300
[ $rc -ne 0 ] || rc=6
exit $rc
