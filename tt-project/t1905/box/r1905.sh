#!/bin/bash
# Task 1905, on yyz2-d30u08, inside a broker job (templates/broker-box/job.sh runs it): one process, one ErosMax load
# and the clips of the plan in its order (the plain twins of seed 43 last, so they are what a short budget drops).
# A clip whose mp4 exists is skipped: a second job with a new tag goes on where the first stopped.
#   r1905.sh erosmax               the only model of this task (frame: tt-project/t1900/box/r1900.sh)
#   r1905.sh collect <model>...    no device: pytest --collect-only with the devices hidden (import and plan check)
# Codes (job.sh): 0 every model done, 7 stopped on time (send again), 75 nothing opened, else a failure.
set -u
T=/mnt/raid/smarton/fasth3-d30u08
K=$T/t1905 W=$T/tree-721c4cfd08d2 B=$T/build-a29b7b89691c
V1T=$T/models/v1/v1t.safetensors
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "r1905: this is not yyz2-d30u08: nothing opened"; exit 75; }
MODE=run
if [ "${1:-}" = collect ]; then
  MODE=collect
  shift
fi
[ $# -ge 1 ] || { echo "r1905: no model named: nothing opened"; exit 75; }
for f in $K/drive1905.py $K/plan-eros.json $W/COMMIT $W/pytest.ini $B/build_Release/lib $V1T \
  $T/models/minimax-h3/transformer_ref $K/in/owl/first.jpg $K/in/owl/last.jpg $K/in/owl/prompt.txt \
  $K/in/room/first.jpg $K/in/room/last.jpg $K/in/room/prompt.txt $K/in/voices/male3.wav; do
  [ -e "$f" ] || { echo "r1905: $f missing: nothing opened"; exit 75; }
done
if [ $MODE = collect ]; then
  MASK="TT_VISIBLE_DEVICES="
elif [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "r1905: the devices are hidden from this shell; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else
  MASK=
fi
SHA=$(cut -c1-12 $W/COMMIT)
mkdir -p $K/out $K/jobs $K/cwd $K/home $T/tmp/job || exit 75
cd $K/cwd || exit 75

setup() { # model -> PLAN, FWD, ADAPTER, mextra
  case $1 in
    erosmax)
      PLAN=$K/plan-eros.json FWD=8 ADAPTER=
      mextra="H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$V1T H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32"
      mextra="$mextra MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced"
      mextra="$mextra MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi MINIMAX_H3_LOWRES_STEPS=0"
      ;;
    *) return 1 ;;
  esac
}

py() { # the run's environment, then the command
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$K/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 $mextra \
    T1905_MODEL=$MODEL T1905_ROOT=$O T1905_PLAN=$PLAN T1905_FORWARDS=$FWD T1905_ADAPTER=$ADAPTER \
    T1905_DEADLINE=$DL T1905_SHA=$SHA T1905_JOB=${BROKER_JOB_TAG:-manual} "$@"
}

if [ $MODE = collect ]; then
  for MODEL in "$@"; do
    setup $MODEL || { echo "r1905: unknown model $MODEL"; exit 75; }
    O=$K/out/collect-$MODEL DL=0
    mkdir -p $O
    py timeout -k 5 170 $T/venv/bin/python -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -q -p no:cacheprovider \
      --collect-only $K/drive1905.py 2>&1 | tail -n 8 | cut -c1-300
    rmdir $O 2> /dev/null
  done
  exit 0
fi

RAN=0
one() { # model -> 0 done, 7 stopped on time, 75 nothing opened, else failed
  MODEL=$1
  setup $MODEL || { echo "r1905: unknown model $MODEL"; return 75; }
  O=$K/out/$MODEL
  if [ -e $O/done ]; then
    echo "r1905: $MODEL has its done marker: skipped"
    return 0
  fi
  now=$(date +%s)
  left=$((${BROKER_JOB_DEADLINE:-$((now + 560))} - now - 8))
  [ $left -le 560 ] || left=560
  if [ $left -lt 200 ]; then
    echo "r1905: $left s left of the budget before $MODEL: not loaded"
    [ $RAN -eq 1 ] || return 75
    return 7
  fi
  RAN=1
  DL=$((now + left - 30))
  RUNLOG=$K/jobs/${BROKER_JOB_TAG:-manual}-$MODEL.log
  mkdir -p $O || return 75
  py nice -n 5 timeout --foreground -k 10 $((left + 25)) $T/venv/bin/python -u -m pytest -c $W/pytest.ini \
    --rootdir=$W -p conftest -sv -p no:cacheprovider $K/drive1905.py -k test_t1905 --timeout=$((left + 20)) \
    > $RUNLOG 2>&1 &
  CH=$!
  trap 'echo "r1905: asked to end: SIGTERM to the run (pid $CH)"; kill -TERM $CH 2> /dev/null' TERM INT HUP
  i=0
  while kill -0 $CH 2> /dev/null; do # a line every 20 s: the broker reaps a job that is silent for 300 s
    sleep 5 &
    wait $!
    i=$((i + 1))
    [ $((i % 4)) -ne 0 ] || echo "hb $MODEL $(($(date +%s) - now)) s: $(tail -n 1 $RUNLOG 2> /dev/null | tr -d '\r' | cut -c1-120)"
  done
  wait $CH
  rc=$?
  trap - TERM INT HUP
  echo "r1905: $MODEL ended rc $rc, clips $(ls $O/clips/*.mp4 2> /dev/null | grep -vc part)"
  if [ -e $O/done ]; then return 0; fi
  if [ -e $O/stopped ]; then
    echo "r1905: $(head -c 200 $O/stopped)"
    return 7
  fi
  echo "r1905: first error lines of $RUNLOG:"
  grep -n -m 5 -E "Error|Traceback|FAILED|refus" $RUNLOG | cut -c1-300
  echo "r1905: last 20 lines:"
  tail -n 20 $RUNLOG | cut -c1-300
  [ $rc -ne 0 ] || rc=6
  return $rc
}

for m in "$@"; do
  one $m
  rc=$?
  [ $rc -eq 0 ] || exit $rc
done
exit 0
