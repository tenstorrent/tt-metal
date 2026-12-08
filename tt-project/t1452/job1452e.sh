#!/bin/bash
# FastH3 task 1452: one direct device job on the Beanfield box yyz2-d35u08 (no broker there; Quad's note
# 576136803e740854 lends the box). Runs ON THE BOX, started from blx04 under an exclusive `ttp lock yyz2-d35u08`:
#   job1452e.sh build   TAG [BUDGET_S] [PLAN]   load the ErosMax v1t pipeline; missing weight-cache leaves are built,
#                                               tensor by tensor, and a cut job's tensors are kept for the next one
#   job1452e.sh clip    TAG [BUDGET_S] [PLAN]   the twin job: task 1422's load recipe (label srv) and its plan token
#   job1452e.sh collect TAG                     CPU only, no device: pytest --collect-only of the driver
#   job1452e.sh holders TAG                     read only: who holds a chip now, as a job would see it
# It ends by itself: BUDGET_S is at most 570 (default 570). It resets nothing and changes no setting of the box: it
# only reads /proc and writes under /mnt/raid/smarton/fasth3-dev1452 (its own HOME, TMPDIR and caches there).
# Exit: 0 done, 7 stopped on its time (run the same line again: it goes on), 6 failed, 3 inputs missing,
# 4 someone else holds the chips, 75 another FastH3 job runs, 2 bad arguments.
set -uo pipefail
MODE=${1:?build, clip or collect}; JOB=${2:?job tag}; BUDGET=${3:-570}; PLAN=${4:-ex4fl-10-f4-eu-s44}
T=/mnt/raid/smarton/fasth3-dev1452; SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0; B=$T/tt-metal-${SHA:0:12}; W=$B
O=$T/out; R=$O/srv; J=$T/jobs/$JOB; U=$T/models/upscaler/upscaler.safetensors
START=$(date +%s)
trap '' PIPE
say() { echo "job1452e $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
case $MODE in build|clip|collect|holders) ;; *) echo "build, clip, collect or holders"; exit 2 ;; esac
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
# yyz2-d35u08: direct, under the exclusive ttp lock. yyz2-d26u02 (the fallback of the 16:00 PST update): only as a
# job of tt-buddy's broker there (tt-device-mcp run-bg), never direct.
case $(hostname -s) in bh-glx-803-d35u08|bh-glx-803-d26u02) ;; *) echo "this is $(hostname -s), not yyz2-d35u08 or yyz2-d26u02"; exit 2 ;; esac
for f in $T/DONE-eros $T/DONE-venv $T/DONE-check $T/DONE-parts $T/bin/drive1452.py $T/in/cases.json \
  $T/in/frames/ex4-first.png $T/models/v1/v1t.safetensors $T/models/minimax-h3/model_index.json; do
  [ -e $f ] || { echo "missing: $f"; exit 3; }
done
[ $MODE != clip ] || [ -e $T/DONE-upscaler ] || { echo "missing: the upscaler file (DONE-upscaler)"; exit 3; }
mkdir -p $R $O/home $J $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
exec 9> $T/job.lock
flock -n 9 || { echo "another FastH3 job holds $T/job.lock"; exit 75; }

holders() {  # read only: who has a chip open. Same account: by open file, or a chip tool as the command itself
  # (Quad's CPU-only suite shards carry the tools' names inside long bash -c texts: they hold no chip).
  # Other accounts (their open files cannot be read): by command line.
  local d p c a0 a1
  for d in /proc/[0-9]*; do
    p=${d#/proc/}
    c=$( { tr '\0' ' ' < $d/cmdline; } 2> /dev/null | cut -c1-120)
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      if ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent; then echo "open $p $c"; continue; fi
      read -r a0 a1 _ <<< "$c"
      case "${a0##*/} ${a1##*/}" in
        *job1452e*) ;;
        tt-smi\ *|tt-burnin\ *|tt_burnin\ *|tt-flash\ *|*\ tt-smi|*\ tt-burnin|*\ tt_burnin|*\ tt-flash) echo "name $p $c" ;;
      esac
    else
      case $c in *tt-smi*|*tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;; esac
    fi
  done
}
if [ $MODE = holders ]; then
  H=$(holders); echo "${H:-holders: none}" | head -n 8 | cut -c1-200
  say "chips $(ls /dev/tenstorrent | wc -l), load $(cut -d' ' -f1-3 /proc/loadavg), DONE files $(ls $T | grep -c '^DONE-')"; exit 0
fi

ENVV=(PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$T/models/v1/v1t.safetensors H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
  MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
  MINIMAX_H3_SDPA_MM_FIDELITY=lofi T1422_LABEL=srv T1422_CASES=$T/in/cases.json T1422_FRAMES=$T/in/frames
  T1422_PLAN=$PLAN T1422_OPT= T1422_COMMIT=$SHA T1422_JOB=$JOB)
KEYS="H3_SOL_ATTN H3_VAE_TILE_OVERLAP MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY"
if [ -e $T/DONE-upscaler ]; then ENVV+=(MINIMAX_H3_LOWRES_UPSCALER=$U); KEYS="$KEYS MINIMAX_H3_LOWRES_UPSCALER"; fi
ENVV+=("T1422_LOAD_KEYS=$KEYS")
[ $MODE = build ] && ENVV+=(T1452_BUILD=1)
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1452_${JOB//-/_}.py
PY="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider"

if [ $MODE = collect ]; then
  mkdir -p $T/tmp/collect && cd $T/tmp/collect || exit 3
  cp $T/bin/drive1452.py $DRV
  env -i "${ENVV[@]}" TT_VISIBLE_DEVICES= T1422_ROOT=$T/tmp/collect T1422_DEADLINE=0 taskset -c 0,3,32,35 nice -n 10 \
    timeout -k 10 240 $PY -q --collect-only "$DRV" -k test_t1422 > $J/collect.log 2>&1
  rc=$?; rm -f $DRV
  tail -c 600 $J/collect.log; say "collect rc $rc"; exit $rc
fi

H=$(holders)
if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8; exit 4; fi
say "$MODE job $JOB: budget $BUDGET s, plan $PLAN, upscaler $([ -e $T/DONE-upscaler ] && echo yes || echo 'not yet'), chips $(ls /dev/tenstorrent | wc -l)"
cp $T/bin/drive1452.py $DRV
cd $O || exit 3
rm -f $R/stopped $R/done $R/build-stopped $R/build-loaded
# an earlier job's clip error would count as "nothing missing" in the driver: it moves to that job's folder
for f in $R/*.error; do [ -e "$f" ] && mv "$f" "$J/$(basename "$f").before"; done
left=$((START + BUDGET - $(date +%s)))
# the driver stops by itself 60 s before the end; TERM 35 s before it, KILL 10 s before it
env -i "${ENVV[@]}" T1422_ROOT=$R T1422_DEADLINE=$((START + BUDGET - 60)) taskset -c 16-31,48-63 \
  timeout -s TERM -k 25 $((left - 35)) $PY -sv --timeout=$((left - 12)) "$DRV" -k test_t1422 > $J/run.log 2>&1 &
CPID=$!
trap 'kill -TERM $CPID 2> /dev/null' TERM HUP INT
prc=0
while kill -0 $CPID 2> /dev/null; do wait $CPID; prc=$?; done
trap - TERM HUP INT
rm -f $DRV
cat $J/run.log >> $R/run.log
passed=$(grep -acE '^=+ 1 passed' $J/run.log)
grep -a '"kind"' $R/setup.jsonl 2> /dev/null | grep -a "\"job\": \"$JOB\"" | cut -c1-330 | tail -n 12
say "pytest rc $prc, passed $passed, $(($(date +%s) - START)) s; dit cache $(du -sh $T/cache/dit 2> /dev/null | cut -f1), jit cache $(du -sh $T/cache/jit 2> /dev/null | cut -f1), folder $(du -sh $T 2> /dev/null | cut -f1), /mnt/raid free $(df -h --output=avail /mnt/raid | tail -n 1 | tr -d ' ')"
say "box after: chips $(ls /dev/tenstorrent | wc -l), still open: $(holders | wc -l), load $(cut -d' ' -f1-3 /proc/loadavg)"
# a clip that raised is a failure of the job, whatever else it built (job b1 read "DONE build" over one)
ERRF=$(ls $R/*.error 2> /dev/null | head -n 1)
if [ -n "$ERRF" ]; then say "FAILED clip (rc $prc): $(head -c 420 "$ERRF")"; grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/run.log | head -n 3 | cut -c1-260; exit 6; fi
if [ $MODE = clip ] && [ $prc = 0 ] && [ "$passed" = 1 ] && [ -e $R/done ] && [ -e $R/srv-$PLAN.json ]; then say "DONE clip"; exit 0; fi
if [ $MODE = build ] && [ "$passed" = 1 ] && [ -e $R/build-loaded ] && { [ -e $R/done ] || [ ! -e $T/DONE-upscaler ]; }; then
  say "DONE build: $(cat $R/build-loaded)"; exit 0
fi
if [ -e $R/build-stopped ]; then say "STOPPED on time, tensors kept: $(cut -c1-260 $R/build-stopped)"; exit 7; fi
if [ "$passed" = 1 ] || [ -e $R/stopped ]; then say "STOPPED on time: $(head -c 200 $R/stopped 2> /dev/null)"; exit 7; fi
case $prc in 124|130|137|143) say "STOPPED by the time limit (rc $prc)"; grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW' $J/run.log | head -n 3 | cut -c1-220; tail -n 6 $J/run.log | cut -c1-220; exit 7 ;; esac
say "FAILED (rc $prc); first error line and the log's end:"
grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/run.log | head -n 3 | cut -c1-260
tail -n 20 $J/run.log | cut -c1-220
exit 6
