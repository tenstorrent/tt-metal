#!/bin/bash
# Task 1486, the port arm on yyz2-d35u08: one 10 s cell of our port as served, 1 warm call + 3 timed calls (seeds 44,
# 42, 43), 6 forwards. tt-project/t1467/flashtask1467.sh with a mode argument, its own results folder, the read-only
# chip telemetry (telem1500.py) and the host load at start and end. Run by the lane's job script (job1467.sh own)
# through a wrapper without arguments: pt.sh (text alone), pa.sh (first picture), pe.sh (first + last picture).
#   port1486.sh <t|a|e>
# Mode t renders the scene `mo` (the tracking shot), a and e the scene `ex4`: the driver's plan check refuses a text
# clip of `ex4` and a picture clip of `mo`.
# Results: $T/out/t1486/port/q86<mode>/ (q86<mode>-<clip>.json per timed call, setup.jsonl, results.jsonl,
# progress.jsonl, times.json, telem.<job>.jsonl, uptime.jsonl, run.log).
# Exit 0 done (all three timed clips exist), 7 stopped on time (send it again: clips that exist are skipped, the warm
# call is made again), 3 something is missing (no device opened), else failed.
# t1666 guard: this body still has the old trap (`trap true TERM HUP INT`), not the stop path of commit 610bb9728a6a,
# so a stopped job may leave the device open. It is not ported: port it by tt-project/t1658/PORT-STOPPATH.md (the
# port removes this guard) before a job runs it or a new chain copies it.
echo "$(basename "$0"): refused, this body still has the old trap (no stop path): port it by tt-project/t1658/PORT-STOPPATH.md"; exit 3
set -uo pipefail
T=${T1467_T:?}; JOB=${T1467_JOB:?}; J=${T1467_JOBDIR:?}; DL=${T1467_DEADLINE:?}
MODE=${1:-}
case $MODE in t) SCENE=mo ;; a | e) SCENE=ex4 ;; *) echo "port1486: mode t, a or e, not '$MODE'"; exit 3 ;; esac
LABEL=q86$MODE; C=${SCENE}s-n243-f6-$MODE; PLAN=w$C-s44,$C-s44,$C-s42,$C-s43
B=$T/tt-metal-74d30a3909cd; W=$T/tree-ddc859a8060c; O=$T/out; ROOT=$O/t1486/port/$LABEL; K=$T/tasks/t1486
say() { echo "port1486 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
for f in DONE-venv DONE-check DONE-parts DONE-port-ddc859a8060c DONE-flash-fl2va_bf16 tree-ddc859a8060c/COMMIT tasks/t1486/drive_flash1486.py \
  tasks/t1486/telem1500.py in/cases.json in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json; do
  [ -e $T/$f ] || { say "missing: $f"; exit 3; }
done
grep -q '# READY1205' $K/drive_flash1486.py || { say "the driver copy is not whole"; exit 3; }
grep -q '"'$SCENE'"' $T/in/cases.json || { say "in/cases.json has no scene $SCENE"; exit 3; }
mkdir -p $ROOT $O/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
load() { printf '{"job": "%s", "label": "%s", "at": "%s", "t": %s, "loadavg": "%s", "rc": "%s"}\n' "$JOB" "$LABEL" "$1" "$(date +%s)" "$(cat /proc/loadavg)" "${2:-}" >> $ROOT/uptime.jsonl; }
load start
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_${JOB//-/_}.py
cp $K/drive_flash1486.py $DRV || exit 3
cd $O || exit 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
[ $left -ge 60 ] || { say "only $left s left: nothing started"; rm -f $DRV; load end 7; exit 7; }
# a TERM of the job's own timer reaches python as well: it stops by itself and this script reports how it ended
trap 'true' TERM HUP INT
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1467_BUILD=1 T1500_TELEM=$K/telem1500.py T1500_TELEM_OUT=$ROOT/telem.$JOB.jsonl \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 45)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!
rc=0
while kill -0 $PID 2> /dev/null; do wait $PID; rc=$?; done
rm -f $DRV
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
grep -aE 'T1205 load|T1205 stopped|T1467 |T1500 ' $J/flash.log | tail -n 14 | cut -c1-240
tail -n 40 $ROOT/setup.jsonl 2> /dev/null | grep -a "\"$JOB\"" | grep -aE 'leaf built|build stopped' | cut -c1-300
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then
  load end 0
  say "DONE port $LABEL: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"
  exit 0
fi
if [ $rc -ge 129 ] && [ $rc -le 159 ]; then
  load end $rc
  say "FAILED: the command died by signal $((rc - 128))"; errs; tail -n 20 $J/flash.log | cut -c1-300
  exit $rc
fi
if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
  load end 7
  say "STOPPED on time, send it again: $(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"
  exit 7
fi
load end 6
say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
exit 6
