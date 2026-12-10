#!/bin/bash
# Task 1486, the profiled port cell on yyz2-d35u08 (pp.sh runs this; no arguments): the box version of the `pr*`
# labels of tt-project/t1491/run1491.sh. ONE 10 s first + last Flash clip (ex4s-n243-f6-e-s44, 6 forwards, the first
# clip of its process, no warm clip) under the streaming profiler, with the switches of the profiled blx04 cell (arm
# Dn: the served settings plus T1474_LADDER=fit512 and MINIMAX_H3_AGMM_TABLE_FLOOR=1). The clip ends when the audio
# section starts (right after forward 6): no decode, no mp4.
# Two jobs, the same script each time (exit 7 after the first = send it again):
#   pass warm  (no $ROOT/warm.txt yet) compiles the profiled kernels into their own cache $T/cache/jit_prof1486, with
#              4 MiB host FIFOs so the mesh close is short (about 4 s per MiB), keeps no CSV, writes warm.txt, exit 7;
#   pass prof  (warm.txt exists) 32 MiB FIFOs as on blx04: the close writes the ops CSV in about 130 s. Exit 0 with
#              $ROOT/ops.csv, $ROOT/prof.<job>.json (hook records and marks with op ids) and $ROOT/PROF.txt.
# One cold job cannot hold load + cold compile + a 130 s close inside 510 s for sure, and a cut close leaves no CSV
# (blx04 job 022). The driver cuts the clip at its next event when less than the close's time is left.
# Results: $T/out/t1486/prof/p86e/ (ops.csv, prof.<job>.json, PROF.txt, warm.txt, setup.jsonl, progress.jsonl,
# uptime.jsonl, run.log). Exit 0 done, 7 send it again, 3 something is missing (no device opened), else failed.
# t1666 guard: this body still has the old trap (`trap true TERM HUP INT`), not the stop path of commit 610bb9728a6a,
# so a stopped job may leave the device open. It is not ported: port it by tt-project/t1658/PORT-STOPPATH.md (the
# port removes this guard) before a job runs it or a new chain copies it.
echo "$(basename "$0"): refused, this body still has the old trap (no stop path): port it by tt-project/t1658/PORT-STOPPATH.md"; exit 3
set -uo pipefail
T=${T1467_T:?}; JOB=${T1467_JOB:?}; J=${T1467_JOBDIR:?}; DL=${T1467_DEADLINE:?}
LABEL=p86e; PLAN=ex4s-n243-f6-e-s44
B=$T/tt-metal-74d30a3909cd; W=$T/tree-ddc859a8060c; O=$T/out; ROOT=$O/t1486/prof/$LABEL; K=$T/tasks/t1486
JIT=$T/cache/jit_prof1486
say() { echo "prof1486 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
for f in DONE-venv DONE-check DONE-parts DONE-port-ddc859a8060c DONE-flash-fl2va_bf16 tree-ddc859a8060c/COMMIT tasks/t1486/drive_flash1486p.py \
  tasks/t1486/prof1486.py in/cases.json in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json; do
  [ -e $T/$f ] || { say "missing: $f"; exit 3; }
done
grep -q '# READY1205' $K/drive_flash1486p.py || { say "the driver copy is not whole"; exit 3; }
mkdir -p $ROOT $O/home $T/tmp/job $JIT $T/cache/dit || exit 3
if [ -s $ROOT/ops.csv ] && [ -e $ROOT/PROF.txt ]; then say "DONE before: $(head -c 300 $ROOT/PROF.txt | tr '\n' ' ')"; exit 0; fi
# the kept profile only over kernels that are compiled: warm.txt counts with a filled cache folder alone
[ -n "$(ls -A $JIT 2> /dev/null | head -n 1)" ] || rm -f $ROOT/warm.txt
if [ -e $ROOT/warm.txt ]; then PASS=prof; FIFO=32; CSV=$ROOT/ops.$JOB.part; else PASS=warm; FIFO=4; CSV=$ROOT/ops.warm.$JOB.part; fi
CLOSE=$((FIFO * 4 + 25)); NEED=$((CLOSE + 90))
load() { printf '{"job": "%s", "label": "%s", "pass": "%s", "at": "%s", "t": %s, "loadavg": "%s", "rc": "%s"}\n' "$JOB" "$LABEL" "$PASS" "$1" "$(date +%s)" "$(cat /proc/loadavg)" "${2:-}" >> $ROOT/uptime.jsonl; }
load start
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_${JOB//-/_}.py
cp $K/drive_flash1486p.py $DRV || exit 3
cd $O || exit 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
[ $left -ge $((NEED + 60)) ] || { say "only $left s left: nothing started"; rm -f $DRV; load end 7; exit 7; }
say "pass $PASS: FIFO $FIFO MiB, close about $CLOSE s, $left s to the deadline"
# a TERM of the job's own timer reaches python as well: it stops by itself and this script reports how it ended
trap 'true' TERM HUP INT
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1474_LADDER=fit512 MINIMAX_H3_AGMM_TABLE_FLOOR=1 \
  TT_METAL_STREAMING_PROFILER=1 TT_METAL_STREAMING_PROFILER_OPS_CSV=$CSV TT_METAL_STREAMING_PROFILER_FIFO_MB=$FIFO \
  T1491_PROF=$K/prof1486.py T1491_PROF_STOP=audio T1491_PROF_NEED=$NEED T1486_PROF_PASS=$PASS T1486_PROF_CLOSE=$CLOSE \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1467_BUILD=1 \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 45)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!
# the mesh close is silent while it writes the CSV: one line every 30 s until python is gone
(while sleep 30 && kill -0 $PID 2> /dev/null; do
  echo "prof1486 watch $(date +%T): ops csv $(stat -c %s $CSV 2> /dev/null || echo 0) bytes, $((DL - $(date +%s))) s to the deadline"
done) &
HB=$!
rc=0
while kill -0 $PID 2> /dev/null; do wait $PID; rc=$?; done
pkill -P $HB 2> /dev/null; kill $HB 2> /dev/null; wait $HB 2> /dev/null
rm -f $DRV
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
grep -aE 'T1205 load|T1205 stopped|T1467 |T1486 prof' $J/flash.log | tail -n 8 | cut -c1-240
grep -aiE 'missed|capture:|dropped' $J/flash.log | tail -n 4 | cut -c1-240
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ] && [ $PASS = prof ]; then
  if [ -s $CSV ] && [ -s $ROOT/prof.$JOB.json ]; then
    mv -f $CSV $ROOT/ops.csv
    echo "job=$JOB label=$LABEL clip=$LABEL-$PLAN ops=ops.csv rows=$(wc -l < $ROOT/ops.csv) bytes=$(stat -c %s $ROOT/ops.csv) prof=prof.$JOB.json fifo_mb=$FIFO at=$(date +%s)" > $ROOT/PROF.txt
    load end 0
    say "DONE profile: $(cat $ROOT/PROF.txt)"
    exit 0
  fi
  load end 6
  say "FAILED: the clip was profiled but the ops CSV or prof.$JOB.json is empty ($(stat -c %s $CSV 2> /dev/null || echo no) bytes of CSV)"; errs
  tail -n 20 $J/flash.log | cut -c1-300
  exit 6
fi
# the warm pass keeps no CSV and a cut profile pass has no whole last forward; a profile pass that ended badly after
# its clip keeps what the close wrote as ops.<job>.part, for a look on the box
if [ $PASS = prof ] && [ -e $ROOT/done ]; then say "kept: $CSV ($(stat -c %s $CSV 2> /dev/null || echo no) bytes)"; else rm -f $CSV; fi
if [ $rc -ge 129 ] && [ $rc -le 159 ]; then
  load end $rc
  say "FAILED: the command died by signal $((rc - 128))"; errs; tail -n 20 $J/flash.log | cut -c1-300
  exit $rc
fi
if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
  load end 7
  say "STOPPED (pass $PASS), send it again: $(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ') $(head -c 200 $ROOT/warm.txt 2> /dev/null | tr '\n' ' ')"
  exit 7
fi
load end 6
say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
exit 6
