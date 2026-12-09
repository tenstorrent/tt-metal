#!/bin/bash
# FastH3 task 1526, ON yyz2-d35u08: one arm of chain1526.sh's first six jobs, moved from blx04 to the Beanfield box.
# It is t1526/run1526.sh's recipe (the same load switches, plan, driver drive_flash1526.py and cases1526.json) with
# the lane's conventions of t1486/port1486.sh (task 1467's lane: job1467.sh own gives T1467_T, T1467_JOB,
# T1467_JOBDIR, T1467_DEADLINE). Staged by t1526/stage1526d.sh as tasks/t1526/arm1526d.sh; the lane runs it through
# a wrapper without arguments (tasks/t1526/d-<arm>.sh).
#   arm1526d.sh <off-mo|on-mo|off-sc1|on-sc1|ld-mo|ld-sc1>          inside a broker job (job1467.sh own)
#   arm1526d.sh <arm> check                                         no device, host CPU, seconds: plain ssh
# Arms (run1526.sh's labels; every arm has the served keys MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
# MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 and MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1):
#   on-*   flashon-*   the served keys alone (ON: the 15 s text request pads to 109568)
#   off-*  flashoff-*  and MINIMAX_H3_AGMM_TABLE_FLOOR=0 (OFF: 111616)
#   ld-*   flashld-*   and MINIMAX_H3_AGMM_TABLE_FLOOR=0 T1488_LADDER=110592 (DENSE2: 110592)
# Plans: mo wmos-n362-f6-t-s44 + s44, s42, s43; sc1 wsc1s-n362-f6-t-s43 + s43, s44, s45 (the first clip is the
# untimed warm call). Text alone: no start picture is read.
# Tree: tree-4c8f8bd1563f (the head's Python side) over the box's built tt-metal-74d30a3909cd, as the lane laid
# tree-ddc859a8060c. Results: $T/out/t1526/<label>/ in blx04's layout (<label>-<clip>.json/.mp4/.rows.npy, frames/,
# noise/, setup.jsonl, results.jsonl, progress.jsonl, times.json, done or stopped, run.log, run.last.log, load.txt)
# plus telem.<job>.jsonl (the chips' read-only telemetry, t1486/telem1500.py, through the pytest plugin
# telem1526d.py; a file tasks/t1526/NO_TELEM turns it off).
# Exit 0 all timed clips exist; 7 stopped on time (send it again: clips that exist are skipped, the warm call is
# made again); 3 something is missing (no device opened); 6 failed; 129..159 the command died by a signal (the
# lane's rule: that code goes on as it is). It calls no reset and ends by itself before the job's limit.
set -uo pipefail
ARM=${1:-}; MODE=${2:-}
SHA=4c8f8bd1563f43a701639882bf735feb6bad7819; BUILD=74d30a3909cd40dedd637b3e458001c13a5e30f0
MO=wmos-n362-f6-t-s44,mos-n362-f6-t-s44,mos-n362-f6-t-s42,mos-n362-f6-t-s43
SC=wsc1s-n362-f6-t-s43,sc1s-n362-f6-t-s43,sc1s-n362-f6-t-s44,sc1s-n362-f6-t-s45
case $ARM in
  off-mo) LABEL=flashoff-mo; PLAN=$MO; SCENE=mo ;;
  on-mo) LABEL=flashon-mo; PLAN=$MO; SCENE=mo ;;
  off-sc1) LABEL=flashoff-sc1; PLAN=$SC; SCENE=sc1 ;;
  on-sc1) LABEL=flashon-sc1; PLAN=$SC; SCENE=sc1 ;;
  ld-mo) LABEL=flashld-mo; PLAN=$MO; SCENE=mo ;;
  ld-sc1) LABEL=flashld-sc1; PLAN=$SC; SCENE=sc1 ;;
  *) echo "T1205_INPUT arm off-mo, on-mo, off-sc1, on-sc1, ld-mo or ld-sc1, not '$ARM'"; exit 3 ;;
esac
case $MODE in '' | check) ;; *) echo "T1205_INPUT second argument: check or nothing, not '$MODE'"; exit 3 ;; esac
# the arm's load switches: run1526.sh's case, word for word
case $LABEL in
  flashon*) ARMENV=(MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0) ;;
  flashoff*) ARMENV=(MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_TABLE_FLOOR=0) ;;
  flashld*) ARMENV=(MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_AGMM_TABLE_FLOOR=0 T1488_LADDER=110592) ;;
esac
PASSES=flash
if [ "$MODE" = check ]; then
  T=${T1467_T:-/mnt/raid/smarton/fasth3-dev1452}; JOB=check; J=; DL=0
else
  T=${T1467_T:?}; JOB=${T1467_JOB:?}; J=${T1467_JOBDIR:?}; DL=${T1467_DEADLINE:?}
fi
B=$T/tt-metal-${BUILD:0:12}; W=$T/tree-${SHA:0:12}; K=$T/tasks/t1526; O=$T/out; ROOT=$O/t1526/$LABEL
E=$T/cache/dit/minimax-h3; F=$T/models/flash/fl2va_bf16
say() { echo "arm1526d $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: a SIGTERM to this body is seen without delay
for f in DONE-venv DONE-check DONE-parts DONE-flash-fl2va_bf16 venv/bin/python tree-${SHA:0:12}/COMMIT \
  tree-${SHA:0:12}/pytest.ini tasks/t1526/drive_flash1526.py tasks/t1526/cases1526.json tasks/t1526/head.sha256 \
  in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json models/minimax-h3/text_encoder \
  tt-metal-${BUILD:0:12}/ttnn/ttnn/_ttnn.so tt-metal-${BUILD:0:12}/build_Release/lib/_ttnncpp.so \
  models/flash/fl2va_bf16/config.json models/flash/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json; do
  [ -e $T/$f ] || { echo "T1205_INPUT missing $T/$f"; exit 3; }
done
[ "$(cat $W/COMMIT)" = $SHA ] || { echo "T1205_INPUT $W holds $(head -c 40 $W/COMMIT), not $SHA"; exit 3; }
# the files that differ between the build's tree and the head are the head's (17 small files: milliseconds)
(cd $W && sha256sum -c --quiet $K/head.sha256 > /dev/null 2>&1) || { echo "T1205_INPUT files of $W differ from the head's (tasks/t1526/head.sha256)"; exit 3; }
grep -q '^# READY1205' $K/drive_flash1526.py || { echo "T1205_INPUT the driver $K/drive_flash1526.py is not ready"; exit 3; }
grep -q "\"$SCENE\"" $K/cases1526.json || { echo "T1205_INPUT $K/cases1526.json has no scene $SCENE"; exit 3; }
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
LEAF=$E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
# The weight leaves a text clip of Flash loads. The driver refuses to convert a transformer or a text encoder that
# has no leaf (drive_flash1526.py has no T1467_BUILD), so these two are checked here, before a device is opened.
for f in $LEAF $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP; do
  [ -e $f ] || { echo "T1205_INPUT missing $f"; exit 3; }
done
[ -z "$(find $T/cache/dit -maxdepth 4 -xtype l 2> /dev/null | head -1)" ] || { echo "T1205_INPUT broken link under $T/cache/dit"; exit 3; }
TEL=()
if [ -s $K/telem1500.py ] && [ -s $K/telem1526d.py ] && [ ! -e $K/NO_TELEM ]; then
  TEL=(T1500_TELEM=$K/telem1500.py T1500_TELEM_OUT=$ROOT/telem.$JOB.jsonl)
fi
# The process's whole environment (env -i): the lane's of port1486.sh, with run1526.sh's keys.
ENVV=(PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools:$K PYTHONDONTWRITEBYTECODE=1
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash "${ARMENV[@]}"
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$K/cases1526.json T1205_FRAME=$T/in/frames/ex4-first.png
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_FIRST=flash T1205_SHA=$SHA
  T1205_DEADLINE=$DL T1205_JOB=$JOB)
SW="$(printf '%s\n' "${ENVV[@]}" | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|PROMPT|DYNAMIC)|H3_VAE_DECODER|LTX_TRACED|T1488_VSA|T1488_LADDER)' | sort | tr '\n' ' ')"
if [ "$MODE" = check ]; then
  # The picture decoder's leaf ends in a hash of its checkpoint file's real path, size and mtime (utils/cache.py),
  # so its name is each machine's own: c42e2d98bd5de on blx04 (run1526.sh), cff8c78d064f0 on this box.
  more=
  ls -d $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_* > /dev/null 2>&1 || more="$more; no leaf vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_* yet (the first job converts it)"
  [ -e $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 ] || more="$more; no leaf audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 yet (the first job converts it)"
  echo "T1205 check ok: $LABEL on $SHA, build $BUILD, plan $PLAN, passes $PASSES, flash leaf $DIG, load switches $SW$more"
  exit 0
fi
mkdir -p $ROOT $O/home $T/tmp/job $T/cache/jit || exit 3
load() { echo "T1205 load $1: $(uptime | sed 's/^ *//')"; echo "$JOB $1 $(date +%s) $(cut -d' ' -f1-3 /proc/loadavg)" >> $ROOT/load.txt; }
load start
left=$((DL - $(date +%s)))
printf '%s=%s\n' LABEL "$LABEL" SHA "$SHA" left "$left" job "$JOB" cache "$T/cache/dit" plan "$PLAN" passes "$PASSES" load_switches "$SW"
[ $left -ge 110 ] || { say "$LABEL: only $left s left before the flash pass: nothing started, resumable"; load end; exit 7; }
PLUG=
if [ ${#TEL[@]} -gt 0 ]; then
  if env -i PATH=$T/venv/bin:/usr/bin:/bin PYTHONPATH=$K PYTHONDONTWRITEBYTECODE=1 $T/venv/bin/python -c 'import telem1526d' 2> /dev/null; then
    PLUG="-p telem1526d"
  else
    say "telemetry off: the plugin telem1526d does not import"; TEL=()
  fi
else
  say "telemetry off (no telem1500.py or telem1526d.py, or tasks/t1526/NO_TELEM is there)"
fi
LB=$(echo "$LABEL" | tr - _)
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LB}_${JOB//-/_}.py
cp $K/drive_flash1526.py $DRV || exit 3
cd $ROOT || exit 3
rm -f $ROOT/stopped $ROOT/done
echo "T1205 pass flash: plan $PLAN, $left s left"
# Stop path (t1658, commit 610bb9728a6a): a stop goes to the driver as its stop file, SIGTERM follows 4 s later, a
# stack dump (SIGUSR1) at 8 s; this script never sends SIGKILL and waits for the driver's own device close. A TERM
# of the job's own timer reaches python as well: outside the test body the driver only records it.
STOPF=$J/stop; rm -f $STOPF
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
env -i "${ENVV[@]}" T1205_STOP_FILE=$STOPF ${TEL[@]+"${TEL[@]}"} \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider $PLUG --timeout=$((left + 45)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!
# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
# after 4 s, a stack dump (SIGUSR1) after 8 s. This body never sends SIGKILL: the driver closes the device itself
# and this body waits for that close, however long it takes (nobody may reset this box for us).
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ $now -ge $((DL + 25)) ]; then WHY="STOPPED 25 s past the driver's deadline"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
    [ $((i % 240)) = 0 ] && say "running, $((DL - now)) s to the deadline"
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
rm -f $DRV
cp $J/flash.log $ROOT/run.last.log
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1205 stopped before the device open' $J/flash.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/flash.log); fi
bad=$(grep -acE '^=+ .*(failed|error|skipped)' $J/flash.log)
grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1500 ' $J/flash.log | tail -n 14 | cut -c1-240
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
load end
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ "$bad" = 0 ] && [ -e $ROOT/done ]; then
  say "DONE $LABEL: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"
  echo "T1205 $LABEL: ok"
  exit 0
fi
if [ $rc -ge 129 ] && [ $rc -le 159 ]; then
  say "FAILED: the command died by signal $((rc - 128))"; errs; tail -n 20 $J/flash.log | cut -c1-300
  exit $rc
fi
if [ $rc = 0 ] && { { [ "$passed" -ge 1 ] && [ "$bad" = 0 ]; } || [ "$skipped" -ge 1 ]; }; then
  say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"
  echo "T1205 $LABEL: the test passed but the flash plan is not all kept: resumable"
  exit 7
fi
echo "T1205_PYTEST_FAIL $LABEL pass flash rc=$rc"
say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
exit 6
