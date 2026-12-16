#!/bin/bash
# Task 1946, box side on yyz2-c21u08 (a broker box): one device job of the voice-match renders (voice B, ref2va, ErosMax
# fast v1t) on tree c43101b15110 + build 91b739f8f40b. It runs only as the command of the broker kit's job.sh
# (templates/broker-box: tt-buddy's broker, -t 600, preemptable, body 570 s at most), never by hand and never direct:
#   job1946c.sh <label> run   <arms joined by +>    arms of drive1946.py: 6f-af+6f-al+1p-af+1p-al (v-start, v-text, vs too)
#   job1946c.sh <label> build -                     the leaf build: the resumable writer of task 1588 (drive1946b.py)
#   job1946c.sh <label> check <arms or ->           no device: prints every file the body needs that is missing (0 none, 3 some)
# The body of tt-project/t1946/run1946.sh (blx04): the same env block (t1946/env/c21.env), voice B, the woman scene, seeds 42-44.
# Outputs: t1946/out/<label>/voice (run), t1946/out/build (build). The stop path is task 1936's job1936c.sh: a stop goes to the
# driver as its stop file (SIGTERM after 4 s and SIGUSR1 after 8 s only while the driver catches them; never SIGKILL, no
# timeout(1) around the driver; the driver closes the chips itself and this body waits for that).
# Ends 0 when done, 7 when stopped on time (the next tag goes on), 75 when nothing was opened, 6 on a failure.
# No reset, no chip write, no sudo; only this job's own child pid is ever signalled. File RESULT in jobs/<tag>.
# Cold kernel cache: the first clip of a new build compiles about 240 s (task 1936's cold clip), so with a kernel cache under
# 300 MB the driver's guard for its first clip is 270 s (T1946_FIRST_S) instead of 60 s.
set -uo pipefail
LABEL=${1:?label}; MODE=${2:?run, build or check}; ARMS=${3:--}
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1946; BK=91b739f8f40b; TREE=c43101b15110
# label prefix picks the tree: s- = served tree 54bc1bd94258 (build a29b7b89691c), o- = the 12-13 tree a03c58046a92 (build 7521c0d87053)
case $LABEL in s-*) BK=a29b7b89691c; TREE=54bc1bd94258 ;; o-*) BK=7521c0d87053; TREE=a03c58046a92 ;; esac
B=$T/build-$BK; W=$T/tree-$TREE; IN=$Q/in; JOB=${BROKER_JOB_TAG:-run}; JIT=$Q/cache/jit-$BK
MORE=c21.env; SCENE=$IN/scene
LEAF=$T/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
START=$(date +%s)
say() { echo "job1946c $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)?
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 75 ;; esac
case $MODE in run|build|check) ;; *) echo "mode: run, build or check"; exit 75 ;; esac
case $ARMS in ''|*[!a-z0-9+-]*) echo "arms: tokens of a-z, 0-9 and -, joined by +"; exit 75 ;; esac
LIST=${ARMS//+/,}
# the files the body needs (a missing one: nothing is opened)
needs() {
  local f
  for f in $Q/env/$MORE $Q/job/drive1946c.py $Q/job/drive1946b.py $W/COMMIT $W/pytest.ini $W/conftest.py $B/build_Release/lib \
    $T/models-t1946/minimax-h3/model_index.json $T/models-t1946/minimax-h3/transformer_ref/config.json $T/models/upscaler/upscaler.safetensors \
    $IN/v1t.safetensors $IN/voiceB-ref.wav $T/cache/dit/minimax-h3/text_encoder $T/venv/bin/python $Q/job.env; do echo "$f"; done
  case ",$LIST," in *,6f-*|*,1p-*) echo $SCENE/first.jpg; echo $SCENE/last.jpg; echo $SCENE/prompt.txt ;; esac
  case ",$LIST," in *,v-start,*|*,v-text,*|*,vs,*) echo $IN/home.png; echo $IN/prompt.txt ;; esac
}
# build-91b739f8f40b starts as a hard-linked copy of build-a29b7b89691c (stage-build-c21.sh); rsync replaces each changed file, so a
# library still linked twice is not the new build yet
stale() { local f; for f in _ttnncpp.so _ttnn.so; do [ "$(stat -c %h $B/build_Release/lib/$f 2> /dev/null)" = 1 ] || echo "$B/build_Release/lib/$f is still the hard link of the old build"; done; }
if [ "$MODE" = check ]; then
  miss=0
  while IFS= read -r f; do echo "missing: $f"; miss=1; done < <(stale)
  while IFS= read -r f; do [ -e "$f" ] || { echo "missing: $f"; miss=1; }; done < <(needs)
  [ -e $LEAF/cache_dict.json ] && echo "leaf: whole ($(du -sm $LEAF | cut -f1) MB)" || echo "leaf: not built ($(du -sm $LEAF.t1588-staging 2> /dev/null | cut -f1) MB in staging)"
  echo "kernel cache: $(du -sm $JIT 2> /dev/null | cut -f1) MB; chips: $(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]') of 32; free disk: $(df -m --output=avail $T | tail -n 1) MB"
  [ "$miss" = 0 ] && { echo "check: all files there"; exit 0; } || { echo "check: files missing"; exit 3; }
fi
[ "$(hostname -s)" = bh-glx-803-c21u08 ] || { echo "job1946c: this is $(hostname -s), not yyz2-c21u08"; exit 75; }
case $JOB in ''|*[!A-Za-z0-9_.-]*) echo "job tag: letters, digits, _ . and - only"; exit 75 ;; esac
J=$Q/jobs/$JOB
if [ $MODE = run ]; then ROOT=$Q/out/$LABEL/voice; else ROOT=$Q/out/build; fi
mkdir -p $J $ROOT $Q/home $Q/tmp $Q/cwd $JIT $T/cache/dit || exit 75
end() { echo "$1" > $J/RESULT; say "RESULT $1"; exit "$2"; }
# where a masking variable hides the chips, this is not a broker job: nothing is opened (it is never unset here)
if [ "${TT_VISIBLE_DEVICES+set}" = set ] && [ -z "${TT_VISIBLE_DEVICES}" ]; then say "the chips are masked: not a broker job; nothing opened"; end "FAILED chips masked, not a broker job" 75; fi
while IFS= read -r f; do [ -e "$f" ] || { say "missing: $f; nothing opened"; end "FAILED missing $f" 75; }; done < <(needs)
while IFS= read -r f; do say "$f; nothing opened"; end "FAILED $f" 75; done < <(stale)
[ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ] || { say "$Q/cwd holds a tree"; end "FAILED cwd holds a tree" 75; }
grep -q '_t1946_first_guard' $Q/job/drive1946c.py && grep -q 'T1946_BUILD_DRIVER' $Q/job/drive1946b.py || { say "a driver is not the patched copy; nothing opened"; end "FAILED driver" 75; }
if [ $MODE = run ]; then
  [ -e $LEAF/cache_dict.json ] || { say "the leaf is not built ($LEAF); build first, nothing opened"; end "FAILED leaf not built" 75; }
  [ "$LIST" != - ] || { say "no arms"; end "FAILED no arms" 75; }
  alldone=1
  for a in ${LIST//,/ }; do for s in 42 43 44; do [ -e $ROOT/done-$a-s$s.json ] || alldone=0; done; done
  [ $alldone = 1 ] && { say "every clip of $LIST is saved already; nothing opened"; end "DONE $LABEL $LIST" 0; }
else
  [ ! -e $LEAF/cache_dict.json ] || { say "the leaf is whole already; nothing opened"; end "DONE leaf is whole" 0; }
fi
EXTRA=()
while IFS= read -r l; do case $l in [A-Z]*=*) EXTRA+=("$l") ;; esac; done < $Q/env/$MORE
exec 9> $Q/job.lock
flock -n 9 || { say "another job of this task holds $Q/job.lock; nothing opened"; end "STOPPED another job of the task runs" 75; }
PID=; WHY=; SENT=0; TERMSENT=; DUMPED=
STOPF=$ROOT/stop; rm -f $STOPF
stop() { [ -n "$WHY" ] && return 0; WHY=$1; SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY"; return 0; }
trap 'stop "signal from the broker or the kit"' TERM HUP INT
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; end "FAILED $N of 32 chips" 75; }
DL=$((${BROKER_JOB_DEADLINE:-$((START + 540))} - 30))
left=$((DL - $(date +%s)))
[ $left -ge 200 ] || { say "only $left s to the deadline; nothing opened"; end "STOPPED too little time" 75; }
FIRST=60; [ "$(du -sm $JIT 2> /dev/null | cut -f1)" -lt 300 ] && FIRST=270
WARM=; case ",$LIST," in *,vs,*) WARM="MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2 MINIMAX_H3_LOWRES_STEPS=3" ;; esac
if [ $MODE = run ]; then
  SRC=$Q/job/drive1946c.py; K=test_t1946; DRV=$Q/job/run_$JOB.py; EXTRA+=("T1946_SCENE=$SCENE" "T1946_FIRST_S=$FIRST")
else
  SRC=$Q/job/drive1946b.py; K=test_t1946b; DRV=$Q/job/runb_$JOB.py; EXTRA+=("T1588_BUILD=1"); WARM=
fi
cp $SRC $DRV || end "FAILED driver copy" 75
cd $Q/cwd || { rm -f $DRV; end "FAILED no cwd" 75; }
rm -f $ROOT/stopped $ROOT/done $ROOT/failed
say "start $JOB: label $LABEL, $MODE $LIST, $left s to the deadline, first-clip guard $FIRST s, tree $(cut -c1-12 $W/COMMIT), build $BK, load $(cut -d' ' -f1 /proc/loadavg), kernels $(du -sm $JIT 2> /dev/null | cut -f1) MB"
[ -z "$WHY" ] || { rm -f $DRV; end "STOPPED by $WHY before the start, nothing opened" 75; }
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$Q/tmp LANG=C.UTF-8 \
  ${TT_VISIBLE_DEVICES+TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES} \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models-t1946/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 H3_SOL_ATTN=0 \
  T1946_ROOT=$ROOT T1946_ARMS=$LIST T1946_PROC=voice T1946_DEADLINE=$DL T1946_JOB=$JOB T1946_STOP_FILE=$STOPF T1946_IN=$IN \
  T1946_VOICE=$IN/voiceB-ref.wav T1946_SEEDS=42,43,44 MINIMAX_H3_WARMUP_SPLIT_VOICE="$WARM" "${EXTRA[@]}" \
  nice -n 5 $T/venv/bin/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k $K > $J/flash.log 2>&1 &
PID=$!   # env execs nice, nice execs python: $! is the driver itself
rc=0
while kill -0 $PID 2> /dev/null; do
  now=$(date +%s)
  # the job's own time limit, 25 s past the driver's deadline (the driver had started a clip it could not end in time)
  if [ -z "$WHY" ] && [ $now -ge $((DL + 25)) ]; then stop "the time limit of the job itself"; fi
  if [ -n "$WHY" ] && [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -n "$WHY" ] && [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
  nap 0.25
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the chips itself"; fi
rm -f $DRV
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
grep -aE 'T1946 ROW|T1588 |T1946 build|T1946 FAILED' $J/flash.log | tail -n 14 | cut -c1-240
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
say "end $JOB after $(($(date +%s) - START)) s, rc $rc${WHY:+, stopped by: $WHY}, kernels $(du -sm $JIT 2> /dev/null | cut -f1) MB, clips: $(cd $ROOT && ls done-*.json 2> /dev/null | wc -l), records: $(cd $ROOT && ls built done stopped 2> /dev/null | tr '\n' ' ')"
if [ $MODE = build ]; then
  if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/built ] && [ -e $LEAF/cache_dict.json ]; then end "DONE leaf built" 0; fi
  if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/stopped ]; then end "STOPPED ${WHY:+by $WHY}$([ -n "$WHY" ] || echo "on time"), send it again: $(head -c 300 $ROOT/stopped | tr '\n' ' ')" 7; fi
elif [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then end "DONE $LABEL $LIST" 0
elif [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
  end "STOPPED ${WHY:+by $WHY}$([ -n "$WHY" ] || echo "on time"), send it again: $(grep -h -a stopped $ROOT/rows.jsonl 2> /dev/null | tail -n 1 | cut -c1-200)" 7
fi
say "FAILED rc $rc; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
if [ -n "$WHY" ] && ! grep -aqE 'Traceback|TT_FATAL|TT_THROW' $J/flash.log; then end "STOPPED by $WHY (rc $rc), send it again" 7; fi
end "FAILED rc $rc" 6
