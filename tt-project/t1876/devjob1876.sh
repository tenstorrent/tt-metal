#!/bin/bash
# t1876 device job, box side (yyz2-d30u08; a copy of tt-project/t1843/devjob1843.sh, adapted).
# Started by the box's device broker only (tt-device-mcp run-bg, -t 600, preemptable). One python process: LightX2V
# v1.3 as served (MiniMaxH3TurboPipeline, the v1.3 adapter, strength 1.0) on the hedgehog ex4 start-picture case
# (seed 44, 107 frames, 1344x768, 4 forwards), FORWARD 1 ONLY, with the hidden state read back after every one of
# the 50 transformer blocks (bin1876/drive1876.py). No forward 2, no decode.
#   devjob1876.sh [TAG]        (default dev-f1; the output folder is out/<TAG>)
# Keys passed on: T1876_OWN=1 (our own prompt rows and condition rows: nothing of the authors' fed but the noise),
# T1876_OWN_PROMPT=1 (our own text encoder's prompt rows; the condition rows still the authors'),
# T1876_FEED_PACKED=<folder under in/> (the fed arm: the authors' block-0 input), T1876_SLOTS, T1876_MID, T1876_REDO=1,
# T1876_MIN_FREE_GB, T1876_TRUE_EXIT=1.
# Folder Q=/mnt/raid/smarton/fasth3-t1876: bin1876 (the kit), in (prompt, picture, noise files, record.json),
# in/ref (the authors' forward00.pt and text-state.pt), out/<TAG> (written: blocks-f1, points.json, DONE-f1, job.log,
# job.rc, run logs, cwd, home). The lane /mnt/raid/smarton/fasth3-d30u08 is read (tree, build, venv, models) but for
# its tmp/job and cache folders, as task 1843's job used them.
# The whole body runs under `timeout -s TERM 570`. The driver starts no read 470 s after the start and then leaves
# the denoise loop at the end of the forward; a job that ends early is sent again and goes on from the files.
# No reset, no sudo, no lock of our own, and nothing here opens a device: only the python job does. The chips'
# clock is read from the driver's sysfs files (a read).
# True exit code in out/<TAG>/job.rc: 0 DONE-f1 is there. 7 stopped or out of time (send again). 75 box not free.
# 2 usage. 3 a file is missing. 4 chips. 6 failed. The broker sees 0 for 7 and 75 as well.
set -uo pipefail
Q=/mnt/raid/smarton/fasth3-t1876
if [ "${1:-}" != _body ]; then
  TAG=${1:-dev-f1}
  case $TAG in dev-*) ;; *) echo "devjob1876.sh [TAG] (TAG starts with dev-)"; exit 2 ;; esac
  O=$Q/out/$TAG
  mkdir -p $O/cwd $O/home; rm -f $O/job.rc
  timeout --foreground --preserve-status -s TERM -k 20 570 bash "$0" _body $TAG &
  P=$!; trap 'kill -TERM $P 2> /dev/null' TERM INT HUP
  while :; do wait $P; rc=$?; kill -0 $P 2> /dev/null || break; done
  wait $P 2> /dev/null; r2=$?; [ $r2 = 127 ] || rc=$r2
  echo $rc > $O/job.rc
  echo "devjob1876 exit $rc"
  [ "${T1876_TRUE_EXIT:-0}" = 1 ] && exit $rc
  case $rc in 2 | 3 | 4 | 7 | 75) exit 0 ;; 6) if [ -e $O/failed ]; then exit 0; fi ;; esac
  exit $rc
fi

TAG=${2:?tag}; O=$Q/out/$TAG
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08
DRV=$Q/bin1876/drive1876.py; PROMPT=$Q/in/prompt.txt; NOISE=$Q/in; REF=$Q/in/ref; PIC=$Q/in/ex4-first.png
A=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
exec > >(trap '' TERM INT HUP; exec tee -a $O/job.log) 2>&1
clock() { echo "chip clock MHz lowest highest: $(cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ')of $(ls /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | wc -l) chips; load1 $(cut -d' ' -f1 /proc/loadavg)"; }
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "devjob1876: not yyz2-d30u08"; exit 2; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
W=${T1876_TREE:-$T/tree-bd5ff4ccf50e}; B=${T1876_BUILD:-$T/build-a29b7b89691c}
NEED="$DRV $PROMPT $PIC $NOISE/noise-condition.pt $NOISE/noise-video.pt $NOISE/noise-audio.pt $A $W/COMMIT $W/pytest.ini"
NEED="$NEED $W/models/tt_dit $B/build_Release/lib $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae"
NEED="$NEED $T/models/minimax-h3/audio_vae $T/venv/bin/python"
[ -z "${T1876_FEED_PACKED:-}" ] || NEED="$NEED $Q/in/$T1876_FEED_PACKED/token_refiner.pt $Q/in/$T1876_FEED_PACKED/proj_in.pt $Q/in/$T1876_FEED_PACKED/audio_proj_in.pt"
for f in $NEED; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
SHA=$(cut -c1-12 $W/COMMIT); WANTSHA=${T1876_SHA:-bd5ff4ccf50e}
[ "$SHA" = "$WANTSHA" ] || { echo "devjob1876: the tree $W is at $SHA, not $WANTSHA"; exit 3; }
[ "$(stat -c %s $A)" = 1383677808 ] || { echo "devjob1876: the adapter $A is $(stat -c %s $A) bytes, not 1383677808"; exit 3; }
mkdir -p $O/cwd $O/home $T/tmp/job $T/cache/jit $T/cache/dit
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT HUP; trap ':' PIPE
echo "devjob1876 tag $TAG tree $W ($SHA) build $B ($(cat $B/BUILD-KEY $B/BUILD_KEY $B/build.key 2> /dev/null | head -c 40 | tr '\n' ' ')) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
echo "start: $(clock)"
if [ "${T1876_REDO:-0}" != 1 ] && [ -e $O/DONE-f1 ]; then echo "devjob1876: DONE-f1 already; nothing opened"; exit 0; fi
# about 26 GB a forward (50 blocks of 500 MB); with T1876_MID=all twice that
FREE=$(df -BG --output=avail $O 2> /dev/null | tail -n 1 | tr -dc 0-9)
PER=35; [ -z "${T1876_MID:-}" ] || PER=65
MINFREE=${T1876_MIN_FREE_GB:-$PER}
[ -z "$FREE" ] || [ "$FREE" -ge "$MINFREE" ] || { echo "devjob1876: $FREE GB free under $O, $MINFREE GB wanted (T1876_MIN_FREE_GB); nothing opened"; exit 3; }
echo "disk: ${FREE:-?} GB free, $MINFREE GB wanted"
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "devjob1876: TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"; echo "device mask from the broker: set"
else
  MASK=; echo "device mask from the broker: not set"
fi
# no lock of our own: the broker runs one job at a time
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0\n' '  ' < $d/cmdline | cut -c1-100)"; done; return 0; }
others() { holders | grep -v -E "tt-device|broker" | grep open; return 0; }
H=$(others); w=0
while [ -n "$H" ] && [ $w -lt 4 ] && [ $STOP = 0 ]; do sleep 15 & wait $!; w=$((w + 1)); H=$(others); done
[ -z "$H" ] || { echo "chips held by a process that is not the broker; nothing opened: $H" | head -n 4; exit 75; }
[ $STOP = 1 ] || rm -f $O/stop  # a stop file left by an earlier job
[ $STOP = 0 ] || { echo "devjob1876: stop asked before the start"; exit 7; }
DL=$((START + 470)); left=$((DL - $(date +%s)))
[ $left -ge 200 ] || { echo "devjob1876: $left s left, not started"; exit 7; }
# the authors' prompt rows and condition rows are fed when their files are staged (T1876_OWN=1: ours)
FEED=
if [ "${T1876_OWN:-0}" != 1 ]; then
  [ ! -e $REF/text-state.pt ] || [ "${T1876_OWN_PROMPT:-0}" = 1 ] || FEED="$FEED T1876_FEED_PROMPT=1 T1876_PROMPT_ROWS=$REF/text-state.pt"
  [ ! -e $REF/forward00.pt ] || FEED="$FEED T1876_FEED_COND=1"
fi
echo "feeds:${FEED:- none (our own prompt rows and condition rows)}${T1876_FEED_PACKED:+ T1876_FEED_PACKED_DIR=$Q/in/$T1876_FEED_PACKED}"
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1876"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
# python: TERM 70 s after the driver's deadline at the latest (530 s after the start), under the body's 570 s.
# The served LightX2V keys (tt-project/t1839/job1839.sh, arm served): H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0
# MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=6.0 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
# MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1. MINIMAX_H3_STEP_CACHE=0 is this job's own (no effect on forward 1).
(cd $O/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
  H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=6.0 MINIMAX_H3_STEP_CACHE=0 \
  T1876_OUT=$O T1876_MODE=f1 T1876_PROMPT_FILE=$PROMPT T1876_NOISE=$NOISE T1876_REF=$REF T1876_PICTURE=$PIC T1876_ADAPTER=$A \
  T1876_DEADLINE=$DL T1876_STOP_FILE=$O/stop T1876_SHA=$SHA T1876_BUILD=$(basename $B) $FEED \
  ${T1876_FEED_PACKED:+T1876_FEED_PACKED_DIR=$Q/in/$T1876_FEED_PACKED} \
  ${T1876_MID:+T1876_MID=$T1876_MID} ${T1876_SLOTS:+T1876_SLOTS=$T1876_SLOTS} ${T1876_REDO:+T1876_REDO=$T1876_REDO} \
  nice -n 5 timeout --foreground -k 15 $((left + 70)) $PYT --timeout=$((left + 60)) > $RUNLOG 2>&1) &
PID=$!
# a line every 20 s: the broker reaps a job that is silent for 300 s (the loop ends with the run, and by itself)
(while kill -0 $PID 2> /dev/null && [ $(date +%s) -lt $((START + 590)) ]; do
  sleep 20 > /dev/null 2>&1
  echo "hb $(($(date +%s) - START)) s: f1 $(ls $O/blocks-f1 2> /dev/null | grep -c -E '^block[0-9]+\.pt$') block files; $(tail -n 1 $RUNLOG 2> /dev/null | cut -c1-120)"
done) &
HB=$!
while :; do wait $PID; rc=$?; kill -0 $PID 2> /dev/null || break; done
kill $HB 2> /dev/null; wait $HB 2> /dev/null
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T1876 |packed sequence" $RUNLOG | cut -c1-700 | head -n 40
tail -n 12 $RUNLOG | cut -c1-300
echo "end: $(clock)"
echo "devjob1876 rc $rc after $(($(date +%s) - START)) s, stop $STOP, block files f1 $(ls $O/blocks-f1 2> /dev/null | grep -c -E '^block[0-9]+\.pt$'), markers $(cd $O && ls | grep -E '^(DONE|PARTIAL)-f|^(failed|stopped)$' | tr '\n' ' ')"
[ ! -e $O/DONE-f1 ] || { echo "devjob1876: DONE-f1"; exit 0; }
[ ! -e $O/failed ] || { echo "devjob1876: failed: $(head -c 400 $O/failed | tr '\n' ' ')"; head -n 12 $O/error.txt 2> /dev/null | cut -c1-300; exit 6; }
[ ! -e $O/PARTIAL-f1 ] || echo "PARTIAL-f1: $(head -c 600 $O/PARTIAL-f1)"
{ [ -e $O/stopped ] || [ $STOP = 1 ]; } && { echo "devjob1876: stopped, forward 1 not DONE: $(head -c 200 $O/stopped 2> /dev/null | tr '\n' ' ')"; exit 7; }
exit 6
