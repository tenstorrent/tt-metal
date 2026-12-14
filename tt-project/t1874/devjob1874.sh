#!/bin/bash
# t1843 device job, box side (yyz2-d30u08; from tt-project/t1841/devjob1841.sh and tt-project/t1842/job1842.sh).
# Started by the box's device broker only (tt-device-mcp run-bg, -t 600, preemptable). One python process: our
# HyperFlow H3 Flash port on the text case (seed 42, 107 frames, 1344x768, 6 forwards, dense attention), with the
# hidden state read back after every transformer block of forward 1 and / or forward 2 (bin1843/drive1843.py).
#   devjob1843.sh [--mode] f1|f2|both        (default both)
#     f1    forward 1 from the start noise files of the authors' run
#     f2    forward 2 on the authors' inputs of forward 2 (x, xa of ref-text-s42-fp32/forward01.pt)
#     both  f1, then f2 in the same process when the time allows; else this job ends with DONE-f1 and the next does f2
# Tree and build by the environment: T1843_TREE (the staged Python tree, with its COMMIT file) and T1843_BUILD (the
# folder that holds build_Release). The job's TT_METAL_HOME is taken as the tree when it is a staged tree, as the
# build when it holds build_Release/lib. Defaults: the lane's tree-721c4cfd08d2 and build-a29b7b89691c.
# Other keys passed on: T1843_FLASH, T1843_SHA, T1843_MID (all, or authors' block slots: also blockNN.mid.pt),
# T1843_SLOTS (only these slots: ends PARTIAL), T1843_REDO=1, T1843_MIN_FREE_GB, T1843_TRUE_EXIT=1.
# Folder Q=/mnt/raid/smarton/fasth3-t1843: bin1843 (the kit), in, noise-text-s42, ref-text-s42-fp32 (read), and
# dev-blocks (written: blocks-f1, blocks-f2, points.json, DONE-fN, job.log, job.rc, run logs, cwd, home).
# The whole body runs under `timeout -s TERM 570`. The driver starts no read 470 s after the start and then leaves
# the denoise loop at the end of the forward at hand; a job that ends early is sent again and goes on from the files.
# On SIGTERM the driver stops reading, ends at the forward's end and the device is closed in the normal way.
# No reset, no sudo, no lock of our own, and nothing here opens a device: only the python job does.
# True exit code in dev-blocks/job.rc: 0 the mode's DONE files are all there. 7 stopped or out of time (send again).
# 75 box not free. 2 usage. 3 a file is missing. 4 chips. 6 failed. The broker sees 0 for 7 and 75 as well (it resets
# the mesh after a job that ends without 0); T1843_TRUE_EXIT=1 hands the true code on.
set -uo pipefail
Q=/mnt/raid/smarton/fasth3-t1843; O=/mnt/raid/smarton/fasth3-t1874/${T1843_OUTNAME:-dev-blocks}
if [ "${1:-}" != _body ]; then
  [ "${1:-}" = --mode ] && shift
  MODE=${1:-both}
  case $MODE in f1 | f2 | both) ;; *) echo "devjob1843.sh [--mode] f1|f2|both"; exit 2 ;; esac
  mkdir -p $O/cwd $O/home; rm -f $O/job.rc
  timeout --foreground --preserve-status -s TERM -k 20 570 bash "$0" _body $MODE &
  P=$!; trap 'kill -TERM $P 2> /dev/null' TERM INT HUP
  while :; do wait $P; rc=$?; kill -0 $P 2> /dev/null || break; done
  wait $P 2> /dev/null; r2=$?; [ $r2 = 127 ] || rc=$r2
  echo $rc > $O/job.rc
  echo "devjob1843 exit $rc"
  [ "${T1843_TRUE_EXIT:-0}" = 1 ] && exit $rc
  # the script's own stop codes end 0 for the broker (it resets the mesh and holds the box after any other code);
  # a crash or a timeout of the body stays as it is. The true code is in job.rc.
  case $rc in 2 | 3 | 4 | 7 | 75) exit 0 ;; 6) if [ -e $O/failed ]; then exit 0; fi ;; esac
  exit $rc
fi

MODE=${2:?mode}
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08
DRV=/mnt/raid/smarton/fasth3-t1874/ctl1874.py; PROMPT=$Q/in/st1-prompt.txt; NOISE=$Q/noise-text-s42; REF=$Q/ref-text-s42-fp32
exec > >(trap '' TERM INT HUP; exec tee -a $O/job.log) 2>&1
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "devjob1843: not yyz2-d30u08"; exit 2; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
# the tree (Python) and the build (libraries), by the environment
W=${T1843_TREE:-}; B=${T1843_BUILD:-}; G=${TT_METAL_HOME:-}
if [ -n "$G" ]; then
  [ -n "$W" ] || { [ -e "$G/COMMIT" ] && [ -d "$G/models/tt_dit" ] && W=$G; }
  [ -n "$B" ] || { [ -d "$G/build_Release/lib" ] && B=$G; }
fi
W=${W:-$T/tree-721c4cfd08d2}; B=${B:-$T/build-a29b7b89691c}
F=${T1843_FLASH:-}
if [ -z "$F" ]; then
  F=$T/models/flash; [ -e $F/fl2va_bf16/config.json ] || F=/mnt/raid/smarton/fasth3-t1793/flash
fi
case $MODE in f1) WANT="1" ;; f2) WANT="2" ;; *) WANT="1 2" ;; esac
NEED="$DRV $PROMPT $NOISE/rows-video.pt $NOISE/rows-audio.pt $F/fl2va_bf16/config.json $W/COMMIT $W/pytest.ini"
NEED="$NEED $W/models/tt_dit $B/build_Release/lib $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae"
NEED="$NEED $T/models/minimax-h3/audio_vae $T/venv/bin/python"
case $MODE in f1) ;; *) NEED="$NEED $REF/forward01.pt" ;; esac
for f in $NEED; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
SHA=$(cut -c1-12 $W/COMMIT); WANTSHA=${T1843_SHA:-721c4cfd08d2}
[ "$SHA" = "$WANTSHA" ] || { echo "devjob1843: the tree $W is at $SHA, not $WANTSHA"; exit 3; }
mkdir -p $O/cwd $O/home $T/tmp/job $T/cache/jit $T/cache/dit
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT HUP; trap ':' PIPE
echo "devjob1843 mode $MODE tree $W ($SHA) build $B flash $F at $(TZ=America/Los_Angeles date +%H:%M:%S) PST load $(cut -d' ' -f1 /proc/loadavg)"
if [ "${T1843_REDO:-0}" != 1 ]; then
  TODO=; for n in $WANT; do [ -e $O/DONE-f$n ] || TODO="$TODO $n"; done
  [ -n "$TODO" ] || { echo "devjob1843: DONE already for mode $MODE; nothing opened"; exit 0; }
else
  TODO=" $WANT"
fi
# about 17 GB a forward (47 blocks of 352 MB); with T1843_MID=all twice that
FREE=$(df -BG --output=avail $O 2> /dev/null | tail -n 1 | tr -dc 0-9); NF=$(echo $TODO | wc -w)
PER=20; [ -z "${T1843_MID:-}" ] || PER=40
MINFREE=${T1843_MIN_FREE_GB:-$((NF * PER + 5))}
[ -z "$FREE" ] || [ "$FREE" -ge "$MINFREE" ] || { echo "devjob1843: $FREE GB free under $O, $MINFREE GB wanted (T1843_MIN_FREE_GB); nothing opened"; exit 3; }
echo "disk: ${FREE:-?} GB free, $MINFREE GB wanted; forwards to read:$TODO"
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "devjob1843: TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"; echo "device mask from the broker: set"
else
  MASK=; echo "device mask from the broker: not set"
fi
# no lock of our own: the broker runs one job at a time (order o918)
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0\n' '  ' < $d/cmdline | cut -c1-100)"; done; return 0; }
others() { holders | grep -v -E "tt-device|broker" | grep open; return 0; }
H=$(others); w=0
while [ -n "$H" ] && [ $w -lt 4 ] && [ $STOP = 0 ]; do sleep 15 & wait $!; w=$((w + 1)); H=$(others); done
[ -z "$H" ] || { echo "chips held by a process that is not the broker; nothing opened: $H" | head -n 4; exit 75; }
[ $STOP = 1 ] || rm -f $O/stop  # a stop file left by an earlier job
[ $STOP = 0 ] || { echo "devjob1843: stop asked before the start"; exit 7; }
DL=$((START + 470)); left=$((DL - $(date +%s)))
[ $left -ge 200 ] || { echo "devjob1843: $left s left, not started"; exit 7; }
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1843"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
# python: TERM 70 s after the driver's deadline at the latest (530 s after the start), under the body's 570 s
(cd $O/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
  H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=0 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_LOWRES_STEPS=0 \
  MINIMAX_H3_FLASH_PATH=$F T1843_FLASH=$F T1843_OUT=$O T1843_MODE=$MODE T1843_PROMPT_FILE=$PROMPT T1843_NOISE=$NOISE \
  T1843_REF=$REF T1843_DEADLINE=$DL T1843_STOP_FILE=$O/stop T1843_SHA=$SHA T1843_BUILD=$(basename $B) \
  ${T1843_ADALN:+MINIMAX_H3_ADALN_PRECOMPUTE=$T1843_ADALN} ${T1843_PRECOMP:+T1843_PRECOMP=$T1843_PRECOMP} \
  ${T1843_HIFI4:+T1843_HIFI4=1 MINIMAX_H3_SDPA_MM_FIDELITY=HiFi4 MINIMAX_H3_QKV_MM_FIDELITY=HiFi4 MINIMAX_H3_FF_UP_MM_FIDELITY=HiFi4} ${T1843_APPROX:+T1843_APPROX=$T1843_APPROX} \
  ${T1843_FEED_PROMPT:+T1843_FEED_PROMPT=1 T1843_PROMPT_ROWS=$Q/blk-text-s42-fp32/blocks-f1/inputs.pt} \
  ${T1843_FEED_PACKED:+T1843_FEED_PACKED_DIR=$Q/$T1843_FEED_PACKED/blocks-f1} \
  ${T1843_MID:+T1843_MID=$T1843_MID} ${T1843_B0STEPS:+T1843_B0STEPS=$T1843_B0STEPS} ${T1843_WREAD:+T1843_WREAD=1} ${T1843_SLOTS:+T1843_SLOTS=$T1843_SLOTS} ${T1843_REDO:+T1843_REDO=$T1843_REDO} \
  nice -n 5 timeout --foreground -k 15 $((left + 70)) $PYT --timeout=$((left + 60)) > $RUNLOG 2>&1) &
PID=$!
# a line every 20 s: the broker reaps a job that is silent for 300 s (the loop ends with the run, and by itself)
(while kill -0 $PID 2> /dev/null && [ $(date +%s) -lt $((START + 590)) ]; do
  sleep 20 > /dev/null 2>&1
  echo "hb $(($(date +%s) - START)) s: f1 $(ls $O/blocks-f1 2> /dev/null | grep -c -E '^block[0-9]+\.pt$') f2 $(ls $O/blocks-f2 2> /dev/null | grep -c -E '^block[0-9]+\.pt$') block files; $(tail -n 1 $RUNLOG 2> /dev/null | cut -c1-120)"
done) &
HB=$!
while :; do wait $PID; rc=$?; kill -0 $PID 2> /dev/null || break; done
kill $HB 2> /dev/null; wait $HB 2> /dev/null
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T1843 |packed sequence" $RUNLOG | cut -c1-700 | head -n 40
tail -n 12 $RUNLOG | cut -c1-300
echo "devjob1843 rc $rc after $(($(date +%s) - START)) s, stop $STOP, block files f1 $(ls $O/blocks-f1 2> /dev/null | grep -c -E '^block[0-9]+\.pt$') f2 $(ls $O/blocks-f2 2> /dev/null | grep -c -E '^block[0-9]+\.pt$'), markers $(cd $O && ls | grep -E '^(DONE|PARTIAL)-f|^(failed|stopped)$' | tr '\n' ' '), load $(cut -d' ' -f1 /proc/loadavg)"
MISS=; for n in $WANT; do [ -e $O/DONE-f$n ] || MISS="$MISS $n"; done
[ -n "$MISS" ] || { echo "devjob1843: DONE for mode $MODE"; exit 0; }
[ ! -e $O/failed ] || { echo "devjob1843: failed: $(head -c 400 $O/failed | tr '\n' ' ')"; head -n 12 $O/error.txt 2> /dev/null | cut -c1-300; exit 6; }
for n in $MISS; do [ ! -e $O/PARTIAL-f$n ] || echo "PARTIAL-f$n: $(head -c 600 $O/PARTIAL-f$n)"; done
{ [ -e $O/stopped ] || [ $STOP = 1 ]; } && { echo "devjob1843: stopped, forward$MISS not DONE: $(head -c 200 $O/stopped 2> /dev/null | tr '\n' ' ')"; exit 7; }
exit 6
