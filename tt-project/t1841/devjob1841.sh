#!/bin/bash
# t1841 device job, box side (yyz2-d30u08). Started by the box's device broker only (tt-device-mcp run-bg, -t 600,
# preemptable; tt-project/t1841/send1841.sh). One process: task 1808's arm a2 of HyperFlow H3 Flash (reference voice +
# the picture as a plain reference, 243 frames 1344x768, 6 forwards, MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0), seed 42
# only, with every forward dumped (bin/drive1841.py over bin/drive1808.py).
# Folder Q: bin (the kit), out (out/a2-s42 the dump, out/vpic the clip as drive1808 writes it), cwd, home.
# The lane's tree, build, models, venv and Flash weights are read in place, as tt-project/t1808/job1808.sh does.
# The whole body runs under `timeout -s TERM 570`; the driver starts no clip after 510 s. On SIGTERM the driver ends
# at its next forward or clip boundary and the device is closed in the normal way.
# Exit code in out/job.rc: 0 the dump is DONE. 7 stopped (send again). 75 box not free. Else failed. The broker sees 0
# for 7 and 75 as well: it resets the mesh after a job that ends without 0 (update of 22:10 PST 12-13).
set -uo pipefail
Q=/mnt/raid/smarton/fasth3-t1841/dev
if [ "${1:-}" != _body ]; then
  mkdir -p $Q/out $Q/cwd $Q/home; rm -f $Q/out/job.rc
  timeout --foreground --preserve-status -s TERM -k 20 570 bash "$0" _body &
  P=$!; trap 'kill -TERM $P 2> /dev/null' TERM INT HUP
  while :; do wait $P; rc=$?; kill -0 $P 2> /dev/null || break; done
  wait $P 2> /dev/null; r2=$?; [ $r2 = 127 ] || rc=$r2
  echo $rc > $Q/out/job.rc
  echo "devjob1841 exit $rc"
  case $rc in 7 | 75) exit 0 ;; esac
  exit $rc
fi

START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08; B=$T/build-a29b7b89691c; W=$T/tree-b5fe2096ada7; S=/mnt/raid/smarton/fasth3-t1793
DRV=$Q/bin/drive1841.py; F=$S/flash; O=$Q/out/vpic; D=$Q/out/a2-s42
exec > >(trap '' TERM INT HUP; exec tee -a $Q/out/job.log) 2>&1
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "devjob1841: not yyz2-d30u08"; exit 2; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $Q/bin/drive1808.py $Q/DEV.sha256 $S/in/voice/voice.wav $S/in/voice/first.png $S/in/voice/prompt.txt \
  $F/ref2va_bf16/config.json $W/COMMIT $W/pytest.ini $B/build_Release/lib \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = b5fe2096ada7 ] || { echo "tree"; exit 3; }
(cd $Q && sha256sum -c --quiet DEV.sha256) || { echo "the kit is not the one DEV.sha256 lists"; exit 3; }
mkdir -p $O $D $T/tmp/job $T/cache/jit $T/cache/dit
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT HUP; trap ':' PIPE
echo "devjob1841 at $(TZ=America/Los_Angeles date +%H:%M:%S) PST load $(cut -d' ' -f1 /proc/loadavg)"
[ ! -e $D/DONE ] || { echo "devjob1841: the dump is DONE already"; exit 0; }
[ ! -e $O/a2/failed ] || { echo "devjob1841: the clip failed in an earlier job: $(head -c 300 $O/a2/failed | tr '\n' ' ')"; head -n 12 $O/a2/error.txt 2> /dev/null | cut -c1-300; exit 6; }
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "devjob1841: TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"; echo "device mask from the broker: set"
else
  MASK=; echo "device mask from the broker: not set"
fi
# no lock of our own: the broker runs one job at a time (order o918)
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0\n' '  ' < $d/cmdline | cut -c1-100)"; done; return 0; }
others() { holders | grep -v -E "tt-device|broker" | grep open; return 0; }
H=$(others); w=0
while [ -n "$H" ] && [ $w -lt 4 ] && [ $STOP = 0 ]; do sleep 15 9>&- & wait $!; w=$((w + 1)); H=$(others); done
[ -z "$H" ] || { echo "chips held by a process that is not the broker; nothing opened: $H" | head -n 4; exit 75; }
[ $STOP = 1 ] || rm -f $O/stop  # a stop file left by an earlier job
[ $STOP = 0 ] || { echo "devjob1841: stop asked before the start"; exit 7; }
DL=$((START + 510)); left=$((DL - $(date +%s)))
[ $left -ge 200 ] || { echo "devjob1841: $left s left, not started"; exit 7; }
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1841"
RUNLOG=$Q/out/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
  MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  MINIMAX_H3_FLASH_PATH=$F T1808_FLASH=$F T1808_ARMS=a2 T1808_TASK=ref2va T1808_ROOT=$O T1808_IN_VOICE=$S/in/voice \
  T1808_IN_PICS=$S/in/pics T1808_SHEET=$S/in/t1808/sheet.png T1808_DEADLINE=$DL T1808_SHA=b5fe2096ada7 T1808_BUILD=a29b7b89691c \
  T1841_BASE=$Q/bin/drive1808.py T1841_DUMP=$D \
  nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1) &
PID=$!
# a line every 20 s: the broker reaps a job that is silent for 300 s (the loop ends with the run, and by itself)
(exec 9>&-  # the lane lock is the job's, not this loop's
while kill -0 $PID 2> /dev/null && [ $(date +%s) -lt $((START + 590)) ]; do
  sleep 20 > /dev/null 2>&1
  echo "hb $(($(date +%s) - START)) s: $(ls $D 2> /dev/null | grep -c 'npy$') dump files; $(tail -n 1 $RUNLOG 2> /dev/null | cut -c1-120)"
done) &
HB=$!
while :; do wait $PID; rc=$?; kill -0 $PID 2> /dev/null || break; done
kill $HB 2> /dev/null; wait $HB 2> /dev/null
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T1808 (ROW|loaded|stops|FAILED|leaf)|T1841|packed sequence" $RUNLOG | cut -c1-700 | head -n 30
tail -n 12 $RUNLOG | cut -c1-300
echo "devjob1841 rc $rc after $(($(date +%s) - START)) s, stop $STOP, $(ls $D 2> /dev/null | grep -c 'npy$') dump files, load $(cut -d' ' -f1 /proc/loadavg)"
[ ! -e $D/INCOMPLETE ] || { echo "INCOMPLETE:"; head -n 8 $D/INCOMPLETE | cut -c1-300; }
[ -e $D/DONE ] && { echo "devjob1841: DONE"; exit 0; }
{ [ -e $O/stopped ] || [ $STOP = 1 ]; } && { echo "devjob1841: stopped: $(head -c 200 $O/stopped 2> /dev/null | tr '\n' ' ')"; exit 7; }
exit 6
