#!/bin/bash
# task 1758, box side on yyz2-c21u08: the VBench scorer of tt-metal pull request 68772 (head c75cccda0748, unchanged).
# Everything of ours is in <lane>/t1758: w (his models tree), site (his Python requirements), vbcache (weights), build
# (the pull-request head's build, key 70b419353142: hard links to equal files of the lane's build-f1d42f712847, the rest
# from task 1711's two archives, each file checked by sha256), drv, in (clips), out, jobs, cache/jit, tmp, stage.
#   box1758.sh asm                      put the build together and check it and the weights (CPU only)
#   box1758.sh cpu <tag>                CPU backend, one clip, 24 threads at nice 19 (CPU only)
#   box1758.sh tt <job> <budget> <run>  device backend, every clip not yet in run <run>; one process; at most 570 s
#   box1758.sh folder <run> <dir> [budget]  device backend on every *.mp4 of <dir> (the hand-back command); out/<basename of dir>
#   box1758.sh holders                  read only: who has a chip open
# A device job (tt, folder) runs only as a job of tt-buddy's broker (task 1855; the owner's agent, message id 5651:
# 'No direct device job, no private lock.'): harness bin/fasth3-score-device sends `folder` with
# templates/broker-box/send.sh, whose job.sh is the broker's command (it ends 0 for the broker on 7 and 75, and it
# refuses on a HOLD file or a process of our own account with a chip open). Started any other way it opens nothing
# (75). No lock of our own, no look at a soak or at other accounts' processes: the broker keeps the jobs apart.
# cpu and asm use host CPUs only. The start and end lines of a device job carry the chip clock and the host load.
# No reset, no chip write, no sudo. A stop (signal to this body, the budget) goes to the driver as its stop file, SIGTERM
# 4 s later only if the driver catches it, never SIGKILL: the driver's own exit closes the device.
# Exit: 0 done, 7 stopped on time (send it again), 6 failed, 75 nothing opened, 4 fewer than 32 chips, 3 a file is missing.
set -uo pipefail
MODE=${1:?asm, cpu, tt, folder or holders}
[ "$(hostname -s)" = bh-glx-803-c21u08 ] || { echo "box1758: this is $(hostname -s), not yyz2-c21u08"; exit 2; }
T=/mnt/raid/smarton/fasth3-c21u08; M=$T/t1758; B=$M/build; W=$M/w; X=$M/stage; LANE=$T/build-f1d42f712847
S=/mnt/raid/smarton/fasth3-score
START=$(date +%s)
say() { echo "box1758 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() { local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null); [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]; }
nap() { sleep $1 & wait $!; }
holders() {
  local d p c
  for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" != $$ ] || continue
    c=$( { tr '\0' ' ' < $d/cmdline; } 2> /dev/null | cut -c1-110)
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $c"
    else
      case $c in *tt-smi*|*tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;; esac
    fi
  done
  return 0
}
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | uniq -c | awk '{printf "%s chips at %s MHz; ", $1, $2}'; }
case $MODE in
holders) holders; exit 0 ;;
asm)
  [ -e $M/DONE-build ] && { echo "ASM_OK already done"; exit 0; }
  for f in plan.tsv delta.tar.xz want.files fix.tar.xz fix.list fix.files weights.sha256; do [ -s $X/$f ] || { echo "ASM_FAILED no $X/$f"; exit 3; }; done
  [ -d $LANE ] || { echo "ASM_FAILED no $LANE"; exit 3; }
  cd $M || exit 3
  bad=$(nice -n 19 sha256sum -c --quiet $X/weights.sha256 2>&1 | head -n 3 | tr '\n' ' ')
  [ -z "$bad" ] || { echo "ASM_FAILED weights sha256: $bad"; exit 8; }
  [ -s $M/vbcache/torch_hub/hub/facebookresearch_dino_main/hubconf.py ] && [ -s $W/models/tt_dit/vbench_tt/scorer.py ] || { echo "ASM_FAILED no hubconf.py or scorer.py"; exit 3; }
  rm -rf $M/build.tmp; [ ! -e $M/build ] || { echo "ASM_FAILED $M/build is there without DONE-build"; exit 5; }
  mkdir -p $M/build.tmp || exit 5
  nice -n 19 python3 -I $M/drv/asm1758.py $LANE $M/build.tmp $X/plan.tsv L || { echo "ASM_FAILED links"; exit 6; }
  nice -n 19 tar -C $M/build.tmp --unlink-first -xJf $X/delta.tar.xz || { echo "ASM_FAILED untar"; exit 7; }
  nice -n 19 python3 -I $M/drv/asm1758.py $LANE $M/build.tmp $X/plan.tsv D || { echo "ASM_FAILED repeats"; exit 6; }
  nice -n 19 python3 -I $M/drv/asm1758.py $LANE $M/build.tmp $X/plan.tsv S || { echo "ASM_FAILED symlinks"; exit 6; }
  cd $M/build.tmp || exit 5
  nice -n 19 sha256sum -c --quiet $X/want.files > $X/verify.txt 2>&1 || { echo "ASM_FAILED verify: $(grep -c . $X/verify.txt) lines: $(tail -n 2 $X/verify.txt | tr '\n' ' ' | cut -c1-200)"; exit 8; }
  MB=$(realpath $M/build.tmp)
  while read -r p; do
    r=$(realpath -m "$(dirname "$p")")
    case "$r" in $MB|$MB/*) ;; *) echo "ASM_FAILED $(dirname "$p") leads outside our tree: $r"; exit 1;; esac
  done < $X/fix.list
  nice -n 19 tar -C $M/build.tmp --unlink-first -xJf $X/fix.tar.xz || { echo "ASM_FAILED fix tar"; exit 7; }
  bad=$(nice -n 19 sha256sum -c --quiet $X/fix.files 2>&1 | head -n 3 | tr '\n' ' ')
  [ -z "$bad" ] || { echo "ASM_FAILED fix sha256: $bad"; exit 8; }
  ls ttnn/ttnn/_ttnn.so build_Release/lib runtime/hw/lib/blackhole/substitutes.o > /dev/null || { echo "ASM_FAILED no _ttnn.so, lib or substitutes.o"; exit 9; }
  cd $M && mv build.tmp build && touch DONE-build && echo "ASM_OK build files=$(wc -l < $X/want.files) + $(wc -l < $X/fix.files) left-out run-time files, sha256 all equal; weights $(grep -c . $X/weights.sha256) files sha256 equal"
  exit 0 ;;
cpu)
  TAG=${2:?tag}
  [ -e $M/DONE-build ] && [ -s $M/drv/clips.txt ] || { say "not staged"; exit 3; }
  mkdir -p $M/out $M/tmp $M/jobs
  exec 8> $M/cpu.lock; flock -n 8 || { say "another CPU run of ours is on"; exit 75; }
  say "cpu $TAG: load $(cut -d' ' -f1-3 /proc/loadavg)"
  env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$M/vbcache/home TMPDIR=$M/tmp LANG=C.UTF-8 VBENCH_CACHE_DIR=$M/vbcache \
    TORCH_HOME=$M/vbcache/torch_hub PYTHONPATH=$W:$M/site PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
    nice -n 19 $S/venv/bin/python -u $M/drv/score1758.py --backend cpu --clips $M/drv/clips.txt --only $TAG \
    --out $M/out --run 1 --threads 24 >> $M/jobs/cpu-$TAG.log 2>&1; rc=$?
  say "cpu $TAG ended rc $rc after $(($(date +%s) - START)) s: $(grep -a 'CLIP \|RESULT' $M/jobs/cpu-$TAG.log | tail -n 2 | tr '\n' ' ' | cut -c1-400)"
  exit $rc ;;
tt|folder) ;;
*) echo "box1758: asm, cpu, tt, folder or holders"; exit 2 ;;
esac
# ---- device job
if [ $MODE = folder ]; then
  RUN=${2:?run number}; DIR=$(realpath "${3:?folder of clips}"); BUDGET=${4:-570}; JOB=folder-$(basename $DIR)-r$RUN; OUT=$M/out/$(basename $DIR)
  mkdir -p $OUT; CLIPS=$OUT/clips.txt
  for f in $DIR/*.mp4; do [ -s "$f" ] && echo "$(basename "$f" .mp4) $f"; done > $CLIPS
else
  JOB=${2:?job name}; BUDGET=${3:-570}; RUN=${4:-1}; OUT=$M/out; CLIPS=$M/drv/clips.txt
fi
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ $BUDGET -ge 100 ] && [ $BUDGET -le 570 ] || { echo "budget 100..570 s"; exit 2; }
case ${BROKER_JOB_DEADLINE:-} in ''|*[!0-9]*) say "a device job here runs only as a broker job (harness templates/broker-box/send.sh; message id 5651); nothing opened"; exit 75 ;; esac
[ $((BROKER_JOB_DEADLINE - START)) -ge $BUDGET ] || BUDGET=$((BROKER_JOB_DEADLINE - START))
[ $BUDGET -ge 100 ] || { say "$BUDGET s are left of the broker job's time: under 100 s; nothing opened"; exit 75; }
[ -e $T/READY ] || { say "the lane has no READY file; nothing opened"; exit 75; }
for f in $M/DONE-build $B/ttnn/ttnn/_ttnn.so $W/models/tt_dit/vbench_tt/scorer.py $M/drv/score1758.py $CLIPS $M/site $M/vbcache/amt_model/amt-s.pth; do
  [ -e $f ] || { say "not staged: $f is missing; nothing opened"; exit 3; }
done
if [ "${TT_VISIBLE_DEVICES+set}" = set ] && [ -z "${TT_VISIBLE_DEVICES}" ]; then say "the chips are masked here (TT_VISIBLE_DEVICES is empty); nothing opened"; exit 75; fi
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; exit 4; }
J=$M/jobs/$JOB-$(date +%s); mkdir -p $J $OUT $M/tmp $M/cache/jit || exit 3
STOPF=$J/stop; rm -f $STOPF; LOG=$J/tt.log
TERMED=; trap 'TERMED=1' TERM INT HUP
CLK0=$(clk)
say "job $JOB run $RUN: budget $BUDGET s, load $(cut -d' ' -f1-3 /proc/loadavg), $N chips, clock at the start: ${CLK0:-not read}, jit cache $(ls $M/cache/jit 2> /dev/null | wc -l) entries, clips $(grep -c . $CLIPS)"
left=$((BUDGET - 25 - ($(date +%s) - START)))
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$M/vbcache/home TMPDIR=$M/tmp LANG=C.UTF-8 \
  ${TT_VISIBLE_DEVICES+TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES} \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools:$M/site PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$M/cache/jit VBENCH_CACHE_DIR=$M/vbcache TORCH_HOME=$M/vbcache/torch_hub \
  nice -n 5 $T/venv/bin/python -u $M/drv/score1758.py --backend tt --clips $CLIPS --out $OUT --run $RUN \
  --budget $left --stop-file $STOPF > $LOG 2>&1 &
PID=$!; echo $PID > $J/pid
WHY=; SENT=0; TERMSENT=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ $now -ge $((START + BUDGET - 12)) ]; then WHY="STOPPED the budget of $BUDGET s"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY"; fi
    [ $((i % 240)) = 0 ] && say "running $((now - START)) s: $(grep -a 'CLIP \|loaded' $LOG | tail -n 1 | cut -c1-160)"
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  fi
done
wait $PID; rc=$?
rm -f $J/pid
secs=$(($(date +%s) - START)); echo $secs > $J/secs
say "job $JOB run $RUN ended rc $rc after $secs s, load $(cut -d' ' -f1-3 /proc/loadavg), clock at the start: ${CLK0:-not read}, at the end: $(clk)"
grep -a 'loaded:\|CLIP \|RESULT\|closed\|close failed' $LOG | cut -c1-420
if [ $rc != 0 ] && [ $rc != 7 ]; then
  echo "--- first error line:"; grep -anE 'error|Error|FAILED|Traceback|refus' $LOG | head -n 1 | cut -c1-400
  echo "--- last 20 lines:"; tail -n 20 $LOG | cut -c1-400
fi
exit $rc
