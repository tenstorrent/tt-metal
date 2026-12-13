#!/bin/bash
# chain1776.sh <model> [part]: the device jobs of task 1776 (the audio decoder keeps the trace of each clip length)
# for one model, one after the other; each job is one `send1776.sh send` (at most 570 s under the box's lock, which is
# released between jobs). From tt-project/t1761/chainda1761.sh.
#   chain1776.sh lightx2v          yyz2-c21u08: lx-before-a, lx-after-a, lx-after-b
#   chain1776.sh erosmax           yyz2-d30u08: em-before-a, em-after-a
#   chain1776.sh lightx2v voice    yyz2-c21u08: lx-before-v, lx-after-v   (BOX=yyz2-d30u08 when c21u08 lacks the
#   chain1776.sh erosmax voice     yyz2-d30u08: em-before-v, em-after-v    voice weights: the job then ends 3)
# before = tree 4faae95565f6 (the ltx-rt tip), after = tree fbda14f1b271 (the traces kept). One model load a job.
# Plans (scene ex4, seed 44; LightX2V 4 forwards from the start picture, ErosMax its served one-pass stream clip:
# 4 forwards, start and last picture). Frames 107 = 4 s, 124 = 5 s, 158 = 6 s, 192 = 8 s, 243 = 10 s:
#   a: each length once 243,124,107,158,192; mixed 243,124,243,107,158,192,124,243; steady 243,243
#   b: each length once in another order 192,158,107,124,243; mixed 124,243,192,107,158
#   v: voice clips (task ref2va, a process of its own: the pipeline's task is fixed when it is built) at
#      243,124,107,158,192, then 124 again: the voice clip made after the five lengths' traces are captured
# A repeat of a length is the same token with -rN, so it is the same noise: its hashes must equal the first one's.
# A job that ends 7 (out of time, send it again) or 75 (the box is busy) is sent again after 60 s, at most 20 sends;
# the clips that exist are kept and the next process makes the rest (the reader counts by process). Any other
# non-zero end stops the chain with that code. A label that ended 0 is in chain.state and is not run again.
# After each job that ran on the box: one `ttp progress report result` line and one fasth3-box-hours line.
# Results: /home/smarton/fasth3/data/audio-traces/out/<label>/, logs .../audio-traces/jobs/, chain.log beside them.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/audio-traces; TTP=$P/harness/bin/ttp
BEFORE=4faae95565f6; AFTER=fbda14f1b271
MODEL=${1:-}; PART=${2:-main}
case $MODEL in
lightx2v) BOX=${BOX:-yyz2-c21u08}; L=lx; CLIP=lex4:f4-a; VCLIP=lvo:f4-v ;;
erosmax) BOX=${BOX:-yyz2-d30u08}; L=em; CLIP=xex4:f4-e; VCLIP=xvo:f6-v ;;
*) echo "chain1776.sh <lightx2v|erosmax> [main|voice]"; exit 2 ;;
esac
case $PART in main|voice) ;; *) echo "chain1776.sh <lightx2v|erosmax> [main|voice]"; exit 2 ;; esac
A="243 124 107 158 192  243:1 124:1 243:2 107:1 158:1 192:1 124:2 243:3  243:4 243:5"
B="192 158 107 124 243  124:1 243:1 192:1 107:1 158:1"
V="243 124 107 158 192  124:1"
plan() {  # plan <scene:forwards-mode> <frames[:repeat]>...: the driver's tokens joined by commas
  local pre=${1%%:*} fm=${1#*:} out= x; shift
  for x in "$@"; do
    case $x in *:*) out="$out,${pre}s-n${x%%:*}-$fm-s44-r${x#*:}" ;; *) out="$out,${pre}s-n$x-$fm-s44" ;; esac
  done
  echo "${out#,}"
}
if [ "${3:-}" = plans ]; then  # no device: print the plans of this part
  if [ $PART = main ]; then echo "a $(plan $CLIP $A)"; [ $MODEL != lightx2v ] || echo "b $(plan $CLIP $B)"; else echo "v $(plan $VCLIP $V)"; fi
  exit 0
fi
mkdir -p $D/jobs || exit 1; touch $D/chain.state
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $D/chain.log; }
job() {  # job <commit> <label> <plan>
  local commit=$1 label=$2 plan=$3 base=${2%-served} n tries=0 rc=0 s TAG
  grep -qx "$label" $D/chain.state && { say "$label: done before"; return 0; }
  n=$(ls $D/jobs 2> /dev/null | grep -c "^$base-[0-9]*\.send$")
  while [ $tries -lt 20 ]; do
    tries=$((tries + 1)); n=$((n + 1)); TAG=$base-$n
    bash $HERE/send1776.sh send $BOX $commit $TAG 570 $label $plan > $D/jobs/$TAG.send 2>&1; rc=$?
    # the seconds of a job that ran on the box (send1776.sh's last log line); none when nothing was started
    s=$(sed -n "s/^send1776: $TAG rc .* after \([0-9]*\) s on .*/\1/p" $D/jobs/$TAG.log 2> /dev/null | tail -n 1)
    say "$TAG rc $rc${s:+ after $s s on $BOX}: $(grep -h -E '^(job1700 .*(DONE|STOPPED|FAILED|REFUSED|missing|not started)|send1776:)' $D/jobs/$TAG.log $D/jobs/$TAG.send 2> /dev/null | tail -n 2 | tr '\n' ';' | cut -c1-400)"
    if [ -n "$s" ]; then
      $TTP progress report result --key $TAG "$TAG rc=$rc" > /dev/null 2>&1 || true
      $P/harness/bin/fasth3-box-hours add $BOX 1776 $s "$TAG" > /dev/null 2>&1 || true
    fi
    case $rc in
    0) echo $label >> $D/chain.state; return 0 ;;
    7|75) [ $tries -lt 20 ] && sleep 60 ;;
    *) return $rc ;;
    esac
  done
  return $rc
}
run() { job "$@"; rc=$?; [ $rc = 0 ] || { say "CHAIN1776 $MODEL $PART END stopped at $2 rc $rc"; exit $rc; }; }
say "CHAIN1776 $MODEL $PART on $BOX"
if [ $PART = main ]; then
  run $BEFORE $L-before-a-served "$(plan $CLIP $A)"
  run $AFTER $L-after-a-served "$(plan $CLIP $A)"
  [ $MODEL != lightx2v ] || run $AFTER $L-after-b-served "$(plan $CLIP $B)"
else
  run $BEFORE $L-before-v-served "$(plan $VCLIP $V)"
  run $AFTER $L-after-v-served "$(plan $VCLIP $V)"
fi
say "CHAIN1776 $MODEL $PART END all jobs rc 0"
