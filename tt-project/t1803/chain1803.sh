#!/bin/bash
# t1803, blx04 side: sends the one device job of the landing head to yyz2-d30u08 and pulls its records. Made from
# tt-project/t1783/chain1783.sh (the lock, the occupancy check, the busy tries, the box-hours row: unchanged); the
# pull takes the records, sound and logs of <label> and <label>-tip (the tip's processes), no mp4.
#   chain1803.sh yyz2-d30u08 <label> <procs file staged by stage1803.sh>
# T1803_SENDS=1: one device job (570 s at most), a plan the deadline cut is not sent again.
# Exit 0 every process done, 6 a job failed, 7 the plan is not done, 75 the box or its lock stayed busy.
set -u
# P: the project's own checkout (the harness and the gate live there alone); HERE: this script, wherever it is started from
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/split-voice
HERE=$(cd "$(dirname "$0")" && pwd)
MODE=chain; case ${1:-} in _job|frames) MODE=$1; shift ;; esac
TAG=; if [ $MODE = _job ]; then TAG=${1:?tag}; shift; fi
BOX=${1:?box: yyz2-d30u08}; LABEL=${2:?label}; PF=${3:-}; BLD=${4:-}
case $BOX in
yyz2-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
*) echo "chain1803: box yyz2-d30u08"; exit 2 ;;
esac
case $LABEL in ''|*[!a-z0-9-]*) echo "chain1803: label of a-z, 0-9 and -"; exit 2 ;; esac
PN=${PF##*/}; case $PN in .*|*[!A-Za-z0-9_.-]*) echo "chain1803: procs file name of letters, digits, _ . and -"; exit 2 ;; esac
case $BLD in ''|build) ;; *) echo "chain1803: last word build, or nothing"; exit 2 ;; esac
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; TTP=$P/harness/bin/ttp
O=$D/out1803/$LABEL; C=$D/chain1803; R=$T/t1803/out/$LABEL
say() { echo "[chain1803] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
pull1() {  # $1: the suffix of the folder (the tip's processes write <label>-tip)
  nice -n 19 timeout ${2:-200} rsync -a --timeout=60 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" \
    --include='*.jsonl' --include='*.json' --include='*.wav' --include='run.log' --include='done' \
    --include='done-*' --include='stopped-*' --exclude='*' $BOX:$R$1/ $O$1/; echo "chain1803 pull${1:+ $1} rc=$?"
}
pull() {  # the records, the rows' sound and the logs; the mp4 and the lossless frames stay on the box
  pull1 ''; pull1 -tip 90
}
gate() {  # yyz2-d35u02 is a borrowed box: is a Quad test on it or waiting for it? (read only; 0 free)
  [ $BOX != yyz2-d35u02 ] || timeout 150 $P/t1731/gate1731.sh
}
mkdir -p $O $O-tip $C
if [ $MODE = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box
  [ -n "$PN" ] || exit 2
  echo "chain1803 lock held at $(date +%s)"
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1803.sh run "$TAG" 570 $LABEL $PN $BLD; rc=$?
  if [ $rc = 255 ]; then for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done; fi
  pull
  exit $rc
fi
if [ $MODE = frames ]; then
  # Over lane rule 6 (about 200 MB into blx04's copy queue): only on the caller's word. Under the lock, so that no
  # device job runs on the box beside the copy (lane rule 4); 540 s a call at most, a later call goes on (--partial).
  [ "${T1803_FRAMES_OK:-}" = 1 ] || { say "frames: 376 MB a clip, over lane rule 6; set T1803_FRAMES_OK=1 to copy them"; exit 2; }
  gate > $C/frames-$LABEL.gate 2>&1 || { say "frames: gate1731.sh says not now"; exit 75; }
  mkdir -p $O/frames
  $TTP lock --timeout 600 $BOX -- timeout 540 nice -n 19 rsync -a --partial --timeout=120 --bwlimit=${T1803_BWLIMIT_KB:-40000} \
    --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" $BOX:$R/frames/ $O/frames/; rc=$?
  say "frames rc=$rc: $(ls $O/frames | grep -c 'yuv$') yuv files, $(du -sh $O/frames | cut -f1) in $O/frames"
  exit $rc
fi
[ -n "$PF" ] && [ -s "$PF" ] || { echo "chain1803: no procs file ${PF:-(none named)}"; exit 2; }
# the job reads the staged copy on the box, by name: send only what was staged
cmp -s "$PF" $D/stage1803/in/t1803/$PN || { echo "chain1803: $PF is not the file stage1803.sh staged ($D/stage1803/in/t1803/$PN): stage again"; exit 2; }
k=0; n75=0; rc=7
while [ $k -lt ${T1803_SENDS:-4} ]; do  # T1803_SENDS=1: one device job, a plan the deadline cut is not sent again
  k=$((k + 1)); tag=t1803-$LABEL-$k-$(date +%H%M%S)
  timeout 40 $TTP occupancy $BOX --step test > $C/$tag.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
  if [ $rc = 0 ]; then gate >> $C/$tag.occ 2>&1 || rc=75; fi
  if [ $rc = 0 ]; then
    t0=$(date +%s)
    $TTP lock --timeout 600 $BOX -- $HERE/chain1803.sh _job $tag $BOX $LABEL $PN $BLD > $C/$tag.log 2>&1; rc=$?
    t1=$(date +%s)
  elif [ $rc != 75 ]; then
    say "$tag: occupancy check rc=$rc: $(tail -n 1 $C/$tag.occ | cut -c1-200)"; rc=75
  fi
  if [ $rc = 75 ]; then
    n75=$((n75 + 1)); k=$((k - 1)); say "$tag: the box or its lock is busy (75), try $n75: $(grep -a . $C/$tag.log $C/$tag.occ 2> /dev/null | tail -n 1 | cut -c1-200)"
    [ $n75 -ge ${T1803_BUSY_TRIES:-3} ] && break
    sleep 120; continue
  fi
  secs=$(grep -ao "end $tag after [0-9]* s" $C/$tag.log | tail -n 1 | grep -o '[0-9]* s$' | tr -dc 0-9)
  ld=$(grep -ao "end $tag after [0-9]* s, rc [0-9]*, load [0-9.]*" $C/$tag.log | tail -n 1 | grep -o '[0-9.]*$')
  say "$tag rc=$rc, job ${secs:-?} s, $((t1 - t0)) s with the wait for the lock and the pull, box load ${ld:-?}: $(grep -a 'job1803 ' $C/$tag.log | tail -n 1 | cut -c1-220)"
  grep -a 'job1803 .*start \|job1803 .*: proc \|A1783 kept\|A1783 loaded\|A1783 build\|A1783 stopped\|chain1803 pull' $C/$tag.log | cut -c1-240 | tail -n 36
  [ -n "$secs" ] && $P/harness/bin/fasth3-box-hours add $BOX 1803 $secs "ErosMax split recipe with a voice on the landing head, $LABEL ($PN)${BLD:+ (leaf build on)}, direct run $tag under the lane lock, rc $rc, box load1 ${ld:-?}" > /dev/null 2>&1
  h=$(grep -ao 'chain1803 lock held at [0-9]*' $C/$tag.log | head -n 1 | grep -o '[0-9]*$')  # the wait for the lock alone
  w=$(( (${h:-$t1} - t0) / 60 )); [ $w -ge 5 ] && $P/harness/bin/fasth3-box-hours add --wait $BOX 1803 $w "the lane lock was held by other jobs before $tag" > /dev/null 2>&1
  $TTP progress report result --key "t1803-$tag" "$BOX job $tag rc=$rc: $(grep -a 'job1803 ' $C/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  [ $rc = 255 ] && { say "ssh was lost during $tag; the next job continues from the clips on the box"; rc=7; }
  [ $rc = 0 ] && break
  [ $rc = 7 ] && continue
  say "$tag failed (rc $rc); first error lines and the last 20 lines:"; grep -av '^chain1803 pull' $C/$tag.log | tail -n 26 | cut -c1-300
  say "CHAIN_END rc=6 job $tag failed on $BOX"; exit 6
done
[ $rc = 75 ] && { say "CHAIN_END rc=75 the box or its lock stayed busy"; exit 75; }
[ $rc = 0 ] && { say "CHAIN_END rc=0 every process of $PN done on $BOX in $k job(s): $(ls $O | grep -c 'mp4$') mp4 and $(ls $O | grep -c 'wav$') wav in $O"; exit 0; }
say "CHAIN_END rc=7 plan not done after $k jobs on $BOX${BLD:+ (leaf build on: a send that writes the leaf renders nothing)}"; exit 7
