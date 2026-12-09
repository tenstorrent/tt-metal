#!/bin/bash
# t1612 chain, blx04 side. Waits for blx04's build of ltx-rt a29b7b89691c, stages it to yyz2-c21u08 (stage1612.sh),
# then sends the clips of two labels, each job as its own direct run under `ttp lock yyz2-c21u08` (the lock is free
# for the other tasks between jobs): t1612-flash (Flash, 6 forwards: served, decoder fidelity off, text rung off,
# low-res) and t1612-hf (8-step HyperFlow: served, low-res, Sol). A job that stops on time is sent again; the clips
# made stay. Records, clips, logs and the lossless frames come back to $D/out/<label>. It judges nothing.
# Usage: ttp detach chain1612 --idle-ok "waits on yyz2-c21u08 jobs" -- tt-project/t1612/chain1612.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
# the lane (yyz2-c21u08 unless BOX1612, T1612 and D1612 name another: yyz2-d30u08 with its own state folder on blx04)
BOX=${BOX1612:-yyz2-c21u08}; T=${T1612:-/mnt/raid/smarton/fasth3-c21u08}; KEY=${BOX#yyz2-}; KEY=${KEY%u08}
export BOX1612=$BOX T1612=$T
D=${D1612:-/home/smarton/fasth3/data/t1612}; B0=/home/smarton/fasth3/data/builds/a29b7b89691c
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
FL=t1612-flash; HL=t1612-hf
# the plans, each on one line (stage1612.sh reads these two lines for its check). A token: [w = warm-up, no row]
# [h = 8-step HyperFlow] <scene>s-n<frames>-f<forwards>-<t text | a start picture>-s<seed>[-<arm: d l a r, none = served>]
PLAN_FLASH=wmos-n243-f6-t-s43,wmos-n243-f6-t-s45,mos-n243-f6-t-s42,mos-n243-f6-t-s44,wmos-n243-f6-t-s43-d,mos-n243-f6-t-s42-d,mos-n243-f6-t-s44-d,mos-n243-f6-t-s43,mos-n243-f6-t-s43-d,mos-n243-f6-t-s45,mos-n243-f6-t-s45-d,wmos-n243-f6-t-s43-r,mos-n243-f6-t-s42-r,mos-n243-f6-t-s44-r,wex4s-n243-f6-a-s45,ex4s-n243-f6-a-s42,ex4s-n243-f6-a-s43,ex4s-n243-f6-a-s44,wmos-n243-f6-t-s43-l,mos-n243-f6-t-s44-l,wex4s-n243-f6-a-s45-l,ex4s-n243-f6-a-s44-l
PLAN_HF=whmos-n243-f8-t-s43,hmos-n243-f8-t-s42,hmos-n243-f8-t-s44,whmos-n243-f8-t-s43-l,hmos-n243-f8-t-s42-l,hmos-n243-f8-t-s44-l,whmos-n243-f8-t-s43-a,hmos-n243-f8-t-s42-a,hmos-n243-f8-t-s44-a,whex4s-n243-f8-a-s45,hex4s-n243-f8-a-s42,hex4s-n243-f8-a-s43,whex4s-n243-f8-a-s45-l,hex4s-n243-f8-a-s42-l,hex4s-n243-f8-a-s43-l,whex4s-n243-f8-a-s45-a,hex4s-n243-f8-a-s42-a,hex4s-n243-f8-a-s43-a
[ -z "${PLANF1612:-}" ] || PLAN_FLASH=$PLANF1612  # another Flash plan for this lane (the seconds rows of the quiet lane)
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

if [ "${1:-}" = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box (it ends by
  # itself inside its budget), so the other side never starts on chips our job still holds
  shift
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1612.sh flash "$@"; rc=$?
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi
mkdir -p $D/chain $D/out

# 0. blx04's build of the commit (at most 45 min), then the stage: tree, build, driver, job script, env files, check
for i in $(seq 91); do
  [ -e $B0/.fh-build-ok ] && break
  [ $i = 91 ] && { say "CHAIN_FAIL build: no $B0/.fh-build-ok after 45 min"; exit 1; }
  sleep 30
done
say "build: $B0/.fh-build-ok is there"
$P/t1612/stage1612.sh > $D/chain/stage.log 2>&1; rc=$?
if [ $rc != 0 ] || ! grep -q '^STAGE_OK$' $D/chain/stage.log; then
  say "CHAIN_FAIL stage: rc=$rc: $(grep -a . $D/chain/stage.log | tail -n 2 | tr '\n' ' ' | cut -c1-300)"; exit 1
fi
say "stage: $(grep -a IMPORT_OK $D/chain/stage.log | tail -n 1 | cut -c1-200)"

job() {  # job <tag> <label> <plan> [env file under tasks/]: 0 done, 7 stopped on time, 255 ssh lost, else failed
  local tag=$1 rc n=0; shift
  echo $tag >> $D/chain/$1.tags
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { say "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; return 90; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock $BOX -- $P/t1612/chain1612.sh _job $tag 570 "$@" > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 24 ] && break
    say "$tag: the box or its lock is busy (75), try $n; again in 5 min"; sleep 300
  done
  say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  $P/harness/bin/ttp progress report result --key "$KEY-$tag" "$BOX job $tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  return $rc
}

run() {  # run <tag prefix> <most jobs> <label> <plan> [env file]: sends the job again while it stops on time. The
  # tags (1612f1-<time>, 1612h1-<time>) name the job folders under $T/jobs, which every task on the box shares
  local pre=$1 most=$2 i=0 rc; shift 2
  $SSH $BOX "test -e $T/out/$1/done" && { say "$1: done already"; return 0; }
  while :; do
    i=$((i + 1)); job $pre$i-$(date +%H%M%S) "$@"; rc=$?
    [ $rc = 0 ] && { say "$1: all clips exist after $i jobs"; return 0; }
    { [ $rc = 7 ] || [ $rc = 255 ]; } && [ $i -lt $most ] && continue
    say "FAILED $1: job $i of at most $most ended rc=$rc"; return 1
  done
}

fetch() {  # fetch <label>: its records, clips and job logs, back to $D/out/<label>; a failure is said, nothing more
  local L=$1 tag
  mkdir -p $D/out/$L
  "${RS[@]}" --exclude='*.tmp.mp4' --include='*.json' --include='results.jsonl' --include='setup.jsonl' --include='*.mp4' --exclude='*' \
    $BOX:$T/out/$L/ $D/out/$L/ > $D/chain/fetch-$L.log 2>&1 || say "fetch $L: rsync rc=$?: $(tail -n 1 $D/chain/fetch-$L.log | cut -c1-200)"
  for tag in $(sort -u $D/chain/$L.tags 2> /dev/null); do
    "${RS[@]}" $BOX:$T/jobs/$tag/flash.log $D/out/$L/$tag.flash.log >> $D/chain/fetch-$L.log 2>&1 || true
  done
  say "fetch $L: $(ls $D/out/$L | grep -c '\.mp4$') clips, $(ls $D/out/$L | grep -c '\.flash\.log$') job logs in $D/out/$L"
}

frames() {  # frames <label>: the lossless frames of its row clips (376 M each); a warm-up clip's name starts <label>-w
  local L=$1
  mkdir -p $D/out/$L/frames
  "${RS[@]}" --exclude="$L-w*" --include='*.yuv' --exclude='*' $BOX:$T/out/$L/frames/ $D/out/$L/frames/ > $D/chain/frames-$L.log 2>&1 \
    || say "frames $L: rsync rc=$?: $(tail -n 1 $D/chain/frames-$L.log | cut -c1-200)"
  say "frames $L: $(ls $D/out/$L/frames | grep -c '\.yuv$') files, $(du -sh $D/out/$L/frames | cut -f1)"
}

# 1. Flash, 6 forwards (extra rung 75776 for the start-picture clips); 2. its records back and the decode rows as a note
F=0; run 1612f 6 $FL $PLAN_FLASH t1612-flash.env || F=1
fetch $FL
LINE=$(python3 $P/t1612/decode1612.py $D/out/$FL 2> $D/chain/decode.err | tail -n 1 | cut -c1-900) || LINE=
say "decode rows: ${LINE:-none read ($(tail -n 1 $D/chain/decode.err 2> /dev/null | cut -c1-160))}"
case $LINE in
''|'no rows'*) ;;
*) $P/harness/bin/ttp note "ROWS: $LINE" > $D/chain/note.log 2>&1 || say "the ROWS note was not sent: $(tail -n 1 $D/chain/note.log | cut -c1-200)" ;;
esac
say "FLASH_ROWS_READY"

# 3. the 8-step HyperFlow clips. Every job carries T1588_BUILD=1 (t1612-hfbuild.env): while the adapter's transformer
# leaf is missing a job writes it and stops on time (exit 7, sent again; the part written stays); once the leaf is
# there the same switch changes nothing and the jobs render. Without the switch a missing leaf fails the job.
H=0
if [ "${HF1612:-1}" = 0 ]; then
  say "$HL: not sent to $BOX (HF1612=0): the 8-step clips go to the quiet lane"
elif $SSH $BOX "test -e $T/DONE-transformer && test -e $T/DONE-adapters && test -s $T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors"; then
  run 1612h 12 $HL $PLAN_HF t1612-hfbuild.env || H=1
else
  say "FAILED $HL: the box has no checked base transformer or 8-step adapter (DONE-transformer, DONE-adapters); no job sent"; H=1
fi

# 4. its records back, then the lossless frames of the row clips of both labels
[ "${HF1612:-1}" = 0 ] || fetch $HL
say "HF_ROWS_READY"
[ "${FRAMESF1612:-1}" = 0 ] || frames $FL
[ "${HF1612:-1}" = 0 ] || frames $HL
say "FRAMES_READY"
if [ $F = 0 ] && [ $H = 0 ]; then say "CHAIN_DONE"; exit 0; fi
say "CHAIN_FAIL$([ $F = 0 ] || echo " $FL")$([ $H = 0 ] || echo " $HL"): see the FAILED lines above"
exit 1
