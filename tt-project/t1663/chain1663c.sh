#!/bin/bash
# chain1663c.sh: the compare of the stage check on the lane host (task 1663).
# Coordinator update of 13:20 EST 12-09: no CPU step of this task on the project host; the compare runs on
# yyz2-d30u08's host under its own `ttp lock`, at nice 19. chain1663b.sh keeps the device jobs and the fetch of the
# dumps; its own compare step is refused on the project host by cmp1663.py's guard (it then ends `FAILED: compare`).
#   1. stage to the lane: the compare scripts and the first arm's numbers (in/t1663/cmp/), the reference's compare
#      files of task 1542 (in/t1663/ref/: record.json, forward00-03.pt, final-latent-video.pt, text-state.pt; 312 MB)
#   2. wait until the three arms of chain1663b's job have their arm.json on the lane (or chain1663b ended without them)
#   3. under the lane's lock: cmplane1663.sh (cmp1663.py per arm, cmp1663b.py; 4 threads, nice 19, no device)
#   4. fetch out/t1663/cmp/ -> $D/lane-cmp/ (CMP-1663b.txt's last line starts `STAGE: `)
# Ends with `CHAIN1663C DONE ...` (exit 0) or `CHAIN1663C FAILED: <what>` (exit 1).
# Usage: ttp detach chain1663c --idle-ok "waits on the lane job" -- bash /home/smarton/fasth3/tt-metal/tt-project/t1663/chain1663c.sh <chain1663b's rc file>
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1663; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; LOCK=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1663; CD=$D/chainc; OUT=$D/lane-cmp
REF=/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44
BRC=${1:?the rc file of chain1663b}
ARMS="lxr-fl-b lxr-fl-refenc lxr-fl-ref4"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
rs() {  # rs <what> <rsync args...>: 40 tries, 15 s apart
  local what=$1 i; shift
  for i in $(seq 40); do
    "${RS[@]}" "$@" >> $CD/rsync.log 2>&1 && return 0
    sleep 15
  done
  say "$what: rsync failed 40 times: $(tail -n 1 $CD/rsync.log | cut -c1-200)"; return 1
}
have() {
  local n
  n=$($SSH $BOX "for a in $ARMS; do [ -e $T/out/t1663/\$a/arm.json ] && echo \$a; done | wc -l" 2>/dev/null) || return 255
  echo "${n:-0}"
}
mkdir -p $CD $OUT
[ -s $D/cmp1663-lxr-fl.json ] || { say "CHAIN1663C FAILED: no $D/cmp1663-lxr-fl.json"; exit 1; }

ok=; for i in $(seq 20); do $SSH $BOX "mkdir -p $T/in/t1663/cmp $T/in/t1663/ref" 2>> $CD/rsync.log && { ok=1; break; }; sleep 15; done
[ -n "$ok" ] || { say "CHAIN1663C FAILED: the lane did not answer for the folders"; exit 1; }
rs scripts $H/cmp1663.py $H/cmp1663b.py $H/cmplane1663.sh $D/cmp1663-lxr-fl.json $BOX:$T/in/t1663/cmp/ || { say "CHAIN1663C FAILED: the scripts did not reach the lane"; exit 1; }
rs reference $REF/record.json $REF/forward00.pt $REF/forward01.pt $REF/forward02.pt $REF/forward03.pt \
  $REF/final-latent-video.pt $REF/text-state.pt $BOX:$T/in/t1663/ref/ || { say "CHAIN1663C FAILED: the reference's compare files did not reach the lane"; exit 1; }
say "staged: compare scripts and the reference's compare files"

got=0
for try in $(seq 300); do  # up to 150 min
  g=$(have) && got=$g
  [ "$got" = 3 ] && break
  if [ -e "$BRC" ]; then
    for i in 1 2 3; do g=$(have) && { got=$g; break; }; sleep 15; done
    [ "$got" = 3 ] && break
    say "CHAIN1663C FAILED: chain1663b ended (rc $(cat $BRC)) with $got of 3 arms on the lane: $(tail -n 1 $P/state/runs/6352/chain1663b.log | cut -c1-200)"; exit 1
  fi
  sleep 30
done
[ "$got" = 3 ] || { say "CHAIN1663C FAILED: $got of 3 arms after 150 min"; exit 1; }
say "3 of 3 arms have their record"

rc=75
for try in $(seq 90); do
  $TTP occupancy $BOX --step test > $CD/cmp.occ 2>&1; rc=$?
  [ $rc = 0 ] || [ $rc = 75 ] || { say "CHAIN1663C FAILED: occupancy check rc=$rc: $(tail -n 1 $CD/cmp.occ | cut -c1-200)"; exit 1; }
  if [ $rc = 0 ]; then
    $TTP lock $LOCK -- $SSH $BOX "bash $T/in/t1663/cmp/cmplane1663.sh $T" > $CD/cmp.log 2>&1; rc=$?
  fi
  [ $rc = 75 ] || [ $rc = 255 ] || break
  say "compare: rc $rc, try $try: $(tail -n 1 $CD/cmp.log 2>/dev/null | cut -c1-160)"; sleep 60
done
say "compare on the lane: rc=$rc: $(tail -n 1 $CD/cmp.log | cut -c1-500)"
rs "fetch tables" $BOX:$T/out/t1663/cmp/ $OUT/ || { say "CHAIN1663C FAILED: the tables were not fetched (they are in $BOX:$T/out/t1663/cmp)"; exit 1; }
if [ $rc = 0 ] && grep -q '^STAGE: ' $OUT/CMP-1663b.txt; then
  say "CHAIN1663C DONE table $OUT/CMP-1663b.txt"; exit 0
fi
say "CHAIN1663C FAILED: compare rc=$rc (log $CD/cmp.log, tables $OUT)"; exit 1
