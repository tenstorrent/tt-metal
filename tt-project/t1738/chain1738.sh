#!/bin/bash
# FastH3 task 1738 (order o690): the pair of the Flash table floor at 79872 (head) against the parent's table (base arm
# of drive_flash1738.py), as direct runs under `ttp lock yyz2-d30u08` (bin/job1738.sh there), body 570 s, never more.
# T1738_KEY names the tasks file t1738-<key>.env and the label, T1738_PLAN the clips. A job that stops on time is sent
# again with a new tag: the driver skips the clips it has. Rows reach $O only after the short-prompt clip of seed 44
# equals the lanes' twin by bytes (latent 4f8fb198efee2097, frames 1130b80fcce284ad).
#   CHAIN_END rc: 0 plan done, twin equal; 6 a job failed; 7 not done after 4 jobs; 8 twin differs; 9 a job hung;
#   75 the box or its lock stayed busy.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/flash-floor-79872
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
if [ "${1:-}" = _job ]; then K=$3; PLAN=$4; else K=${T1738_KEY:?}; PLAN=${T1738_PLAN:?}; fi
LABEL=t1738-$K
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; TTP=$P/harness/bin/ttp
IN=$D/out/in-$K; O=$D/out/$K; C=$D/chain
say() { echo "[chain1738] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
if [ "${1:-}" = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1738.sh flash "$2" 570 $LABEL $PLAN t1738-$K.env; rc=$?
  if [ $rc = 255 ]; then for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done; fi
  exit $rc
fi
mkdir -p $IN $O $C
pull() {  # pull <tag>: the records, the clips that are rows (no warm-up clip) and the job's own log lines
  nice -n 19 rsync -a --timeout=120 -e "$SSH" --exclude='*.tmp.mp4' --include="$LABEL-*.json" --include="$LABEL-[nbceqr]*.mp4" --exclude='*' $BOX:$T/out/$LABEL/ $IN/ || say "pull rc=$?"
  $SSH $BOX "grep -aE 'T1205|T1713 |packed sequence|h3 bucket ladder|Error|Traceback|FAILED|refus' $T/jobs/$1/flash.log | tail -n 90 | cut -c1-300" > $C/$1.flash.tail 2>&1 || say "tail of $1 rc=$?"
}
twin() {  # 0 equal by bytes, 1 differs, 2 no record yet
  python3 - $IN/$LABEL-ex4s-n243-f6-e-s44.json <<'PY'
import json, os, sys
p = sys.argv[1]
if not os.path.exists(p):
    print("TWIN yyz2-d30u08 NO_STOCK_S44_RECORD"); sys.exit(2)
r = json.load(open(p))
ok = str(r.get("latent_sha256", "")).startswith("4f8fb198efee2097") and str(r.get("frames_sha256", "")).startswith("1130b80fcce284ad")
print("TWIN yyz2-d30u08", "BYTES_EQUAL" if ok else "DIFFERS", "latent", str(r.get("latent_sha256"))[:16], "frames", str(r.get("frames_sha256"))[:16], "(the lanes' twin at trees with a3bcb6465a02: 4f8fb198efee2097, 1130b80fcce284ad)")
sys.exit(0 if ok else 1)
PY
}
k=0; n75=0; rc=7; tw=2
while [ $k -lt 4 ]; do
  k=$((k + 1)); tag=t1738k$K$k-$(date +%H%M%S)
  timeout 40 $TTP occupancy $BOX --step test > $C/$tag.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
  if [ $rc = 0 ]; then
    t0=$(date +%s)
    $TTP lock --timeout 600 $BOX -- $P/t1738/chain1738.sh _job $tag $K $PLAN > $C/$tag.log 2>&1; rc=$?
    t1=$(date +%s)
  elif [ $rc != 75 ]; then
    say "$tag: occupancy check rc=$rc: $(tail -n 1 $C/$tag.occ | cut -c1-200)"; rc=75
  fi
  if [ $rc = 75 ]; then
    n75=$((n75 + 1)); k=$((k - 1)); say "$tag: the box or its lock is busy (75), try $n75: $(grep -a . $C/$tag.log $C/$tag.occ 2> /dev/null | tail -n 1 | cut -c1-200)"
    [ $n75 -ge ${T1738_BUSY_TRIES:-3} ] && break
    sleep 120; continue
  fi
  secs=$(grep -ao "end $tag after [0-9]* s" $C/$tag.log | tail -n 1 | grep -o '[0-9]* s$' | tr -dc 0-9)
  say "$tag rc=$rc, job ${secs:-?} s, $((t1 - t0)) s with the wait for the lock: $(grep -a . $C/$tag.log | tail -n 1 | cut -c1-220)"
  grep -a 'job1738 .*start \|T1205 clip\|T1205 load' $C/$tag.log | cut -c1-240 | tail -n 12
  [ -n "$secs" ] && $P/harness/bin/fasth3-box-hours add $BOX 1738 $secs "Flash floor-79872 pair $K (order o690), direct run $tag under the lane lock, rc $rc" > /dev/null 2>&1
  w=$(( (t1 - t0 - ${secs:-0}) / 60 )); [ $w -ge 5 ] && $P/harness/bin/fasth3-box-hours add --wait $BOX 1738 $w "the lane lock was held by other jobs before $tag" > /dev/null 2>&1
  $TTP progress report result --key "t1738-$tag" "yyz2-d30u08 job $tag rc=$rc: $(grep -a . $C/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  [ $rc = 255 ] && { say "ssh was lost during $tag; the next job continues from the clips on the box"; rc=7; }
  pull $tag
  twin; tw=$?
  if [ $tw = 1 ]; then say "CHAIN_END rc=8 the short-prompt clip of seed 44 from $BOX differs from its lane twin: no row from this box counts"; exit 8; fi
  if [ $tw = 0 ]; then nice -n 19 rsync -a $IN/ $O/; say "twin equal: $(ls $O | grep -c 'json$') records and $(ls $O | grep -c 'mp4$') clips in $O"; fi
  [ $rc = 0 ] && break
  [ $rc = 7 ] && continue
  [ $rc = 9 ] && { say "CHAIN_END rc=9 HANG: $tag hung on $BOX and its driver was ended by pid; nothing more is sent there: $(grep -a HANG $C/$tag.log | tail -n 1 | cut -c1-200)"; exit 9; }
  say "$tag failed (rc $rc); first error lines and the last 20 lines:"; tail -n 26 $C/$tag.log | cut -c1-300
  say "CHAIN_END rc=6 job $tag failed on $BOX"; exit 6
done
[ $rc = 75 ] && { say "CHAIN_END rc=75 the box or its lock stayed busy"; exit 75; }
[ $rc = 0 ] && [ $tw = 0 ] && { say "CHAIN_END rc=0 plan done on $BOX in $k job(s), twin equal by bytes"; exit 0; }
[ $rc = 0 ] && { say "CHAIN_END rc=8 plan done but the twin record is missing"; exit 8; }
say "CHAIN_END rc=7 plan not done after $k jobs on $BOX"; exit 7
