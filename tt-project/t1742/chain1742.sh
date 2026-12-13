#!/bin/bash
# t1713 chain k, blx04 side: Flash's low-res-first arms against stock on yyz2-c21u08, a FastH3 lane with no broker:
# each job is a direct run under `ttp lock yyz2-c21u08` (bin/job1713.sh flash <tag> 570 t1713-<arm> <plan>
# t1713ab-<arm>.env; body 570 s at most, the driver stops at its deadline and a new tag goes on with whole pairs).
# In a job the driver in/t1713/drive_flash1713.py renders stock and the arm in the same process, pair by pair (warm
# stock, warm arm, then seeds 44, 42, 43 as stock, arm): both arms of the A/B in one job on one box. After each job
# the records and clips are pulled here, the job's stock seed-44 clip is set against its blx04 twin by bytes, and one
# line per clip is printed. It judges nothing. An arm whose `done` file is on the box is collected and not sent again.
# CHAIN_END rc: 0 every arm had its jobs, 6 a job failed before the model loaded (nothing more sent), 8 the twin
# differs (no row from this box counts), 9 a job hung (its driver ended by pid, nothing more sent), 75 the box or its
# lock stayed busy.
# Usage: ttp detach --idle-ok "waits on yyz2-c21u08 jobs" --step none chain1742 -- bash tt-project/t1742/chain1742.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1742
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43; CLIP=ex4s-n243-f6-e-s44
ARMS=${T1742_ARMS:-"h1"}; SENDS=${T1742_SENDS:-4}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; TTP=$P/harness/bin/ttp; C=$D/chain
export TTP_TASK_ID=${TTP_TASK_ID:-1742}
say() { echo "[chain1742] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
if [ "${1:-}" = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1713.sh flash "$2" 570 "$3" $PLAN "$4"; rc=$?
  if [ $rc = 255 ]; then for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done; fi
  exit $rc
fi
mkdir -p $C $D/out
collect() {  # collect <label> [<tag>]: records first (small), then the row clips (no warm-up clip), then the log's tail
  local label=$1 o=$D/out/c21-$1
  mkdir -p $o
  nice -n 19 rsync -a --timeout=120 -e "$SSH" --include='*.json' --exclude='*' $BOX:$T/out/$label/ $o/ || say "pull records rc=$?"
  nice -n 19 rsync -a --timeout=300 -e "$SSH" --exclude='*.tmp.mp4' --exclude="$label-w*" --include='*.mp4' --exclude='*' $BOX:$T/out/$label/ $o/ || say "pull clips rc=$?"
  [ -n "${2:-}" ] && { $SSH $BOX "grep -aE 'T1205|T1713 |packed sequence|Error|Traceback|FAILED|refus|OutOfTime' $T/jobs/$2/flash.log | tail -n 60 | cut -c1-300; echo ---; tail -n 20 $T/jobs/$2/flash.log | cut -c1-300" > $C/$2.flash.tail 2>&1 || say "tail of $2 rc=$?"; }
}
rows() {  # one line per clip record, then the twin by bytes: 0 equal, 1 differs, 2 no record yet. Nothing judged.
  python3 - "$D/out/c21-$1" "$1" "$CLIP" <<'PY'
import glob, json, os, sys
d, label, clip = sys.argv[1:4]
for p in sorted(glob.glob(os.path.join(d, label + "-*.json"))):
    try:
        r = json.load(open(p))
    except Exception as e:
        print("ROWREC", os.path.basename(p), "unreadable", e); continue
    if "call_s" not in r:
        continue
    host = r.get("host") or {}
    print("ROWREC", os.path.basename(p)[:-5], "arm=%s" % r.get("arm"), "call_s=%s" % r.get("call_s"), "steps=%d" % len(r.get("step_t") or []),
          "first_of_kind=%s" % r.get("first_of_kind_in_process"), "job=%s" % r.get("job", ""), "load=%s" % (host.get("loadavg") or host.get("load") or ""),
          "latent=%s" % str(r.get("latent_sha256"))[:16], "frames=%s" % str(r.get("frames_sha256"))[:16])
p = os.path.join(d, "%s-%s.json" % (label, clip))
if not os.path.exists(p):
    print("TWIN yyz2-c21u08", label, "NO_STOCK_S44_RECORD"); sys.exit(2)
r = json.load(open(p))
ok = str(r.get("latent_sha256", "")).startswith("9e4ba95f7a2ecf18") and str(r.get("frames_sha256", "")).startswith("0b9816e082610250")
print("TWIN yyz2-c21u08", label, "BYTES_EQUAL" if ok else "DIFFERS", "latent", str(r.get("latent_sha256"))[:16], "frames", str(r.get("frames_sha256"))[:16], "(the twin from blx04: 9e4ba95f7a2ecf18, 0b9816e082610250)")
sys.exit(0 if ok else 1)
PY
}
say "chain1742 starts: box $BOX, arms $ARMS, plan $PLAN, up to $SENDS jobs an arm"
first=1
for arm in $ARMS; do
  label=t1742-$arm; more=t1742ab-$arm.env; n=0; n75=0; armrc=7
  if $SSH $BOX "test -e $T/out/$label/done"; then
    say "$arm: its done file is on the box; collected, nothing sent"; collect $label; rows $label; say "ARM_END $arm rc=0 jobs=0"; continue
  fi
  while [ $n -lt $SENDS ]; do
    n=$((n + 1)); tag=t1742k$arm$n-$(date +%H%M%S)
    $TTP occupancy $BOX --step test > $C/$tag.occ 2>&1; rc=$?
    if [ $rc = 0 ]; then
      t0=$(date +%s)
      $TTP lock --timeout 1500 $BOX -- $P/t1742/chain1742.sh _job $tag $label $more > $C/$tag.log 2>&1; rc=$?
      t1=$(date +%s)
    elif [ $rc != 75 ]; then
      say "$tag: occupancy check rc=$rc: $(tail -n 1 $C/$tag.occ | cut -c1-200)"; rc=75
    fi
    if [ $rc = 75 ]; then
      n75=$((n75 + 1)); n=$((n - 1)); say "$tag: the box or its lock is busy (75), try $n75: $(grep -a . $C/$tag.log $C/$tag.occ 2> /dev/null | tail -n 1 | cut -c1-200)"
      [ $n75 -ge 4 ] && { say "CHAIN_END rc=75 the box or its lock stayed busy at arm $arm"; exit 75; }
      sleep 120; continue
    fi
    secs=$(grep -ao "end $tag after [0-9]* s" $C/$tag.log | tail -n 1 | grep -o '[0-9]* s$' | tr -dc 0-9)
    say "$tag ($arm, job $n) rc=$rc, job ${secs:-?} s, $((t1 - t0)) s with the wait for the lock: $(grep -a . $C/$tag.log | tail -n 1 | cut -c1-220)"
    grep -a 'job1713 .*start \|T1205 load' $C/$tag.log | cut -c1-240 | tail -n 4
    [ -n "$secs" ] && $P/harness/bin/fasth3-box-hours add $BOX 1742 $secs "Flash A/B stock against $arm, direct run $tag under the lane lock, rc $rc" > /dev/null 2>&1
    w=$(( (t1 - t0 - ${secs:-0}) / 60 )); [ $w -ge 5 ] && $P/harness/bin/fasth3-box-hours add --wait $BOX 1742 $w "the lane lock was held by other jobs before $tag" > /dev/null 2>&1
    $TTP progress report result --key "c21-$tag" "yyz2-c21u08 job $tag rc=$rc: $(grep -a . $C/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
    [ $rc = 255 ] && { say "ssh was lost during $tag; the next job continues from the clips on the box"; rc=7; }
    collect $label $tag; rows $label; tw=$?
    [ $tw = 1 ] && { say "CHAIN_END rc=8 the stock clip of seed 44 from $BOX differs from its blx04 twin: no row from this box counts"; exit 8; }
    if [ $first = 1 ] && [ $tw = 0 ]; then first=0; say "FIRST_TWIN_EQUAL $tag"; fi
    [ $rc = 9 ] && { say "CHAIN_END rc=9 HANG: $tag hung on $BOX and its driver was ended by pid; nothing more is sent there"; exit 9; }
    [ $rc = 0 ] && { armrc=0; break; }
    [ $rc = 7 ] && continue
    # a job that failed after the model loaded is the arm's own failure: the next arm goes on; before the load it
    # may be the box: the chain ends and nothing more is sent
    say "$tag failed (rc $rc); the last lines of its log:"; tail -n 24 $C/$tag.log | cut -c1-300
    grep -aq 'T1205 loaded in\|T1205 load ' $C/$tag.flash.tail $C/$tag.log 2> /dev/null || { say "CHAIN_END rc=6 $tag failed before the model loaded: nothing more is sent to $BOX"; exit 6; }
    say "ARM_FAILED $arm $tag (after the load; the next arm goes on)"; armrc=6; break
  done
  say "ARM_END $arm rc=$armrc jobs=$n"
done
say "CHAIN_END rc=0 every arm had its jobs ($ARMS)"; exit 0
