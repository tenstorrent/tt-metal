#!/bin/bash
# t1747, blx04 side: the ONE device job on the landed tip, on yyz2-d35u02 as a direct run under `ttp lock yyz2-d35u02`
# (bin/job1747.sh there = job1731.sh with the driver in/t1747/drive_flash1738.py), body 570 s, never more, no reset by
# us. Clips: the short-prompt clip at 77824 (must equal the lanes' twin by bytes) and the served-length first+last clip
# (padded 79872, seed 44), each after its warm-up clip. One job, then the lock is released; no second try from here.
# Exit: 0 pass; 8 twin differs; 75 box or lock busy, nothing ran; else the job's rc (records in $D/tip).
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1747/tip
BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02; LABEL=t1747-tip
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,wnex4s-n243-f6-e-s44,nex4s-n243-f6-e-s44
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; TTP=$P/harness/bin/ttp
say() { echo "[tip1747] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
if [ "${1:-}" = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1747.sh flash "$2" 570 $LABEL $PLAN t1747-tip.env; rc=$?
  if [ $rc = 255 ]; then for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done; fi
  exit $rc
fi
mkdir -p $D; tag=t1747tip-$(date +%H%M%S)
timeout 40 $TTP occupancy $BOX --step test > $D/$tag.occ 2>&1 || { say "TIP_END rc=75 occupancy: $(tail -n 1 $D/$tag.occ | cut -c1-200)"; exit 75; }
$P/t1731/gate1731.sh > $D/$tag.gate 2>&1 || { say "TIP_END rc=75 gate: $(tail -n 1 $D/$tag.gate | cut -c1-200)"; exit 75; }
t0=$(date +%s)
$TTP lock --timeout 600 $BOX -- $P/t1747/tip1747.sh _job $tag > $D/$tag.log 2>&1; rc=$?
t1=$(date +%s)
secs=$(grep -ao "end $tag after [0-9]* s" $D/$tag.log | tail -n 1 | grep -o '[0-9]* s$' | tr -dc 0-9)
say "$tag rc=$rc, job ${secs:-?} s, $((t1 - t0)) s with the wait for the lock: $(grep -a . $D/$tag.log | tail -n 1 | cut -c1-220)"
grep -a 'job1747 .*start \|T1205 clip\|T1205 load' $D/$tag.log | cut -c1-240 | tail -n 12
[ -n "$secs" ] && $P/harness/bin/fasth3-box-hours add $BOX 1747 $secs "Flash floor-79872 landed tip b81e9c0ca24f (order o690), direct run $tag under the lane lock, rc $rc" > /dev/null 2>&1
if [ $rc = 75 ] && [ -z "$secs" ]; then say "TIP_END rc=75 the box or its lock is busy, nothing ran"; exit 75; fi
nice -n 19 rsync -a --timeout=120 -e "$SSH" --include="$LABEL-*.json" --exclude='*' $BOX:$T/out/$LABEL/ $D/ || say "pull rc=$?"
$SSH $BOX "grep -aE 'T1205|T1713 |packed sequence|h3 bucket ladder|Error|Traceback|FAILED|refus' $T/jobs/$tag/flash.log | tail -n 90 | cut -c1-300; echo LAST20; tail -n 20 $T/jobs/$tag/flash.log | cut -c1-300" > $D/$tag.flash.tail 2>&1 || say "tail of $tag rc=$?"
python3 - $D $LABEL $tag <<'PY' | tee $D/$tag.verdict
import json, os, sys
d, label, tag = sys.argv[1:4]
def rec(clip):
    p = os.path.join(d, f"{label}-{clip}.json")
    if not os.path.exists(p): return None
    r = json.load(open(p)); return r if r.get("job") == tag else None
s, n = rec("ex4s-n243-f6-e-s44"), rec("nex4s-n243-f6-e-s44")
bad = 0
if s is None: print("TWIN yyz2-d35u02 NO_RECORD of this job"); bad = 2
else:
    ok = str(s.get("latent_sha256", "")).startswith("4f8fb198efee2097") and str(s.get("frames_sha256", "")).startswith("1130b80fcce284ad")
    print("TWIN yyz2-d35u02", "BYTES_EQUAL" if ok else "DIFFERS", "latent", str(s.get("latent_sha256"))[:16], "frames", str(s.get("frames_sha256"))[:16], "sound", str(s.get("audio_sha256"))[:16], "bucket", s.get("bucket"), "tree", str(s.get("tree"))[:12], "(the lanes' twin: 4f8fb198efee2097, 1130b80fcce284ad, e72f3fe53ece761c)")
    if not ok: bad = 8
if n is None: print("SERVED yyz2-d35u02 NO_RECORD of this job"); bad = bad or 2
else:
    st = n.get("step_t") or []; fw = [round(b - a, 3) for a, b in zip(st, st[1:])]
    steady = round(sum(fw) / len(fw), 3) if fw else None
    fast = n.get("bucket") == 79872 and 9984 in (n.get("floor_rows_run") or []) and n.get("rows_pins_run") is True
    print("SERVED yyz2-d35u02", "FAST_ENTRY" if fast else "NOT_FAST", "steady forward", steady, "s", fw, "call", n.get("call_s"), "s bucket", n.get("bucket"), "rows", n.get("request_rows"), "floor rows run", n.get("floor_rows_run"), "pins", n.get("rows_pins_run"), "kernel builds", n.get("programs_built"), "load1", round((n.get("host") or {}).get("load1", -1), 1), "tree", str(n.get("tree"))[:12], "latent", str(n.get("latent_sha256"))[:16], "frames", str(n.get("frames_sha256"))[:16], "(d30u08 head clip of the pair: 8f004a96d0492eb7, c5227d37e9857f6f; 2.27 s)")
    if not fast or steady is None or steady > 2.36: bad = bad or 6
sys.exit(bad)
PY
v=${PIPESTATUS[0]}
[ $rc = 0 ] && rc=$v
[ $rc = 0 ] || { say "first error lines and the last 20 lines of $tag:"; tail -n 26 $D/$tag.log | cut -c1-300; }
say "TIP_END rc=$rc job $tag"; exit $rc
