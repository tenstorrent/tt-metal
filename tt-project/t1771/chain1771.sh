#!/bin/bash
# FastH3 task 1771, blx04 side: one A/B pair of ErosMax or Mystic clips (a line of plans1771.txt) on a lane box, as
# direct runs under `ttp lock <box>` (bin/job1771.sh there), body 570 s, never more. Made from t1738/chain1738.sh.
#   chain1771.sh <yyz2-d30u08 | yyz2-d35u02> <label> <plan> [build]
#   chain1771.sh frames <box> <label>     (the rows' lossless frames, 376 MB a clip; only with T1771_FRAMES_OK=1)
# Up to 4 sends a call. Each: `ttp occupancy <box> --step test`, on yyz2-d35u02 also tt-project/t1731/gate1731.sh,
# then the job under the lock, the small files of <lane>/t1771/out/<label> back to data/t1771/out/<label> inside the
# hold (records, mp4, logs: no CPU step on the box while a device job of anyone runs), a box-hours row. A job that
# stops on time is sent again with a new tag: the driver skips the clips it has. `build`: a missing transformer leaf
# is written by the job (several sends) instead of refused.
# Twin: the plan's first clip must equal, by latent and frames hashes, task 1712's record of the same clip name
# (data/t1712/outA/<em-a|em-b|mys>/results.jsonl). If it differs: TWIN-MISMATCH in the label's folder, nothing more
# is sent (also not by a later call, until that file is removed).
#   CHAIN_END rc: 0 plan done, twin equal; 6 a job failed; 7 not done after 4 jobs; 8 twin differs or has no record;
#   75 the box or its lock stayed busy.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/stream-3p2
MODE=chain; case ${1:-} in _job|frames) MODE=$1; shift ;; esac
TAG=; if [ $MODE = _job ]; then TAG=${1:?tag}; shift; fi
BOX=${1:?box: yyz2-d30u08 or yyz2-d35u02}; LABEL=${2:?label}; PLAN=${3:-}; BLD=${4:-}
case $BOX in
yyz2-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
yyz2-d35u02) T=/mnt/raid/smarton/fasth3-d35u02 ;;
*) echo "chain1771: box yyz2-d30u08 or yyz2-d35u02"; exit 2 ;;
esac
case $LABEL in em-[a-z0-9]*|mys*) ;; *) echo "chain1771: label em-<x> (ErosMax) or mys<x> (Mystic)"; exit 2 ;; esac
case $LABEL in *[!a-z0-9-]*) echo "chain1771: label of a-z, 0-9 and -"; exit 2 ;; esac
case $PLAN in *[!a-z0-9,-]*) echo "chain1771: plan of tokens joined by commas"; exit 2 ;; esac
case $BLD in ''|build) ;; *) echo "chain1771: last word build, or nothing"; exit 2 ;; esac
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; TTP=$P/harness/bin/ttp
O=$D/out/$LABEL; C=$D/chain; R=$T/t1771/out/$LABEL
say() { echo "[chain1771] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
pull() {  # the records, the rows' mp4 and the logs; the lossless frames (frames/) stay on the box, see `frames`
  nice -n 19 timeout 150 rsync -a --timeout=60 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" --exclude='*.tmp.mp4' \
    --include='*.jsonl' --include='*.json' --include='*.mp4' --include='run.log' --include='done' --include='stopped' \
    --exclude='*' $BOX:$R/ $O/; echo "chain1771 pull rc=$?"
}
gate() {  # yyz2-d35u02 is a borrowed box: is a Quad test on it or waiting for it? (read only; 0 free)
  [ $BOX != yyz2-d35u02 ] || timeout 150 $P/t1731/gate1731.sh
}
mkdir -p $O $C
if [ $MODE = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box
  [ -n "$PLAN" ] || exit 2
  echo "chain1771 lock held at $(date +%s)"
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1771.sh run "$TAG" 570 $LABEL $PLAN t1771.env $BLD; rc=$?
  if [ $rc = 255 ]; then for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done; fi
  pull
  exit $rc
fi
if [ $MODE = frames ]; then
  # Over lane rule 6 (about 200 MB into blx04's copy queue): only on the caller's word. Under the lock, so that no
  # device job runs on the box beside the copy (lane rule 4); 540 s a call at most, a later call goes on (--partial).
  [ "${T1771_FRAMES_OK:-}" = 1 ] || { say "frames: 376 MB a clip, over lane rule 6; set T1771_FRAMES_OK=1 to copy them"; exit 2; }
  gate > $C/frames-$LABEL.gate 2>&1 || { say "frames: gate1731.sh says not now"; exit 75; }
  mkdir -p $O/frames
  $TTP lock --timeout 600 $BOX -- timeout 540 nice -n 19 rsync -a --partial --timeout=120 --bwlimit=${T1771_BWLIMIT_KB:-40000} \
    --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" $BOX:$R/frames/ $O/frames/; rc=$?
  say "frames rc=$rc: $(ls $O/frames | grep -c 'yuv$') yuv files, $(du -sh $O/frames | cut -f1) in $O/frames"
  exit $rc
fi
[ -n "$PLAN" ] || { echo "chain1771: no plan"; exit 2; }
FIRST=${PLAN%%,*}; case $LABEL in em-*) FIRST=em-$FIRST ;; *) FIRST=mys-$FIRST ;; esac
twin() {  # 0 equal by bytes, 1 differs, 2 no record of ours yet, 3 task 1712 has no record of that clip
  python3 - "$O/results.jsonl" "$FIRST" "$BOX" << 'PY'
import json, os, sys

ours, clip, box = sys.argv[1:4]


def first(path):  # the first whole row of that clip (it is rendered again in every process: one is enough)
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("clip") == clip and not r.get("error") and r.get("latent_sha256") and r.get("frames_sha256"):
                return r
    return None


b = src = None
for lab in ("em-a", "em-b", "mys"):
    p = f"/home/smarton/fasth3/data/t1712/outA/{lab}/results.jsonl"
    r = first(p)
    if r:
        b, src = r, p
if b is None:
    print(f"TWIN {box} NO_1712_RECORD of {clip}")
    sys.exit(3)
a = first(ours)
if a is None:
    print(f"TWIN {box} NO_RECORD_YET of {clip} (task 1712: latent {b['latent_sha256']}, frames {b['frames_sha256'][:16]}, {src})")
    sys.exit(2)
ok = a["latent_sha256"] == b["latent_sha256"] and a["frames_sha256"] == b["frames_sha256"]
print(f"TWIN {box} {'BYTES_EQUAL' if ok else 'DIFFERS'} {clip}: latent {a['latent_sha256']} frames {a['frames_sha256'][:16]}"
      f" (job {a.get('job')}, tree {str(a.get('tree'))[:12]}); task 1712: latent {b['latent_sha256']} frames"
      f" {b['frames_sha256'][:16]} (job {b.get('job')}, tree {str(b.get('overlay_commit'))[:12]}, {src})")
sys.exit(0 if ok else 1)
PY
}
[ -e $O/TWIN-MISMATCH ] && { say "CHAIN_END rc=8 $O/TWIN-MISMATCH is there: nothing is sent: $(head -n 1 $O/TWIN-MISMATCH | cut -c1-200)"; exit 8; }
TW=$C/$LABEL.TWIN-OK
if [ ! -s $TW ]; then
  twin > $C/$LABEL.twin 2>&1; tw=$?
  [ $tw = 3 ] && { say "CHAIN_END rc=8 $(cat $C/$LABEL.twin | cut -c1-200): the plan must start with a clip of task 1712; nothing sent"; exit 8; }
fi
k=0; n75=0; rc=7
while [ $k -lt 4 ]; do
  k=$((k + 1)); tag=t1771-$LABEL-$k-$(date +%H%M%S)
  timeout 40 $TTP occupancy $BOX --step test > $C/$tag.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
  if [ $rc = 0 ]; then gate >> $C/$tag.occ 2>&1 || rc=75; fi
  if [ $rc = 0 ]; then
    t0=$(date +%s)
    $TTP lock --timeout 600 $BOX -- $P/t1771/chain1771.sh _job $tag $BOX $LABEL $PLAN $BLD > $C/$tag.log 2>&1; rc=$?
    t1=$(date +%s)
  elif [ $rc != 75 ]; then
    say "$tag: occupancy check rc=$rc: $(tail -n 1 $C/$tag.occ | cut -c1-200)"; rc=75
  fi
  if [ $rc = 75 ]; then
    n75=$((n75 + 1)); k=$((k - 1)); say "$tag: the box or its lock is busy (75), try $n75: $(grep -a . $C/$tag.log $C/$tag.occ 2> /dev/null | tail -n 1 | cut -c1-200)"
    [ $n75 -ge ${T1771_BUSY_TRIES:-3} ] && break
    sleep 120; continue
  fi
  secs=$(grep -ao "end $tag after [0-9]* s" $C/$tag.log | tail -n 1 | grep -o '[0-9]* s$' | tr -dc 0-9)
  ld=$(grep -ao "end $tag after [0-9]* s, rc [0-9]*, load [0-9.]*" $C/$tag.log | tail -n 1 | grep -o '[0-9.]*$')
  say "$tag rc=$rc, job ${secs:-?} s, $((t1 - t0)) s with the wait for the lock and the pull, box load ${ld:-?}: $(grep -a 'job1771 ' $C/$tag.log | tail -n 1 | cut -c1-220)"
  grep -a 'job1771 .*start \|A1771 kept\|A1771 loaded\|A1771 build\|A1771 stopped\|chain1771 pull' $C/$tag.log | cut -c1-240 | tail -n 14
  [ -n "$secs" ] && $P/harness/bin/fasth3-box-hours add $BOX 1771 $secs "ErosMax first+last stream 3 small + 2 full read $LABEL${BLD:+ (leaf build on)}, direct run $tag under the lane lock, rc $rc, box load1 ${ld:-?}" > /dev/null 2>&1
  h=$(grep -ao 'chain1771 lock held at [0-9]*' $C/$tag.log | head -n 1 | grep -o '[0-9]*$')  # the wait for the lock alone
  w=$(( (${h:-$t1} - t0) / 60 )); [ $w -ge 5 ] && $P/harness/bin/fasth3-box-hours add --wait $BOX 1771 $w "the lane lock was held by other jobs before $tag" > /dev/null 2>&1
  $TTP progress report result --key "t1771-$tag" "$BOX job $tag rc=$rc: $(grep -a 'job1771 ' $C/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  [ $rc = 255 ] && { say "ssh was lost during $tag; the next job continues from the clips on the box"; rc=7; }
  if [ ! -s $TW ]; then
    twin > $C/$LABEL.twin 2>&1; tw=$?; say "$(cat $C/$LABEL.twin | cut -c1-400)"
    if [ $tw = 1 ]; then
      { cat $C/$LABEL.twin; echo "job $tag on $BOX; remove this file to send again"; } > $O/TWIN-MISMATCH
      say "CHAIN_END rc=8 the first clip $FIRST from $BOX differs from task 1712's record: no row of this label counts ($O/TWIN-MISMATCH)"; exit 8
    fi
    [ $tw = 0 ] && cp $C/$LABEL.twin $TW
  fi
  [ $rc = 0 ] && break
  [ $rc = 7 ] && continue
  say "$tag failed (rc $rc); first error lines and the last 20 lines:"; grep -av '^chain1771 pull' $C/$tag.log | tail -n 26 | cut -c1-300
  say "CHAIN_END rc=6 job $tag failed on $BOX"; exit 6
done
[ $rc = 75 ] && { say "CHAIN_END rc=75 the box or its lock stayed busy"; exit 75; }
[ $rc = 0 ] && [ -s $TW ] && { say "CHAIN_END rc=0 plan done on $BOX in $k job(s), twin equal by bytes: $(ls $O | grep -c 'mp4$') clips in $O"; exit 0; }
[ $rc = 0 ] && { say "CHAIN_END rc=8 plan done but the first clip has no record to compare"; exit 8; }
say "CHAIN_END rc=7 plan not done after $k jobs on $BOX${BLD:+ (leaf build on: a send that writes the leaf renders nothing)}"; exit 7
