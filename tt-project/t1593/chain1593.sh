#!/bin/bash
# t1593 chain, blx04 side. Waits for the set-up markers on yyz2-c21u08, then sends the leaf-build jobs and the proof
# job, each as its own direct run under `ttp lock yyz2-c21u08` (the lock is free for Quad between jobs), then sets the
# proof clip's record beside its blx04 twin in $D/ROWS.txt. It judges nothing and writes no READY file.
# Usage: ttp detach chain1593 --idle-ok "waits on yyz2-c21u08 jobs" -- tt-project/t1593/chain1593.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08
D=/home/smarton/fasth3/data/t1593
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; CLIP=ex4s-n243-f6-e-s44
BL=flashon-c21b; PL=flashon-c21   # the label whose jobs build the leaves, and the proof label (no build switch)
TWIN=${T1593_TWIN:-/home/smarton/fasth3/data/t1526/out/flashon-b21574/flashon-b21574-$CLIP.json}
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

if [ "${1:-}" = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box (it ends by
  # itself inside its budget), so the other side never starts on chips our job still holds
  shift
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1593.sh flash "$@"; rc=$?
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi
mkdir -p $D/chain $D/out

# 1. the set-up markers (the weights fetch and the build copy run beside this chain); at most 90 min
for i in $(seq 90); do
  M=$($SSH $BOX "cd $T && ls DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base 2> /dev/null | wc -l") || M=no-ssh
  [ "$M" = 6 ] && break
  # the import check of the copied build, once the copy has ended (CPU only, no device)
  C=$($SSH $BOX "cd $T && if [ -e DONE-build ] && [ ! -e DONE-check ]; then bin/box1593.sh check > tmp/check.out 2>&1 || echo CHECK_BAD; fi")
  [ "$C" = CHECK_BAD ] && { say "CHAIN_FAIL import check: $($SSH $BOX "tail -n 3 $T/tmp/check.out" | cut -c1-300)"; exit 3; }
  [ $i = 90 ] && { say "CHAIN_FAIL set-up markers: $M of 6 after 90 min"; exit 3; }
  sleep 60
done
say "set-up markers: 6 of 6"

job() {  # job <tag> <label> [env file under tasks/]: 0 done, 7 stopped on time, 255 ssh lost, else failed
  local tag=$1 rc n=0; shift
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { say "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; return 90; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock $BOX -- $P/t1593/chain1593.sh _job $tag 570 $1 $PLAN "${@:2}" > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 24 ] && break
    say "$tag: the box or its lock is busy (75), try $n; again in 5 min"; sleep 300
  done
  say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  $P/harness/bin/ttp progress report result --key "c21-$tag" "yyz2-c21u08 job $tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  return $rc
}

run() {  # run <tag prefix> <most jobs> <label> [env file]: sends the job again while it stops on time
  local pre=$1 most=$2 i=0 rc; shift 2
  $SSH $BOX "test -e $T/out/$1/done" && { say "$1: done already"; return 0; }
  while :; do
    i=$((i + 1)); job $pre$i-$(date +%H%M%S) "$@"; rc=$?
    [ $rc = 0 ] && return 0
    { [ $rc = 7 ] || [ $rc = 255 ]; } && [ $i -lt $most ] && continue
    say "CHAIN_FAIL $1: job $i of at most $most ended rc=$rc"; return 1
  done
}

# 2. the leaves a Flash clip loads, written on the box over as many jobs as it takes; 3. the proof clip
run b 14 $BL build.env || exit 4
run p 3 $PL || exit 5

# 4. the records beside the twin
for L in $PL $BL; do mkdir -p $D/out/$L; scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-$CLIP.json $D/out/$L/ || say "no record of $L"; done
python3 - $TWIN $D/out/$PL/$PL-$CLIP.json $D/out/$BL/$BL-$CLIP.json > $D/ROWS.txt <<'EOF'
import json, os, sys
keys = ("noise_sha256", "latent_sha256", "frames_sha256", "audio_sha256")
recs = [(p, json.load(open(p))) for p in sys.argv[1:] if os.path.exists(p)]
twin = recs[0][1]
for p, r in recs:
    print(json.dumps({"record": p, "tree": r.get("tree", "")[:12], "job": r.get("job"), "call_s": r.get("call_s"),
                      "forwards": r.get("forwards"), "frames_shape": r.get("frames_shape"),
                      **{k: (r.get(k) if isinstance(r.get(k), dict) else str(r.get(k))[:16]) for k in keys},
                      "equal_to_twin": {k: r.get(k) == twin.get(k) for k in keys}}))
ok = len(recs) > 1 and all(recs[1][1].get(k) == twin.get(k) for k in keys)
print("BYTES_EQUAL" if ok else "BYTES_DIFFER", "proof clip against", sys.argv[1])
EOF
tail -n 1 $D/ROWS.txt
say "CHAIN_DONE"
