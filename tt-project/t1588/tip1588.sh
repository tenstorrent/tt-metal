#!/bin/bash
# t1588 tip proof, blx04 side. Waits for the tip staging (tipstage1588.sh) and for the chain's proof job, then sends
# the proof request on the tip tree and its own build as direct runs under `ttp lock yyz2-d30u08` (again while a job
# stops on time: the first one pays the kernel compile), and sets its record beside the blx04 twin in $D/ROWS-tip.txt.
# The last line of its log starts `TIP: BYTES_EQUAL` or `TIP_NO:`. It writes no READY file and no notes.
# Usage: ttp detach tip1588 --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1588/tip1588.sh <build key> \
#          <rc file of tipstage1588> <rc file of chain1588>
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1588
K=${1:?build key}; SRC=${2:?rc file of tipstage1588}; CRC=${3:?rc file of chain1588}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; CLIP=ex4s-n243-f6-e-s44; L=flashon-d30t
TWIN=${T1588_TWIN:-/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-$CLIP.json}
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
report() { $P/harness/bin/ttp progress report result --key "$1" "$2" > /dev/null 2>&1 || true; }
mkdir -p $D/chain $D/out/$L

# 1. the tip build and tree are on the box and import (at most 2 h)
for _ in $(seq 120); do [ -e $SRC ] && break; sleep 60; done
[ "$(cat $SRC 2> /dev/null)" = 0 ] || { say "TIP_NO: the tip staging ended rc=$(cat $SRC 2> /dev/null || echo none-after-2h)"; exit 3; }
$SSH $BOX "test -e $T/DONE-check-$K && test -s $T/tasks/tip-$K.env" || { say "TIP_NO: no DONE-check-$K or no tasks/tip-$K.env on the box"; exit 3; }
say "tip staged: build-$K, $($SSH $BOX "grep T1588_TREE $T/tasks/tip-$K.env")"
# 2. the chain's proof job goes first (at most 8 h)
for _ in $(seq 480); do [ -e $CRC ] && break; sleep 60; done
[ -e $CRC ] || { say "TIP_NO: the chain has not ended after 8 h"; exit 4; }
say "chain ended rc=$(cat $CRC)"

# 3. the jobs: each its own run under the lock, at most 570 s; 7 = stopped on time, send it again
i=0
while :; do
  i=$((i + 1)); tag=t$i-$(date +%H%M%S); n=0
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { say "TIP_NO: $tag occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; exit 90; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock $BOX -- $P/t1588/chain1588.sh _job $tag 570 $L $PLAN tip-$K.env > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 24 ] && break
    say "$tag: the box or its lock is busy (75), try $n; again in 5 min"; sleep 300
  done
  say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  report "d30-$tag" "yyz2-d30u08 tip job $tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-160)"
  [ $rc = 0 ] && break
  { [ $rc = 7 ] || [ $rc = 255 ]; } && [ $i -lt 8 ] && continue
  say "TIP_NO: job $i of at most 8 ended rc=$rc (log $D/chain/$tag.log)"; exit 5
done

# 4. the record beside the twin
scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-$CLIP.json $D/out/$L/ || { say "TIP_NO: no record of $L"; exit 6; }
python3 - $TWIN $D/out/$L/$L-$CLIP.json > $D/ROWS-tip.txt <<'EOF'
import json, sys
keys = ("noise_sha256", "latent_sha256", "frames_sha256", "audio_sha256")
recs = [(p, json.load(open(p))) for p in sys.argv[1:]]
twin = recs[0][1]
for p, r in recs:
    host = r.get("host") if isinstance(r.get("host"), dict) else {}
    print(json.dumps({"record": p, "tree": r.get("tree", "")[:12], "job": r.get("job"), "call_s": r.get("call_s"),
                      "load1": host.get("load1", r.get("load1")), "forwards": r.get("forwards"),
                      "frames_shape": r.get("frames_shape"), **{k: str(r.get(k))[:16] for k in keys},
                      "equal_to_twin": {k: r.get(k) == twin.get(k) for k in keys}}))
ok = all(recs[1][1].get(k) == twin.get(k) for k in keys)
print("BYTES_EQUAL" if ok else "BYTES_DIFFER", "tip clip against", sys.argv[1])
EOF
R=$(tail -n 1 $D/ROWS-tip.txt)
case $R in
  BYTES_EQUAL*) say "TIP: $R (build-$K, job $tag, rows $D/ROWS-tip.txt)"; report d30-tip "TIP: yyz2-d30u08 build-$K job $tag: $R"; exit 0 ;;
  *) say "TIP_NO: $R (build-$K, job $tag, rows $D/ROWS-tip.txt)"; report d30-tip "TIP_NO: yyz2-d30u08 build-$K job $tag: $R"; exit 7 ;;
esac
