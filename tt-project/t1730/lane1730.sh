#!/bin/bash
# FastH3 task 1730, blx04 side: the yyz2-d26u08 lane again after Quad's release of 12-12. The lane folder of task
# 1594 is still on the box (tree ba296b215de6 built there, weights, venv); its DiT cache was removed (ledger 8670).
#   lane1730.sh cache   rebuilds the DiT cache leaves in build jobs of at most 570 s, each under its own hold of the
#                       lock (label flashon-d26c), until out/flashon-d26c/done. Exit 0 built; 10 busy; 11 under 32
#                       chips; 12 a job failed.
#   lane1730.sh proof   one plain proof job (label flashon-d26p, budget 300 s) under the lock, then its record beside
#                       the blx04 twin (job 343) in $D/PROOF.txt: BYTES_EQUAL or BYTES_DIFFER. It judges nothing more.
#   lane1730.sh all     cache, then proof.
# No reset, no chip write, no sudo: the box side is bin/job1594.sh of the lane folder.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d26u08; T=/home/smarton/fasth3-d26u08
D=/home/smarton/fasth3/data/t1730; TTP=$P/harness/bin/ttp
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; CLIP=ex4s-n243-f6-e-s44
TWIN=/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-$CLIP.json   # blx04 job 343 (tree 14036f3c9c2f)
CL=flashon-d26c; PL=${T1730_PROOF_LABEL:-flashon-d26p}
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
mkdir -p $D/chain
fail() {  # fail <tag> <rc>: the first error line and the last 20 lines of a failed job's log
  say "LANE_NO: job $1 rc=$2; its first error line, then the log's last 20 lines:"
  grep -a -m 1 -E 'error|Error|FAILED|Traceback|refus|CHIPS' $D/chain/$1.log | cut -c1-300
  tail -n 20 $D/chain/$1.log | cut -c1-300
}
job() {  # job <tag> <budget> <label> [tasks file]: one device job under its own hold of the lock
  timeout 30 $TTP occupancy $BOX --step test > $D/chain/occ.txt 2>&1 \
    || { say "LANE_NO: occupancy says stay off $BOX: $(tail -n 1 $D/chain/occ.txt | cut -c1-200)"; return 75; }
  $TTP lock --timeout 600 $BOX -- $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1594.sh flash $1 $2 $3 $PLAN ${4:-} > $D/chain/$1.log 2>&1
}
cache() {
  local i=0 tag rc
  $SSH $BOX "test -e $T/out/$CL/done" && { say "CACHE_OK $CL: done already"; return 0; }
  while [ $i -lt 8 ]; do
    i=$((i + 1)); tag=c$i-$(date -u +%H%M%S)
    say "$CL: build job $tag"
    job $tag 570 $CL build.env; rc=$?
    grep -ahE 'job1594 .*(start|end) ' $D/chain/$tag.log | cut -c1-200 | sed 's/^/LOAD /'
    $SSH $BOX "test -e $T/out/$CL/done" && { say "CACHE_OK $CL: built in $i jobs"; return 0; }
    { [ $rc = 0 ] || [ $rc = 7 ]; } && continue
    fail $tag $rc
    [ $rc = 9 ] && return 11
    [ $rc = 75 ] && return 10
    return 12
  done
  say "LANE_NO: $CL not done after 8 build jobs"; return 12
}
proof() {
  local tag rc
  $SSH $BOX "[ \$(ls $T/cache/dit/minimax-h3 2> /dev/null | wc -l) -ge 6 ]" || { say "LANE_NO: no DiT cache on $BOX"; return 13; }
  if ! $SSH $BOX "test -e $T/out/$PL/done"; then
    tag=p1-$(date -u +%H%M%S); say "$PL: proof job $tag"
    job $tag 300 $PL; rc=$?
    grep -ahE 'job1594 .*(start|end) ' $D/chain/$tag.log | cut -c1-200 | sed 's/^/LOAD /' | tee $D/chain/proof.load
    [ $rc = 0 ] || { fail $tag $rc; [ $rc = 9 ] && return 11; [ $rc = 75 ] && return 10; return 12; }
  fi
  recs=""
  for L in $PL $CL; do   # the proof clip first; the build label's clip as a second row
    mkdir -p $D/out/$L
    scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-$CLIP.json $D/out/$L/ 2> /dev/null || { say "no record of $L"; continue; }
    scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-w$CLIP.json $D/out/$L/ 2> /dev/null
    recs="$recs $D/out/$L/$L-$CLIP.json"
  done
  T1730_PL=$PL python3 - $TWIN $recs > $D/PROOF.txt.new <<'PY' || { say "LANE_NO: the rows step failed"; return 12; }
import json, os, sys
keys = ("noise_sha256", "latent_sha256", "frames_sha256", "audio_sha256")
recs = [(p, json.load(open(p))) for p in sys.argv[1:] if os.path.exists(p)]
twin = recs[0][1]
for p, r in recs:
    print(json.dumps({"record": p, "tree": r.get("tree", "")[:12], "job": r.get("job"), "call_s": r.get("call_s"),
                      "forwards": r.get("forwards"), "frames_shape": r.get("frames_shape"),
                      "step_t": r.get("step_t"), "host": r.get("host"),
                      "first_of_kind_in_process": r.get("first_of_kind_in_process"),
                      **{k: (r.get(k) if isinstance(r.get(k), dict) else str(r.get(k))[:16]) for k in keys},
                      "equal_to_twin": {k: r.get(k) == twin.get(k) for k in keys}}))
# the verdict is the proof clip's alone (the first record after the twin)
ok = len(recs) >= 2 and os.environ["T1730_PL"] in recs[1][0] and all(recs[1][1].get(k) == twin.get(k) for k in keys)
print("BYTES_EQUAL" if ok else "BYTES_DIFFER", "proof clip against", sys.argv[1])
PY
  cat $D/chain/proof.load >> $D/PROOF.txt.new 2> /dev/null
  mv $D/PROOF.txt.new $D/PROOF.txt
  say "rows written: $(grep -a '^BYTES_' $D/PROOF.txt | cut -c1-200)"
}
case ${1:-} in
cache) cache ;;
proof) proof ;;
all) cache || exit $?; proof ;;
*) sed -n 2,11p "$0"; exit 2 ;;
esac
