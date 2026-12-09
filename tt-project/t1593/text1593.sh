#!/bin/bash
# t1593 text clip at the ltx-rt tip 77a54c85f2b5 on yyz2-c21u08 (the 03:32 EST update of 12-09), blx04 side: the tip's
# tree beside build-a29b7b89691c (Python only, no rebuild), the import check, one Flash 10 s clip from text (scene mo,
# seed 44, 1344x768, after its warm-up clip) under `ttp lock yyz2-c21u08`, then the rung it took, its seconds with the
# 1-minute host load and its exit code, as a ROWS note; a clip that fails or takes another rung is a FIRST note at once.
# On a pass the lane's tip env file and the READY file's builds block move to the new tree.
# Exit 0: rung 73728, notes and READY written. 9: the clip rendered at another rung. Anything else: failed (FIRST note).
# Usage: ttp detach text1593 --idle-ok "waits on yyz2-c21u08 jobs" -- tt-project/t1593/text1593.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08
D=/home/smarton/fasth3/data/t1593; S=$D/stage
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
TIP=77a54c85f2b5b7be4cda105df81a576671819655; T12=${TIP:0:12}; K=a29b7b89691c; RUNG=73728
CLIP=mos-n243-f6-t-s44; PLAN=w$CLIP,$CLIP; L=flashon-c21x; ENVF=t1593-tip77.env
TWIN=/home/smarton/fasth3/data/t1526/out/flashon-x1574t/flashon-x1574t-$CLIP.json   # blx04 job 371, rung 73728 (read only)
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M EST'; }
note() { $P/harness/bin/ttp note "$1" > /dev/null 2>&1 || say "the note was not posted: $1"; }
first() { say "TEXT_FAIL $1"; echo "$1" > $D/TEXT.first; note "FIRST: tip $T12 fails: $1 [Authored by AI]"; }
mkdir -p $D/chain $D/out/$L

# 1. the tree, its env file and the import check
$P/t1593/stage1593.sh tree $TIP $K > $D/chain/text-tree.log 2>&1 || { first "the tree did not reach $BOX (no device clip ran): $(tail -n 1 $D/chain/text-tree.log | cut -c1-200)"; exit 3; }
mkdir -p $S/tasks; printf '%s\n' T1593_TREE=tree-$T12 T1593_BUILD=build-$K > $S/tasks/$ENVF
nice -n 19 rsync -a -e "$SSH" $S/tasks/$ENVF $BOX:$T/tasks/ || { first "the env file did not reach $BOX (no device clip ran)"; exit 3; }
$SSH $BOX "$T/bin/build1593.sh check $K tree-$T12" > $D/chain/text-check.log 2>&1
grep -aq IMPORT_OK $D/chain/text-check.log || { first "the import check of tree-$T12 on build-$K: $(tail -n 2 $D/chain/text-check.log | tr '\n' ' ' | cut -c1-300)"; exit 4; }
say "tree-$T12 on $BOX: $(grep -a IMPORT_OK $D/chain/text-check.log | cut -c1-160)"

# 2. the clip: sent again while it stops on time (a rung's kernels compile cold) or the ssh is lost
i=0; TAG=
while :; do
  i=$((i + 1)); TAG=x$i-$(date +%H%M%S); n=0
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$TAG.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { first "the occupancy check of $BOX rc=$rc (no device clip ran): $(tail -n 1 $D/chain/$TAG.occ | cut -c1-200)"; exit 5; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock $BOX -- $P/t1593/tip1593.sh _job $TAG 570 $L $PLAN $ENVF > $D/chain/$TAG.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 24 ] && break
    say "$TAG: the box or its lock is busy (75), try $n; again in 5 min"; sleep 300
  done
  say "$TAG rc=$rc: $(grep -a . $D/chain/$TAG.log | tail -n 1 | cut -c1-220)"
  [ $rc = 0 ] && break
  { [ $rc = 7 ] || [ $rc = 255 ]; } && [ $i -lt 5 ] && continue
  $SSH $BOX "tail -n 20 $T/jobs/$TAG/flash.log" 2> /dev/null | cut -c1-400 > $D/chain/$TAG.tail
  first "job $TAG ($i of at most 5) ended with exit code $rc: $(grep -a . $D/chain/$TAG.log | tail -n 1 | cut -c1-240)"; exit 6
done
echo $TAG > $D/TEXT.tag

# 3. the record and the log line that names the rung
scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-$CLIP.json $D/out/$L/ || { first "job $TAG ended with exit code 0 and left no record of $CLIP"; exit 6; }
$SSH $BOX "grep -a 'T1205 clip $CLIP:' $T/jobs/$TAG/flash.log | tail -n 1" 2> /dev/null | cut -c1-3000 > $D/TEXT.line
python3 -I $P/t1593/cmp1593.py $D/out/$L/$L-$CLIP.json $TWIN > $D/CMP-text.txt 2> $D/chain/text-cmp.err || say "no compare rows beside blx04's job 371 (see chain/text-cmp.err)"
python3 -I - $D/out/$L/$L-$CLIP.json $D/CMP-text.txt $RUNG $TAG $T12 > $D/TEXT.row << 'PY'
import json, sys
r = json.load(open(sys.argv[1])); want = int(sys.argv[3])
row = same = None
for l in open(sys.argv[2]):
    if l.startswith("ROW ") and row is None:
        row = json.loads(l[4:])
    elif l.startswith("CMP "):
        same = json.loads(l[4:])["equal"]
out = {"job": sys.argv[4], "tree": r["tree"][:12], "bucket": r.get("bucket"), "buckets_seen": r.get("buckets_seen"),
       "call_s": r["call_s"], "load1": round(r["host"]["load1"], 1), "latent": (r.get("latent_sha256") or "")[:16],
       "frames": (r.get("frames_sha256") or "")[:16], "row": row, "equal_to_blx04_job_371": same,
       "pass": r.get("bucket") == want and r["tree"][:12] == sys.argv[5]}
print(json.dumps(out))
PY
[ -s $D/TEXT.row ] || { first "job $TAG ended with exit code 0 and its record does not read"; exit 6; }
say "TEXT_ROW $(cut -c1-900 $D/TEXT.row)"
f() { python3 -I -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[k] if v is not None else None
print(v)' $D/TEXT.row $1; }
B=$(f bucket); CS=$(f call_s); LD=$(f load1); ENC=$(f row.encoder_s); DN=$(f row.denoise_s); FW=$(f row.forward_s); VAE=$(f row.vae_s)
SEC="encoder $ENC s, denoise $DN s ($FW s a forward), VAE decode $VAE s, the call $CS s, at a 1-minute host load of $LD"
AGAIN=; python3 -I -c "import sys; sys.exit(0 if float('$LD') > 16 else 1)" && AGAIN=" The load was over 16: this seconds row is to be taken again."
if [ "$(f pass)" != True ]; then
  first "the Flash 10 s text clip (seed 44, 1344x768, job $TAG on $BOX, exit code 0) took rung $B (rungs seen $(f buckets_seen)), not $RUNG; $SEC"; exit 9
fi
note "ROWS tip $T12: rung $B (Flash 10 s from text, scene mo, seed 44, 1344x768, job $TAG on $BOX, tree-$T12 on build-$K), $SEC, exit code 0.$AGAIN [Authored by AI]"

# 4. the lane's tip moves to the new tree: the env file other jobs name, then the READY file's builds block
$P/t1593/stage1593.sh bin tree-$T12 > $D/chain/text-bin.log 2>&1 && grep -aq BIN_OK $D/chain/text-bin.log || { say "TEXT_PART: the clip passed; tasks/t1593-tip.env did not move to tree-$T12: $(tail -n 1 $D/chain/text-bin.log | cut -c1-200)"; exit 7; }
[ -e $D/READY.block.b3c8 ] || cp $D/READY.block $D/READY.block.b3c8
{ sed -e 's/(tasks\/t1593-tip.env has just these)/(tasks\/t1593-tip.env had these until the tip tree moved: see the next line but one)/' $D/READY.block.b3c8
  echo "  tip tree since $(now): tree-$T12 (ltx-rt $T12: Python only on top of $K, so build-$K serves it; no rebuild). tasks/t1593-tip.env now has T1593_TREE=tree-$T12 and T1593_BUILD=build-$K; tree-b3c81d4fdda5 stays on the box for a job that names it. Text check clip at this tree (job $TAG: Flash 10 s from text, scene mo, seed 44, 1344x768): rung $B, exit code 0. Seconds: $SEC.$AGAIN"
} > $D/READY.block.new && mv $D/READY.block.new $D/READY.block
cat $D/READY.base $D/READY.block > $D/READY.new && mv $D/READY.new $D/READY
scp -q -o BatchMode=yes -o ConnectTimeout=15 $D/READY $BOX:$T/READY.new && $SSH $BOX "mv $T/READY.new $T/READY && sha256sum $T/READY | cut -c1-16" || { say "TEXT_PART: the clip passed; the READY file did not reach the box (it is $D/READY here)"; exit 7; }
note "READY: yyz2-c21u08's tip tree is now tree-$T12 (ltx-rt $T12) on build-$K (ltx-rt $K, copied from blx04; no rebuild): tasks/t1593-tip.env names both, and the Flash 10 s text clip at it took rung $B with exit code 0. [Authored by AI]"
say "TEXT_DONE $(sha256sum $D/READY | cut -c1-16)"
