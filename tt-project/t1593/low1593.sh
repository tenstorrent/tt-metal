#!/bin/bash
# t1593 seconds row at a 1-minute host load of 16 or under on yyz2-c21u08 (the 00:45 EST update of 12-09: a row read
# at a load over 16 is taken again), blx04 side. One device job of at most 570 s under `ttp lock yyz2-c21u08`: the
# proof clip's request (Flash 10 s first + last, hedgehog ex4, seed 44, 1344x768, after its warm-up clip) at the
# lane's tip tree (tasks/t1593-tip.env), beside this box's proof clip and blx04's twin (job 366).
# Exit 0: LOW.row written, one line added to the READY file and the ROWS note posted. 75: the load was over 16 before
# or at the clip, or the box or its lock is busy: no row, call it again later. 6: the job failed. 8: the clip's bytes
# differ from the proof clip (a FIRST note). Safe to run twice: each call renders under a label of its own.
# Usage: ttp detach low1593 --idle-ok "waits on the yyz2-c21u08 lock" -- tt-project/t1593/low1593.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08
D=/home/smarton/fasth3/data/t1593
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
CLIP=ex4s-n243-f6-e-s44; PLAN=w$CLIP,$CLIP; ENVF=t1593-tip.env; MAX=16
PROOF=$D/out/flashon-c21/flashon-c21-$CLIP.json   # this box's proof clip, byte-equal to blx04 job 366
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M EST'; }
note() { $P/harness/bin/ttp note "$1" > /dev/null 2>&1 || say "the note was not posted: $1"; }
over() { python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$1" $MAX; }
[ -s $PROOF ] && [ -s $D/READY ] || { say "LOW_FAIL: no proof record or no $D/READY"; exit 3; }

# 1. the load now, read only: over 16 sends nothing
LD=$($SSH $BOX "cut -d' ' -f1 /proc/loadavg") || { say "LOW_WAIT: ssh to $BOX failed, nothing ran"; exit 75; }
over "$LD" && { say "LOW_WAIT: the 1-minute load of $BOX is $LD, over $MAX: nothing ran"; exit 75; }

# 2. one job, sent again only when it stops on time or the ssh is lost
TAG=; L=; i=0
while :; do
  i=$((i + 1)); TAG=l$i-$(date +%H%M%S); L=flashon-c21l-$(date +%d%H%M%S)
  $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$TAG.occ 2>&1 || { say "LOW_WAIT: the occupancy check says no: $(tail -n 1 $D/chain/$TAG.occ | cut -c1-200)"; exit 75; }
  $P/harness/bin/ttp lock $BOX -- $P/t1593/tip1593.sh _job $TAG 570 $L $PLAN $ENVF > $D/chain/$TAG.log 2>&1; rc=$?
  say "$TAG rc=$rc: $(grep -a . $D/chain/$TAG.log | tail -n 1 | cut -c1-220)"
  [ $rc = 0 ] && break
  [ $rc = 75 ] && { say "LOW_WAIT: the box or its lock is busy, nothing ran"; exit 75; }
  { [ $rc = 7 ] || [ $rc = 255 ]; } && [ $i -lt 3 ] && continue
  $SSH $BOX "tail -n 20 $T/jobs/$TAG/flash.log" 2> /dev/null | cut -c1-400 > $D/chain/$TAG.tail
  say "LOW_FAIL: job $TAG ($i of at most 3) ended with exit code $rc"; exit 6
done

# 3. the record beside the proof clip; the frames stay on the box only as hashes in the record
mkdir -p $D/out/$L
scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-$CLIP.json $D/out/$L/ || { say "LOW_FAIL: job $TAG left no record of $CLIP"; exit 6; }
$SSH $BOX "cd $T/out && rm -rf ./$L" || say "the job's own output folder out/$L stays on the box"
python3 -I $P/t1593/cmp1593.py $D/out/$L/$L-$CLIP.json $PROOF > $D/CMP-low.txt || { say "LOW_FAIL: no compare rows"; exit 6; }
python3 -I - $D/CMP-low.txt $TAG > $D/LOW.row.new << 'PY' || { say "LOW_FAIL: the compare rows do not read"; exit 6; }
import json, sys
same = row = None
for l in open(sys.argv[1]):
    if l.startswith("CMP "):
        same = json.loads(l[4:])["equal"]
    elif l.startswith("ROW ") and row is None:
        row = json.loads(l[4:])
print(json.dumps({"job": sys.argv[2], "row": row, "equal_to_proof_clip": same, "equal": all(same.values())}))
PY
f() { python3 -I -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): v=v[k]
print(v)' $D/LOW.row.new $1; }
SEC="encoder $(f row.encoder_s) s, denoise $(f row.denoise_s) s ($(f row.forward_s) s a forward), VAE decode $(f row.vae_s) s, the call $(f row.call_s) s, at a 1-minute host load of $(f row.load1) (tree $(f row.tree))"
if [ "$(f equal)" != True ]; then
  mv $D/LOW.row.new $D/LOW.row.differs
  note "FIRST: yyz2-c21u08's low-load clip (job $TAG) does not equal the lane's proof clip byte for byte: $(grep -a '^CMP ' $D/CMP-low.txt | cut -c1-300) [Authored by AI]"
  say "LOW_DIFFER $(cut -c1-600 $D/LOW.row.differs)"; exit 8
fi
if over "$(f row.load1)"; then
  mv $D/LOW.row.new $D/LOW.row.over; say "LOW_WAIT: the load at the clip was over $MAX ($SEC): no row"; exit 75
fi
mv $D/LOW.row.new $D/LOW.row; say "LOW_ROW $(cut -c1-600 $D/LOW.row)"

# 4. one line in the READY file, then the note
echo "  seconds at a host load of $MAX or under ($(now), job $TAG, the proof clip's request and seed, bytes equal to the proof clip): $SEC. blx04's twin (job 366): the call 17.186 s at a load of 44.8." >> $D/READY.block
cat $D/READY.base $D/READY.block > $D/READY.new && mv $D/READY.new $D/READY
scp -q -o BatchMode=yes -o ConnectTimeout=15 $D/READY $BOX:$T/READY.new && $SSH $BOX "mv $T/READY.new $T/READY" || say "the READY file did not reach the box (it is $D/READY here)"
note "ROWS yyz2-c21u08 at a host load of $MAX or under: Flash 10 s first + last, hedgehog ex4, seed 44, 1344x768 (job $TAG), bytes equal to the lane's proof clip: $SEC. blx04's twin (job 366): the call 17.186 s at a load of 44.8. [Authored by AI]"
say "LOW_DONE $(sha256sum $D/READY | cut -c1-16)"
