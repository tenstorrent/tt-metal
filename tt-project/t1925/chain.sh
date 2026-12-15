#!/bin/bash
# t1925 device proof: one broker job per cell on yyz2-d30u08, in order, on serving's device set, tree 1f1a3ed0714e
# (the resident AdaLN tables allocated at the build). Each cell's clips are compared with the list of tree
# 03e000630779. Stops at the first job that does not end clean or the first cell that is not byte-equal.
# usage: chain.sh   (under `ttp detach --step none --idle-ok ...`; state and rows in tt-project/t1925/)
# a cell: tag, clip sha, sound sha (- -: no list entry, the cell only has to run to its end), frames, build, job args
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box
export BROKER_BOX_STATE=$D/broker
BOX=yyz2-d30u08; L=/mnt/raid/smarton/fasth3-d30u08; Q=$L/t1925; SHA=1f1a3ed0714e; TREE=$Q/tree-$SHA
mkdir -p $D/broker $D/rows
while read -r tag want wantsound frames build args; do
  [ -n "$tag" ] || continue
  [ -e $D/rows/$tag.ok ] && continue
  for try in 1 2 3; do
    $K/send.sh run $BOX 1925 $tag 570 "t1925 tables-first proof $tag" -- env T1908_FRAMES=$frames bash $Q/bin/job1925.sh $TREE $SHA $L/$build $args < /dev/null
    rc=$?; echo "chain: $tag try $try rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
    [ $rc = 7 ] && continue
    break
  done
  timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=15 $BOX "cat $Q/out/$tag/rows.jsonl; grep -E \"^job1925|=== arm|adaLN tables\" $Q/out/$tag/job.log" > $D/rows/$tag.jsonl 2> /dev/null
  python3 - $D/rows/$tag.jsonl $tag $want $wantsound ${args%% *} <<'PY' | tee -a $D/proof.log
import json, sys
path, tag, want, wantsound, arms = sys.argv[1:6]
clips = []
for line in open(path):
    try:
        row = json.loads(line)
    except ValueError:
        continue
    if isinstance(row, dict) and row.get("kind") == "clip":
        clips.append(row)
# a resent tag appends to its rows: every clip of every try counts, and every set-up must be there
ok = {c.get("arm") for c in clips} == set(arms.split(","))
if want != "-":
    ok = ok and all(c["sha"] == want and c["sound_sha"] == wantsound for c in clips)
for c in clips:
    print(f"CLIP {tag} arm {c.get('arm')} sha {c['sha']} sound {c['sound_sha']} wall_s {c.get('wall_s')} want {want} {wantsound}")
print(f"CELL {tag} clips {len(clips)} {'PASS' if ok else 'FAIL'}")
PY
  [ $rc = 0 ] || { echo "chain: $tag ended rc $rc; stop"; exit $rc; }
  tail -n 1 $D/proof.log | grep -q "CELL $tag .* PASS" || { echo "chain: $tag is not byte-equal; stop"; exit 9; }
  touch $D/rows/$tag.ok
done <<'CELLS'
lxvs cb3e5994dbb07653 6de36759eb4e705f 243 build-91b739f8f40b lazy,first voice serving lx 0 0 /mnt/raid/smarton/fasth3-d30u08/build-a29b7b89691c
lxfl 7af952b15179b38c f57fadb103cc8f24 243 build-a29b7b89691c lazy,first fl serving lx 0
lxtext 4f22a1784540ba04 4fc783f6b12a6f5a 243 build-a29b7b89691c lazy,first text serving lx 0
eros 5481000b72838e54 b00199da8fb065cb 243 build-a29b7b89691c lazy,first fl serving eros 0
fltext 004e7d66061566a2 3a4914c03fc0b7ce 243 build-a29b7b89691c lazy,first text serving flash 0
mem15 - - 362 build-a29b7b89691c first voice serving lx 0
CELLS
echo "chain: all cells done at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
