#!/bin/bash
# t1916 device proof: one broker job per cell on yyz2-d30u08, in order, each compared with task 1908's forward-first
# hashes. Stops at the first job that does not end clean or the first cell that is not byte-equal.
# usage: chain.sh   (under `ttp detach --step none --idle-ok ...`; state and rows in tt-project/t1916/)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box
export BROKER_BOX_STATE=$D/broker
BOX=yyz2-d30u08; L=/mnt/raid/smarton/fasth3-d30u08; Q=$L/t1916; SHA=6529b06a6551; TREE=$Q/tree-$SHA; B=$L/build-91b739f8f40b
mkdir -p $D/broker $D/rows
order() { # box order: while a task 1908 job runs or waits, send only after two reads 40 s apart show none
  local s seen=0 clear=0
  while :; do
    s=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "tt-device-mcp status" 2> /dev/null | sed -n '/^RUNNING/,/^RECENT/p')
    if echo "$s" | grep -q '/t1908/'; then seen=1; clear=0; else clear=$((clear + 1)); fi
    [ $seen = 0 ] && return 0
    [ $clear -ge 2 ] && return 0
    sleep 40
  done
}
while read -r tag want wantsound args; do
  [ -n "$tag" ] || continue
  [ -e $D/rows/$tag.ok ] && continue
  for try in 1 2 3; do
    order
    $K/send.sh run $BOX 1916 $tag 570 "t1916 set-up fix proof $tag" -- bash $Q/bin/job1916.sh $TREE $SHA $B $args
    rc=$?; echo "chain: $tag try $try rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
    [ $rc = 7 ] && continue
    # a cold kernel cache (the first jobs of a new build): an arm that ran into pytest's timeout compiled kernels the
    # next try finds, so that try is sent again; any other failure stops the chain
    [ $rc = 6 ] && timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "ls -t $Q/out/$tag/run-*.log | head -1 | xargs grep -q 'Failed: Timeout'" && continue
    break
  done
  timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "cat $Q/out/$tag/rows.jsonl; grep -E \"^job1916|=== arm\" $Q/out/$tag/job.log" > $D/rows/$tag.jsonl 2> /dev/null
  python3 - $D/rows/$tag.jsonl $tag $want $wantsound <<'PY' | tee -a $D/proof.log
import json, sys
path, tag, want, wantsound = sys.argv[1:5]
clips = []
for line in open(path):
    try:
        row = json.loads(line)
    except ValueError:
        continue
    if isinstance(row, dict) and row.get("kind") == "clip":
        clips.append(row)
# a resent tag appends to its rows: every clip of every try counts, and both set-ups must be there
ok = {c.get("arm") for c in clips} == {"lazy", "first"} and all(c["sha"] == want and c["sound_sha"] == wantsound for c in clips)
for c in clips:
    print(f"CLIP {tag} arm {c.get('arm')} sha {c['sha']} sound {c['sound_sha']} wall_s {c.get('wall_s')} want {want} {wantsound}")
print(f"CELL {tag} clips {len(clips)} {'PASS' if ok else 'FAIL'}")
PY
  [ $rc = 0 ] || { echo "chain: $tag ended rc $rc; stop"; exit $rc; }
  tail -n 1 $D/proof.log | grep -q "CELL $tag .* PASS" || { echo "chain: $tag is not byte-equal; stop"; exit 9; }
  touch $D/rows/$tag.ok
done <<'CELLS'
lxvs cb3e5994dbb07653 6de36759eb4e705f lazy,first voice serving lx 0
lxvt cb3e5994dbb07653 6de36759eb4e705f lazy,first voice tree lx 0
lxfl 7af952b15179b38c f57fadb103cc8f24 lazy,first fl tree lx 0
lxtext 4f22a1784540ba04 4fc783f6b12a6f5a lazy,first text tree lx 0
flfl 436e15def240e56d 32797334e39ce385 lazy,first fl tree flash 0
fltext 004e7d66061566a2 3a4914c03fc0b7ce lazy,first text tree flash 0
eros 5481000b72838e54 b00199da8fb065cb lazy,first fl serving eros 0
CELLS
echo "chain: all cells done at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
