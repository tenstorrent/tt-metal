#!/bin/bash
# t1916 second lane beside chain.sh: cell (a) on serving's set with the host libraries of the landing head's own
# build (build-91b739f8f40b) on the kernel root of build-a29b7b89691c, whose kernel cache is warm (the head's own
# root has about 2670 kernels of the capture-first arm never compiled and no compile-only route); then the seconds job.
# usage: lane2.sh   (under `ttp detach --step none --idle-ok ...`); rows in rows/lxvs91.jsonl, verdict in proof91.log
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box
export BROKER_BOX_STATE=$D/broker
BOX=yyz2-d30u08; L=/mnt/raid/smarton/fasth3-d30u08; Q=$L/t1916; SHA=03e000630779; TREE=$Q/tree-$SHA
tag=lxvs91; want=cb3e5994dbb07653; wantsound=6de36759eb4e705f
mkdir -p $D/broker $D/rows
if [ ! -e $D/rows/$tag.ok ]; then
  $K/send.sh run $BOX 1916 $tag 570 "t1916 set-up fix proof $tag" -- bash $Q/bin/job1916.sh $TREE $SHA \
    $L/build-91b739f8f40b lazy,first voice serving lx 0 0 $L/build-a29b7b89691c < /dev/null
  rc=$?; echo "lane2: $tag rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
  timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=15 $BOX "cat $Q/out/$tag/rows.jsonl; grep -E \"^job1916|=== arm\" $Q/out/$tag/job.log; grep -h \"JIT cache stats\" $Q/out/$tag/run-*.log" > $D/rows/$tag.jsonl 2> /dev/null
  python3 - $D/rows/$tag.jsonl $tag $want $wantsound <<'PY' | tee -a $D/proof91.log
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
ok = {c.get("arm") for c in clips} == {"lazy", "first"} and all(c["sha"] == want and c["sound_sha"] == wantsound for c in clips)
for c in clips:
    print(f"CLIP {tag} arm {c.get('arm')} sha {c['sha']} sound {c['sound_sha']} wall_s {c.get('wall_s')} want {want} {wantsound}")
print(f"CELL {tag} clips {len(clips)} {'PASS' if ok else 'FAIL'}")
PY
  [ $rc = 0 ] || { echo "lane2: $tag ended rc $rc; stop"; exit $rc; }
  tail -n 1 $D/proof91.log | grep -q "CELL $tag .* PASS" || { echo "lane2: $tag is not byte-equal; stop"; exit 9; }
  touch $D/rows/$tag.ok
fi
bash $D/time.sh sec first 4 < /dev/null
rc=$?; echo "lane2: seconds job rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"; exit $rc
