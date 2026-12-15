#!/bin/bash
# t1925 device proof on yyz2-d30u08, serving's device set, tree 1f1a3ed0714e (the tables are allocated at the build).
# usage: chain.sh [cells|mem15|final]. One broker job a pass. Every arm stops itself 110 s before its share ends (job1925.sh),
# so no job runs into the broker's limit; an arm counts only from a pass in which it compiled no kernel (judge.py), and
# the arms not yet proven are sent again. A cell: tag, clip sha, sound sha (- -: only has to run to its end), frames,
# host libraries, arms, the other job arguments.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box
export BROKER_BOX_STATE=$D/broker
BOX=yyz2-d30u08; L=/mnt/raid/smarton/fasth3-d30u08; Q=$L/t1925; SHA=${T1925_SHA:-1f1a3ed0714e}; TREE=$Q/tree-$SHA; A29=$L/build-a29b7b89691c
WHICH=${1:-cells}
mkdir -p $D/broker $D/rows
cells() {
  if [ $WHICH = mem15 ]; then echo "mem15 - - 362 build-91b739f8f40b first voice serving lx 0 0 $A29"; return; fi
  # final: the one cell the landing head needs when it is not the head the five cells ran on (T1925_SHA names it)
  if [ $WHICH = final ]; then echo "final-$SHA cb3e5994dbb07653 6de36759eb4e705f 243 build-91b739f8f40b lazy,first voice serving lx 0 0 $A29"; return; fi
  cat <<CELLS
lxvs cb3e5994dbb07653 6de36759eb4e705f 243 build-91b739f8f40b lazy,first voice serving lx 0 0 $A29
lxfl 7af952b15179b38c f57fadb103cc8f24 243 build-a29b7b89691c lazy,first fl serving lx 0
lxtext 4f22a1784540ba04 4fc783f6b12a6f5a 243 build-a29b7b89691c lazy,first text serving lx 0
eros 5481000b72838e54 b00199da8fb065cb 243 build-a29b7b89691c lazy,first fl serving eros 0
fltext 004e7d66061566a2 3a4914c03fc0b7ce 243 build-a29b7b89691c lazy,first text serving flash 0
CELLS
}
while read -r tag want wantsound frames build arms rest <&3; do
  [ -n "$tag" ] || continue
  [ -e $D/rows/$tag.ok ] && continue
  left=$arms; pass=0; closed=0
  while [ $pass -lt 7 ]; do
    pass=$((pass + 1)); ptag=$tag-p$pass
    early=; [ $tag = mem15 ] && [ $pass = 1 ] && early=T1925_STOP_AFTER=240  # the first cold pass stops early: the stop itself is proven with room to spare
    $K/send.sh run $BOX 1925 $ptag 570 "t1925 tables-first proof $tag pass $pass ($left)" -- env T1908_FRAMES=$frames $early bash $Q/bin/job1925.sh $TREE $SHA $L/$build $left $rest < /dev/null
    rc=$?; echo "chain: $ptag arms $left rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
    if [ $rc = 75 ] && [ $closed -lt 30 ]; then closed=$((closed + 1)); pass=$((pass - 1)); rm -f $D/broker/$ptag.job; sleep 90; continue; fi
    [ $rc = 0 ] || { echo "chain: $ptag ended rc $rc; stop"; exit $rc; }
    timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=15 $BOX "cat $Q/out/$ptag/rows.jsonl; grep -E \"^job1925|=== arm|adaLN tables|^JIT cache stats\" $Q/out/$ptag/job.log" > $D/rows/$ptag.txt 2> /dev/null
    python3 $D/judge.py $D/rows/$ptag.txt $tag $pass $want $wantsound $left > $D/rows/$ptag.judge || { echo "chain: no verdict for $ptag; stop"; exit 8; }
    cat $D/rows/$ptag.judge | tee -a $D/proof.log
    grep -q "^VERDICT ok" $D/rows/$ptag.judge || { echo "chain: $ptag is not byte-equal; stop" | tee -a $D/proof.log; exit 9; }
    left=$(sed -n "s/^LEFT //p" $D/rows/$ptag.judge)
    [ "$left" = - ] && break
  done
  [ "$left" = - ] || { echo "chain: $tag not proven after $pass passes (left $left); stop" | tee -a $D/proof.log; exit 10; }
  echo "CELL $tag PASS after $pass passes" | tee -a $D/proof.log; touch $D/rows/$tag.ok
done 3< <(cells)
echo "chain: $WHICH done at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
