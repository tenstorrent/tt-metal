#!/bin/bash
# flick-levers.sh [set ...]: task #1424's flicker rows of the levers of 12-07 (still pixels of the sign and leaves
# windows, flick1424.py on raw frames). Run under harness/bin/fasth3-cpu from the project root. Sets:
#   4sK   4 s, seeds 44/42/43: S, K0 (S with MINIMAX_H3_PROMPT_KEYFRAMES=0), O, T1115
#   10s   10 s, seeds 44/42/43: S, T1115 (whole clip and its first 107 frames); seed 44 also with O
#   4sX   4 s, seeds 44/42/43: S and each of sdpa2, B11 that has its clips
# Output: <OUTD>/flicker/flick-<set>.jsonl and the sheets and difference videos flick-<window>-<tag>.{png,mp4}
set -o pipefail
OUT=${OUTD:-/home/smarton/fasth3/private/blur-olderos/regress}/flicker; D=/home/smarton/fasth3/data/t1424/out
PY="python_env/bin/python -I tt-project/t1424/flick1424.py"; mkdir -p $OUT
one() {  # one <set> <seed> <tag> <window> [first107] <name=label:token> ...
  local set=$1 s=$2 tag=$3 w=$4; shift 4
  $PY $OUT $tag $w "$@" | sed "s/^{/{\"set\": \"$set\", \"seed\": $s, \"tag\": \"$tag\", /" >> $OUT/flick-$set.jsonl.new || { echo "FLICK_FAIL $set $tag $w"; exit 6; }
}
for set in ${@:-4sK 10s}; do
  rm -f $OUT/flick-$set.jsonl.new
  for s in 44 42 43; do for w in sign leaves; do
    case $set in
      4sK) one $set $s 4sK-s$s $w S=S:ex4-4-srv-s$s K0=S:ex4-4-tx-s$s O=O:ex4-4-srv-s$s T1115=T1115:ex4-4-srv-s$s ;;
      10s) one $set $s 10s-s$s $w S=S:ex4-10-srv-s$s T1115=T1115:ex4-10-srv-s$s
           one $set $s 10s107-s$s $w first107 S=S:ex4-10-srv-s$s T1115=T1115:ex4-10-srv-s$s
           [ $s != 44 ] || one $set $s 10sO-s$s $w S=S:ex4-10-srv-s$s O=O:ex4-10-srv-s$s T1115=T1115:ex4-10-srv-s$s ;;
      4sX) a=; for l in sdpa2 B11; do [ ! -e $D/$l/$l-ex4-4-srv-s$s.json ] || a="$a $l=$l:ex4-4-srv-s$s"; done
           [ -n "$a" ] || { echo "FLICK_FAIL no sdpa2 or B11 clip of seed $s"; exit 3; }
           one $set $s 4sX-s$s $w S=S:ex4-4-srv-s$s $a ;;
      *) echo "unknown set $set"; exit 2 ;;
    esac
  done; done
  mv $OUT/flick-$set.jsonl.new $OUT/flick-$set.jsonl; echo "FLICK_OK $set $(wc -l < $OUT/flick-$set.jsonl) lines"
done
