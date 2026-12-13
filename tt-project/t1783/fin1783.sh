#!/bin/bash
# fin1783.sh <label> <base job>:<base stem> <arm job>:<arm stem> "<left words>" "<right words>" [<label to reuse>]
# Task 1783: the picture lines of an arm against a base of the same seeds (42, 43, 44), with task 1777's measure chain
# as it is (tt-project/t1777/measure1777.sh: lines A, B1, B2, B3, C, stills, TABLE.md), the VBench first read on the
# device scorer (tt-project/harness/bin/fasth3-score --device --list) and the playable pairs, base left and arm right
# with the arm's sound (tt-project/t1712/pairs1712.sh), in /home/smarton/fasth3/private/split-voice/.
#   em-sv1783   sv1:em-ex4fl-10-f2r2-2p      sv1:em-ex4fl-10-f2r2-2p-va   B against A (rule line 3)
#   em-svc1783  sv1:em-ex4fl-10-f4-eu-va     sv1:em-ex4fl-10-f2r2-2p-va   C (one pass with a voice, as served) against A
#   em-svd1783  sv1:em-ex4fl-10-f2r2-2p      sv2:ec-ex4fl-10-f2r2-2p-va   B against D1 (card file 2 + 2)
# The file measured is the tree's own mp4 of both arms (M1777_SRC=delivered): the lossless frames stay on the lane,
# which is not waited for. A card-file clip (ec-...) gets an em- name here (-f becomes -cardf): the chain reads em-*.
# The label to reuse names a label measured before: per-clip files of clips with the same name are taken from it.
# Not to be started under fasth3-cpu (measure1777.sh and pairs1712.sh take that lock themselves).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/split-voice
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; E12=/home/smarton/fasth3/data/t1712/enc
PAIRS=/home/smarton/fasth3/private/split-voice; SEEDS="42 43 44"
L=$1; BJ=${2%%:*}; BS=${2#*:}; AJ=${3%%:*}; AS=${3#*:}; LW=$4; RW=$5; RE=${6:-}
say() { echo "fin1783 $L $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
alias_of() { case $1 in ec-*) echo "em-$(echo "${1#ec-}" | sed 's/-f/-cardf/')" ;; *) echo "$1" ;; esac; }
BA=$(alias_of $BS); AA=$(alias_of $AS); O=$D/mout/$L; MR=$D/measures; W=$MR/$L/delivered
mkdir -p $O $MR $D/pairs-skip $PAIRS $W/{outA,enc,measures,b3,bg,stills,vb} || exit 1
for s in $SEEDS; do
  ln -sfn $D/out/$BJ/$BS-s$s.mp4 $O/$BA-s$s.mp4; ln -sfn $D/out/$AJ/$AS-s$s.mp4 $O/$AA-s$s.mp4
  [ -s $D/pairs-skip/pair-$L-s$s.mp4 ] || echo skip > $D/pairs-skip/pair-$L-s$s.mp4   # measure1777.sh makes no pair
done
$PY -I - $D/out/$BJ/results.jsonl $BS $BA $D/out/$AJ/results.jsonl $AS $AA > $O/results.jsonl.tmp <<'PYEOF' && mv $O/results.jsonl.tmp $O/results.jsonl || { say "results.jsonl failed"; exit 1; }
import sys, json
a = sys.argv[1:]
for f, stem, al in ((a[0], a[1], a[2]), (a[3], a[4], a[5])):
    for l in open(f):
        if not l.strip().startswith("{"):
            continue
        r = json.loads(l)
        c = r.get("clip") or ""
        if c.rsplit("-s", 1)[0] == stem and not r.get("warm_up_clip"):
            r["clip"] = al + "-s" + c.rsplit("-s", 1)[1]
            print(json.dumps(r))
PYEOF
: > $O/done
echo "a $L $(for s in $SEEDS; do printf '%s-s%s,' ${BA#em-} $s; done)$(for s in $SEEDS; do printf '%s-s%s,' ${AA#em-} $s; done | sed 's/,$//')" > $D/mout/plans-$L.txt
if [ -n "$RE" ] && [ -d $MR/$RE/delivered ]; then   # per-clip files of clips measured under another label
  R=$MR/$RE/delivered; n=0
  for c in $BA $AA; do for s in $SEEDS; do k=$c-s$s
    [ -e $R/measures/$k.rule.ok ] && [ ! -e $W/measures/$k.rule.ok ] || continue
    ln -sfn $O $W/outA/$k; [ -e $W/enc/$k.mp4 ] || ln -s $O/$k.mp4 $W/enc/$k.mp4
    cp -p $R/measures/$k.* $W/measures/ 2> /dev/null; cp -p $R/b3/$k.txt $W/b3/ 2> /dev/null
    cp -p $R/bg/one-$k.jsonl $W/bg/ 2> /dev/null; cp -p $R/stills/$k.png $W/stills/ 2> /dev/null; n=$((n + 1))
  done; done
  for tag in as arm; do   # the VBench rows of the same clip under the other label
    read -r _ _ om oam < <($PY -I -c "import sys; t=open(sys.argv[1]).read().split()[2].split(','); print(0, 0, 'em-'+t[0].rsplit('-s',1)[0], 'em-'+t[-1].rsplit('-s',1)[0])" $D/mout/plans-$RE.txt)
    for mine in "as $BA" "arm $AA"; do set -- $mine
      { [ $tag = as ] && [ "$om" = "$2" ]; } || { [ $tag = arm ] && [ "$oam" = "$2" ]; } || continue
      for s in $SEEDS; do [ -s $R/vb/vb-$tag-s$s.log ] && [ ! -s $W/vb/vb-$1-s$s.log ] && cp -p $R/vb/vb-$tag-s$s.log $W/vb/vb-$1-s$s.log; done
    done
  done
  say "reused the per-clip files of $n clip(s) of $RE"
fi
say "measure starts"
M1777_OUT=$D/mout M1777_MEASURES=$MR M1777_PLANS=$D/mout/plans-$L.txt M1777_PAIRS=$D/pairs-skip M1777_SRC=delivered \
  bash $P/t1777/measure1777.sh $L > $MR/$L.measure.log 2>&1; mrc=$?
say "measure rc=$mrc: $(tail -n 1 $MR/$L.measure.log | cut -c1-200)"
# VBench, first read on the device scorer: the rows still missing
: > $MR/$L/vbench.need
while read -r mp4 tag dims log; do grep -qs '^VB ' $log || echo "$mp4 $tag $dims $log" >> $MR/$L/vbench.need; done < $MR/$L/vbench.list
src=0
if [ -s $MR/$L/vbench.need ]; then
  $P/harness/bin/fasth3-score --device --list $MR/$L/vbench.need > $MR/$L.score.log 2>&1; src=$?
  say "score rc=$src ($(wc -l < $MR/$L/vbench.need) clip(s)): $(tail -n 1 $MR/$L.score.log | cut -c1-200)"
fi
M1777_OUT=$D/mout M1777_MEASURES=$MR M1777_PLANS=$D/mout/plans-$L.txt M1777_PAIRS=$D/pairs-skip M1777_SRC=delivered \
  bash $P/t1777/measure1777.sh --foldD $L >> $MR/$L.measure.log 2>&1 || say "foldD failed"
prc=0
for s in $SEEDS; do
  [ -s $PAIRS/pair-$L-s$s.mp4 ] && continue
  bash -c 'echo $$ > "$0"; exec bash "$@"' $W/pairs.pid $P/t1712/pairs1712.sh "$(realpath -m --relative-to=$E12 $PAIRS/pair-$L-s$s)" \
    "$(readlink -f $O/$BA-s$s.mp4)" "$LW seed $s" "$(readlink -f $O/$AA-s$s.mp4)" "$RW seed $s" >> $MR/$L.pairs.log 2>&1 \
    || { say "pair of seed $s failed"; prc=1; rm -f $E12/pairs.tmp.$(cat $W/pairs.pid).mp4; }
done
say "END measure=$mrc score=$src pairs=$prc; table $MR/$L/TABLE.md; pairs $PAIRS/pair-$L-s{42,43,44}.mp4"
[ $mrc = 0 ] && [ $prc = 0 ] && { [ $src = 0 ] || [ $src = 75 ]; }
