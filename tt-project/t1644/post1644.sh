#!/bin/bash
# post1644.sh <rc file of the render chain> <rc file of the frames fetch>: CPU steps of task 1644 on blx04, one at a time.
#  1. quick read of a cell as soon as its small files are here (<cell>.small): quick1644.py on the driver mp4s
#     -> post/quick/<cell>/{QUICK.txt,quick.json,sheet-s<seed>.png}, marker post/quick/<cell>.done
#  2. the rule-file measures of a cell and seed once its lossless frames are here (<cell>.fetched): qual1644.sh
#     (CPU only, through fasth3-cpu inside that script) -> post/s<seed>/<cell>.qual (its exit code), log <cell>.qual.log
#  3. at the end: 1280 px pairs of the portrait cells (sbs1644.sh), the quick read again on the raw exports
#     (post/quickraw/<cell>/), and the raw exports to fasth3-score (never on blx04; no route: logged, exit code kept).
# Ends when all is done, or when both chains have ended and nothing more can come, or after POST1644_WALL seconds.
# Last line: POST1644 DONE rc=<n>.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1644
OUT=/home/smarton/fasth3/data/t1644/out; P=/home/smarton/fasth3/data/t1644/post
PRIV=/home/smarton/fasth3/private/flash/firstlast-rung-shapes
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
LRC=${1:?rc file of the render chain}; FRC=${2:?rc file of the frames fetch}
CELLS="fl10-768x1344 fl15-768x1344 fl10-1536x672 fl15-1536x672"
WALL=${POST1644_WALL:-25200}; t0=$(date +%s); last=0; worst=0
say() { echo "post1644 $(TZ=America/Toronto date +%H:%M:%S) EST: $*"; }
mkdir -p $P/quick $P/quickraw $P/s42 $P/s43 $P/vb
while :; do
    did=0; pend=0
    for c in $CELLS; do
        [ -e $P/quick/$c.done ] && continue
        pend=1
        [ -e $OUT/$c.small ] || continue
        mkdir -p $P/quick/$c
        $T/harness/bin/fasth3-cpu $PY -I $D/quick1644.py $c mp4 $P/quick/$c > $P/quick/$c.log 2>&1; rc=$?
        echo $rc > $P/quick/$c.done; did=1
        say "$c: quick read rc $rc ($P/quick/$c/QUICK.txt)"
        ttp progress report result --key quick-$c "quick read of $c on the driver mp4s, rc $rc: $P/quick/$c/QUICK.txt" > /dev/null 2>&1
    done
    if [ $did = 0 ]; then
        for c in $CELLS; do for s in 42 43; do
            [ -e $P/s$s/$c.qual ] && continue
            pend=1
            [ $did = 0 ] && [ -e $OUT/$c.fetched ] || continue
            bash $D/qual1644.sh $c $s > $P/s$s/$c.qual.log 2>&1; rc=$?
            echo $rc > $P/s$s/$c.qual; did=1; [ $rc -gt $worst ] && worst=$rc
            say "$c seed $s: qual1644.sh rc $rc (log $P/s$s/$c.qual.log)"
            ttp progress report result --key qual-$c-s$s "rule-file measures of $c seed $s, rc $rc: $PRIV/s$s/QUAL-$c.txt" > /dev/null 2>&1
        done; done
    fi
    [ $pend = 0 ] && break
    [ $did = 1 ] && continue
    if [ -e $LRC ] && [ -e $FRC ]; then
        [ $last = 1 ] && { say "both chains have ended and cells are still missing"; worst=7; break; }
        last=1; continue
    fi
    [ $(($(date +%s) - t0)) -gt $WALL ] && { say "wall of $WALL s reached"; worst=7; break; }
    sleep 30
done
bash $D/sbs1644.sh > $P/sbs1644.log 2>&1; say "1280 px pairs of the portrait cells: rc $? (log $P/sbs1644.log)"
for c in $CELLS; do
    mkdir -p $P/quickraw/$c
    $T/harness/bin/fasth3-cpu $PY -I $D/quick1644.py $c raw $P/quickraw/$c > $P/quickraw/$c.log 2>&1
    say "$c: quick read on the raw exports rc $? ($P/quickraw/$c/QUICK.txt)"
done
LIST=$P/vb1644.list; : > $LIST
for c in $CELLS; do for s in 42 43; do for ARM in on off; do
    f=$(ls $PRIV/s$s/flash$ARM-t1644-$c-*-s$s-raw.mp4 2>/dev/null | head -1)
    [ -n "$f" ] && echo "$f t1644-$c-s$s-$ARM subject_consistency,background_consistency,imaging_quality $P/vb/$c-s$s-$ARM.log" >> $LIST
done; done; done
vrc=0
if [ -s $LIST ]; then
    $T/harness/bin/fasth3-score --list $LIST > $P/vb1644.log 2>&1; vrc=$?
    say "scoring of $(wc -l < $LIST) clips: fasth3-score rc $vrc (log $P/vb1644.log)"
    ttp progress report result --key vbench "fasth3-score of $(wc -l < $LIST) raw exports, rc $vrc: $P/vb/" > /dev/null 2>&1
fi
[ $worst = 0 ] && worst=$vrc
echo "POST1644 DONE rc=$worst"
exit $worst
