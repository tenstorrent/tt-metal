#!/bin/bash
# afterall1465.sh: the CPU post after each of this task's chains, one at a time in the wrapper's order (seq1465.sh):
# waits for t1465/<chain>.done, runs the post script on the chain's label when the job left a clip, and writes
# t1465/post-<chain>.done "<chain rc> <post rc or none>". A chain the wrapper left out (the wrapper's rc file is there,
# the chain's exit file is not) gets "none no-chain". Started detached; it holds no device, and no CPU while it waits
# (the post scripts take fasth3-cpu per command themselves).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1465
SEQRC=${SEQRC:-$T/state/runs/5488/seq1465b.rc}
one() {  # one <chain> <label> <post script>
    local N=$1 LABEL=$2 POST=$3 OUT=$D/post-$1.done n=0 rc prc=none
    [ -s "$OUT" ] && return 0
    while [ ! -s "$D/$N.done" ]; do
        if [ -s "$SEQRC" ]; then
            sleep 5
            [ -s "$D/$N.done" ] && break
            echo "none no-chain" > "$OUT.tmp"; mv -f "$OUT.tmp" "$OUT"; return 0
        fi
        n=$((n + 1))
        if [ $n -gt 2880 ]; then echo "none timeout" > "$OUT.tmp"; mv -f "$OUT.tmp" "$OUT"; return 3; fi
        sleep 30
    done
    rc=$(cat "$D/$N.done")
    if ls /home/smarton/fasth3/data/t1465/out/$LABEL/*.mp4 > /dev/null 2>&1 || ls /home/smarton/fasth3/data/t1465/out/$LABEL/frames/*.yuv > /dev/null 2>&1; then
        bash $D/$POST $LABEL < /dev/null; prc=$?
    fi
    echo "$rc $prc" > "$OUT.tmp"; mv -f "$OUT.tmp" "$OUT"
}
one s41 flashs41 post1465.sh || exit 3
one s42 flashs42 post1465.sh || exit 3
one o61 flasho61 post1465.sh || exit 3
one m1 flashm1 postm1465.sh || exit 3
