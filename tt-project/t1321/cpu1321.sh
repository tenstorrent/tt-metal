#!/bin/bash
# cpu1321.sh [seed ...]: the CPU batch of task #1321 over the frames of its blx04 job (label lxh, adapter v1.3).
# Per seed: the exports (pin, nopin, raw at crf 17; raw23, raw23sf) into exports3/, the rows into rows3.jsonl
# (ours, Console's clip and the as-served clip of the chat's batch). Then tables3.txt, the same-noise check against
# job 707's seed-44 frames, the chat's fixed perframe.py beside our D on new clips, and the rule's decisions.
# One process at a time, each through fasth3-cpu. Safe to rerun: exports and rows that exist are skipped.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal; T=$P/tt-project/t1321; cd $P
PY="tt-project/harness/bin/fasth3-cpu python_env/bin/python -I -B"
FR=/home/smarton/fasth3/data/t1321/out/lxh; PIC=/home/smarton/fasth3/data/t1321/frames/ex4-first.png
X=/home/smarton/fasth3/private/lx-frame0-pin/exports3; C=/home/smarton/chat-run/cb/b1; CT=/home/smarton/chat-run
ROWS=$T/rows3.jsonl
FR12=/home/smarton/fasth3/data/t1321/out/lxh12
seeds=${*:-44 42 43}; have=; have12=
for s in $seeds; do
    y=$FR/lxh-ex4s-n243-f4-a-s$s.yuv
    [ -e $y ] && [ -e ${y%.yuv}.json ] || { echo "CPU1321 seed $s: no finished frames yet"; continue; }
    have="$have $s"
    { [ -e $X/v13-s$s-raw23sf.mp4 ] && [ -e $X/v13-s$s.fit.json ]; } || $PY $T/lx1321.py export $y $PIC $X v13-s$s
    it=
    for a in pin nopin raw; do it="$it v13-s$s-$a=$X/v13-s$s-$a.mp4,$X/v13-s$s-$a.pre.npy"; done
    $PY $T/lx1321.py rows $PIC $ROWS $it v13-s$s-raw23=$X/v13-s$s-raw23.mp4 v13-s$s-raw23sf=$X/v13-s$s-raw23sf.mp4 \
        console-s$s=$C/ttc-s$s.mp4 served-s$s=$C/lx-s$s.mp4
    # adapter v1.2 on our stack (label lxh12), same noise: the raw arm and the two Console recipes
    y=$FR12/lxh12-ex4s-n243-f4-a-s$s.yuv
    if [ -e $y ] && [ -e ${y%.yuv}.json ]; then
        { [ -e $X/v12-s$s-raw23sf.mp4 ] && [ -e $X/v12-s$s.fit.json ]; } || $PY $T/lx1321.py export $y $PIC $X v12-s$s
        $PY $T/lx1321.py rows $PIC $ROWS v12-s$s-raw=$X/v12-s$s-raw.mp4,$X/v12-s$s-raw.pre.npy v12-s$s-nopin=$X/v12-s$s-nopin.mp4,$X/v12-s$s-nopin.pre.npy \
            v12-s$s-raw23=$X/v12-s$s-raw23.mp4 v12-s$s-raw23sf=$X/v12-s$s-raw23sf.mp4
        have12="$have12 $s"
    fi
done
[ -n "$have" ] || { echo "CPU1321 nothing to do"; exit 4; }
{
    echo "tables3.txt  task 1321, made $(TZ=America/Los_Angeles date '+%H:%M PST %Y-%m-%d') on blx04. Seeds:$have."
    echo "Tools (sha256): lx1321.py $(sha256sum < $T/lx1321.py | cut -c1-16), serving1321.py $(sha256sum < $T/serving1321.py | cut -c1-16);"
    echo "  the chat's perframe.py $(sha256sum < $CT/perframe.py | cut -c1-64)"
    echo "  first.py $(sha256sum < $CT/first.py | cut -c1-64)"
    echo "  bands.py $(sha256sum < $CT/bands.py | cut -c1-64)"
    echo "All figures here are in true units (read after 02:50 PST 12-05)."
    echo "D is the rule's whole-frame read (perframe.py with MARGIN=0). D16 leaves a 16-pixel border out of frame and picture:"
    echo "perframe.py's default since its change at 05:09 PST 12-05. A whole-frame figure never sits beside a D16 one unnamed."
    for s in $have; do
        echo; echo "=== seed $s ==="
        v12=; case " $have12 " in *" $s "*) v12="v12-s$s-raw v12-s$s-raw23 v12-s$s-raw23sf" ;; esac
        $PY $T/lx1321.py table $ROWS v13-s$s-pin v13-s$s-nopin v13-s$s-raw v13-s$s-raw23 v13-s$s-raw23sf $v12 console-s$s served-s$s
    done
} > $T/tables3.txt.tmp
mv $T/tables3.txt.tmp $T/tables3.txt
# The chat's fixed perframe.py beside our D on a new clip of each seed (the pin export) and Console's clip.
{
    echo "check-perframe3.txt  the chat's perframe.py ($(sha256sum < $CT/perframe.py | cut -c1-16)) as it is now, $(TZ=America/Los_Angeles date '+%H:%M PST %Y-%m-%d')"
    for s in $have; do
        echo "--- seed $s, MARGIN=0 (whole frame, the rule's D)"
        MARGIN=0 $PY $CT/perframe.py $PIC $X/v13-s$s-pin.mp4 $X/v13-s$s-raw.mp4 $C/ttc-s$s.mp4
        echo "--- seed $s, perframe.py's default (16-pixel border left out, our D16)"
        $PY $CT/perframe.py $PIC $X/v13-s$s-pin.mp4 $X/v13-s$s-raw.mp4 $C/ttc-s$s.mp4
    done
} > $T/check-perframe3.txt.tmp 2>&1 || echo "CPU1321 perframe.py failed (see check-perframe3.txt)"
mv $T/check-perframe3.txt.tmp $T/check-perframe3.txt
# Same noise, same clip: this job's seed 44 against job 707's frames (task 1299).
if [ -e $FR/lxh-ex4s-n243-f4-a-s44.yuv ]; then
    $PY $T/same1321.py $FR/lxh-ex4s-n243-f4-a-s44.yuv /home/smarton/fasth3/data/t1299/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv > $T/same-s44.txt.tmp 2>&1 || true
    mv $T/same-s44.txt.tmp $T/same-s44.txt
fi
python3 -I -B $T/decide1321.py $ROWS > $T/decide3.txt.tmp; mv $T/decide3.txt.tmp $T/decide3.txt
echo "CPU1321 done:$have; adapter v1.2:${have12:- none}"
