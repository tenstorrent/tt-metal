#!/bin/bash
# Task 1328, rule line D5 of RULE-SHARP2P.txt: the chat's perframe.py on the fur window (BOX), raw and sharpened
# exports, the stream sets, the web shapes, Console's clips and task 1324's 10-seed clips. CPU only, through
# fasth3-cpu. Reads only; writes $R/tools/perframe.fur.*.txt. A rerun skips finished files.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/stream-2pass
C=/home/smarton/chat-run; CB=$C/cb/b1; H=/home/smarton/fasth3/private/head-dip-rate/clips   # read only
BOX=100,330,320,240; MG=16
export TZ=America/Los_Angeles
grep -q "^D5\. ADDED" "$R/RULE-SHARP2P.txt" || { echo "fur: rule line D5 is not in RULE-SHARP2P.txt"; exit 1; }
say() { echo "fur $(date '+%H:%M:%S PST'): $*"; }
{ sha256sum "$C/perframe.py"; echo "BOX=$BOX MARGIN=$MG start picture $C/chili/ex4-first.jpg"; date '+%Y-%m-%d %H:%M:%S PST'; } > "$R/tools/TOOLS-FUR.sha256"
run() {  # run <tag> <box or -> clip...
    local tag=$1 box=$2; shift 2
    local out="$R/tools/perframe.$tag.txt"
    [ -s "$out" ] && { say "$tag done before"; return 0; }
    if [ "$box" = - ]; then
        MARGIN=$MG "$CPU" "$PY" -I "$C/perframe.py" "$C/chili/ex4-first.jpg" "$@" > "$out.tmp" 2> "$R/log/perframe.$tag.err" || { say "FAILED $tag"; exit 1; }
    else
        BOX=$box MARGIN=$MG "$CPU" "$PY" -I "$C/perframe.py" "$C/chili/ex4-first.jpg" "$@" > "$out.tmp" 2> "$R/log/perframe.$tag.err" || { say "FAILED $tag"; exit 1; }
    fi
    mv "$out.tmp" "$out"; say "$tag: $(grep -c frames "$out") clips"
}
cl() { local mode=$1; shift; for c in "$@"; do printf '%s ' "$R/clips/$c.$mode.mp4"; done; }
run fur.console "$BOX" "$CB/ttc-s44.mp4" "$CB/ttc-s42.mp4" "$CB/ttc-s43.mp4"
for mode in st st.sharp; do
    run "fur.eu.$mode" "$BOX" $(cl $mode SRVe-s44 2Pe-s44 SRVe-s42 2Pe-s42)
    run "fur.lcm.$mode" "$BOX" $(cl $mode SRV-s44 2P-s44 O32-s44 SRV-s42 2P-s42 O32-s42)
    run "fur.web.$mode" "$BOX" $(cl $mode WSV-s44 W43-s44 WSV-s42 W43-s42 WSV-s43 W43-s43 W83-s44 W83e-s42)
done
# the tool's whole-frame figures today against the rows stored before its 05:58 PST edit (same clips, MARGIN=16)
run whole.recheck - "$R/clips/SRV-s44.st.sharp.mp4" "$R/clips/2P-s44.st.sharp.mp4" "$CB/ttc-s44.mp4"
# beside, a measure only: task 1324's 10 seeds (its measure export, no sharpen), served and 3 small + 1 full
for a in f4-eu f3r1-2e f3r1-2p; do
    clips=(); for s in 42 43 44 45 46 47 48 49 50 51; do clips+=("$H/srv-ex4fl-10-$a-s$s.mp4"); done
    run "fur.h10.$a" "$BOX" "${clips[@]}"
done
date > "$R/log/done.fur"; say "all done"
