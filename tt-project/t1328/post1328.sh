#!/bin/bash
# Task 1328 step A: the sharpen rows of the two-pass stream cut, CPU only, from task 1316's lossless frames.
# Every CPU step goes through fasth3-cpu (one process at a time, 4 threads, nice 19, CPUs 16-23).
# RULE-SHARP2P.txt was written before this script first ran. Reruns resume: finished exports and rows are skipped.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1328
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/stream-2pass; DATA=/home/smarton/fasth3/data/t1328
O=/home/smarton/fasth3/data/t1316/out; F=/home/smarton/fasth3/data/t1316/frames
C=/home/smarton/chat-run; CB=$C/cb/b1   # read only
export TZ=America/Los_Angeles
[ -s "$R/RULE-SHARP2P.txt" ] || { echo "post: no RULE-SHARP2P.txt, the rule comes first"; exit 1; }
(cd "$R" && sha256sum -c RULE-SHARP2P.sha256 > /dev/null) || echo "post: note: RULE-SHARP2P.txt has dated lines added since its first hash"
mkdir -p "$R/tools" "$R/bg" "$R/log" "$DATA/clips"
[ -e "$R/clips" ] || ln -s "$DATA/clips" "$R/clips"
say() { echo "post $(date '+%H:%M:%S PST'): $*"; }
fail() { say "FAILED: $*"; exit 1; }
sha256sum "$C/perframe.py" "$C/bands.py" "$C/first.py" "$T/t990/bgstab.py" > "$R/tools/TOOLS.sha256"

ITEMS=()
for s in 44 42; do
    ITEMS+=("SRV-s$s=$O/srv/srv-ex4fl-10-f4-eu-s$s" "2P-s$s=$O/srv/srv-ex4fl-10-f3r1-2p-s$s"
            "O32-s$s=$O/sol/sol-ex4fl-10-f3r1-2p-s$s")
done

tools() {  # tools <tag> clip...   the chat's measures, both margins
    local tag=$1; shift
    for mg in 0 16; do
        MARGIN=$mg "$CPU" "$PY" -I "$C/perframe.py" "$C/chili/ex4-first.jpg" "$@" > "$R/tools/perframe.$tag.m$mg.txt.tmp" \
            2> "$R/log/perframe.$tag.m$mg.err" || fail "perframe $tag margin $mg"
        mv "$R/tools/perframe.$tag.m$mg.txt.tmp" "$R/tools/perframe.$tag.m$mg.txt"
    done
    "$CPU" "$PY" -I "$C/first.py" "$@" > "$R/tools/first.$tag.txt.tmp" 2> "$R/log/first.$tag.err" || fail "first $tag"
    mv "$R/tools/first.$tag.txt.tmp" "$R/tools/first.$tag.txt"
}
bands() {
    local tag=$1; shift
    for mg in 0 16; do
        MARGIN=$mg "$CPU" "$PY" -I "$C/bands.py" "$C/chili/ex4-first.jpg" "$@" > "$R/tools/bands.$tag.m$mg.txt.tmp" \
            2> "$R/log/bands.$tag.m$mg.err" || fail "bands $tag margin $mg"
        mv "$R/tools/bands.$tag.m$mg.txt.tmp" "$R/tools/bands.$tag.m$mg.txt"
    done
}
bg() {  # bg <mode>   arm against SRV under the same export and seed
    local mode=$1
    [ -e "$R/log/done.bg.$mode" ] && return 0
    : > "$R/bg/pairs-$mode.txt.tmp"
    for a in 2P O32; do for s in 44 42; do
        echo "$a-s$s.$mode $R/clips/SRV-s$s.$mode.mp4 $R/clips/$a-s$s.$mode.mp4" >> "$R/bg/pairs-$mode.txt.tmp"
    done; done
    mv "$R/bg/pairs-$mode.txt.tmp" "$R/bg/pairs-$mode.txt"
    "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$R/bg/pairs-$mode.txt" --out "$R/bg/rows.jsonl" --viz "$R/bg/viz" \
        --cell "$mode" > "$R/log/bgstab-$mode.log" 2>&1 || fail "bgstab $mode"
    date > "$R/log/done.bg.$mode"
}
pairs() {
    local mode=$1 what=$2
    for s in 44 42; do
        "$CPU" "$PY" -I "$D/measure1328.py" pair "$R" "2P-s$s.$mode" "$R/clips/SRV-s$s.$mode.mp4" "$R/clips/2P-s$s.$mode.mp4" \
            "LEFT served, one pass 4 ($what) seed $s" "RIGHT two passes 3 small + 1 full ($what) seed $s" "$R/clips/2P-s$s.wav" || fail "pair 2P $s $mode"
        "$CPU" "$PY" -I "$D/measure1328.py" pair "$R" "O32-s$s.$mode" "$R/clips/SRV-s$s.$mode.mp4" "$R/clips/O32-s$s.$mode.mp4" \
            "LEFT served, one pass 4 ($what) seed $s" "RIGHT 3 small + 1 full, overlap 32 ($what) seed $s" "$R/clips/O32-s$s.wav" || fail "pair O32 $s $mode"
    done
}

for mode in st.sharp st me.sharp me; do
    [ -e "$R/log/done.$mode" ] && { say "$mode done before"; continue; }
    say "$mode: export"
    "$CPU" "$PY" -I "$D/measure1328.py" export "$R" "$mode" "${ITEMS[@]}" || fail "export $mode"
    clips=()
    for a in SRV 2P O32; do for s in 44 42; do clips+=("$R/clips/$a-s$s.$mode.mp4"); done; done
    "$CPU" "$PY" -I "$D/measure1328.py" check "$R" "${clips[@]}" || fail "check $mode"
    say "$mode: the chat's tools"
    tools "$mode" "${clips[@]}"
    say "$mode: rows of RULE-CUTS"
    "$CPU" "$PY" -I "$D/measure1328.py" rows "$R" "$F/ex4-first.png" "$F/ex4-last.png" "${clips[@]}" || fail "rows $mode"
    date > "$R/log/decide.$mode"
    bands "$mode" "${clips[@]}"
    if [ "$mode" = st.sharp ]; then
        say "console clips"
        tools console "$CB/ttc-s44.mp4" "$CB/ttc-s42.mp4" "$CB/ttc-s43.mp4"
        bands console "$CB/ttc-s44.mp4" "$CB/ttc-s42.mp4" "$CB/ttc-s43.mp4"
        "$CPU" "$PY" -I "$D/measure1328.py" rows "$R" "$F/ex4-first.png" - "$CB/ttc-s44.mp4" "$CB/ttc-s42.mp4" "$CB/ttc-s43.mp4" || fail "rows console"
        say "$mode: background"
        bg "$mode"
        say "$mode: pairs and crops"
        pairs "$mode" "sharpened, stream encode"
        for s in 44 42; do
            "$CPU" "$PY" -I "$D/measure1328.py" crops "$R" "$F/ex4-first.png" "crops-s$s.jpg" "served sharp=$R/clips/SRV-s$s.$mode.mp4" \
                "3+1 sharp=$R/clips/2P-s$s.$mode.mp4" "3+1 ov32 sharp=$R/clips/O32-s$s.$mode.mp4" "console=$CB/ttc-s$s.mp4" || fail "crops $s"
        done
    fi
    if [ "$mode" = st ]; then
        bg "$mode"
        pairs "$mode" "plain, stream encode"
    fi
    date > "$R/log/done.$mode"
    say "$mode: done"
done
say "all done"
