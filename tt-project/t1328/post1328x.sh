#!/bin/bash
# Task 1328 step A, the sets added by the dated lines of RULE-SHARP2P.txt (D3, D4), CPU only, through fasth3-cpu.
#   post1328x.sh web   the web's two-pass shapes under serving's sharpen: 4 small + 3 full LCM (task 1315's frames,
#                      three seeds, with its as-served arm) and 8 small + 3 full LCM (task 1317's frames, seed 44;
#                      its Euler twin of seed 42 beside)
#   post1328x.sh eu    the Euler set: one pass 4 Euler and 3 small + 1 full Euler, seeds 44 and 42, dumps copied
#                      from task 1324's stream-pair job by copy1328.sh
# Reruns resume: finished exports, rows and background pairs are skipped.
set -u
SET=${1:?web or eu}
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1328
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
R=/home/smarton/fasth3/private/stream-2pass; DATA=/home/smarton/fasth3/data/t1328
F=/home/smarton/fasth3/data/t1316/frames; C=/home/smarton/chat-run; CB=$C/cb/b1   # read only
export TZ=America/Los_Angeles
grep -q '^D4\. ' "$R/RULE-SHARP2P.txt" || { echo "post: the dated lines D1-D4 are not in RULE-SHARP2P.txt"; exit 1; }
mkdir -p "$R/tools" "$R/bg" "$R/log" "$DATA/clips"
say() { echo "post $SET $(date '+%H:%M:%S PST'): $*"; }
fail() { say "FAILED: $*"; exit 1; }
run() { "$CPU" "$PY" -I "$D/measure1328.py" "$@"; }

tools() {  # tools <tag> clip...   the chat's measures, both margins
    local tag=$1; shift
    for mg in 16 0; do
        for tool in perframe bands; do
            [ -s "$R/tools/$tool.$tag.m$mg.txt" ] && continue
            MARGIN=$mg "$CPU" "$PY" -I "$C/$tool.py" "$C/chili/ex4-first.jpg" "$@" > "$R/tools/$tool.$tag.m$mg.txt.tmp" \
                2> "$R/log/$tool.$tag.m$mg.err" || fail "$tool $tag margin $mg"
            mv "$R/tools/$tool.$tag.m$mg.txt.tmp" "$R/tools/$tool.$tag.m$mg.txt"
        done
    done
    [ -s "$R/tools/first.$tag.txt" ] && return 0
    "$CPU" "$PY" -I "$C/first.py" "$@" > "$R/tools/first.$tag.txt.tmp" 2> "$R/log/first.$tag.err" || fail "first $tag"
    mv "$R/tools/first.$tag.txt.tmp" "$R/tools/first.$tag.txt"
}
bg() {  # bg <cell> <pairs file>
    "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$2" --out "$R/bg/rows.jsonl" --viz "$R/bg/viz" --cell "$1" \
        >> "$R/log/bgstab-$SET.log" 2>&1 || fail "bgstab $1"
}
clip() { echo "$R/clips/$1.mp4"; }

if [ "$SET" = web ]; then
    A=/home/smarton/fasth3/data/t1315/out/v1t; B=/home/smarton/fasth3/data/t1317/out/v1t
    ITEMS=(); FL=(); SP=("W83-s44" "W83e-s42")
    for s in 44 42 43; do
        ITEMS+=("WSV-s$s=$A/v1t-ex4fl-10-sv-s$s" "W43-s$s=$A/v1t-ex4fl-10-2p4-s$s"); FL+=("WSV-s$s" "W43-s$s")
    done
    ITEMS+=("W83-s44=$B/v1t-ex4s-10-f8-2p-s44" "W83e-s42=$B/v1t-ex4s-10-f8-2e-s42")
    for mode in st.sharp st; do
        [ -e "$R/log/done.web.$mode" ] && { say "$mode done before"; continue; }
        say "$mode: export"
        run export "$R" "$mode" "${ITEMS[@]}" || fail "export $mode"
        fl=(); sp=()
        for n in "${FL[@]}"; do fl+=("$(clip "$n.$mode")"); done
        for n in "${SP[@]}"; do sp+=("$(clip "$n.$mode")"); done
        run check "$R" "${fl[@]}" "${sp[@]}" || fail "check $mode"
        say "$mode: the chat's tools"
        tools "web.$mode" "${fl[@]}" "${sp[@]}"
        say "$mode: rows of RULE-CUTS"
        run rows "$R" "$F/ex4-first.png" "$F/ex4-last.png" "${fl[@]}" || fail "rows $mode"
        run rows "$R" "$F/ex4-first.png" - "${sp[@]}" || fail "rows $mode start picture"
        : > "$R/bg/pairs-web.$mode.txt"
        for s in 44 42 43; do
            echo "W43-s$s.$mode $(clip "WSV-s$s.$mode") $(clip "W43-s$s.$mode")" >> "$R/bg/pairs-web.$mode.txt"
        done
        bg "$mode" "$R/bg/pairs-web.$mode.txt"
        date > "$R/log/done.web.$mode"
    done
    say "what the sharpen itself does to the background"
    : > "$R/bg/pairs-web.self.txt"
    for n in W43-s44 W43-s42 W43-s43 WSV-s44 W83-s44 W83e-s42; do
        echo "$n.self $(clip "$n.st") $(clip "$n.st.sharp")" >> "$R/bg/pairs-web.self.txt"
    done
    bg self "$R/bg/pairs-web.self.txt"
    date > "$R/log/done.web.rows"
    say "pairs"
    for s in 44 42 43; do
        run pair "$R" "W43-s$s.st.sharp" "$(clip "WSV-s$s.st.sharp")" "$(clip "W43-s$s.st.sharp")" \
            "LEFT served, one pass 4 (sharpened) seed $s" "RIGHT two passes 4 small + 3 full (sharpened) seed $s" "$R/clips/W43-s$s.wav" || fail "pair W43 $s"
    done
    run pair "$R" "W83-s44.sharp-vs-plain" "$(clip "W83-s44.st")" "$(clip "W83-s44.st.sharp")" \
        "LEFT 8 small + 3 full, plain (as served today) seed 44" "RIGHT the same clip with the sharpen" "$R/clips/W83-s44.wav" || fail "pair W83"
    run pair "$R" "W43-s44.sharp-vs-plain" "$(clip "W43-s44.st")" "$(clip "W43-s44.st.sharp")" \
        "LEFT 4 small + 3 full, plain (as served today) seed 44" "RIGHT the same clip with the sharpen" "$R/clips/W43-s44.wav" || fail "pair W43 self"
    date > "$R/log/done.web"
    say "all done"
    exit 0
fi

[ "$SET" = eu ] || { echo "post: unknown set $SET"; exit 1; }
E=$DATA/eu
ITEMS=()
for s in 44 42; do
    for n in srv-ex4fl-10-f4-eu-s$s srv-ex4fl-10-f3r1-2e-s$s; do [ -e "$E/$n.ok" ] || fail "no copied dump $n"; done
    ITEMS+=("SRVe-s$s=$E/srv-ex4fl-10-f4-eu-s$s" "2Pe-s$s=$E/srv-ex4fl-10-f3r1-2e-s$s")
done
for mode in st.sharp st me.sharp me; do
    [ -e "$R/log/done.eu.$mode" ] && { say "$mode done before"; continue; }
    say "$mode: export"
    run export "$R" "$mode" "${ITEMS[@]}" || fail "export $mode"
    clips=()
    for a in SRVe 2Pe; do for s in 44 42; do clips+=("$(clip "$a-s$s.$mode")"); done; done
    run check "$R" "${clips[@]}" || fail "check $mode"
    say "$mode: the chat's tools"
    tools "eu.$mode" "${clips[@]}"
    say "$mode: rows of RULE-CUTS"
    run rows "$R" "$F/ex4-first.png" "$F/ex4-last.png" "${clips[@]}" || fail "rows $mode"
    if [ "$mode" = st.sharp ] || [ "$mode" = st ]; then
        : > "$R/bg/pairs-eu.$mode.txt"
        for s in 44 42; do
            echo "2Pe-s$s.$mode $(clip "SRVe-s$s.$mode") $(clip "2Pe-s$s.$mode")" >> "$R/bg/pairs-eu.$mode.txt"
        done
        bg "$mode" "$R/bg/pairs-eu.$mode.txt"
        [ "$mode" = st.sharp ] && what="sharpened, stream encode" || what="plain, stream encode"
        for s in 44 42; do
            run pair "$R" "2Pe-s$s.$mode" "$(clip "SRVe-s$s.$mode")" "$(clip "2Pe-s$s.$mode")" \
                "LEFT served, one pass 4 Euler ($what) seed $s" "RIGHT two passes 3 small + 1 full Euler ($what) seed $s" "$R/clips/2Pe-s$s.wav" || fail "pair 2Pe $s $mode"
        done
    fi
    if [ "$mode" = st.sharp ]; then
        for s in 44 42; do
            run crops "$R" "$F/ex4-first.png" "crops-eu-s$s.jpg" "served sharp=$(clip "SRVe-s$s.$mode")" \
                "3+1 Euler sharp=$(clip "2Pe-s$s.$mode")" "3+1 LCM sharp=$(clip "2P-s$s.$mode")" "console=$CB/ttc-s$s.mp4" || fail "crops $s"
        done
    fi
    date > "$R/log/done.eu.$mode"
    say "$mode: done"
done
say "all done"
