#!/usr/bin/env bash
# Task 1332: CPU post step of the blur arms. Every step skips what is done, so a rerun resumes.
#   post1332.sh pass          one pass over the clips that exist now (exports, rows, table, crops, pairs, background)
#   post1332.sh loop RUNDIR   passes until the four device chains have ended, one last pass, VBench, table and page
# All CPU work goes through harness/bin/fasth3-cpu (one process at a time, 4 threads, CPUs 16-23).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1332
R=/home/smarton/fasth3/private/blur-4step
O=/home/smarton/fasth3/data/t1332/out
F=/home/smarton/fasth3/data/t1332/frames
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg
B1=$CHAT/cb/b1
LABELS="v1t q7a v1tm q7ah"
SEEDS="44 42 43"
export TZ=America/Los_Angeles
mkdir -p "$R/clips" "$R/pairs" "$R/log" "$R/bg" "$R/vb" "$R/pf" "$R/bd" "$R/console"
say() { echo "post1332 $(date '+%H:%M:%S PST'): $*"; }

names() { # clips of a label whose frames, sound and record are all on disk
    local j b
    for j in "$O/$1"/*-s4[234].json; do
        [ -f "$j" ] || continue
        b=${j%.json}
        [ -f "$b.yuv" ] && [ -f "$b.aud.npy" ] && basename "$b"
    done
}

served() { # the as-served clip of the same model and seed: <label> <seed>
    case $1 in v1t | v1tm) echo "$R/clips/v1t-ex4fl-10-sv-s$2.mp4" ;; *) echo "$R/clips/q7a-ex4fl-10-sv-s$2.mp4" ;; esac
}

tool() { # the chat's perframe.py or bands.py on one clip, kept per clip: <pf|bd> <script> <clip>
    local out
    out="$R/$1/$(basename "$3" .mp4).txt"
    [ -s "$out" ] && return 0
    if "$CPU" "$PY" -I "$CHAT/$2" "$PIC" "$3" > "$out.tmp" 2>> "$R/log/$1.err"; then mv "$out.tmp" "$out"; else
        say "$2 failed on $3"
        rm -f "$out.tmp"
    fi
}

NOTED=1
table() { # table and page; once both served arms have rows, one interim note with the first rows
    "$PY" -I "$D/table1332.py" > "$R/log/table.log" 2>&1 || say "table failed (see log/table.log)"
    [ $NOTED = 0 ] || return 0
    "$PY" -I "$D/table1332.py" --brief > "$R/log/brief.txt" 2> /dev/null || return 0
    grep -q "^erosmax-served .*(3 seeds)" "$R/log/brief.txt" && grep -q "^olderos-served .*(3 seeds)" "$R/log/brief.txt" || return 0
    "$T/harness/bin/ttp" note "t1332 first rows (interim; detail at frames 8/24/120, line 1.40, raw export | with sharpen): $(grep -E '^(console|erosmax-served|erosmax-refine|erosmax-lcm4|erosmax-8fwd|olderos-served|olderos-refine|olderos-card)' "$R/log/brief.txt" | cut -c1-140 | tr '\n' ';' | cut -c1-1700)" > /dev/null 2>&1
    NOTED=1
    date '+%H:%M:%S PST' > "$R/log/first-rows.done"
}

pass() {
    local l n s c b arm clips=() chat=() raw=() pairs
    # 1. exports: raw and with serving's sharpen, from the same lossless frames
    for l in $LABELS; do
        mapfile -t ns < <(names "$l")
        [ ${#ns[@]} -gt 0 ] || continue
        "$CPU" "$PY" -I "$D/measure1332.py" export "$O/$l" "$R" --sharp "${ns[@]}" >> "$R/log/export.log" 2>&1 || say "export failed for $l"
        for n in "${ns[@]}"; do
            [ -f "$R/clips/$n.mp4" ] && clips+=("$R/clips/$n.mp4")
            [ -f "$R/clips/$n.sharp.mp4" ] && clips+=("$R/clips/$n.sharp.mp4")
        done
    done
    say "exports: ${#clips[@]} files"
    # 2. the rule's rows: the chat's tools as they are now, on our exports and on the chat's clips as they are
    for s in $SEEDS; do
        for b in ttc sem soe em4 em oe4; do [ -f "$B1/$b-s$s.mp4" ] && chat+=("$B1/$b-s$s.mp4"); done
        [ -f "$B1/ttc-s$s.mp4" ] && [ ! -f "$R/console/ttc-s$s.mp4" ] && cp "$B1/ttc-s$s.mp4" "$R/console/"
    done
    # (the chat's clips and the raw exports first; bands only on those: the sharpened export needs the detail row alone)
    for c in ${chat[@]+"${chat[@]}"} ${clips[@]+"${clips[@]}"}; do
        case $c in *.sharp.mp4) continue ;; esac
        tool pf perframe.py "$c"
    done
    for c in ${clips[@]+"${clips[@]}"}; do
        case $c in *.sharp.mp4) tool pf perframe.py "$c" ;; esac
    done
    table
    for c in ${chat[@]+"${chat[@]}"} ${clips[@]+"${clips[@]}"}; do
        case $c in *.sharp.mp4) continue ;; esac
        tool bd bands.py "$c"
        raw+=("$c")
    done
    say "perframe $(ls "$R/pf" | grep -c 'txt$') bands $(ls "$R/bd" | grep -c 'txt$')"
    # 3. our own rows: fur window, brightness, flicker in the sign and leaves boxes, last frame
    "$CPU" "$PY" -I "$D/measure1332.py" rows "$R" "$F/ex4-first.png" "$F/ex4-last.png" ${raw[@]+"${raw[@]}"} >> "$R/log/rows.log" 2>&1 || say "rows failed"
    table
    # 4. crops: the fur window at frames 8, 24, 120 at 2x, one sheet per seed and model
    for s in $SEEDS; do
        local em=() oe=()
        [ -f "$B1/ttc-s$s.mp4" ] && em+=("console=$B1/ttc-s$s.mp4") && oe+=("console=$B1/ttc-s$s.mp4")
        [ -f "$B1/sem-s$s.mp4" ] && em+=("chat-sem=$B1/sem-s$s.mp4")
        [ -f "$B1/soe-s$s.mp4" ] && oe+=("chat-soe=$B1/soe-s$s.mp4")
        for arm in v1t:sv v1t:sv.sharp v1t:r347 v1t:r533 v1t:r3 v1t:lcm4 v1t:e8 v1t:c8 v1t:2p4 v1tm:sv v1tm:e8 v1tm:r347; do
            l=${arm%%:*} n=${arm#*:} c="$R/clips/$l-ex4fl-10-${n%.sharp}-s$s.mp4"
            [ "$n" != "${n%.sharp}" ] && c="${c%.mp4}.sharp.mp4"
            [ -f "$c" ] && em+=("$l-$n=$c")
        done
        for arm in q7a:sv q7a:sv.sharp q7a:p30 q7a:p31 q7a:p28 q7a:e8 q7ah:sv q7ah:e8 q7ah:p30; do
            l=${arm%%:*} n=${arm#*:} c="$R/clips/$l-ex4fl-10-${n%.sharp}-s$s.mp4"
            [ "$n" != "${n%.sharp}" ] && c="${c%.mp4}.sharp.mp4"
            [ -f "$c" ] && oe+=("$l-$n=$c")
        done
        for b in erosmax olderos; do
            if [ $b = erosmax ]; then set -- ${em[@]+"${em[@]}"}; else set -- ${oe[@]+"${oe[@]}"}; fi
            [ $# -gt 0 ] || continue
            [ "$(cat "$R/log/crops-s$s-$b.n" 2> /dev/null)" = "$#" ] && continue
            "$CPU" "$PY" -I "$D/measure1332.py" crops "$R" "$F/ex4-first.png" "$R/crops-s$s-$b.jpg" "$@" >> "$R/log/crops.log" 2>&1 \
                && echo "$#" > "$R/log/crops-s$s-$b.n" || say "crops failed for seed $s $b"
        done
    done
    say "crops done"
    # 5. pairs against the as-served clip of the same model and seed (first pass, pair video, difference video);
    #    for the served clips the pair is the raw export against the sharpened one
    pairs="$R/bg/pairs.txt"
    : > "$pairs.tmp"
    for l in $LABELS; do
        for n in $(names "$l"); do
            s=${n##*-s}
            b=$(served "$l" "$s")
            [ -f "$b" ] && [ -f "$R/clips/$n.mp4" ] || continue
            if [ "$b" = "$R/clips/$n.mp4" ]; then
                [ -f "$R/pairs/$n.sharp.diff.mp4" ] || "$CPU" "$PY" -I "$D/measure1332.py" pair "$R" "$n.sharp" "$b" "$R/clips/$n.sharp.mp4" >> "$R/log/pair.log" 2>&1 || say "pair failed: $n.sharp"
                continue
            fi
            [ -f "$R/pairs/$n.diff.mp4" ] || "$CPU" "$PY" -I "$D/measure1332.py" pair "$R" "$n" "$b" "$R/clips/$n.mp4" >> "$R/log/pair.log" 2>&1 || say "pair failed: $n"
            grep -qs "\"label\": \"$n\"" "$R/bg/rows.jsonl" || echo "$n $b $R/clips/$n.mp4" >> "$pairs.tmp"
        done
    done
    say "pairs done"
    mv "$pairs.tmp" "$pairs"
    table
    say "pass done"
}

ended() { for l in $LABELS; do [ -f "$D/c1332$l.done" ] || return 1; done; }
core() { for l in v1t q7a v1tm; do [ -f "$D/c1332$l.done" ] || return 1; done; }

after() { # once, when the chains of the 12 cells have ended and a whole pass ran: background and VBench rows
    [ -f "$R/log/after.started" ] && return 0
    date '+%H:%M:%S PST' > "$R/log/after.started"
    # background stability of each arm beside the served clip of the same seed
    [ -s "$R/bg/pairs.txt" ] && { timeout 2400 "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$R/bg/pairs.txt" --out "$R/bg/rows.jsonl" --cell blur >> "$R/log/bg.log" 2>&1 || say "bgstab ended rc $?"; }
    table
    # VBench of the raw exports (its own places; more than 4 clips go to exabox by itself)
    : > "$R/vb/list.txt.tmp"
    for c in "$R"/clips/*.mp4; do
        case $c in *.sharp.mp4) continue ;; esac
        b=$(basename "$c" .mp4)
        echo "$c $b subject_consistency,background_consistency,imaging_quality $R/vb/$b.log" >> "$R/vb/list.txt.tmp"
    done
    mv "$R/vb/list.txt.tmp" "$R/vb/list.txt"
    timeout 2700 "$T/harness/bin/fasth3-score" --list "$R/vb/list.txt" > "$R/log/vb.log" 2>&1 || say "VBench list ended rc $? (see log/vb.log)"
    table
    date '+%H:%M:%S PST' > "$R/log/post.done"
}

case ${1:-} in
    pass) pass ;;
    loop)
        n=0
        [ -f "$R/log/first-rows.done" ] || NOTED=0
        while :; do
            ended && last=1 || last=0
            core && coredone=1 || coredone=0
            pass
            if [ $coredone = 1 ]; then
                [ -f "$R/log/rows.done" ] || date '+%H:%M:%S PST' > "$R/log/rows.done"
                after
            fi
            [ $last = 1 ] && break
            n=$((n + 1))
            [ $n -gt 200 ] && { say "the device chains did not end in time"; break; }
            sleep 30
        done
        say "loop done"
        ;;
    *) echo "usage: post1332.sh pass | loop RUNDIR" >&2; exit 2 ;;
esac
