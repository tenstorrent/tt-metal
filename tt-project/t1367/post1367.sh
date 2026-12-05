#!/usr/bin/env bash
# Task 1367: CPU post step of the 20 new old Eros clips (step grids g16 = nodes 0 8 16 31 32 and g24 = nodes
# 0 8 24 31 32, seeds 42-51) of chains c1367g16 and c1367g24. Served's side (arm sv) is task 1357's: its kept exports,
# rows and scoring logs are copied (reflinks) from grid10 into this task's result folder grid10b, never rendered or
# measured again; grid10 itself is only read.
#   post1367.sh pass   one pass over the clips that exist now, arm after arm: exports (raw, as served, raw + sharpen),
#                      the arm's VBench list once its 10 raw exports exist, the rule's rows (measure1367.py), pairs,
#                      sheets, the chest-fur row, the flow count, the background-stability rows, the arm's table
#   post1367.sh loop   a pass a minute until both device chains have ended; then a last pass, the wait for the scores,
#                      the tables again and log/post.done. It also sends the WAIT20 note when a job of a chain has
#                      waited over 20 minutes in blx04's queue, one progress report per rendered clip, and the FIRST
#                      note when the first arm's rule lines a2 and g are both known.
# Writes only under this task's result folder and data folder (blx04 change ledger). Every step skips what is done,
# so a rerun resumes. CPU work through harness/bin/fasth3-cpu (one process at a time, 4 threads, nice 19); scoring
# only through harness/bin/fasth3-score. No device, no kill.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1367
G=/home/smarton/fasth3/private/blur-olderos/grid10b
G0=/home/smarton/fasth3/private/blur-olderos/grid10
O=/home/smarton/fasth3/data/t1367/out/q7a
PIC=/home/smarton/fasth3/data/t1367/frames/ex4-first.png
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
TTP=$T/harness/bin/ttp
B1=/home/smarton/chat-run/cb/b1
SEEDS="42 43 44 45 46 47 48 49 50 51"
ARMS="g16 g24"
export TZ=America/Los_Angeles
mkdir -p "$G/clips" "$G/pairs" "$G/log" "$G/crops" "$G/first" "$G/stills" "$G/rows" "$G/vb" "$G/pf/fur" "$G/pf/whole" "$G/pf/chest" "$G/bg"
say() { echo "post1367 $(date '+%H:%M:%S PST'): $*"; }
M() { "$CPU" "$PY" -I "$D/measure1367.py" "$@"; } # the arm comes from T1367_ARM

seed() { # served's kept parts of task 1357 (and TT Console's rows), copied once; nothing of them is computed here
    local f n v
    [ -e "$G/log/seeded" ] && return 0
    for f in "$G0"/clips/q7a-ex4fl-10-sv-s*-raw.mp4 "$G0"/clips/q7a-ex4fl-10-sv-s*-as8.mp4 "$G0"/clips/q7a-ex4fl-10-sv-s*-raw-sharp.mp4; do
        [ -e "$G/clips/$(basename "$f")" ] || cp --reflink=auto "$f" "$G/clips/" || return 1
    done
    for n in head pose first export; do
        [ -e "$G/rows/$n.jsonl" ] || { grep -- '-sv-' "$G0/rows/$n.jsonl" > "$G/rows/.$n.tmp"; mv "$G/rows/.$n.tmp" "$G/rows/$n.jsonl"; }
    done
    for v in fur whole chest; do
        for f in "$G0/pf/$v"/q7a-ex4fl-10-sv-*.txt "$G0/pf/$v"/ttc-s*.txt "$G0/pf/$v"/*.json; do
            [ -e "$f" ] || continue
            [ -e "$G/pf/$v/$(basename "$f")" ] || cp --reflink=auto "$f" "$G/pf/$v/" || return 1
        done
    done
    for f in "$G0"/vb/q7a-ex4fl-10-sv-s*-raw.*.log; do
        [ -e "$G/vb/$(basename "$f")" ] || cp --reflink=auto "$f" "$G/vb/" || return 1
    done
    date '+%H:%M:%S PST' > "$G/log/seeded"
    say "served's parts copied from grid10: $(ls "$G/clips" | grep -c -- '-sv-') exports, $(ls "$G/vb" | grep -c -- '-sv-') scoring logs, $(wc -l < "$G/rows/head.jsonl") head rows"
}

names() { # clips of one arm whose frames, sound and record are all on disk (the record is written last)
    local s b
    for s in $SEEDS; do
        b=$O/q7a-ex4fl-10-$1-s$s
        [ -f "$b.json" ] && [ -f "$b.yuv" ] && [ -f "$b.aud.npy" ] && basename "$b"
    done
}
count() { { names g16; names g24; } | grep -c . || true; }
all() { # every clip path of one arm and export kind, existing or not (the measure skips what is missing)
    local s
    for s in $SEEDS; do echo "$G/clips/q7a-ex4fl-10-$1-s$s-$2.mp4"; done
}
have() { local c; for c in $(all "$1" "$2"); do [ -f "$c" ] || return 1; done; }
yuvs() { local s; for s in $SEEDS; do echo "$O/q7a-ex4fl-10-$1-s$s.yuv"; done; }

report() { # one progress report per rendered clip (obligation o496), model-free
    local n a
    touch "$G/log/progress.seen"
    for a in $ARMS; do
        for n in $(names "$a"); do
            grep -qx "$n" "$G/log/progress.seen" && continue
            "$TTP" progress report result --key "$n" "clip $n rendered on blx04 (record $O/$n.json)" && echo "$n" >> "$G/log/progress.seen"
        done
    done
}

wait20() { # the note the task owes when a job of a chain has waited over 20 minutes in the queue
    local a id st at now
    for a in $ARMS; do
        [ -e "$D/c1367$a.state" ] && [ ! -e "$D/c1367$a.done" ] || continue
        id=$(awk 'END { print $NF }' "$D/c1367$a.state" 2> /dev/null)
        [ -n "$id" ] && [ ! -e "$G/log/wait20.$id" ] || continue
        st=$(tt-device-mcp status -j "$id" 2> /dev/null | awk '/^Status:/ { print $2 }')
        [ "$st" = queued ] || continue
        at=$(stat -c %Y "$D/c1367$a.state"); now=$(date +%s)
        [ $((now - at)) -gt $((20 * 60)) ] || continue
        "$TTP" note "WAIT20: task 1367's blx04 job $id (old Eros grid $a, 10 clips, one 600 s job) has waited $(((now - at) / 60)) min in the broker's queue behind other tenants' jobs; nothing is wrong on our side, the CPU post step waits for its clips" \
            && date '+%H:%M:%S PST' > "$G/log/wait20.$id"
    done
}

scores() { # one arm's VBench list (five dimensions, raw exports), started once, in the background of this script
    local a=$1 c n
    [ -e "$G/vb/list-$a.txt" ] && return 0
    have "$a" raw || return 0
    for c in $(all "$a" raw); do n=$(basename "$c" .mp4); echo "$c $n dynamic_degree $G/vb/$n.dd.log"; done > "$G/vb/list-$a.tmp"
    for c in $(all "$a" raw); do n=$(basename "$c" .mp4); echo "$c $n subject_consistency,background_consistency,imaging_quality $G/vb/$n.q.log"; done >> "$G/vb/list-$a.tmp"
    for c in $(all "$a" raw); do n=$(basename "$c" .mp4); echo "$c $n motion_smoothness $G/vb/$n.ms.log"; done >> "$G/vb/list-$a.tmp"
    mv "$G/vb/list-$a.tmp" "$G/vb/list-$a.txt"
    "$T/harness/bin/fasth3-score" --list "$G/vb/list-$a.txt" > "$G/log/score-$a.log" 2>&1 &
    echo $! > "$G/log/score-$a.pid"
    say "scoring of $a started: $(wc -l < "$G/vb/list-$a.txt") rows (log/score-$a.log)"
}

noise_ok() { # the arm's start noise is served's on every seed rendered so far; a seed that differs stops the arm's rows
    "$PY" -I - "$G/rows/noise-$1.json" "$1" <<'EOF'
import json, sys
rows = json.load(open(sys.argv[1]))
bad = [s for s, r in rows.items() if r.get(sys.argv[2]) and not r["same"]]
print("noise differs from served on seeds: " + " ".join(bad) if bad else "noise equals served's on %d seeds" % sum(1 for r in rows.values() if r["same"]))
sys.exit(1 if bad else 0)
EOF
}

first_note() { # FIRST: the moment an arm's rule lines a2 and g are both known (model-free), once
    local a=$1 text
    [ -e "$G/log/first.sent" ] && return 0
    text=$("$PY" -I "$D/note1367.py" first "$a" 2> /dev/null) || return 0
    "$TTP" note "$text" && echo "$a $(date '+%H:%M:%S PST')" > "$G/log/first.sent"
}

early_note() { # a progress note once an arm's head-travel line and fur row are known, its scores still running
    local a=$1 text
    [ -e "$G/log/early-$a.sent" ] && return 0
    text=$("$PY" -I "$D/note1367.py" early "$a" 2> /dev/null) || return 0
    "$TTP" note "$text" && date '+%H:%M:%S PST' > "$G/log/early-$a.sent"
}

arm_pass() {
    local a=$1 n tmp f ok s
    export T1367_ARM=$a
    # 1. exports from the lossless frames: raw, as served (as8), raw + sharpen; into a temp folder, then moved
    for n in $(names "$a"); do
        ok=1; for f in raw as8 raw-sharp; do [ -f "$G/clips/$n-$f.mp4" ] || ok=0; done
        [ $ok = 1 ] && continue
        tmp=$G/clips/.tmp-$n; mkdir -p "$tmp"
        if "$CPU" "$PY" -I "$T/t1345/measure1345.py" export "$O/$n.yuv" "$PIC" "$tmp" --arms raw,as8 --sharp >> "$G/rows/export.jsonl" 2>> "$G/log/export.err"; then
            for f in raw as8 raw-sharp; do mv "$tmp/$n-$f.mp4" "$G/clips/$n-$f.mp4"; done
        else
            say "export failed for $n (log/export.err)"
        fi
        rm -f "$tmp/$n-as8-sharp.mp4" "$tmp/$n-raw.mp4" "$tmp/$n-as8.mp4" "$tmp/$n-raw-sharp.mp4"; rmdir "$tmp" 2> /dev/null
    done
    scores "$a"
    [ -n "$(names "$a")" ] || return 0
    # 2. the start noise first: no row of the arm is read unless it equals served's
    M noise >> "$G/log/noise.log" 2>&1
    if ! noise_ok "$a" > "$G/log/noise-$a.check" 2>&1; then say "$a: $(cat "$G/log/noise-$a.check"): no row of this arm is read"; return 0; fi
    # 3. the rule's rows; the judged raw rows first, then as served and the sharpen beside
    M head $(all "$a" raw) >> "$G/log/head.log" 2>&1
    M pf fur $(all "$a" raw) >> "$G/log/pf.log" 2>&1
    M table > "$G/log/table-$a.log" 2>&1 || say "table of $a failed (log/table-$a.log)"
    early_note "$a"
    M pf whole $(all "$a" raw) >> "$G/log/pf.log" 2>&1
    M pose $(yuvs "$a") >> "$G/log/pose.log" 2>&1
    M first $(all "$a" raw) >> "$G/log/first.log" 2>&1
    M pf whole $(all "$a" as8) >> "$G/log/pf.log" 2>&1
    M pf fur $(all "$a" as8) $(all "$a" raw-sharp) >> "$G/log/pf.log" 2>&1
    M head $(yuvs "$a") >> "$G/log/head.log" 2>&1
    # 4. pairs (served left), sheets
    M pair $SEEDS >> "$G/log/pair.log" 2>&1
    M sheets $SEEDS >> "$G/log/sheets.log" 2>&1
    # 5. second views that decide nothing, once the arm's exports are all there: the chest-fur row, the flow count
    #    (it needs the arm's dynamic_degree scores) and the background-stability rows against served
    if have "$a" raw && have "$a" as8; then
        "$CPU" "$PY" -I "$D/chest1367.py" rows >> "$G/log/chest.log" 2>&1
        [ -e "$G/crops/q7a-chest-2x-sv-$a.jpg" ] || "$CPU" "$PY" -I "$D/chest1367.py" sheets >> "$G/log/chest.log" 2>&1
        "$CPU" "$PY" -I "$D/chest1367.py" table >> "$G/log/chest.log" 2>&1 || say "chest table of $a failed (log/chest.log)"
        if [ ! -s "$G/rows/bgstab-$a.jsonl" ]; then
            for s in $SEEDS; do echo "s$s $G/clips/q7a-ex4fl-10-sv-s$s-raw.mp4 $G/clips/q7a-ex4fl-10-$a-s$s-raw.mp4"; done > "$G/bg/pairs-$a.txt"
            "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$G/bg/pairs-$a.txt" --out "$G/bg/.bgstab-$a.jsonl" --viz "$G/bg/$a" --cell "old Eros $a against served" > "$G/log/bgstab-$a.log" 2>&1 \
                && mv "$G/bg/.bgstab-$a.jsonl" "$G/rows/bgstab-$a.jsonl" || say "background-stability rows of $a failed (log/bgstab-$a.log)"
        fi
        if [ "$(cat "$G"/vb/q7a-ex4fl-10-"$a"-s*-raw.dd.log 2> /dev/null | grep -c '^VB ')" -ge 10 ]; then
            "$CPU" "$PY" -I "$D/motion1367.py" > "$G/log/motion-$a.log" 2>&1 || say "flow count of $a failed (log/motion-$a.log)"
        fi
    fi
    M table > "$G/log/table-$a.log" 2>&1 || say "table of $a failed (log/table-$a.log)"
    first_note "$a"
}

pass() {
    local a
    seed || { say "copying served's parts from grid10 failed: no pass"; return 1; }
    report
    for a in $ARMS; do arm_pass "$a"; done
    say "pass done: $(count) clips on disk, $(ls "$G/clips" | grep -v -- '-sv-' | grep -c 'raw.mp4$') raw exports, $(ls "$G/pf/fur" 2> /dev/null | grep -v -- '-sv-' | grep -c '^q7a.*txt$') fur rows, $(cat "$G"/vb/q7a-ex4fl-10-g*.log 2> /dev/null | grep -c '^VB ') score rows"
}

chains_ended() { # both chains have their .done marker, or the wrapper that runs them has ended
    [ -e "$D/both1367.done" ] && return 0
    [ -e "$D/c1367g16.done" ] && [ -e "$D/c1367g24.done" ]
}

case ${1:-pass} in
    pass) pass ;;
    loop)
        rm -f "$G/log/post.done"
        while :; do
            ended=0
            chains_ended && ended=1
            wait20
            pass
            [ $ended = 1 ] && break
            sleep 60
        done
        say "chains ended: g16 rc $(cat "$D/c1367g16.done" 2> /dev/null || echo none), g24 rc $(cat "$D/c1367g24.done" 2> /dev/null || echo none); $(count) clips"
        for a in $ARMS; do
            [ -e "$G/log/score-$a.pid" ] || continue
            wait "$(cat "$G/log/score-$a.pid")" 2> /dev/null
            while [ -e "/proc/$(cat "$G/log/score-$a.pid")/cmdline" ] && tr '\0' ' ' < "/proc/$(cat "$G/log/score-$a.pid")/cmdline" | grep -q "list-$a.txt"; do sleep 60; done # a list a stopped post loop left running
            say "scoring of $a ended: $(cat "$G"/vb/q7a-ex4fl-10-"$a"-*.log 2> /dev/null | grep -c '^VB ') of $(wc -l < "$G/vb/list-$a.txt") rows"
        done
        pass
        date '+%H:%M:%S PST' > "$G/log/post.done"
        ;;
    *) echo "usage: post1367.sh pass | loop" >&2; exit 2 ;;
esac
