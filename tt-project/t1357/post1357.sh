#!/usr/bin/env bash
# Task 1357: CPU post step of the 20 old Eros clips (served grid sv and new grid g31, seeds 42-51) of chain c1357q7a.
#   post1357.sh pass   one pass over the clips that exist now: exports (raw, as served, raw + sharpen), the VBench list
#                      once all 20 raw exports exist, the rule's rows (measure1357.py), pairs, sheets, table
#   post1357.sh loop   a pass a minute until the device chain has ended; then a last pass, the wait for the scores,
#                      the table again and log/post.done. It also sends the WAIT20 note when a job of the chain has
#                      waited over 20 minutes in blx04's queue, and one progress report per rendered clip.
# Writes only under this task's result folder (machine change #7410) and data folder (#7409). Every step skips what
# is done, so a rerun resumes. CPU work through harness/bin/fasth3-cpu (one process at a time, 4 threads, nice 19,
# CPUs 16-23); scoring only through harness/bin/fasth3-score. No device, no kill.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1357
G=/home/smarton/fasth3/private/blur-olderos/grid10
O=/home/smarton/fasth3/data/t1357/out/q7a
PIC=/home/smarton/fasth3/data/t1357/frames/ex4-first.png
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
TTP=$T/harness/bin/ttp
B1=/home/smarton/chat-run/cb/b1
SEEDS="42 43 44 45 46 47 48 49 50 51"
CHAIN=c1357q7a
export TZ=America/Los_Angeles
mkdir -p "$G/clips" "$G/pairs" "$G/log" "$G/crops" "$G/first" "$G/stills" "$G/rows" "$G/vb" "$G/pf"
say() { echo "post1357 $(date '+%H:%M:%S PST'): $*"; }
M() { "$CPU" "$PY" -I "$D/measure1357.py" "$@"; }

names() { # clips whose frames, sound and record are all on disk (the record is written last)
    local a s b
    for a in sv g31; do
        for s in $SEEDS; do
            b=$O/q7a-ex4fl-10-$a-s$s
            [ -f "$b.json" ] && [ -f "$b.yuv" ] && [ -f "$b.aud.npy" ] && basename "$b"
        done
    done
}
count() { names | grep -c . || true; }
all() { # every clip path of one export kind, existing or not (the measure skips what is missing)
    local a s
    for a in sv g31; do for s in $SEEDS; do echo "$G/clips/q7a-ex4fl-10-$a-s$s-$1.mp4"; done; done
}
yuvs() { local a s; for a in sv g31; do for s in $SEEDS; do echo "$O/q7a-ex4fl-10-$a-s$s.yuv"; done; done; }

report() { # one progress report per rendered clip (obligation o496), model-free
    local n
    touch "$G/log/progress.seen"
    for n in $(names); do
        grep -qx "$n" "$G/log/progress.seen" && continue
        "$TTP" progress report result --key "$n" "clip $n rendered on blx04 (record $O/$n.json)" && echo "$n" >> "$G/log/progress.seen"
    done
}

wait20() { # the note the task owes when a job of the chain has waited over 20 minutes in the queue
    local id st at now
    id=$(awk 'END { print $NF }' "$D/$CHAIN.state" 2> /dev/null)
    [ -n "$id" ] && [ ! -e "$G/log/wait20.$id" ] || return 0
    st=$(tt-device-mcp status -j "$id" 2> /dev/null | awk '/^Status:/ { print $2 }')
    [ "$st" = queued ] || return 0
    at=$(stat -c %Y "$D/$CHAIN.state"); now=$(date +%s)
    [ $((now - at)) -gt $((20 * 60)) ] || return 0
    "$TTP" note "WAIT20: task 1357's blx04 job $id (old Eros, 20 clips, one 600 s job) has waited $(((now - at) / 60)) min in the broker's queue behind other tenants' jobs; nothing is wrong on our side, the CPU post step waits for its clips" \
        && date '+%H:%M:%S PST' > "$G/log/wait20.$id"
}

scores() { # the VBench list (five dimensions, raw exports), started once, in the background of this script
    local c n
    [ -e "$G/vb/list.txt" ] && return 0
    for c in $(all raw); do [ -f "$c" ] || return 0; done
    for c in $(all raw); do n=$(basename "$c" .mp4); echo "$c $n subject_consistency,background_consistency,imaging_quality $G/vb/$n.q.log"; done > "$G/vb/list.tmp"
    for c in $(all raw); do n=$(basename "$c" .mp4); echo "$c $n motion_smoothness $G/vb/$n.ms.log"; done >> "$G/vb/list.tmp"
    for c in $(all raw); do n=$(basename "$c" .mp4); echo "$c $n dynamic_degree $G/vb/$n.dd.log"; done >> "$G/vb/list.tmp"
    mv "$G/vb/list.tmp" "$G/vb/list.txt"
    "$T/harness/bin/fasth3-score" --list "$G/vb/list.txt" > "$G/log/score.log" 2>&1 &
    echo $! > "$G/log/score.pid"
    say "scoring started: $(wc -l < "$G/vb/list.txt") rows (log/score.log)"
}

pass() {
    local n tmp f ok
    report
    # 1. exports from the lossless frames: raw, as served (as8), raw + sharpen; into a temp folder, then moved
    for n in $(names); do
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
    scores
    # 2. the rule's rows; the judged raw rows first, then as served and the sharpen beside
    M noise >> "$G/log/noise.log" 2>&1
    M pf fur "$B1/ttc-s44.mp4" "$B1/ttc-s42.mp4" "$B1/ttc-s43.mp4" $(all raw) >> "$G/log/pf.log" 2>&1
    M pf whole "$B1/ttc-s44.mp4" "$B1/ttc-s42.mp4" "$B1/ttc-s43.mp4" $(all raw) >> "$G/log/pf.log" 2>&1
    M pose $(yuvs) >> "$G/log/pose.log" 2>&1
    M head $(all raw) >> "$G/log/head.log" 2>&1
    M first $(all raw) >> "$G/log/first.log" 2>&1
    M pf whole $(all as8) >> "$G/log/pf.log" 2>&1
    M pf fur $(all as8) $(all raw-sharp) >> "$G/log/pf.log" 2>&1
    M head $(yuvs) >> "$G/log/head.log" 2>&1
    # 3. pairs (served left), sheets, table
    M pair $SEEDS >> "$G/log/pair.log" 2>&1
    M sheets $SEEDS >> "$G/log/sheets.log" 2>&1
    M table > "$G/log/table.log" 2>&1 || say "table failed (log/table.log)"
    say "pass done: $(count) clips on disk, $(ls "$G/clips" | grep -c 'raw.mp4$') raw exports, $(ls "$G/pf/fur" 2> /dev/null | grep -c 'txt$') fur rows, $(cat "$G"/vb/*.log 2> /dev/null | grep -c '^VB ') score rows"
}

case ${1:-pass} in
    pass) pass ;;
    loop)
        rm -f "$G/log/post.done"
        while :; do
            ended=0
            [ -e "$D/$CHAIN.done" ] && ended=1
            wait20
            pass
            [ $ended = 1 ] && break
            sleep 60
        done
        say "chain ended: rc $(cat "$D/$CHAIN.done"); $(count) clips"
        if [ -e "$G/log/score.pid" ]; then
            wait "$(cat "$G/log/score.pid")" 2> /dev/null
            say "scoring ended: $(cat "$G"/vb/*.log 2> /dev/null | grep -c '^VB ') of $(wc -l < "$G/vb/list.txt") rows"
            M table > "$G/log/table.log" 2>&1 || say "table failed (log/table.log)"
        fi
        date '+%H:%M:%S PST' > "$G/log/post.done"
        ;;
    *) echo "usage: post1357.sh pass | loop" >&2; exit 2 ;;
esac
