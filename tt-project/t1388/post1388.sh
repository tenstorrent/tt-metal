#!/usr/bin/env bash
# Task 1388: CPU post step of the old Eros clips of chain c1388q3 (arms a31 = 3 small + 1 full, b41 = 4 small + 1 full,
# tx = one pass with the text-only prompt; seeds 42 43 44) and of the 10-seed chains (c1388q10a, c1388q10b). Served's
# side (arm sv) is the clips the same jobs rendered beside the arms (same tree, same decode): exported, measured and
# scored here like an arm. Task 1357's kept served exports are not used: same latents on hash, other frames (the
# tree's decode of this job changed since). Only TT Console's perframe rows are copied from grid10, which is only read.
# Task 1367's post1367.sh with the arms and folders changed and its notes left out (notes are written from the tables).
#   POST_ARMS="a31 b41 tx" POST_SEEDS="42 43 44" post1388.sh pass          one pass over the clips that exist now
#   POST_ARMS=... POST_SEEDS=... post1388.sh loop <marker file> <tag>      a pass a minute until the marker file
#        exists (the device chains have ended); then a last pass, the wait for the scores, the tables again and
#        log/post-<tag>.done. It also sends the WAIT20 note when a job of a chain has waited over 20 minutes in blx04's
#        queue and one progress report per rendered clip.
# Writes only under this task's result folder and data folder (blx04 change ledger). Every step skips what is done,
# so a rerun resumes. CPU work through harness/bin/fasth3-cpu (one process at a time, 4 threads, nice 19); scoring
# only through harness/bin/fasth3-score. No device, no kill.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1388
G=/home/smarton/fasth3/private/blur-olderos/twopass
G0=/home/smarton/fasth3/private/blur-olderos/grid10
O=/home/smarton/fasth3/data/t1388/out/q7a
PIC=/home/smarton/fasth3/data/t1388/frames/ex4-first.png
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
TTP=$T/harness/bin/ttp
B1=/home/smarton/chat-run/cb/b1
SEEDS=${POST_SEEDS:-42 43 44}
ARMS=${POST_ARMS:-a31 b41 tx}
export TZ=America/Los_Angeles T1388_SEEDS="$SEEDS"
mkdir -p "$G/clips" "$G/pairs" "$G/log" "$G/crops" "$G/first" "$G/stills" "$G/rows" "$G/vb" "$G/pf/fur" "$G/pf/whole" "$G/pf/chest" "$G/bg" "$G/tmp"
say() { echo "post1388 $(date '+%H:%M:%S PST'): $*"; }
M() { "$CPU" "$PY" -I "$D/measure1388.py" "$@"; } # the arm comes from T1388_ARM

seed() { # TT Console's perframe rows (task 1357's), copied once; nothing of them is computed here
    local f v
    [ -e "$G/log/seeded" ] && return 0
    for v in fur whole chest; do
        for f in "$G0/pf/$v"/ttc-s*.txt; do
            [ -e "$f" ] || continue
            [ -e "$G/pf/$v/$(basename "$f")" ] || cp --reflink=auto "$f" "$G/pf/$v/" || return 1
        done
    done
    date '+%H:%M:%S PST' > "$G/log/seeded"
    say "TT Console's rows copied from grid10: $(ls "$G"/pf/*/ttc-s*.txt 2> /dev/null | wc -l) files"
}

names() { # clips of one arm whose frames, sound and record are all on disk (the record is written last)
    local s b
    for s in $SEEDS; do
        b=$O/q7a-ex4fl-10-$1-s$s
        [ -f "$b.json" ] && [ -f "$b.yuv" ] && [ -f "$b.aud.npy" ] && basename "$b"
    done
}
count() { local a; for a in $ARMS; do names "$a"; done | grep -c . || true; }
all() { # every clip path of one arm and export kind, existing or not (the measure skips what is missing)
    local s
    for s in $SEEDS; do echo "$G/clips/q7a-ex4fl-10-$1-s$s-$2.mp4"; done
}
have() { local c; for c in $(all "$1" "$2"); do [ -f "$c" ] || return 1; done; }
yuvs() { local s; for s in $SEEDS; do echo "$O/q7a-ex4fl-10-$1-s$s.yuv"; done; }

report() { # one progress report per rendered clip (obligations o496, o497), model-free
    local n a
    touch "$G/log/progress.seen"
    for a in $ARMS sv; do
        for n in $(names "$a"); do
            grep -qx "$n" "$G/log/progress.seen" && continue
            "$TTP" progress report result --key "$n" "clip $n rendered on blx04 (record $O/$n.json)" && echo "$n" >> "$G/log/progress.seen"
        done
    done
}

wait20() { # the note the task owes when a job of a chain has waited over 20 minutes in the queue
    local f c id st at now
    for f in "$D"/c1388*.state; do
        [ -e "$f" ] || continue
        c=$(basename "$f" .state)
        [ -e "$D/$c.done" ] && continue
        id=$(awk 'END { print $NF }' "$f" 2> /dev/null)
        case $id in '' | *[!0-9]*) continue ;; esac
        [ -e "$G/log/wait20.$id" ] && continue
        st=$(tt-device-mcp status -j "$id" 2> /dev/null | awk '/^Status:/ { print $2 }')
        [ "$st" = queued ] || continue
        at=$(stat -c %Y "$f"); now=$(date +%s)
        [ $((now - at)) -gt $((20 * 60)) ] || continue
        "$TTP" note "WAIT20: task 1388's blx04 job $id (chain $c, old Eros two passes, one 600 s job) has waited $(((now - at) / 60)) min in the broker's queue behind other jobs; nothing is wrong on our side, the CPU post step runs meanwhile and the job starts when the broker frees the device." \
            && date '+%H:%M:%S PST' > "$G/log/wait20.$id"
    done
}

scores() { # one VBench list (five dimensions, raw exports) for served and every arm, started once per seed set
    local a c n k
    k=$(echo "$ARMS" | tr ' ' '_')-$(echo "$SEEDS" | tr ' ' '_')
    [ -e "$G/vb/list-$k.txt" ] && return 0
    for a in sv $ARMS; do have "$a" raw || return 0; done
    for a in sv $ARMS; do for c in $(all "$a" raw); do n=$(basename "$c" .mp4); echo "$c $n subject_consistency,background_consistency,imaging_quality $G/vb/$n.q.log"; done; done > "$G/vb/list-$k.tmp"
    for a in sv $ARMS; do for c in $(all "$a" raw); do n=$(basename "$c" .mp4); echo "$c $n dynamic_degree $G/vb/$n.dd.log"; done; done >> "$G/vb/list-$k.tmp"
    for a in sv $ARMS; do for c in $(all "$a" raw); do n=$(basename "$c" .mp4); echo "$c $n motion_smoothness $G/vb/$n.ms.log"; done; done >> "$G/vb/list-$k.tmp"
    mv "$G/vb/list-$k.tmp" "$G/vb/list-$k.txt"
    "$T/harness/bin/fasth3-score" --list "$G/vb/list-$k.txt" > "$G/log/score-$k.log" 2>&1 &
    echo $! > "$G/log/score-$k.pid"
    say "scoring started: $(wc -l < "$G/vb/list-$k.txt") rows (log/score-$k.log)"
}

noise_ok() { # the arm's start noise is as the rule asks on every seed rendered so far; a seed that differs stops the arm's rows
    "$PY" -I - "$G/rows/noise-$1.json" "$1" << 'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1]))
bad = [s for s, r in rows.items() if r.get(sys.argv[2]) and not r["same"]]
print("start noise differs on seeds: " + " ".join(bad) if bad else "start noise as the rule asks on %d seeds" % sum(1 for r in rows.values() if r["same"]))
sys.exit(1 if bad else 0)
PYEOF
}

exports() { # raw, as served (as8), raw + sharpen from the lossless frames; into a temp folder, then moved (the
    # fourth export the tool writes, as8 + sharpen, stays in tmp/: nothing here deletes)
    local a=$1 n tmp f ok
    for n in $(names "$a"); do
        ok=1; for f in raw as8 raw-sharp; do [ -f "$G/clips/$n-$f.mp4" ] || ok=0; done
        [ $ok = 1 ] && continue
        tmp=$G/tmp/$n; mkdir -p "$tmp"
        if "$CPU" "$PY" -I "$T/t1345/measure1345.py" export "$O/$n.yuv" "$PIC" "$tmp" --arms raw,as8 --sharp >> "$G/rows/export.jsonl" 2>> "$G/log/export.err"; then
            for f in raw as8 raw-sharp; do mv "$tmp/$n-$f.mp4" "$G/clips/$n-$f.mp4"; done
        else
            say "export failed for $n (log/export.err)"
        fi
    done
}

sv_rows() { # served's rows from this job's served clips, the same commands as an arm's (they skip what is done)
    [ -n "$(names sv)" ] || return 0
    M head $(all sv raw) >> "$G/log/head.log" 2>&1
    M pf fur $(all sv raw) >> "$G/log/pf.log" 2>&1
    M pf whole $(all sv raw) >> "$G/log/pf.log" 2>&1
    M pose $(yuvs sv) >> "$G/log/pose.log" 2>&1
    M first $(all sv raw) >> "$G/log/first.log" 2>&1
    M pf whole $(all sv as8) >> "$G/log/pf.log" 2>&1
    M pf fur $(all sv as8) $(all sv raw-sharp) >> "$G/log/pf.log" 2>&1
    M head $(yuvs sv) >> "$G/log/head.log" 2>&1
}

arm_pass() {
    local a=$1 s
    export T1388_ARM=$a
    [ -n "$(names "$a")" ] || return 0
    # 2. the start noise first: no row of the arm is read unless it is as the rule asks
    M noise >> "$G/log/noise.log" 2>&1
    if ! noise_ok "$a" > "$G/log/noise-$a.check" 2>&1; then say "$a: $(cat "$G/log/noise-$a.check"): no row of this arm is read"; return 0; fi
    # 3. the rule's rows; the judged raw rows first, then as served and the sharpen beside
    M head $(all "$a" raw) >> "$G/log/head.log" 2>&1
    M pf fur $(all "$a" raw) >> "$G/log/pf.log" 2>&1
    M pf whole $(all "$a" raw) >> "$G/log/pf.log" 2>&1
    M pose $(yuvs "$a") >> "$G/log/pose.log" 2>&1
    M first $(all "$a" raw) >> "$G/log/first.log" 2>&1
    M last $(all sv raw) $(all "$a" raw) "$B1"/ttc-s42.mp4 "$B1"/ttc-s43.mp4 "$B1"/ttc-s44.mp4 >> "$G/log/last.log" 2>&1
    M table > "$G/log/table-$a.log" 2>&1 || say "table of $a failed (log/table-$a.log)"
    M pf whole $(all "$a" as8) >> "$G/log/pf.log" 2>&1
    M pf fur $(all "$a" as8) $(all "$a" raw-sharp) >> "$G/log/pf.log" 2>&1
    M head $(yuvs "$a") >> "$G/log/head.log" 2>&1
    # 4. pairs (served left), sheets
    M pair $SEEDS >> "$G/log/pair.log" 2>&1
    M sheets $SEEDS >> "$G/log/sheets.log" 2>&1
    # 5. second views that decide nothing, once the arm's exports are all there: the chest-fur row and the
    #    background-stability rows against served
    if have "$a" raw && have "$a" as8; then
        "$CPU" "$PY" -I "$D/chest1388.py" rows >> "$G/log/chest.log" 2>&1
        "$CPU" "$PY" -I "$D/chest1388.py" sheets >> "$G/log/chest.log" 2>&1
        "$CPU" "$PY" -I "$D/chest1388.py" table >> "$G/log/chest.log" 2>&1 || say "chest table of $a failed (log/chest.log)"
        s=$(echo "$SEEDS" | wc -w)
        if [ "$(cat "$G/rows/bgstab-$a.jsonl" 2> /dev/null | wc -l)" -lt "$s" ]; then
            for s in $SEEDS; do echo "s$s $G/clips/q7a-ex4fl-10-sv-s$s-raw.mp4 $G/clips/q7a-ex4fl-10-$a-s$s-raw.mp4"; done > "$G/bg/pairs-$a.txt"
            "$CPU" "$PY" "$T/t990/bgstab.py" --pairs "$G/bg/pairs-$a.txt" --out "$G/bg/.bgstab-$a.jsonl" --viz "$G/bg/$a" --cell "old Eros $a against served" > "$G/log/bgstab-$a.log" 2>&1 \
                && mv "$G/bg/.bgstab-$a.jsonl" "$G/rows/bgstab-$a.jsonl" || say "background-stability rows of $a failed (log/bgstab-$a.log)"
        fi
    fi
    M table > "$G/log/table-$a.log" 2>&1 || say "table of $a failed (log/table-$a.log)"
}

pass() {
    local a
    seed || { say "copying served's parts from grid10 failed: no pass"; return 1; }
    report
    for a in sv $ARMS; do exports "$a"; done
    scores
    export T1388_ARM=${ARMS%% *}
    sv_rows
    for a in $ARMS; do arm_pass "$a"; done
    say "pass done ($ARMS; seeds $SEEDS): $(count) clips on disk, $(ls "$G/clips" | grep -c 'raw.mp4$') raw exports, $(ls "$G/pf/fur" 2> /dev/null | grep -c '^q7a.*txt$') fur rows, $(cat "$G"/vb/q7a-ex4fl-10-*.log 2> /dev/null | grep -c '^VB ') scores"
}

case ${1:-pass} in
    pass) pass ;;
    loop)
        MARK=${2:?marker file}
        TAG=${3:?tag}
        while :; do
            ended=0
            [ -e "$MARK" ] && ended=1
            wait20
            pass
            [ $ended = 1 ] && break
            sleep 60
        done
        say "device chains ended (marker $MARK: $(cat "$MARK" 2> /dev/null)); $(count) clips"
        date '+%H:%M:%S PST' > "$G/log/rows-$TAG.done"
        for f in "$G"/log/score-*.pid; do
            [ -e "$f" ] || continue
            wait "$(cat "$f")" 2> /dev/null
        done
        pass
        date '+%H:%M:%S PST' > "$G/log/post-$TAG.done"
        ;;
    *) echo "usage: post1388.sh pass | loop <marker file> <tag>" >&2; exit 2 ;;
esac
