#!/usr/bin/env bash
# Task 1357: milestone reports while the device job and the CPU post step of chain c1357q7a run unattended.
# Obligation o496 asks for evidence at least every 2 h and people read the notes live; post1357.sh reports each
# rendered clip, this reports what follows (exports, rows, pairs, sheets, scores). Model-free; it reads the result
# folder and writes only its own marker file grid10/log/milestones.seen. No device, no kill.
# It ends when the post step has ended (grid10/log/post.done) or after 8 h.
#   prog1357.sh          the loop, a look every 5 minutes
#   prog1357.sh once     one look
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
G=/home/smarton/fasth3/private/blur-olderos/grid10
O=/home/smarton/fasth3/data/t1357/out/q7a
TTP=$T/harness/bin/ttp
export TZ=America/Los_Angeles
mkdir -p "$G/log"
S=$G/log/milestones.seen
touch "$S"

n() { ls "$1" 2> /dev/null | grep -c -- "$2" || true; } # files in a folder whose name matches
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

mile() { # key, count now, count needed, text, "note" to tell people too
    [ "$2" -ge "$3" ] || return 0
    grep -qx -- "$1" "$S" && return 0
    "$TTP" progress report result --key "t1357-$1" "$4" || return 0
    echo "$1" >> "$S"
    [ "${5:-}" = note ] && "$TTP" note "task 1357 at $(date '+%H:%M PST'): $4"
    return 0
}

look() {
    local clips raw fur whole as8 head first pairs crops vb
    clips=$(n "$O" '^q7a-ex4fl-10-.*-s[0-9]*\.json$')
    raw=$(n "$G/clips" '-raw\.mp4$')
    fur=$(n "$G/pf/fur" '-raw\.txt$')
    whole=$(n "$G/pf/whole" '-raw\.txt$')
    as8=$(n "$G/pf/whole" '-as8\.txt$')
    head=$(lines "$G/rows/head.jsonl")
    first=$(lines "$G/rows/first.jsonl")
    pairs=$(n "$G/pairs" '\.mp4$')
    crops=$(n "$G/crops" '\.jpg$')
    vb=$(cat "$G"/vb/*.log 2> /dev/null | grep -c '^VB ' || true)
    mile clips-20 "$clips" 20 "all 20 old Eros clips are rendered (10 served, 10 on the new step grid; records in $O)" note
    mile exports-10 "$raw" 10 "10 of 20 raw exports written ($G/clips)"
    mile exports-20 "$raw" 20 "all 20 raw exports written ($G/clips); the VBench list starts and the rule's rows follow" note
    mile fur-20 "$fur" 20 "fur-window detail and flicker rows of the 20 raw exports are in ($G/pf/fur)"
    mile whole-20 "$whole" 20 "whole-frame flicker and brightness rows of the 20 raw exports are in ($G/pf/whole)"
    mile head-20 "$head" 20 "head rows of the 20 raw exports are in ($G/rows/head.jsonl)"
    mile first-20 "$first" 20 "background rows of the 20 raw exports are in ($G/rows/first.jsonl)"
    mile as8-20 "$as8" 20 "as-served brightness rows of the 20 clips are in ($G/pf/whole)"
    mile pairs-20 "$pairs" 20 "the 20 side-by-side pairs are written, served left ($G/pairs)"
    mile sheets-10 "$crops" 10 "rows, pairs and sheets of all 10 seeds are written ($G/TABLE.txt); the look and the judging wait for the scores" note
    mile vb-20 "$vb" 20 "20 of 60 VBench rows are in ($G/vb)"
    mile vb-40 "$vb" 40 "40 of 60 VBench rows are in ($G/vb)"
    mile vb-60 "$vb" 60 "all 60 VBench rows are in ($G/vb)" note
}

case ${1:-loop} in
    once) look ;;
    loop)
        end=$(($(date +%s) + 8 * 3600))
        while :; do
            look
            [ -e "$G/log/post.done" ] && break
            [ "$(date +%s)" -ge "$end" ] && break
            sleep 300
        done
        ;;
    *) echo "usage: prog1357.sh [loop | once]" >&2; exit 2 ;;
esac
