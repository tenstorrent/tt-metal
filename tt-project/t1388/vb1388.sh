#!/bin/bash
# task 1388: VBench rows (raw exports) for the given arms, placed as the coordinator ordered on 12-05 22:15 PST:
# dynamic_degree in lists of at most 3 clips, each list its own fasth3-score call on the exabox route (a 10 s clip
# takes about 1390 s there; a job with 12 or more such clips ends at its limit with almost none scored); the fast
# dimensions and motion_smoothness stay one list. Every start is harness/bin/fasth3-score: nothing here starts, stops
# or signals a scoring process itself. A row another list's driver holds (the 36-row list of 12-05 21:27 PST) gets a
# second log beside the first (<clip>.dd.r2.log); the tables read every log under vb/.
# Usage: vb1388.sh <tag> "<arms>" "<seeds>" [dd]       (dd: only the dynamic_degree lists)
#        vb1388.sh <tag> "<arms>" "<seeds>" mirror     (only copies second-log scores into the first logs, once a
#                                                       minute until log/vb-<tag>.done exists, at most 2 hours)
# Ends when every list's call has ended; then writes log/vb-<tag>.done. Run again: rows with a score are skipped.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
G=/home/smarton/fasth3/private/blur-olderos/twopass
S=$T/harness/bin/fasth3-score
TAG=${1:?tag}
ARMS=${2:?arms}
SEEDS=${3:?seeds}
ONLY=${4:-all}
mkdir -p "$G/vb" "$G/log"
say() { echo "vb1388 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
scored() { grep -qs '^VB ' "$1"; }

rows=()
for a in $ARMS; do
    for s in $SEEDS; do
        n=q7a-ex4fl-10-$a-s$s-raw
        [ -f "$G/clips/$n.mp4" ] || { say "no clip $G/clips/$n.mp4: left out"; continue; }
        rows+=("$n")
    done
done
[ ${#rows[@]} -gt 0 ] || { say "no clip to score"; exit 1; }

# a score that landed in the second log also goes into the first when that has none, so the driver that holds the
# first log does not score the clip again (it looks for a score before it starts a row)
mirror() {
    local n
    for n in "${rows[@]}"; do
        if scored "$G/vb/$n.dd.r2.log" && ! scored "$G/vb/$n.dd.log"; then grep -m 1 '^VB ' "$G/vb/$n.dd.r2.log" >> "$G/vb/$n.dd.log"; fi
    done
}
if [ "$ONLY" = mirror ]; then
    for _ in $(seq 120); do
        mirror
        [ -e "$G/log/vb-$TAG.done" ] && exit 0
        sleep 60
    done
    exit 0
fi

pids=()
if [ "$ONLY" != dd ]; then
    f=$G/vb/list-$TAG-fast.txt
    for n in "${rows[@]}"; do
        scored "$G/vb/$n.q.log" || echo "$G/clips/$n.mp4 $n subject_consistency,background_consistency,imaging_quality $G/vb/$n.q.log"
    done > "$f.tmp"
    for n in "${rows[@]}"; do
        scored "$G/vb/$n.ms.log" || echo "$G/clips/$n.mp4 $n motion_smoothness $G/vb/$n.ms.log"
    done >> "$f.tmp"
    mv "$f.tmp" "$f"
    if [ -s "$f" ]; then
        "$S" --list "$f" > "$G/log/score-$TAG-fast.log" 2>&1 &
        pids+=($!)
        say "fast list: $(wc -l < "$f") rows (log/score-$TAG-fast.log)"
    fi
fi

k=0
i=0
rm -f "$G"/vb/list-"$TAG"-dd[0-9]*.txt
for n in "${rows[@]}"; do
    log=$G/vb/$n.dd.log
    scored "$log" && continue
    scored "$G/vb/$n.dd.r2.log" && continue
    if [ -e "$log" ] && ! flock -n "$log" true; then # held by another list's driver
        log=$G/vb/$n.dd.r2.log
        if [ -e "$log" ] && ! flock -n "$log" true; then continue; fi # the second one too: a list of ours has the clip
    fi
    echo "$G/clips/$n.mp4 $n dynamic_degree $log" >> "$G/vb/list-$TAG-dd$k.txt"
    i=$((i + 1))
    if [ $i = 3 ]; then k=$((k + 1)); i=0; fi
done
for f in "$G"/vb/list-"$TAG"-dd[0-9]*.txt; do
    [ -s "$f" ] || continue
    j=$(basename "$f" .txt)
    "$S" --exabox --list "$f" > "$G/log/score-${j#list-}.log" 2>&1 &
    pids+=($!)
    say "dynamic_degree list $j: $(wc -l < "$f") clips (log/score-${j#list-}.log)"
    # the next list starts once this one has its exabox job or has given the route up, 4 minutes at most: two calls
    # that ask for the shared connection in the same seconds sent one of them to blx04's places (cmotion, 22:27 PST)
    for _ in $(seq 24); do
        grep -qs 'exabox job=\|not usable' "$G/log/score-${j#list-}.log" && break
        sleep 10
    done
done
( while :; do mirror; sleep 60; done ) &
mp=$!

bad=0
for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=$((bad + 1)); done
kill "$mp" 2> /dev/null
mirror
got=0
for n in "${rows[@]}"; do if scored "$G/vb/$n.dd.log" || scored "$G/vb/$n.dd.r2.log"; then got=$((got + 1)); fi; done
say "ended: dynamic_degree on $got of ${#rows[@]} clips; $bad list call(s) failed"
TZ=America/Los_Angeles date '+%H:%M:%S PST' > "$G/log/vb-$TAG.done"
exit $((bad > 0))
