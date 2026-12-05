#!/usr/bin/env bash
# Task 1367: the two arms' chains one after the other, so this task has one job in blx04's line at a time
# (FastH3 device jobs run one at a time, behind other tenants). g16 (nodes 0 8 16 31 32) first, then g24
# (nodes 0 8 24 31 32); each chain is one broker job of 10 clips, with one more only for what a preempt or the
# clock left. A chain that ended with a device fault (rc 99) stops the wrapper: no second chain on a faulty box.
# both1367.done holds 0 when both chains ended 0, else 1. A rerun skips a chain whose .done is 0.
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1367
plan() { local s o=; for s in 42 43 44 45 46 47 48 49 50 51; do o="$o,ex4fl-10-$1-s$s"; done; echo "${o#,}"; }
rm -f "$D/both1367.done"
rc=0
for a in g16 g24; do
    n=c1367$a
    if [ "$(cat "$D/$n.done" 2> /dev/null)" != 0 ]; then
        "$D/chain1367.sh" "$n" q7a "$(plan "$a")" - 2
    fi
    r=$(cat "$D/$n.done" 2> /dev/null || echo none)
    echo "$n ended rc $r $(TZ=America/Los_Angeles date '+%H:%M PST')"
    [ "$r" = 0 ] || rc=1
    [ "$r" = 99 ] && break
done
echo $rc > "$D/both1367.done"
exit 0
