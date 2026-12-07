#!/usr/bin/env bash
# Task 1424: the chains named on the command line one after the other, so this task has one job in blx04's line at a
# time (FastH3 device jobs run one at a time, behind other tenants). A chain that ended with a device fault (rc 99)
# stops the wrapper: no next chain on a faulty box. <name>.done holds 0 when every chain ended 0, else 1. A rerun
# skips a chain whose .done is 0.
#   first1424.sh <name> <label>...   labels as run1424.sh's (S O sdpa qkv ffup agmm vaed); chain name c1424<label>
#     S and O: the 4 s start-picture clip on seeds 44, 42, 43 and the 10 s start-picture clip of seed 44
#     the one-switch labels: the 4 s clip on seeds 44, 42, 43
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1424
W=${1:?name}; shift
FOUR=ex4-4-srv-s44,ex4-4-srv-s42,ex4-4-srv-s43
rm -f "$D/$W.done"
rc=0
for c in "$@"; do
    n=c1424$c
    case ${c%%-*} in
        S | O) plan=$FOUR,ex4-10-srv-s44 ;;
        sdpa | qkv | ffup | agmm | vaed) plan=$FOUR ;;
        *) echo "unknown label $c" >&2; rc=1; continue ;;
    esac
    if [ "$(cat "$D/$n.done" 2> /dev/null)" != 0 ]; then
        "$D/chain1424.sh" "$n" "$c" "$plan" - 2
    fi
    r=$(cat "$D/$n.done" 2> /dev/null || echo none)
    echo "$n ended rc $r $(TZ=America/Los_Angeles date '+%H:%M PST')"
    [ "$r" = 0 ] || rc=1
    [ "$r" = 99 ] && break
done
echo $rc > "$D/$W.done"
exit 0
