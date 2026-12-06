#!/usr/bin/env bash
# Task 1367, after blx04's reboot of about 17:15 PST 12-05: the VBench lists that run 4933's post loop had started died
# with the host, and that loop starts a list only once. This starts them again, only through harness/bin/fasth3-score,
# two list loops at a time as before the reboot, grid g16's raw dynamic_degree rows first (the 16:57 PST update: only
# g16's line g decides; nothing waits for g24's scores):
#   1. list-g16.txt, the same command as before (its exabox job 258942 is adopted once the connection is back), and
#      beside it list-g16-ddrev.txt: g16's 10 dynamic_degree rows from seed 51 down, --local. The two loops skip each
#      other's rows by the log's flock and its `VB ` line, so each row is scored once.
#   2. when that second list has ended: list-g24.txt, the same command as before (exabox job 258902)
#   3. once g16's 10 dynamic_degree rows exist: one post1367.sh pass (the flow count, tables)
#   4. when both lists have ended: a last pass and log/post.done
# No kill, no device, no ssh of its own.
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1367
G=/home/smarton/fasth3/private/blur-olderos/grid10b
S=$T/harness/bin/fasth3-score
export TZ=America/Los_Angeles
say() { echo "rescore1367 $(date '+%H:%M:%S PST'): $*"; }
vb() { cat "$G"/vb/q7a-ex4fl-10-"$1"-s*-raw."$2".log 2> /dev/null | grep -c '^VB '; }
rows() { echo "g16 dd $(vb g16 dd) q $(vb g16 q) ms $(vb g16 ms) of 10; g24 dd $(vb g24 dd) q $(vb g24 q) ms $(vb g24 ms) of 10"; }
held() { # a row of the list without its score whose log another call holds (the exabox driver of a hand-over)
    local f tag dims log
    while read -r f tag dims log; do
        grep -qs '^VB ' "$log" && continue
        (exec 7>> "$log"; flock -n 7) || return 0
    done < "$G/vb/list-$1.txt"
    return 1
}
exa_gone() { while held "$1"; do sleep 60; done; } # a list loop on blx04's places hands rows over in its background
cd "$T/.." || exit 1
[ -s "$G/vb/list-g16.txt" ] && [ -s "$G/vb/list-g24.txt" ] || { say "a scoring list is missing"; exit 1; }
rm -f "$G/log/post.done"
grep ' dynamic_degree ' "$G/vb/list-g16.txt" | tac > "$G/vb/.list-g16-ddrev.tmp" && mv "$G/vb/.list-g16-ddrev.tmp" "$G/vb/list-g16-ddrev.txt"
[ "$(wc -l < "$G/vb/list-g16-ddrev.txt")" = 10 ] || { say "the g16 dynamic_degree list has not 10 rows"; exit 1; }
say "start: $(rows)"
"$S" --list "$G/vb/list-g16.txt" >> "$G/log/score-g16.log" 2>&1 &
p16=$!; echo $p16 > "$G/log/score-g16.pid"
sleep 30 # the first loop takes seed 42 before the second starts from seed 51
"$S" --local --list "$G/vb/list-g16-ddrev.txt" >> "$G/log/score-g16-ddrev.log" 2>&1
say "g16's dynamic_degree list from seed 51 down ended rc $?: $(rows)"
"$S" --list "$G/vb/list-g24.txt" >> "$G/log/score-g24.log" 2>&1 &
p24=$!; echo $p24 > "$G/log/score-g24.pid"
while [ "$(vb g16 dd)" -lt 10 ] && [ -e "/proc/$p16" ]; do sleep 30; done
say "g16 dynamic_degree rows: $(vb g16 dd) of 10"
bash "$D/post1367.sh" pass >> "$G/log/rescore-pass.log" 2>&1; say "pass after g16's dynamic_degree rows rc $?"
wait $p16; say "list g16 ended rc $?"; exa_gone g16
wait $p24; say "list g24 ended rc $?"; exa_gone g24
say "lists ended: $(rows)"
bash "$D/post1367.sh" pass >> "$G/log/rescore-pass.log" 2>&1; say "last pass rc $?"
date '+%H:%M:%S PST' > "$G/log/post.done"
say "post.done"
