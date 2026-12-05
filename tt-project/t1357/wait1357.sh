#!/usr/bin/env bash
# Task 1357 wait probe (read only, model-free): exit 0 once the post step of run 4885 has ended, or the chain driver
# is gone without its .done marker (the post loop would then wait for ever); exit 1 while the wait goes on, with one
# fixed line. No kill, no device, no ssh.
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1357
R=$T/state/runs/4885
"$T/harness/bin/ttp" detach --check "$R/post1357.rc" > /dev/null 2>&1
rc=$?
[ "$rc" = 0 ] && { echo "task 1357: post step ended"; exit 0; }
n=c1357q7a
if [ ! -e "$D/$n.done" ]; then
    p=$(cat "$D/$n.pid" 2> /dev/null)
    if [ -z "$p" ] || ! tr '\0' ' ' < "/proc/$p/cmdline" 2> /dev/null | grep -q "chain1357.sh"; then
        echo "task 1357: chain $n is gone without its .done marker"; exit 0
    fi
fi
[ "$rc" = 1 ] || { echo "task 1357: detach --check answered $rc"; exit 0; }
echo "task 1357: waits on the blx04 broker job of chain c1357q7a, then the post step and its scoring"
exit 1
