#!/usr/bin/env bash
# Task 1332 wait probe (read only, model-free): exit 0 once the post step and the progress reporter of run 4831 have
# ended, or a chain driver is gone without its .done marker (the post loop would then wait for ever); exit 1 while
# the wait goes on, with one fixed line. No kill, no device, no ssh.
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1332
R=$T/state/runs/4831
"$T/harness/bin/ttp" detach --check "$R/post1332.rc" "$R/prog1332.rc" > /dev/null 2>&1
rc=$?
[ "$rc" = 0 ] && { echo "task 1332: post step ended"; exit 0; }
for n in c1332q7a c1332q7ah; do
    [ -e "$D/$n.done" ] && continue
    p=$(cat "$D/$n.pid" 2>/dev/null)
    if [ -z "$p" ] || ! tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "chain1332.sh"; then
        echo "task 1332: chain $n is gone without its .done marker"; exit 0
    fi
done
[ "$rc" = 1 ] || { echo "task 1332: detach --check answered $rc"; exit 0; }
echo "task 1332: waits on blx04 broker jobs of chains c1332q7a and c1332q7ah, then the post step"
exit 1
