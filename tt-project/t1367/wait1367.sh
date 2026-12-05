#!/usr/bin/env bash
# Task 1367 wait probe (read only, model-free): exit 0 once the post step of run 4933 has ended, or the chain wrapper
# is gone without its .done marker (the post loop would then wait for ever); exit 1 while the wait goes on, with one
# fixed line. No kill, no device, no ssh.
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1367
R=$T/state/runs/4933
G=/home/smarton/fasth3/private/blur-olderos/grid10b
[ -e "$G/log/post.done" ] && { echo "task 1367: post step ended"; exit 0; }
"$T/harness/bin/ttp" detach --check "$R/post1367.rc" > /dev/null 2>&1
rc=$?
[ "$rc" = 0 ] && { echo "task 1367: post step ended"; exit 0; }
if [ ! -e "$D/both1367.done" ]; then
    "$T/harness/bin/ttp" detach --check "$R/both1367.rc" > /dev/null 2>&1
    [ $? = 1 ] || { echo "task 1367: the chain wrapper is gone without its .done marker"; exit 0; }
fi
[ "$rc" = 1 ] || { echo "task 1367: detach --check of the post step answered $rc"; exit 0; }
echo "task 1367: waits on the blx04 broker jobs of chains c1367g16 and c1367g24, then the post step and its scoring"
exit 1
