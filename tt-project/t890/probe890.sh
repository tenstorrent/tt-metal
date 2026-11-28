#!/bin/bash
# t890 wait probe (retry_when; read-only): exit 0 once the wake has something to judge, 1 while it has not.
# Over when: the post-processing job ended (any outcome), or the job chain ended badly (a failed or stopped device
# job needs a look at once), or it is 20:15 PST 11-27 (the answer was promised in chat for about 21:00 PST).
B=/home/smarton/fasth3/tt-metal/tt-project; T=$B/harness/bin/ttp; D=$B/t890
$T detach --check $B/state/runs/3257/post890b.rc > /dev/null 2>&1; r=$?
[ $r = 0 ] || [ $r = 4 ] && { echo "t890: post-processing ended (check rc $r)"; exit 0; }
[ -e $D/chain890.safety_stop ] && { echo "t890: the chain stopped on a device fault"; exit 0; }
[ -e $D/chain890.done ] && [ "$(tr -d '[:space:]' < $D/chain890.done)" != 0 ] && { echo "t890: the chain ended with $(cat $D/chain890.done)"; exit 0; }
$T detach --check $B/state/runs/3257/chain890.rc > /dev/null 2>&1; c=$?
[ $c = 4 ] && { echo "t890: the chain driver died"; exit 0; }
[ "$(date +%s)" -ge 1795839300 ] && { echo "t890: 20:15 PST reached, post-processing still runs"; exit 0; }
echo "t890: waits on post-processing (chain check rc $c, post check rc $r) or 20:15 PST"; exit 1
