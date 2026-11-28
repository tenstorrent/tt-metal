#!/bin/bash
# t902 wait probe (retry_when; read-only): exit 0 once the wake has something to judge, 1 while it has not.
# Over when: the post-processing job ended (any outcome), or the job chain ended badly (a failed or stopped device
# job needs a look at once), or it is 21:30 PST 11-27.
B=/home/smarton/fasth3/tt-metal/tt-project; T=$B/harness/bin/ttp; D=$B/t902
$T detach --check $B/state/runs/3273/post902b.rc > /dev/null 2>&1; r=$?
[ $r = 0 ] || [ $r = 4 ] && { echo "t902: post-processing ended (check rc $r)"; exit 0; }
[ -e $D/chain902.safety_stop ] && { echo "t902: the chain stopped on a device fault"; exit 0; }
[ -e $D/chain902.done ] && [ "$(tr -d '[:space:]' < $D/chain902.done)" != 0 ] && { echo "t902: the chain ended with $(cat $D/chain902.done)"; exit 0; }
$T detach --check $B/state/runs/3273/chain902.rc > /dev/null 2>&1; c=$?
[ $c = 4 ] && { echo "t902: the chain driver died"; exit 0; }
[ "$(date +%s)" -ge 1795843800 ] && { echo "t902: 21:30 PST reached, post-processing still runs"; exit 0; }
echo "t902: waits on post-processing (chain check rc $c, post check rc $r) or 21:30 PST"; exit 1
