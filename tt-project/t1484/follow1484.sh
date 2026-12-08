#!/bin/bash
# follow1484.sh: after chain c1484a (ONE 600 s blx04 job, label wx4e: the tree's Flash device test alone, on land head
# ddc859a8060c) ends, read its verdict (/home/smarton/fasth3/data/t1463/out/e2e4e/e2e.json).
#   passed, failed, skipped or error: nothing more (exit 0).
#   "not ended in N s" (cut in the warm-up; the arm has its arm.ok): ONE more 600 s job under label wx5e.
#   no verdict and the chain's code 16 (the job was preempted or killed before the arm ended): ONE more 600 s job
#   under wx4e again; no verdict and another code (nothing submitted, a box fault): left to a worker (exit 5).
# The second job is chain c1484b (launch1463.sh, max jobs 1). Never a third job and never a longer timeout: a second
# cut goes back to a worker, who restructures (the audio decode lengths' warm-up in a job of its own).
set -o pipefail
SHA=ddc859a8060ce242068819d82414155ab47a401f
D=/home/smarton/fasth3/tt-metal/tt-project/t1463; Q=/home/smarton/fasth3/data/t1463; PLAN=hex4s-n243-f8-e-s44-H0
n=0
while [ ! -e $D/c1484a.done ] && [ $n -lt 360 ]; do n=$((n + 1)); sleep 30; done
[ -e $D/c1484a.done ] || { echo "follow1484: chain c1484a not done after 3 h"; exit 3; }
v=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' $Q/out/e2e4e/e2e.json 2>/dev/null)
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
case "$v" in
passed|failed*|skipped*|error*) echo "follow1484: job 1 verdict: $v ($(now)); no second job"; exit 0 ;;
"not ended"*) L=wx5e ;;
"") dc=$(cat $D/c1484a.done)   # 16: the chain's one job was preempted or killed and its job cap of 1 was reached
  [ "$dc" = 16 ] || { echo "follow1484: no verdict and chain c1484a ended $dc ($(now)): left to a worker"; exit 5; }
  L=wx4e ;;
*) echo "follow1484: unknown verdict '$v'"; exit 4 ;;
esac
echo "follow1484: job 1 verdict '${v:-none}' ($(now)): one more job under $L (chain c1484b)"
exec bash $D/launch1463.sh $SHA c1484b $L $PLAN 1
