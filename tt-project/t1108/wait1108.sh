#!/bin/bash
# t1108 retry_when (read only): exit 0 once there is something to judge, else 1.
#   wait1108.sh arm <label> <epoch>  that arm's clips posted (and not yet looked at: no looked.<label> with the same count)
#   wait1108.sh pair <epoch>         Mystic and Turbo clips posted
#   wait1108.sh end <epoch>          the chain ended or died
# each also passes once the chain ended or died, or the time bound passed
d=/home/smarton/fasth3/tt-metal/tt-project/t1108; r=$(cat $d/chain1108.rcfile 2>/dev/null)  # the detached chain's rc file
[ -e $d/chain1108.done ] && { echo "t1108: chain ended (code $(cat $d/chain1108.done))"; exit 0; }
[ -n "$r" ] && [ -e $r ] && { echo "t1108: chain process ended (rc $(cat $r))"; exit 0; }
m=$1; shift
if [ "$m" = arm ]; then
  l=$1; shift
  [ -e $d/post1108.$l.posted ] && [ "$(awk '{ print $3 }' $d/post1108.$l.posted)" != "$(cat $d/looked.$l 2>/dev/null)" ] && { echo "t1108: $l clips posted: $(cat $d/post1108.$l.posted)"; exit 0; }
fi
[ "$m" = pair ] && [ -e $d/post1108.m025.posted ] && [ -e $d/post1108.v1t.posted ] && { echo "t1108: Mystic and Turbo clips posted"; exit 0; }
[ "$(date +%s)" -ge "${1:-0}" ] && { echo "t1108: time bound reached"; exit 0; }
echo "t1108: waits on the blx04 chain ($m $l): $(tail -1 $d/chain1108.results 2>/dev/null | cut -c1-140)"; exit 1
