#!/bin/bash
# guardhost1925.sh: the twin of guard1925.sh that runs on yyz2-c31u02 itself (coordinator's update of 17:36 EST 12-09:
# the ssh route from the project host runs through tunnels on the user's Mac and may be down at the 19:08 EST look).
# Same look, same rule, same file: if forward 1 of the bf16 run is not kept at LOOK and would not end by END, it puts
# our own empty stop file $T/stop in our own folder; the job then leaves with 75 after its next saved state. It reads
# only our folder and our job's state, kills nothing, starts nothing and ends after the look (before Quad's window).
# $T/guard1925.skip turns it off. Verdict: $T/guardhost1925.out (DONE, SKIP, RUNS-ON or STOPPED ...); log beside it.
# LOOK and END are epoch seconds, given by the caller. DRY=1: the verdict only, no stop file (a test).
set -u
T=$(cd "$(dirname "$0")/.." && pwd); O=$T/bf16-lxr-fl-s44
[ "$T" = /mnt/raid/smarton/fasth3-t1659/cpubf16 ] && [ "$(hostname -s)" = bh-glx-803-c31u02 ] || { echo "not our folder on yyz2-c31u02: nothing done" >&2; exit 2; }
LOOK=${LOOK:?epoch of the look}; END=${END:?epoch of the limit}
say() { echo "[guardhost1925 $(TZ=America/Toronto date '+%F %T %Z')] $*" >> $T/guardhost1925.log; }
out() { echo "$*" > $T/guardhost1925.tmp && mv $T/guardhost1925.tmp $T/guardhost1925.out; say "$*"; exit 0; }
est() { TZ=America/Toronto date -d "@$1" '+%H:%M %Z'; }
stop_now() {
  [ -n "${DRY:-}" ] && out "DRY: would set the stop file: $1"
  : > $T/stop && [ -e $T/stop ] && out "STOPPED: our stop file is in $T since $(est $(date +%s)): $1"
  out "STOP-FAILED: the stop file could not be written: $1"
}
say "started: the look is at $(est $LOOK), the limit $(est $END)"
while [ "$(date +%s)" -lt "$LOOK" ]; do
  [ -e $O/DONE ] && out "DONE: forward 1 was kept before the look"
  sleep 30
done
[ -e $O/DONE ] && out "DONE: forward 1 is kept at the look"
[ -e $T/guard1925.skip ] && out "SKIP: $T/guard1925.skip is there: no stop file"
[ -e $T/stop ] && [ ! -s $T/stop ] && out "STOPPED: an empty stop file was already there at the look"
st=$(bash $T/bin/statusbf16c31.sh 2> /dev/null)
echo "$st" | grep -q '^sig: ' || stop_now "no status at the look"
[ "$(echo "$st" | sed -n 's/^alive: //p')" = 1 ] || stop_now "the job is not running and forward 1 is not kept: no relaunch in Quad's window"
# the last two block lines of run.log: "[14:09:00 PST +    638s ...] forward 1 block 5 of 50: {... 'seconds': 142.5, ..."
rows=$(echo "$st" | sed -n "s/^\[\([0-9:]*\) PST .*forward 1 block \([0-9]*\) of 50: .*'seconds': \([0-9.]*\),.*/\1 \2 \3/p" | sort -k2,2n -u | tail -n 2)
[ -n "$rows" ] || stop_now "no block line in the status: the end cannot be worked out"
read -r c2 n2 s2 <<< "$(echo "$rows" | tail -n 1)"
t2=$(TZ=America/Los_Angeles date -d "$c2" +%s)
rate=${s2%.*}
if [ "$(echo "$rows" | wc -l)" = 2 ]; then
  read -r c1 n1 s1 <<< "$(echo "$rows" | head -n 1)"
  t1=$(TZ=America/Los_Angeles date -d "$c1" +%s)
  [ "$n2" -gt "$n1" ] && [ "$t2" -gt "$t1" ] && { r=$(( (t2 - t1) / (n2 - n1) )); [ "$r" -gt "$rate" ] && rate=$r; }
fi
proj=$(( t2 + (50 - n2) * rate + 30 ))
word="block $n2 of 50 at $(est $t2), $rate s a block, end expected $(est $proj)"
[ "$proj" -le "$END" ] && out "RUNS-ON: $word, inside the limit: no stop file"
[ "$n2" -ge 45 ] && out "RUNS-ON: $word, past the limit, but no stop check is left before the forward's end: no stop file"
stop_now "$word, past the limit; the job leaves after block $(( (n2 / 5 + 1) * 5 ))"
