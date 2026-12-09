#!/bin/bash
# guard1925.sh: Quad's ask (its note 9a7802e0d17737fe, passed on by the coordinator at 17:10 EST 12-09): task 1659's bf16
# forward on yyz2-c31u02 is done or paused by 19:25 EST 12-09, when Quad's diagnose comparison starts on that box.
# Run on the project host under `ttp detach`. It sleeps until LOOK (19:08 EST), reads the job's state once and, if
# forward 1 is not kept and would not end by END (19:25 EST), puts our empty stop file on the box: the job then leaves
# with 75 after its next saved state (every 5 blocks) and the chain gobf16c31.sh waits while the file is there. It kills
# nothing and starts nothing. From block 45 on no stop check is left before the forward's end, so it sets no file then.
# $D/guard1925.skip (Quad answered that the extra minutes are fine) turns it off. Its one-line verdict goes to
# $D/guard1925.out (DONE, SKIP, RUNS-ON or STOPPED ...), its log to $D/guard1925.log. Exit 0 after the look.
set -u
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp; D=/home/smarton/fasth3/data/t1659
A=yyz2-c31u02; BOX=bh-glx-803-c31u02; T=/mnt/raid/smarton/fasth3-t1659/cpubf16; M=$D/bf16c31-started
LOOK=${LOOK:-$(TZ=America/Toronto date -d '2026-12-09 19:08:00' +%s)}
END=${END:-$(TZ=America/Toronto date -d '2026-12-09 19:25:00' +%s)}
SSHO="-o BatchMode=yes -o ConnectTimeout=20"
say() { echo "[guard1925 $(TZ=America/Toronto date '+%F %T %Z')] $*" >> $D/guard1925.log; }
out() { echo "$*" > $D/guard1925.tmp && mv $D/guard1925.tmp $D/guard1925.out; say "$*"; exit 0; }
est() { TZ=America/Toronto date -d "@$1" '+%H:%M %Z'; }
lk() { timeout 290 $TTP lock --shared $A -- timeout 280 "$@"; }
say "started: the look is at $(est $LOOK), the limit $(est $END)"
while [ "$(date +%s)" -lt "$LOOK" ]; do
  [ -e $M/fetched ] && out "DONE: forward 1 was fetched before the look"
  sleep 30
done
[ -e $M/fetched ] && out "DONE: forward 1 was fetched before the look"
[ -e $D/guard1925.skip ] && out "SKIP: $D/guard1925.skip is there: no stop file"
st=""
for try in 1 2 3 4 5 6; do
  st=$(lk ssh $SSHO $A "[ \"\$(hostname -s)\" = $BOX ] && bash $T/bin/statusbf16c31.sh" 2> /dev/null)
  echo "$st" | grep -q '^sig: ' && break
  say "status try $try: none"; st=""; sleep 60
done
stop_now() {
  for try in 1 2 3 4 5 6; do
    lk ssh $SSHO $A "[ \"\$(hostname -s)\" = $BOX ] && : > $T/stop && [ -e $T/stop ]" && out "STOPPED: the stop file is on $A since $(est $(date +%s)): $1"
    say "stop file try $try: not through"; sleep 45
  done
  out "STOP-FAILED: the stop file could not be put on $A: $1"
}
[ -n "$st" ] || stop_now "no status from the box at the look"
echo "$st" > $D/guard1925.status
case $(echo "$st" | sed -n 's/^sig: //p') in *"done=1"*) out "DONE: forward 1 is kept on the box at the look" ;; esac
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
