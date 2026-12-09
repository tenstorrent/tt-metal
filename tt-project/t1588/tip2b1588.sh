#!/bin/bash
# t1588 device check of an ltx-rt tip on yyz2-d30u08 (coordinator's update of 2026-12-09 04:03 EST, tip 2b2e9aef9905),
# blx04 side. One job under `ttp lock yyz2-d30u08`, at most 570 s, on the tip tree (env file tasks/tip-<12 hex>.env):
#   (a) the lane's proof request, Flash 10 s 1344x768 first + last, seed 44: its bytes against blx04 job 343's;
#   (b) the Flash 10 s 1344x768 text clip, seed 44, as served (job1588.sh's own env), twice warm, with its stage split.
# A job that stops on time is sent again (same label: clips that exist are skipped, the warm-ups are redone). Text rows
# taken at a 1-minute host load over 16 are taken again in a new job, at most two more times. The rows go to
# $D/ROWS-tip2b.txt (rows2b1588.py). The last line of the log holds `ROWS tip <12 hex>:` or `FIRST: tip <12 hex> fails:`.
# Usage: ttp detach tip2b1588 --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1588/tip2b1588.sh <12 hex of the tip>
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1588
C=${1:?12 hex of the tip}; ENVF=tip-$C.env; L=flashon-d30v
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
FL=ex4s-n243-f6-e-s44; TX=mos-n243-f6-t-s44
TWIN=${T1588_TWIN:-/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-$FL.json}
# the rows on this box to set the text clip beside (task 1612, tree a29b7b89691c, coordinator's update of 04:15 EST)
REF="task 1612's rows on tree a29b7b89691c on this box: 14.16 / 14.26 s, decode 1.75 s; decoder fidelity off 13.69 / 13.84 s, decode 1.27 s"
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
report() { $P/harness/bin/ttp progress report result --key "$1" "$2" > /dev/null 2>&1 || true; }
fail() { say "FIRST: tip $C fails: $*"; report d30-tip2b "FIRST: tip $C fails: $*"; }
mkdir -p $D/chain $D/out/$L

$SSH $BOX "test -s $T/tasks/$ENVF && grep -q '^$C' $T/tree-$C/COMMIT" || { fail "no tasks/$ENVF or no tree-$C on the box (or no ssh)"; exit 3; }
say "tip staged: $($SSH $BOX "grep T1588_TREE $T/tasks/$ENVF; cat $T/tree-$C/BUILD 2> /dev/null" | tr '\n' ' ')"

# one job: its own run under the lock, at most 570 s; 75 = busy, again in 5 min; 7 or a lost ssh = send it again
jobs=0
job() { # <plan>; sets tag and rc
  local n=0
  jobs=$((jobs + 1)); tag=v$jobs-$(date +%H%M%S)
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { fail "$tag occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; exit 90; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock $BOX -- $P/t1588/chain1588.sh _job $tag 570 $L $1 $ENVF > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 24 ] && break
    say "$tag: the box or its lock is busy (75), try $n; again in 5 min"; sleep 300
  done
  say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  report "d30-$tag" "yyz2-d30u08 tip $C job $tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-160)"
}
calm() { # waits, at most 30 min, for a 1-minute load of 16 or less on the box; a seconds row needs it
  local i l
  for i in 1 2 3 4 5 6; do
    l=$($SSH $BOX "cut -d' ' -f1 /proc/loadavg") || l=99
    awk -v l="$l" 'BEGIN { exit !(l <= 16) }' && { say "box load $l"; return 0; }
    say "box load $l, over 16: again in 5 min (try $i of 6)"; sleep 300
  done
  say "box load still over 16 after 30 min: the job goes anyway, its rows carry the load"
}

TEXTS=(); round=0; verdict=
while :; do
  round=$((round + 1))
  if [ $round = 1 ]; then a=$TX; b=$TX-r2; PLAN=w$FL,$FL,w$TX,$a,$b
  else # a new process: one more text clip goes first and is no row (the first two decodes of a process are not timed)
    a=$TX-r$((3 * round - 2)); b=$TX-r$((3 * round - 1)); PLAN=w$TX,$TX-r$((3 * round - 3)),$a,$b; fi
  calm
  while :; do
    job $PLAN
    [ $rc = 0 ] && break
    if { [ $rc = 7 ] || [ $rc = 255 ]; } && [ $jobs -lt 8 ]; then continue; fi
    E=$(grep -a -m 1 -E 'error|Error|FAILED|Traceback|refus' $D/chain/$tag.log | cut -c1-300)
    say "last 20 lines of $D/chain/$tag.log:"; tail -n 20 $D/chain/$tag.log | cut -c1-300
    fail "job $tag ended rc=$rc after $jobs jobs; first error line: ${E:-none found}; log $D/chain/$tag.log"; exit 5
  done
  for c in $FL $a $b; do
    [ -s $D/out/$L/$L-$c.json ] || scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-$c.json $D/out/$L/ \
      || { fail "job $tag ended 0 but there is no record of $L-$c"; exit 6; }
  done
  TEXTS+=($D/out/$L/$L-$a.json $D/out/$L/$L-$b.json)
  python3 $P/t1588/rows2b1588.py $C $TWIN $D/out/$L/$L-$FL.json "${TEXTS[@]}" > $D/ROWS-tip2b.txt.new 2> $D/chain/rows2b.err; v=$?
  mv $D/ROWS-tip2b.txt.new $D/ROWS-tip2b.txt
  grep -a -v '^{' $D/ROWS-tip2b.txt | cut -c1-400
  case $v in
    0) verdict=ok; break ;;
    3) verdict=differ; break ;;
    4) [ $round -ge 3 ] && { verdict=load; break; }; say "fewer than two text rows at a load of 16 or less: round $((round + 1))" ;;
    *) fail "rows2b1588.py rc=$v: $(tail -n 1 $D/chain/rows2b.err | cut -c1-200)"; exit 8 ;;
  esac
done
R="$(tail -n 1 $D/ROWS-tip2b.txt); beside $REF"
echo "$R" >> $D/ROWS-tip2b.txt
if [ $verdict = differ ]; then
  fail "the first + last bytes differ from blx04 job 343's (rows $D/ROWS-tip2b.txt)"
  say "$R"; report d30-tip2b-rows "$R"; exit 7
fi
report d30-tip2b "$R"
say "$R"
[ $verdict = ok ] || exit 9
