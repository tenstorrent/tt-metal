#!/bin/bash
# Task 1385: land the head of the 1344x768 narrowing (N1) and the first+last 3 + 1 default (D3) once its gates pass,
# then post the `landed:` notes and the two notes to sulphur. Every gate is a file or hash compare; any miss ends
# the job with nothing pushed and the reason in land-n2.out, for a model run to judge.
#   ttp detach land1385n2b --idle-ok "waits on the blx04 broker, the checks queue and the push queue" -- bash land-n2.sh <run dir>
# Exit 0: landed and posted. 3: the head test did not pass. 4: another gate missed (checks, review, ltx-rt moved,
# worktree). 5: the push ended without landing. 6: landed, a post failed. Nothing is pushed on 3 and 4.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/harness/bin/ttp
D=$ROOT/tt-project/t1385; W=$ROOT/tt-project/worktrees/t1385; EV=$D/evidence; R=/home/smarton/fasth3/data/t1385
RUN=$1; HEAD=4357e651603ed59f4ca6ff6b0b06889b5209ca1d; BASE=ef206bbfd4a500b25f7a7a35c7465c88fd794a3f
S1="minimax_h3: the ErosMax 8 + 3 start-frame job sends its prompt as text alone at 1344x768 only"
S2="minimax_h3: the ErosMax first+last job of 3 + 1 forwards at 10 s 1344x768 sends its prompt as text alone"
NEED="ex4-10-unset-s43 ex4-10-one-s43 ex4-5-unset-s42 ex4-10p-unset-s42 ex4-10-st31u-s42 ex4-10-st31one-s42"
OUT=$D/land-n2.out; mkdir -p $EV
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') $*" | tee -a $OUT; }
unit() { $T progress report result --key "t1385-n2-$1" "$2" > /dev/null 2>&1 || true; }
stop() { rc=$1; shift; say "STOP rc=$rc: $*"; unit stop "$*"; exit $rc; }

# 1. the head test: chain chain1385n2 (blx04 job 225 and at most one resume)
SUB=1796542009  # job 225 submitted 23:26:49 PST 12-05
while [ ! -e $RUN/chain1385n2.rc ]; do
  if [ ! -e $EV/wait20-n2 ] && [ "$(date +%s)" -ge $((SUB + 1200)) ]; then
    st=$(tt-device-mcp status 2>/dev/null)
    if echo "$st" | grep -qE "^ +[0-9]+ +225 "; then
      place=$(echo "$st" | awk '$2 == 225 {print $1; exit}')
      ahead=$(echo "$st" | awk '/^RUNNING/ {r = 1} /^QUEUED/ {r = 2} /^RECENT/ {r = 0} r == 1 && $1 ~ /^[0-9]+$/ {print "running " $1} r == 2 && $2 ~ /^[0-9]+$/ && $2 != 225 && $1 < p {print "queued " $2}' p="$place" | tr '\n' ',' | sed 's/,$//; s/,/, /g')
      $T note "WAIT20: task #1385 n2: blx04 job 225 (head test of ${HEAD:0:12}) has waited over 20 minutes in line since 23:26 PST, place $place now; ahead of it: $ahead. Nothing of ours holds the device." > /dev/null 2>&1
    fi
    touch $EV/wait20-n2
  fi
  sleep 30
done
crc=$(cat $RUN/chain1385n2.rc)
[ "$crc" = 0 ] || stop 3 "chain1385n2 ended rc=$crc: $(tail -2 $D/n2.results 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
jobs=$(awk '$2 == "job" {print $3}' $D/n2.state | sort -u | tr '\n' ' '); J=${jobs% }; J=${J// /, }
loads=$(grep -h '"kind": "load"' $R/out/n2/setup.jsonl 2>/dev/null | wc -l)
other=$(grep -h '"kind": "load"' $R/out/n2/setup.jsonl 2>/dev/null | grep -vc "\"commit\": \"$HEAD\"")
[ "$loads" -ge 1 ] && [ "$other" = 0 ] || stop 3 "the job's load records do not all name $HEAD ($loads loads, $other on another commit)"
$ROOT/tt-project/harness/bin/fasth3-cpu $ROOT/python_env/bin/python $D/spot1385.py n2 > $EV/head-n2-spot.out 2>&1
SPOT=$R/out/n2/SPOT.txt
[ -s $SPOT ] || stop 3 "no $SPOT: $(tail -2 $EV/head-n2-spot.out | tr '\n' ' ' | cut -c1-300)"
cp $SPOT $EV/head-n2-SPOT.txt
! grep -q "DIFFERS" $SPOT || stop 3 "a clip differs: $(grep DIFFERS $SPOT | head -2 | cut -c1-200 | tr '\n' ' ')"
for k in $NEED; do
  [ "$(grep -c "^HEAD $k: .* EQUALS " $SPOT)" = 1 ] || stop 3 "no EQUALS line for $k: $(grep "^HEAD $k:" $SPOT | head -1 | cut -c1-200)"
done
say "head test passed: blx04 job $J on $HEAD, 6 of 6 required clips equal by hash$(grep -c '^HEAD .* EQUALS ' $SPOT | awk '{print " (" $1 " HEAD lines EQUALS)"}')"
unit headtest "blx04 job $J on ${HEAD:0:12}: 6 of 6 required clips equal by hash"

# 2. the other gates
while [ ! -e $RUN/checks8.rc ]; do sleep 30; done
[ "$(cat $RUN/checks8.rc)" = 0 ] || stop 4 "ttp checks ended rc=$(cat $RUN/checks8.rc): $(grep -E 'FAIL|failed|refus' $RUN/checks8.log | tail -2 | cut -c1-200 | tr '\n' ' ')"
grep -q "clean checkout of ${HEAD:0:12}" $RUN/checks8.log || stop 4 "checks8 did not run on ${HEAD:0:12}"
python3 - "$RUN/ponytail.json" "$HEAD" <<'PY' || stop 4 "ponytail.json does not name $HEAD with verdict pass"
import json, sys
d = json.load(open(sys.argv[1])); sys.exit(0 if d.get("head") == sys.argv[2] and d.get("verdict") == "pass" else 1)
PY
cd $W || stop 4 "no worktree"
[ "$(git rev-parse HEAD)" = "$HEAD" ] && [ -z "$(git status --porcelain)" ] || stop 4 "the worktree is not clean on $HEAD"
git fetch -q origin ltx-rt || stop 4 "git fetch failed"
tip=$(git rev-parse origin/ltx-rt)
[ "$tip" = "$BASE" ] || stop 4 "ltx-rt moved to $tip: rebase, a new head test"
added=$(git diff --numstat origin/ltx-rt...HEAD | awk '{s += $1} END {print s + 0}')
[ "$added" -lt 400 ] || stop 4 "$added added lines"
say "gates passed: checks rc 0 on the head, review pass, ltx-rt at ${BASE:0:12}, $added added lines"

# 3. the push
if [ ! -s $EV/push-n2.marker ]; then
  touch $EV/push-n2.stamp
  $T push --detach > $EV/push-n2.out 2>&1; prc=$?
  m=$(grep -o "[^ \"']*state/pushes/t1385-[0-9-]*\.json" $EV/push-n2.out | head -1)
  [ -n "$m" ] || m=$(find $ROOT/tt-project/state/pushes -maxdepth 1 -name 't1385-*.json' -newer $EV/push-n2.stamp | sort | tail -1)
  [ -n "$m" ] || stop 5 "ttp push --detach rc=$prc gave no marker: $(tail -3 $EV/push-n2.out | tr '\n' ' ' | cut -c1-300)"
  case $m in /*) ;; *) m=$ROOT/${m#./} ;; esac
  echo "$m" > $EV/push-n2.marker; say "push queued: $m"; unit pushq "push queued for ${HEAD:0:12}"
fi
marker=$(cat $EV/push-n2.marker)
while :; do $T push --result "$marker" --pushed > /dev/null 2>&1; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || stop 5 "the push ended without landing (rc=$r): $($T push --result "$marker" 2>&1 | tail -6 | tr '\n' ' ' | cut -c1-500)"
git fetch -q origin ltx-rt
n1=$(git log -40 --format='%H %s' origin/ltx-rt | grep -F "$S1" | head -1 | cut -d' ' -f1)
d3=$(git log -40 --format='%H %s' origin/ltx-rt | grep -F "$S2" | head -1 | cut -d' ' -f1)
[ -n "$n1" ] && [ -n "$d3" ] || stop 5 "pushed, but the two subjects are not on ltx-rt"
now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
echo "n1 $n1 d3 $d3 landed $now tip $(git rev-parse origin/ltx-rt) job $J" > $EV/landed-n2.txt
say "landed: n1 ${n1:0:12} d3 ${d3:0:12}"

# 4. the posts, each once (posted-n2.txt)
bad=0
post() { k=$1; shift; grep -qx "$k" $EV/posted-n2.txt 2>/dev/null && return 0
  if "$@"; then echo "$k" >> $EV/posted-n2.txt; else say "post $k failed"; bad=1; fi; }
L=https://github.com/tenstorrent/tt-metal/commit
post landed-n1 $T note "landed: ${n1:0:12} $L/${n1:0:12} ErosMax (v1t) start-picture two-pass 8 + 3 job sends its prompt as text alone at 1344x768 only (every length) when the key is unset; 768x1344 and every other size carry the picture in the prompt again (task #1385; portrait pair 2 missed its lines; head test blx04 job $J on the exact head, 6 of 6 clips equal by hash)"
post landed-d3 $T note "landed: ${d3:0:12} $L/${d3:0:12} ErosMax (v1t) first+last job of 3 small + 1 full forwards at 10 s 1344x768, its measured cell, sends its prompt as text alone when the key is unset; every other length and size keeps the frames in the prompt; MINIMAX_H3_PROMPT_KEYFRAMES=1 is the off switch (task #1385; rows from task #1380's st31 table; head test blx04 job $J)"
t1=$(sed "s#{N1}#${n1:0:12}#g; s#{J}#$J#g" $D/notes/sulphur-n1.txt)
t3=$(sed "s#{D3}#${d3:0:12}#g; s#{N1}#${n1:0:12}#g; s#{J}#$J#g" $D/notes/sulphur-d3.txt)
if [ ${#t1} -lt 3950 ] && [ ${#t3} -lt 3950 ]; then
  post sulphur-n1 $T note --reply 1261d57c3d748af4 "$t1" > $EV/sulphur-n1.out 2>&1
  post sulphur-d3 $T note --reply 1261d57c3d748af4 "$t3" > $EV/sulphur-d3.out 2>&1
else say "a note to sulphur is too long"; bad=1; fi
post o497-n2 $T obligation progress o497 "task #1385: ErosMax first+last 3 + 1 job at 10 s 1344x768 text-only by default landed as $L/${d3:0:12}, the ErosMax 8 + 3 start-picture default narrowed to 1344x768 as $L/${n1:0:12} ($now); head test blx04 job $J; open: first+last one pass 4 (task #1380's rows hold since 00:24 PST 12-06) follows as its own commit; the 4 + 3 start picture waits for task #1380's motion row"
unit landed "landed ${n1:0:12} and ${d3:0:12} at $now"
say "posted: $(tr '\n' ' ' < $EV/posted-n2.txt)"
[ $bad = 0 ] || exit 6
