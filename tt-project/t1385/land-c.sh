#!/bin/bash
# Task 1385: land the head of the first+last one-pass-4 default (commit c) once its gates pass, then post the
# `landed:` note, the note to sulphur and the o497 progress. Every gate is a file or hash compare; any miss ends
# the job with nothing pushed and the reason in land-c.out, for a model run to judge.
#   ttp detach land1385c --idle-ok "waits on the blx04 broker, the checks queue and the push queue" -- bash land-c.sh <run dir>
# The head is /home/smarton/fasth3/data/t1385/c2.head, its base c.base beside this script; the head test is chain
# c2 (detached as chain1385c2 of <run dir>), the checks are checks9 of <run dir>.
# Exit 0: landed and posted. 3: the head test did not pass. 4: another gate missed (checks, review, ltx-rt moved,
# worktree). 5: the push ended without landing. 6: landed, a post failed. Nothing is pushed on 3 and 4.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/harness/bin/ttp
D=$ROOT/tt-project/t1385; W=$ROOT/tt-project/worktrees/t1385; EV=$D/evidence; R=/home/smarton/fasth3/data/t1385
RUN=$1; HEAD=$(cat $R/c2.head); BASE=$(cat $D/c.base)
S="minimax_h3: the ErosMax first+last one pass of 4 forwards at 10 s 1344x768 sends its prompt as text alone"
NEED="ex4-10-st4u-s42 ex4-10-st4one-s42 ex4-10-st31u-s42 ex4-10-unset-s43"
OUT=$D/land-c.out; mkdir -p $EV
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') $*" | tee -a $OUT; }
unit() { $T progress report result --key "t1385-c-$1" "$2" > /dev/null 2>&1 || true; }
stop() { rc=$1; shift; say "STOP rc=$rc: $*"; unit stop "$*"; exit $rc; }
[ ${#HEAD} = 40 ] && [ ${#BASE} = 40 ] || stop 4 "no head or base"

# 1. the head test: chain c2 (one blx04 job and at most one resume)
while [ ! -e $RUN/chain1385c2.rc ]; do
  id=$(awk '$2 == "job" {print $3}' $D/c2.state 2>/dev/null | tail -1)
  if [ -n "$id" ] && [ ! -e $EV/wait20-c2 ]; then
    [ "$(cat $EV/sub-c2 2>/dev/null | cut -d' ' -f1)" = "$id" ] || echo "$id $(date +%s)" > $EV/sub-c2
    if [ "$(date +%s)" -ge $(($(cut -d' ' -f2 $EV/sub-c2) + 1200)) ]; then
      st=$(tt-device-mcp status 2>/dev/null)
      place=$(echo "$st" | awk -v id="$id" '/^QUEUED/ {q = 1; next} /^RECENT/ {q = 0} q && $2 == id {print $1; exit}')
      if [ -n "$place" ]; then
        ahead=$(echo "$st" | awk -v id="$id" -v p="$place" '/^RUNNING/ {r = 1} /^QUEUED/ {r = 2} /^RECENT/ {r = 0} r == 1 && $1 ~ /^[0-9]+$/ {print "running " $1} r == 2 && $2 ~ /^[0-9]+$/ && $2 != id && $1 < p {print "queued " $2}' | tr '\n' ',' | sed 's/,$//; s/,/, /g')
        $T note "WAIT20: task #1385 c2: blx04 job $id (head test of ${HEAD:0:12}) has waited over 20 minutes in line, place $place now; ahead of it: $ahead. Nothing of ours holds the device." > /dev/null 2>&1
      fi
      touch $EV/wait20-c2
    fi
  fi
  sleep 30
done
crc=$(cat $RUN/chain1385c2.rc)
[ "$crc" = 0 ] || stop 3 "chain1385c2 ended rc=$crc: $(tail -2 $D/c2.results 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
grep -q 'chain done fail=0 ' $D/c2.results || stop 3 "chain c2 did not end clean: $(tail -2 $D/c2.results 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
jobs=$(awk '$2 == "job" {print $3}' $D/c2.state | sort -u | tr '\n' ' '); J=${jobs% }; J=${J// /, }
loads=$(grep -h '"kind": "load"' $R/out/c2/setup.jsonl 2>/dev/null | wc -l)
other=$(grep -h '"kind": "load"' $R/out/c2/setup.jsonl 2>/dev/null | grep -vc "\"commit\": \"$HEAD\"")
[ "$loads" -ge 1 ] && [ "$other" = 0 ] || stop 3 "the job's load records do not all name $HEAD ($loads loads, $other on another commit)"
$ROOT/tt-project/harness/bin/fasth3-cpu $ROOT/python_env/bin/python $D/spot1385.py c2 > $EV/head-c2-spot.out 2>&1
SPOT=$R/out/c2/SPOT.txt
[ -s $SPOT ] || stop 3 "no $SPOT: $(tail -2 $EV/head-c2-spot.out | tr '\n' ' ' | cut -c1-300)"
cp $SPOT $EV/head-c2-SPOT.txt
! grep -q "DIFFERS" $SPOT || stop 3 "a clip differs: $(grep DIFFERS $SPOT | head -2 | cut -c1-200 | tr '\n' ' ')"
for k in $NEED; do
  [ "$(grep -c "^HEAD $k: .* EQUALS " $SPOT)" = 1 ] || stop 3 "no EQUALS line for $k: $(grep "^HEAD $k:" $SPOT | head -1 | cut -c1-200)"
done
eq=$(grep -c '^HEAD .* EQUALS ' $SPOT)
say "head test passed: blx04 job $J on $HEAD, 4 of 4 required clips equal by hash ($eq HEAD lines EQUALS)"
unit headtest "blx04 job $J on ${HEAD:0:12}: 4 of 4 required clips equal by hash ($eq HEAD lines EQUALS)"

# 2. the other gates
while [ ! -e $RUN/checks9.rc ]; do sleep 30; done
[ "$(cat $RUN/checks9.rc)" = 0 ] || stop 4 "ttp checks ended rc=$(cat $RUN/checks9.rc): $(grep -E 'FAIL|failed|refus' $RUN/checks9.log | tail -2 | cut -c1-200 | tr '\n' ' ')"
grep -q "clean checkout of ${HEAD:0:12}" $RUN/checks9.log || stop 4 "checks9 did not run on ${HEAD:0:12}"
python3 - "$RUN/ponytail.json" "$HEAD" <<'PY' || stop 4 "ponytail.json does not name $HEAD with verdict pass"
import json, sys
d = json.load(open(sys.argv[1])); sys.exit(0 if d.get("head") == sys.argv[2] and d.get("verdict") == "pass" else 1)
PY
cd $W || stop 4 "no worktree"
[ "$(git rev-parse HEAD)" = "$HEAD" ] && [ -z "$(git status --porcelain)" ] || stop 4 "the worktree is not clean on $HEAD"
git fetch -q origin ltx-rt || stop 4 "git fetch failed"
tip=$(git rev-parse origin/ltx-rt)
[ "$tip" = "$BASE" ] || stop 4 "ltx-rt moved to $tip: rebase, a new head test"
[ "$(git rev-list --count origin/ltx-rt..HEAD)" = 1 ] || stop 4 "the head is not one commit on ltx-rt"
added=$(git diff --numstat origin/ltx-rt...HEAD | awk '{s += $1} END {print s + 0}')
[ "$added" -lt 400 ] || stop 4 "$added added lines"
say "gates passed: checks rc 0 on the head, review pass, ltx-rt at ${BASE:0:12}, $added added lines"

# 3. the push
if [ ! -s $EV/push-c.marker ]; then
  touch $EV/push-c.stamp
  $T push --detach > $EV/push-c.out 2>&1; prc=$?
  m=$(grep -o "[^ \"']*state/pushes/t1385-[0-9-]*\.json" $EV/push-c.out | head -1)
  [ -n "$m" ] || m=$(find $ROOT/tt-project/state/pushes -maxdepth 1 -name 't1385-*.json' -newer $EV/push-c.stamp | sort | tail -1)
  [ -n "$m" ] || stop 5 "ttp push --detach rc=$prc gave no marker: $(tail -3 $EV/push-c.out | tr '\n' ' ' | cut -c1-300)"
  case $m in /*) ;; *) m=$ROOT/${m#./} ;; esac
  echo "$m" > $EV/push-c.marker; say "push queued: $m"; unit pushq "push queued for ${HEAD:0:12}"
fi
marker=$(cat $EV/push-c.marker)
while :; do $T push --result "$marker" --pushed > /dev/null 2>&1; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || stop 5 "the push ended without landing (rc=$r): $($T push --result "$marker" 2>&1 | tail -6 | tr '\n' ' ' | cut -c1-500)"
git fetch -q origin ltx-rt
c=$(git log -40 --format='%H %s' origin/ltx-rt | grep -F "$S" | head -1 | cut -d' ' -f1)
[ -n "$c" ] || stop 5 "pushed, but the subject is not on ltx-rt"
now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
echo "c $c landed $now tip $(git rev-parse origin/ltx-rt) job $J" > $EV/landed-c.txt
say "landed: c ${c:0:12}"

# 4. the posts, each once (posted-c.txt)
bad=0
post() { k=$1; shift; grep -qx "$k" $EV/posted-c.txt 2>/dev/null && return 0
  if "$@"; then echo "$k" >> $EV/posted-c.txt; else say "post $k failed"; bad=1; fi; }
L=https://github.com/tenstorrent/tt-metal/commit
post landed-c $T note "landed: ${c:0:12} $L/${c:0:12} ErosMax (v1t) first+last one pass of 4 forwards at 10 s 1344x768, its measured cell, sends its prompt as text alone when the key is unset; every other length, size and one-pass forward count keeps the frames in the prompt; MINIMAX_H3_PROMPT_KEYFRAMES=1 is the off switch (task #1385; rows from task #1380's st4 table: background kept 0.755 against 0.755, fur flicker 0.99 against 1.07, last frame 29.19 against 29.25 dB; head test blx04 job $J on the exact head, 4 of 4 required clips equal by hash)"
t=$(sed "s#{C}#${c:0:12}#g; s#{J}#$J#g" $D/notes/sulphur-c.txt)
if [ ${#t} -lt 3950 ]; then
  post sulphur-c $T note --reply 1261d57c3d748af4 "$t" > $EV/sulphur-c.out 2>&1
else say "the note to sulphur is too long"; bad=1; fi
post o497-c $T obligation progress o497 "task #1385: ErosMax first+last one pass of 4 forwards at 10 s 1344x768 text-only by default landed as $L/${c:0:12} ($now); head test blx04 job $J; open: the ErosMax 4 + 3 start picture waits for task #1380's motion row"
unit landed "landed ${c:0:12} at $now"
say "posted: $(tr '\n' ' ' < $EV/posted-c.txt)"
[ $bad = 0 ] || exit 6
