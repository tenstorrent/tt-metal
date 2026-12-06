#!/bin/bash
# Task 1405, part A: land the one commit (the text-only table reads a two-pass request's first pass) once its gates
# pass, then post the `landed:` note, the note to sulphur and the o497 progress. Every gate is a file or hash compare;
# any miss ends the job with nothing pushed and the reason in land-a.out, for a model run to judge.
#   ttp detach land1405a --idle-ok "waits on the blx04 broker, the checks queue and the push queue" -- bash land-a.sh <run dir>
# The head is /home/smarton/fasth3/data/t1405/h2.head, its base a.base beside this script; the head test is chain h2
# (run by chains1405.sh; its rc is h2.done beside this script), the checks are checks1405b of <run dir>.
# Exit 0: landed and posted. 3: the head test did not pass. 4: another gate missed (checks, review, ltx-rt moved,
# worktree). 5: the push ended without landing. 6: landed, a post failed. Nothing is pushed on 3 and 4.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/harness/bin/ttp
D=$ROOT/tt-project/t1405; W=$ROOT/tt-project/worktrees/t1405; EV=$D/evidence; R=/home/smarton/fasth3/data/t1405
RUN=$1; HEAD=$(cat $R/h2.head); BASE=$(cat $D/a.base)
SA="minimax_h3: a two-pass frame job sends its prompt as text alone by default only at the first pass it was measured with"
NEED="ex4-10-st4u-s42 ex4-10-st4one-s42 ex4-10-e4u-s42 ex4-10-e4one-s42 ex4-10-st31u-s42 ex4-10-unset-s43"
OUT=$D/land-a.out; mkdir -p $EV
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') $*" | tee -a $OUT; }
unit() { $T progress report result --key "t1405-a-$1" "$2" > /dev/null 2>&1 || true; }
stop() { rc=$1; shift; say "STOP rc=$rc: $*"; unit stop "$*"; exit $rc; }
[ ${#HEAD} = 40 ] && [ ${#BASE} = 40 ] || stop 4 "no head or base"

# 1. the head test: chain h2 (one blx04 job and at most one resume)
while [ ! -e $D/h2.done ]; do
  id=$(awk '$2 == "job" {print $3}' $D/h2.state 2>/dev/null | tail -1)
  if [ -n "$id" ] && [ ! -e $EV/wait20-h2 ]; then
    [ "$(cat $EV/sub-h2 2>/dev/null | cut -d' ' -f1)" = "$id" ] || echo "$id $(date +%s)" > $EV/sub-h2
    if [ "$(date +%s)" -ge $(($(cut -d' ' -f2 $EV/sub-h2) + 1200)) ]; then
      st=$(tt-device-mcp status 2>/dev/null)
      place=$(echo "$st" | awk -v id="$id" '/^QUEUED/ {q = 1; next} /^RECENT/ {q = 0} q && $2 == id {print $1; exit}')
      if [ -n "$place" ]; then
        ahead=$(echo "$st" | awk -v id="$id" -v p="$place" '/^RUNNING/ {r = 1} /^QUEUED/ {r = 2} /^RECENT/ {r = 0} r == 1 && $1 ~ /^[0-9]+$/ {print "running " $1} r == 2 && $2 ~ /^[0-9]+$/ && $2 != id && $1 < p {print "queued " $2}' | tr '\n' ',' | sed 's/,$//; s/,/, /g')
        $T note "WAIT20: task #1405 h2: blx04 job $id (head test of ${HEAD:0:12}) has waited over 20 minutes in line, place $place now; ahead of it: $ahead. Nothing of ours holds the device." > /dev/null 2>&1
      fi
      touch $EV/wait20-h2
    fi
  fi
  sleep 30
done
crc=$(cat $D/h2.done)
[ "$crc" = 0 ] || stop 3 "chain h2 ended rc=$crc: $(tail -2 $D/h2.results 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
grep -q 'chain done fail=0 ' $D/h2.results || stop 3 "chain h2 did not end clean: $(tail -2 $D/h2.results 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
jobs=$(awk '$2 == "job" {print $3}' $D/h2.state | sort -u | tr '\n' ' '); J=${jobs% }; J=${J// /, }
loads=$(grep -h '"kind": "load"' $R/out/h2/setup.jsonl 2>/dev/null | wc -l)
other=$(grep -h '"kind": "load"' $R/out/h2/setup.jsonl 2>/dev/null | grep -vc "\"commit\": \"$HEAD\"")
[ "$loads" -ge 1 ] && [ "$other" = 0 ] || stop 3 "the job's load records do not all name $HEAD ($loads loads, $other on another commit)"
$ROOT/tt-project/harness/bin/fasth3-cpu $ROOT/python_env/bin/python $D/spot1405.py h2 > $EV/head-h2-spot.out 2>&1
SPOT=$R/out/h2/SPOT.txt
[ -s $SPOT ] || stop 3 "no $SPOT: $(tail -2 $EV/head-h2-spot.out | tr '\n' ' ' | cut -c1-300)"
cp $SPOT $EV/head-h2-SPOT.txt
! grep -q "DIFFERS" $SPOT || stop 3 "a clip differs: $(grep DIFFERS $SPOT | head -2 | cut -c1-200 | tr '\n' ' ')"
for k in $NEED; do
  [ "$(grep -c "^HEAD $k: .* EQUALS " $SPOT)" = 1 ] || stop 3 "no EQUALS line for $k: $(grep "^HEAD $k:" $SPOT | head -1 | cut -c1-200)"
done
eq=$(grep -c '^HEAD .* EQUALS ' $SPOT)
nu=$(grep -m1 '^NARROW ' $SPOT | cut -c1-160)
say "head test passed: blx04 job $J on $HEAD, 6 of 6 required clips equal by hash ($eq HEAD lines EQUALS); ${nu:-no NARROW line}"
unit headtest "blx04 job $J on ${HEAD:0:12}: 6 of 6 required clips equal by hash ($eq HEAD lines EQUALS)"

# 2. the other gates
[ "$(cat $RUN/checks1405b.rc 2>/dev/null)" = 0 ] || stop 4 "ttp checks did not end rc 0"
grep -q "clean checkout of ${HEAD:0:12}" $RUN/checks1405b.log || stop 4 "checks1405b did not run on ${HEAD:0:12}"
python3 - "$RUN/ponytail.json" "$HEAD" <<'PY' || stop 4 "ponytail.json does not name $HEAD with verdict pass"
import json, sys
d = json.load(open(sys.argv[1])); sys.exit(0 if d.get("head") == sys.argv[2] and d.get("verdict") == "pass" else 1)
PY
cd $W || stop 4 "no worktree"
[ "$(git rev-parse HEAD)" = "$HEAD" ] && [ -z "$(git status --porcelain)" ] || stop 4 "the worktree is not clean on $HEAD"
git fetch -q origin ltx-rt || stop 4 "git fetch failed"
tip=$(git rev-parse origin/ltx-rt)
[ "$tip" = "$BASE" ] || stop 4 "ltx-rt moved to $tip: rebase, a new head test"
[ "$(git log --reverse --format=%s origin/ltx-rt..HEAD)" = "$SA" ] || stop 4 "the head is not the one commit on ltx-rt"
added=$(git diff --numstat origin/ltx-rt...HEAD | awk '{s += $1} END {print s + 0}')
[ "$added" -lt 400 ] || stop 4 "$added added lines"
say "gates passed: checks rc 0 on the head, review pass, ltx-rt at ${BASE:0:12}, one commit, $added added lines"

# 3. the push (the pre-commit hook check-models-do-not-import-tests fails on ltx-rt itself: skipped, that hook only)
if [ ! -s $EV/push-a.marker ]; then
  touch $EV/push-a.stamp
  SKIP=check-models-do-not-import-tests $T push --detach > $EV/push-a.out 2>&1; prc=$?
  m=$(grep -o "[^ \"']*state/pushes/t1405-[0-9-]*\.json" $EV/push-a.out | head -1)
  [ -n "$m" ] || m=$(find $ROOT/tt-project/state/pushes -maxdepth 1 -name 't1405-*.json' -newer $EV/push-a.stamp | sort | tail -1)
  [ -n "$m" ] || stop 5 "ttp push --detach rc=$prc gave no marker: $(tail -3 $EV/push-a.out | tr '\n' ' ' | cut -c1-300)"
  case $m in /*) ;; *) m=$ROOT/${m#./} ;; esac
  echo "$m" > $EV/push-a.marker; say "push queued: $m"; unit pushq "push queued for ${HEAD:0:12}"
fi
marker=$(cat $EV/push-a.marker)
while :; do $T push --result "$marker" --pushed > /dev/null 2>&1; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || stop 5 "the push ended without landing (rc=$r): $($T push --result "$marker" 2>&1 | tail -6 | tr '\n' ' ' | cut -c1-500)"
git fetch -q origin ltx-rt
k=$(git log -40 --format='%H %s' origin/ltx-rt | grep -F "$SA" | head -1 | cut -d' ' -f1)
[ ${#k} = 40 ] || stop 5 "pushed, but the subject is not on ltx-rt ('$k')"
now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
echo "A $k landed $now tip $(git rev-parse origin/ltx-rt) job $J" > $EV/landed-a.txt
say "landed: A ${k:0:12}"
unit landed "landed A ${k:0:12} at $now"

# 4. the posts, each once (posted-a.txt); a note the harness answers with "not sent" is not posted
bad=0
post() { key=$1; shift; grep -qx "$key" $EV/posted-a.txt 2>/dev/null && return 0
  o=$("$@" 2>&1); prc=$?; echo "$o" > $EV/post-$key.out
  if [ $prc = 0 ] && ! echo "$o" | grep -q "not sent"; then echo "$key" >> $EV/posted-a.txt
  else say "post $key failed (rc=$prc): $(echo "$o" | tail -1 | cut -c1-240)"; bad=1; fi; }
L=https://github.com/tenstorrent/tt-metal/commit
post landed-a $T note "landed: ${k:0:12} $L/${k:0:12} the table of frame jobs that send their prompt as text alone by default now reads a two-pass request's first pass too: a two-pass default (ErosMax and Mystic 8 + 3, ErosMax 4 + 3 and first+last 3 + 1) holds only at scale 2/3 with the learned upscaler, as every row was measured; another scale or upscaler keeps the pictures in the prompt; one-pass cells untouched (task #1405, part A; head test blx04 job $J on the exact head ${HEAD:0:12}, 6 of 6 required clips equal the tip's clips by hash)"
t=$(sed "s#{K}#$k#g; s#{J}#$J#g" $D/notes/sulphur-a.txt)
if [ ${#t} -lt 3950 ]; then post sulphur-a $T note --reply 30225d0c51b1b8e0 "$t"
else say "the note sulphur-a is too long (${#t})"; bad=1; fi
post o497-a $T obligation progress o497 "task #1405 part A: landed on ltx-rt at $now: $L/${k:0:12} (a two-pass text-only default holds only at the first pass it was measured with: scale 2/3, learned upscaler); head test blx04 job $J on the exact head, 6 of 6 required clips equal by hash"
say "posted: $(tr '\n' ' ' < $EV/posted-a.txt)"
[ $bad = 0 ] || exit 6
