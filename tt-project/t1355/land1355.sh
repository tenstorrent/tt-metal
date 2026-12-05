#!/bin/bash
# t1355: once chain l (blx04 job on the landing head, label land) has ended and the head's ttp checks have
# passed, prove the landing head gives the clips of jobs 011 and 018 again (proof1355.py), land the task
# worktree's head on ltx-rt with ttp push, and the minute it is there post the landing, the note to sulphur
# and the o497 receipt, and write the last hand-off (final.json). From t999's land999.sh.
#   land1355.sh <full sha the chain tested> <task run dir>
# Run detached from the task run (ttp checks and the review verdict of that head are in that run's folder):
#   ttp detach land1355 --idle-ok "waits on the blx04 chain, then the push queue and its checks" -- bash land1355.sh <sha> <run dir>
# Exit 0: landed and posted, final.json written. 3: the device proof is not complete or the worktree is not
# the tested head (nothing pushed). 4: the push ended without landing. 6: ltx-rt changed a file of this
# commit since the tested base (nothing pushed). 7: ttp checks of the head did not pass (nothing pushed).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t1355; T=$P/harness/bin/ttp
D=$P/t1355; R=/home/smarton/fasth3/data/t1355; SHA=${1:?full sha}; RUN=${2:?run dir}; S12=${SHA:0:12}; EV=$D/evidence
BASE=91179de6a19ac2a8b0b200ee591fa74b32cc5d9f
SUBJ='no refine noise is drawn for a request whose first pass does not run'
fail() { echo "$2"; $T progress report failure --key t1355-land "$2" || true; exit "$1"; }
until [ -e "$D/l.done" ] || [ -s "$RUN/chain1355l.rc" ]; do sleep 30; done
n=0; until [ -s "$RUN/chain1355l.rc" ] || [ $n -ge 6 ]; do n=$((n + 1)); sleep 10; done   # its read-out
cat "$D/l.results" 2>/dev/null
[ "$(cat "$D/l.done" 2>/dev/null)" = 0 ] || fail 3 "chain l did not end with its plan done: nothing pushed (tt-project/t1355/l.log)"
mkdir -p $EV
python3 -I $D/proof1355.py $R/out/srv/renders.jsonl $R/out/land/renders.jsonl $EV/land-proof.json; prc=$?
python3 -I $D/table1355.py $R/out/srv/renders.jsonl > $EV/table-srv.txt 2>&1
python3 -I $D/table1355.py $R/out/land/renders.jsonl > $EV/table-land.txt 2>&1
cp $D/l.results $EV/ 2>/dev/null; cp $R/out/land/run.last.log $EV/land-run.last.log 2>/dev/null
[ $prc = 0 ] || fail 3 "device proof of $S12 not usable (proof1355.py exit $prc): nothing pushed"
until $T checks --result "$RUN" > /dev/null 2>&1; do sleep 30; done
$T checks --result "$RUN" --passed > $EV/checks-result.txt 2>&1 ||
  fail 7 "ttp checks of $S12 did not pass: nothing pushed ($(tail -1 $EV/checks-result.txt | cut -c1-200))"
cd $W || exit 3
[ -z "$(git status --porcelain --untracked-files=no)" ] && [ "$(git rev-parse HEAD)" = "$SHA" ] ||
  fail 3 "the worktree is not clean at the tested $S12: $(git log -1 --format='%h %s')"
git fetch -q origin ltx-rt; TIP=$(git rev-parse FETCH_HEAD)
moved=$(git diff --name-only $BASE $TIP -- models/tt_dit/pipelines/minimax_h3 \
  models/tt_dit/tests/models/minimax_h3 models/tt_dit/tests/pipelines/minimax_h3 2>/dev/null | head -3 | paste -sd' ')
[ -z "$moved" ] || fail 6 "ltx-rt changed $moved since the tested base ${BASE:0:12}: the device result may not hold, nothing pushed"
out=$($T push --land --detach 2>&1); rc=$?; echo "$out"
marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
[ -n "$marker" ] || fail 4 "ttp push gave no marker (rc=$rc)"
echo "$marker" > $EV/land1355.marker
while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || { $T push --result "$marker" 2>&1 | tail -12; fail 4 "the push of $S12 ended without landing (rc=$r)"; }
git fetch -q origin ltx-rt; TIP=$(git rev-parse FETCH_HEAD)
sha=$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1])).get('sha') or '')" "$marker" 2>/dev/null)
{ [ -n "$sha" ] && git merge-base --is-ancestor "$sha" $TIP 2>/dev/null; } ||
  sha=$(git log $TIP -40 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -d' ' -f1)
[ -n "$sha" ] || fail 4 "pushed, but no commit with this subject on ltx-rt"
nc=$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1]))['clips'])" $EV/land-proof.json)
s=${sha:0:12}; now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d'); job=$(sed -n 's/^l\.1\tjob\t//p' $D/l.state | head -1)
echo "$sha $now" > $EV/land1355.sha; : > $EV/land1355.posted
$T note "landed: $s no refine noise is drawn for a request whose first pass does not run (task 1355; no change in output or clip seconds on two-pass clips; blx04 job $job on $S12: $nc of $nc clips give the earlier hashes). The upscaler trace measured no gain and does not land" &&
  echo "landed note posted" >> $EV/land1355.posted
text=$(python3 -I $D/finish1355.py note $EV/land-proof.json "$sha") && [ ${#text} -lt 3900 ] &&
  $T note --to sulphur "$text" && echo "note to sulphur sent (${#text} characters)" >> $EV/land1355.posted
ev="$s on ltx-rt at $now (task 1355): no refine noise drawn when the first pass does not run; the upscaler trace measured no gain on blx04 jobs 011 and 018 (clip 6.81 -> 6.87 s on 3 small + 1 full Euler, output bit-identical) and does not land; job $job on the landing head gives the same hashes; the 10 s first+last-frame clip is 6.81 s with 3 small + 1 full Euler, 1.19 s under 8.0 s"
{ $T obligation receipt o497 "$ev" || $T obligation receipt --task 1355 o497 "$ev"; } && echo "o497 receipt filed" >> $EV/land1355.posted
$T progress report result --key t1355-land "landed $s at $now" || true
echo "landed $sha at $now"; cat $EV/land1355.posted
# the data folder goes (blx04 ledger 7417) unless another task's script names it
users=$(grep -rlF data/t1355 --include='*.sh' --include='*.py' $P/t135[0-9] $P/t136[0-9] 2>/dev/null | grep -v '/t1355/' | head -3 | paste -sd' ')
if [ -z "$users" ]; then
  rm -rf $R && $T machines change close 7417 --why "task 1355 landed $s; evidence copied to tt-project/t1355/evidence" &&
    kept="removed, blx04 ledger entry 7417 closed" || kept="not fully removed or ledger entry 7417 not closed"
else kept="kept, another task's script names it ($users)"; fi
python3 -I $D/finish1355.py final $EV/land-proof.json "$sha" "$now" $EV/land1355.posted "$kept" > $D/final.json.tmp &&
  mv $D/final.json.tmp $D/final.json && echo "final hand-off written; data folder: $kept"
$P/harness/bin/tp-commit "tt-project: t1355 evidence of the landing ($s; job $job proof, tables)" $EV > /dev/null 2>&1 ||
  echo "evidence not committed in the root (tp-commit failed): commit tt-project/t1355/evidence by hand"
[ -s $D/final.json ]
