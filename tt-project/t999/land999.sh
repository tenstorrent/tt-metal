#!/bin/bash
# t999: once chain999 has ended with the device proof complete on <sha> (same output in both arms, 3 cells x 3 seeds),
# land the task worktree's head (the -land branch: the one code commit) on ltx-rt, and the minute it is there (user
# msg #1423) post the landing, the note to sulphur with the clip times and the o93 record. From t973's land973.sh.
#   land999.sh <full sha the chain tested> <task run dir>
# Run detached from the task run (ttp checks and the lean verdict of that head are in that run's folder):
#   ttp detach land999 --idle-ok "waits on the blx04 chain, then the push queue and its checks" -- bash land999.sh <sha> <run dir>
# Exit 0: landed and posted, final.json written. 3: the device proof is not complete or the worktree is not the tested
# head (nothing pushed). 4: the push ended without landing. 5: same output, but the head is over 0.10 s slower than
# the base in a cell (nothing pushed). 6: ltx-rt has a new commit in the vision tower's folder (nothing pushed).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t999; T=$P/harness/bin/ttp
D=$P/t999; R=/home/smarton/fasth3/data/t999; SHA=${1:?full sha}; RUN=${2:?run dir}; S12=${SHA:0:12}; EV=$D/evidence
SUBJ='the vision tower keeps its interpolated position embeddings per image grid'
fail() { echo "$2"; $T progress report failure --key t999-land "$2" || true; exit "$1"; }
until [ -e "$D/chain999.done" ] || [ -s "$RUN/chain999.rc" ]; do sleep 30; done
n=0; until [ -s "$RUN/chain999.rc" ] || [ $n -ge 6 ]; do n=$((n + 1)); sleep 10; done   # its read-out, post.txt
cat "$D/chain999.results" 2>/dev/null
[ "$(cat "$D/chain999.done" 2>/dev/null)" = 0 ] || fail 3 "chain999 did not end with every cell done: nothing pushed"
mkdir -p $EV
python3 -I $D/proof999.py $R/out $SHA $EV/proof.json; prc=$?
cp $R/post.txt $R/out/run.last.log $D/chain999.results $EV/ 2>/dev/null
for c in f243_fl2v f243_i2v f158_fl2v; do cp $R/out/$c/results.jsonl $EV/results-$c.jsonl 2>/dev/null; done
[ $prc = 0 ] || fail $([ $prc = 5 ] && echo 5 || echo 3) "device proof of $S12 not usable (proof999.py exit $prc): nothing pushed"
cd $W || exit 3
[ -z "$(git status --porcelain)" ] && [ "$(git rev-parse HEAD)" = "$SHA" ] ||
  fail 3 "the worktree is not clean at the tested $S12: $(git log -1 --format='%h %s')"
git fetch -q origin ltx-rt
moved=$(git diff --name-only HEAD~1 origin/ltx-rt -- models/tt_dit/encoders/qwen3vl | head -3 | paste -sd' ')
[ -z "$moved" ] || fail 6 "ltx-rt changed $moved since the tested base: the device result may not hold, nothing pushed"
out=$($T push --detach 2>&1); rc=$?; echo "$out"
marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
[ -n "$marker" ] || fail 4 "ttp push gave no marker (rc=$rc)"
echo "$marker" > $EV/land999.marker
while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || { $T push --result "$marker" 2>&1 | tail -12; fail 4 "the push of $S12 ended without landing (rc=$r)"; }
git fetch -q origin ltx-rt
sha=$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1])).get('sha') or '')" "$marker" 2>/dev/null)
{ [ -n "$sha" ] && git merge-base --is-ancestor "$sha" origin/ltx-rt 2>/dev/null; } ||
  sha=$(git log origin/ltx-rt -40 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -d' ' -f1)
[ -n "$sha" ] || fail 4 "pushed, but no commit with this subject on origin/ltx-rt"
s=${sha:0:12}; now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d'); job=$(cut -d' ' -f3 $R/out/all.done)
echo "$sha $now" > $EV/land999.sha; : > $EV/land999.posted
times=$(python3 -I -c "
import json, sys
c = json.load(open(sys.argv[1]))['cells']
print('; '.join(f\"{n} {c[n]['base']['wall']:.2f} -> {c[n]['head']['wall']:.2f} s\" for n in c))" $EV/proof.json)
$T note "landed: $s the H3 vision tower keeps its interpolated position embeddings per image grid (task 999, on by default, same output); blx04 job $job on $S12, clip seconds before -> after: $times" &&
  echo "landed note posted" >> $EV/land999.posted
text=$(python3 -I $D/finish999.py note $EV/proof.json "$sha") && [ ${#text} -lt 3900 ] &&
  $T note --to sulphur "$text" && echo "note to sulphur sent (${#text} characters)" >> $EV/land999.posted
ev="$s on origin/ltx-rt at $now (task 999): vision tower keeps its position embeddings per image grid; blx04 job $job on $S12, same output in both arms, clip seconds before -> after: $times"
if python3 -I $D/finish999.py under $EV/proof.json; then
  { $T obligation receipt o93 "$ev" || $T obligation receipt --task 999 o93 "$ev"; } && echo "o93 receipt filed" >> $EV/land999.posted
else
  { $T obligation progress o93 "$ev; the 10 s first-and-last-frame clip is not under 10 s on every clip" ||
    $T obligation progress --task 999 o93 "$ev; the 10 s first-and-last-frame clip is not under 10 s on every clip"; } &&
    echo "o93 progress recorded (no receipt: the cell is not under 10 s on every clip)" >> $EV/land999.posted
fi
$T progress report result --key t999-land "landed $s at $now" || true
echo "landed $sha at $now"; cat $EV/land999.posted
# the data folder goes (blx04 ledger 6605) unless another task's script names it; finish999.py writes the last hand-off
users=$(grep -rlF data/t999 --include='*.sh' --include='*.py' $P/t99[0-9] $P/t100[0-9] 2>/dev/null | grep -v '/t999/' | head -3 | paste -sd' ')
if [ -z "$users" ]; then
  rm -rf $R && $T machines change close 6605 --why "task 999 landed $s; evidence copied to tt-project/t999/evidence" &&
    kept="removed, blx04 ledger entry 6605 closed" || kept="not fully removed or ledger entry 6605 not closed"
else kept="kept, another task's script names it ($users)"; fi
python3 -I $D/finish999.py final $EV "$kept" > $D/final.json.tmp && mv $D/final.json.tmp $D/final.json &&
  echo "final hand-off written; data folder: $kept"
