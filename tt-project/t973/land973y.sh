#!/bin/bash
# t973: once chain973<name> has ended with every low-res default cell proven on <sha12> and the task run has said go
# (the lean check and ttp checks passed on that head: the file go-<sha12> beside this script), land the task
# worktree's head (the -land branch, code commits only) on ltx-rt, and the minute it is there (user msg #1423) post
# the landing, the note to sulphur with the measured warm-up seconds, the gap row and the o176 receipt. From t962's
# land962.sh.   land973.sh <chain name> <sha12 the chain tested>
# Run detached from the task run (the push needs that run's ponytail.json of the exact head):
#   ttp detach land973 --idle-ok "waits on the blx04 chain, then the push queue and its checks" -- bash land973.sh a <sha12>
# Exit 0: landed and posted; 3: the device proof is not there or the head is not the tested one (nothing pushed);
# 4: the push ended without landing (its output is in this job's log). Files: land973.{marker,sha,posted} and
# proof-<sha12>.json in the chain's folder.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t973; T=$P/harness/bin/ttp
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t962; C=$R/chain973
N=chain973${1:?chain name}; SHA=${2:?sha12}; PSHA=${3:-$SHA}; O=$R/out/$PSHA
SUBJ='warm-up runs the default low-res cells of the loaded weights'
until [ -e "$C/$N.done" ]; do sleep 30; done
cat "$C/$N.results"
[ "$(cat "$C/$N.done")" = 0 ] || { echo "chain $N failed: nothing pushed"; exit 3; }
python3 -I "$D/proof973.py" "$O" "$C/proof-$SHA.json" ||
  { echo "a default cell is not proven (its first served request compiled, captured or is missing): nothing pushed"
    $T progress report failure --key t973-land "device proof of $SHA not complete: nothing pushed" || true; exit 3; }
jobs=$(grep -v '^rebuild' "$C/$N.results" | sed -n 's/.* job=\([0-9]*\) status=completed exit=0 .*/\1/p' | paste -sd' ')
n=0; until [ -e "$D/go-$SHA" ]; do n=$((n + 1)); [ $n -le 240 ] || { echo "no go-$SHA after 2 h: nothing pushed"; exit 3; }; sleep 30; done
cd $W || exit 3
[ -z "$(git status --porcelain)" ] && [ "$(git rev-parse --short=12 HEAD)" = "$SHA" ] ||
  { echo "the worktree is not clean at the tested $SHA: $(git log -1 --format='%h %s')"; exit 3; }
out=$($T push --detach 2>&1); rc=$?; echo "$out"
marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
[ -n "$marker" ] || { echo "no push marker (rc=$rc)"; $T progress report failure --key t973-land "ttp push gave no marker (rc=$rc)" || true; exit 4; }
echo "$marker" > "$C/land973.marker"
while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || { echo "the push ended without landing (rc=$r)"; $T push --result "$marker" 2>&1 | tail -12
  $T progress report failure --key t973-land "the push of $SHA ended without landing (rc=$r)" || true; exit 4; }
git fetch -q origin ltx-rt
sha=$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1])).get('sha') or '')" "$marker" 2>/dev/null)
{ [ -n "$sha" ] && git merge-base --is-ancestor "$sha" origin/ltx-rt 2>/dev/null; } ||
  sha=$(git log origin/ltx-rt -40 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -d' ' -f1)
[ -n "$sha" ] || { echo "pushed, but no commit with this subject on origin/ltx-rt"; exit 4; }
s=${sha:0:12}; now=$(TZ=America/Los_Angeles date '+%H:%M PST')
echo "$sha $now" > "$C/land973.sha"
$T note "landed: $s low-res warm-up: warmup() runs the default low-res cells of the loaded weights (10Eros-Max 6 s at 4 forwards; HyperFlow 6 and 10 s at 8 forwards); blx04 jobs $jobs on $PSHA (the head before the last review fix: one warm run per cell also on a traced denoise; the jobs ran one): the first served request of each cell adds 0 programs and captures no trace"
text=$(python3 -I "$D/note973.py" "$C/proof-$SHA.json" "$sha" "$jobs") && [ ${#text} -lt 3900 ] &&
  $T note --to sulphur "$text" && echo "note to sulphur sent (${#text} characters)" >> "$C/land973.posted"
$P/harness/bin/fasth3-gap-row low-res 0 "$s" 962 && echo "gap row low-res recorded" >> "$C/land973.posted"
ev="$s on origin/ltx-rt at $now 11-28 (task 973, from 962): warmup() runs the default low-res cells; blx04 jobs $jobs on $PSHA (the head before the last review fix: one warm run per cell also on a traced denoise; the jobs ran one): first served request of each default cell +0 programs, 0 trace captures; 10Eros-Max 10 s at 4 forwards logs no low-res line"
{ $T obligation receipt o176 "$ev" || $T obligation receipt --task 973 o176 "$ev"; } && echo "o176 receipt filed" >> "$C/land973.posted"
$T progress report result --key t973-land "landed $s at $now" || true
echo "landed $sha at $now"; cat "$C/land973.posted"
# the records go to the run folder; then the data folder goes (ledger 6551) unless a link or another task's script
# outside it names it; finish973.py writes the task's last hand-off from the records
EV=$D/evidence; mkdir -p $EV; cp "$C/proof-$SHA.json" "$C/$N.results" "$C/land973.sha" "$C/land973.posted" $EV/
for p in rebuild eros hyperflow; do cp $O/$p/results.jsonl $EV/results-$p.jsonl; done
links=$(timeout 120 find /home/smarton/fasth3/data -maxdepth 6 -type l -lname "$R/*" -not -path "$R/*" -print -quit 2>/dev/null); frc=$?
users=$(grep -rlF data/t962 --include='*.sh' --include='*.py' $P/t9[0-9][0-9] $P/state/runs/34[4-9][0-9]/e2e 2>/dev/null |
  grep -vE '/(t962|t973|runs/(3422|3446|3451|3463|3472))/' | head -3 | paste -sd' ')
if [ $frc != 124 ] && [ -z "$links$users" ]; then
  rm -rf $R && $T machines change close 6551 && kept="removed, blx04 ledger entry 6551 closed" || kept="not fully removed or ledger entry 6551 not closed"
else kept="kept, something outside still names it (find rc=$frc; ${links:-no link}; ${users:-no script})"; fi
python3 -I $D/finish973.py $EV "$SHA" "$kept" > $D/final.json.tmp && mv $D/final.json.tmp $D/final.json && echo "final hand-off written; data folder: $kept"
