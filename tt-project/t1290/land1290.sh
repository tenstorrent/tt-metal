#!/bin/bash
# land1290.sh: task #1290's landing, model-free. It waits for chain1290-fin (the last blx04 job of the task: the tree's
# own switch test and serving's hotswap.h3_dit_swap both ways on the tree copy of the landing head), reads the gate
# from the job's records and, only when the gate is met, pushes the landing head to ltx-rt (the user's rule: no push
# without a blx04 run of that switch; the spec: on the exact head to be pushed). It fails closed: anything else leaves
# the landing to the next model run. After a landing it writes the landed note, the fix-landed receipt of o488, the
# note to sulphur, the PSNR/PCC rows (rows-fin.txt) and publishes the task branch.
#   land1290.sh [gate]      (gate: print the gate's verdict on the records on disk and exit)
#   launched with: ttp detach --step none --idle-ok "waits on the blx04 broker" land1290 -- bash land1290.sh
# Exit: 0 landed. 3 the chain ended and the gate is not met. 4 no chain end in 3 h. 6 worktree or head not as expected.
# 7 origin/ltx-rt moved (a rebase would push a head no blx04 job ran). 8 over 400 added lines. 9 no push marker.
# 10 the push did not land. 11 landed but not found by its subject.
set -o pipefail
D=${T1290_D:-$(cd "$(dirname "$0")" && pwd)}; P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1290
W=$P/worktrees/t1290; O=${T1290_O:-$R/out/fin}; N=chain1290-fin; MODE=${1:-land}; ttp=$P/harness/bin/ttp
CODE=d929be7e91de8c63211a30febe69b09f0a4504ab; TREE=$R/tree-${CODE:0:12}
TASKB=ttp/t1290-fix-a-transformer-swapped-into-the-h3-pi; LAND=$TASKB-land
SUBJECT="a transformer assigned to a built pipeline takes the old one's place in the residency table"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
job() { grep -E "^$N\.[0-9]+ job=[0-9]+ " $D/$N.results 2>/dev/null | tail -1 | sed 's/.* job=\([0-9]*\) .*/\1/'; }
gate() {
  local j; j=$(job)
  [ "$(cat $D/$N.done 2>/dev/null)" = 0 ] || { echo "gate not met: the chain ended $(cat $D/$N.done 2>/dev/null)"; return 1; }
  grep -qE "^$N\.[0-9]+ job=$j status=completed exit=0 rc=0 " $D/$N.results || { echo "gate not met: no clean job row"; return 1; }
  [ "$(cat $TREE/COMMIT 2>/dev/null)" = $CODE ] || { echo "gate not met: the tree copy is not of $CODE"; return 1; }
  for f in models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py models/tt_dit/pipelines/residency.py \
    models/tt_dit/tests/models/minimax_h3/test_transformer_switch_minimax_h3.py; do
    git -C $W show $CODE:$f | cmp -s - $TREE/$f || { echo "gate not met: $f in the tree copy differs from $CODE"; return 1; }
  done
  [ -e $O/repotest.done ] && grep -qE '^=+ 1 passed' $O/repotest.last.log || { echo "gate not met: the tree's switch test did not pass"; return 1; }
  [ -e $O/done ] || { echo "gate not met: the driver's plan did not all run"; return 1; }
  python3 -I - $O "$j" ${CODE:0:12} <<'EOF'
import json, sys

o, job, head = sys.argv[1:4]


def rows(name):
    return [r for r in map(json.loads, filter(str.strip, open(f"{o}/{name}"))) if str(r.get("job")) == job]


bad = []
clips = {r["name"]: r for r in rows("renders.jsonl")}
mystic, erosmax = "442beac0", "e771c80c"  # the fresh-load clips: task 1253's Mystic clip, blx04 job 576's ErosMax clip
for name, crc in {"v1tm025-fresh-1": mystic, "v1t-swapped-1": erosmax, "v1tm025-back-1": mystic}.items():
    r = clips.get(name)
    if r is None:
        bad.append(f"no clip {name}")
    elif r["crc32"] != crc:
        bad.append(f"{name} has crc32 {r['crc32']}, not {crc}")
    elif not (r.get("in_table_before") and r.get("in_table_after")):
        bad.append(f"{name}: its transformer is not in the residency table")
for name, r in clips.items():
    if name.startswith("v1tm025-back-") and name[-1].isdigit() and r["crc32"] != mystic:
        bad.append(f"{name} has crc32 {r['crc32']}, not {mystic}")
switches = rows("switches.jsonl")
if [s["to"] for s in switches] != ["v1t", "v1tm025"]:
    bad.append(f"switches {[s['to'] for s in switches]}, not one each way")
for s in switches:
    if not (s["in_table"] and s["new_loaded"]) or s["old_in_table"] or s["old_in_evicts"] or s["old_loaded"]:
        bad.append(f"switch to {s['to']}: the residency table is not as the fix leaves it")
if bad:
    print("gate not met: " + "; ".join(bad))
    sys.exit(1)
print(f"gate met: blx04 job {job} on the tree copy of {head}: the tree's switch test passed; serving's h3_dit_swap "
      f"Mystic to ErosMax and back: {len(clips)} clips kept, crc32 fresh and back {mystic}, swapped {erosmax}, the old "
      "transformer in no residency entry after either switch")
EOF
}
if [ "$MODE" = gate ]; then gate; exit $?; fi
if [ -s $D/landed.sha ]; then echo "$(now) already landed: $(cat $D/landed.sha)"; exit 0; fi

n=0; until [ -e $D/$N.done ]; do
  n=$((n + 1)); [ $n -le 360 ] || { echo "$(now) no chain end after 3 h: no landing here"; exit 4; }; sleep 30; done
G=$(gate 2>&1) || { echo "$(now) $G"; echo "the chain's rows:"; tail -3 $D/$N.results
  $ttp progress report failure --key t1290-landing "task #1290: no landing, $G" || true; exit 3; }
JOB=$(job); echo "$(now) $G"

cd $W || exit 6
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "worktree not clean: no landing here"; exit 6; }
git switch -q $LAND || { echo "cannot switch to $LAND: no landing here"; exit 6; }
[ "$(git rev-parse HEAD)" = $CODE ] || { echo "$LAND is at $(git rev-parse --short=12 HEAD), not $CODE: no landing here"; exit 6; }
git fetch -q origin ltx-rt || { echo "fetch failed: no landing here"; exit 7; }
[ "$(git rev-parse origin/ltx-rt)" = "$(git rev-parse $CODE~1)" ] || {
  echo "origin/ltx-rt moved to $(git rev-parse --short=12 origin/ltx-rt): a rebased head had no blx04 run, left to the model run"; exit 7; }
added=$(git diff --numstat origin/ltx-rt...$CODE | awk '{ s += $1 } END { print s + 0 }')
[ "$added" -le 400 ] || { echo "$added added lines, over 400: no landing here"; exit 8; }
marker() { echo "$1" | grep -o '/[^ ]*state/pushes/[^ ]*\.json' | head -1; }
PO=$($ttp push --detach 2>&1); echo "$PO"; M=$(marker "$PO")
if [ -z "$M" ]; then PO=$($ttp push --land --detach 2>&1); echo "$PO"; M=$(marker "$PO"); fi
[ -n "$M" ] || { echo "no push marker: no landing here"; exit 9; }
n=0; rc=1
while [ $n -lt 120 ]; do
  rc=0; $ttp push --result "$M" --pushed > /dev/null 2>&1 || rc=$?
  [ $rc = 1 ] || break
  n=$((n + 1)); sleep 30
done
[ $rc = 0 ] || { echo "$(now) push did not land (ttp push --result rc=$rc, marker $M)"; $ttp push --result "$M" 2>&1 | tail -5
  $ttp progress report failure --key t1290-landing "task #1290: the push of ${CODE:0:12} did not land: rc=$rc, marker $M" || true; exit 10; }
git fetch -q origin ltx-rt
SHA=$(git log origin/ltx-rt -1 --format=%H -F --grep="$SUBJECT")
[ -n "$SHA" ] || { echo "pushed, but the commit is not found on origin/ltx-rt by its subject"; exit 11; }
echo "$(now) landed $SHA"; echo "$SHA" > $D/landed.sha; U=https://github.com/tenstorrent/tt-metal
HEADTXT="on the landed head"
[ "$SHA" = $CODE ] || { HEADTXT="on this commit before its rebase onto an ltx-rt that moved during the push"
  echo "the landed commit is not $CODE itself: origin/ltx-rt moved during the push"; }
$ttp note "landed: $SHA minimax_h3: $SUBJECT (serving's ErosMax/Mystic weights switch renders again; no switch, no default changed)" || true
$ttp obligation receipt o488 "fix landed on ltx-rt at $(now) 12-03: $U/commit/$SHA. $G" --milestone fix-landed || true
$ttp note --to sulphur "The fix for the KeyError after your ErosMax/Mystic weights switch is on ltx-rt: $U/commit/$SHA. Deploy that commit and change nothing on your side: hotswap.h3_dit_swap as it is in ltx-server 9c22d25fa renders again, its plain assignment pipeline._transformer = tr is enough.
Cause: $U/commit/c947577e109c ($U/pull/66950, on ltx-rt since merge $U/commit/47da4f5379dd) keeps the pipeline's residency table by module object and fills it once at build, so a transformer assigned later had no entry and residency.load raised KeyError at the next render.
Now the assignment fills the table again: the new transformer has its entry with its own file's cache leaf, the old one is in no entry, and a transformer you already placed is not loaded a second time. No new switch or key, no default changed.
Tested on blx04 with your own h3_dit_swap, ErosMax to Mystic and back (job 576) and Mystic to ErosMax and back $HEADTXT (job $JOB): each start-picture clip after a switch is bit-identical to the fresh-load clip of the same model. [Authored by AI]" || true
$ttp progress report result --key t1290-landing "task #1290 landed $SHA on ltx-rt after blx04 job $JOB" || true

cd $P/.. && $P/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1290/rows1290.py fin/v1tm025-back-1 fin/v1tm025-fresh-1 \
  fin/v1t-swapped-1 s4a/v1t-fresh-1 s4a/v1tm025-swapped-1 fin/v1tm025-fresh-1 s4a/v1t-back-1 s4a/v1t-fresh-1 \
  fin/v1tm025-fresh-1 s4a/v1t-fresh-1 > $D/rows-fin.txt.tmp 2>&1 && mv $D/rows-fin.txt.tmp $D/rows-fin.txt || echo "rows: rc $?"
cd $W && git switch -q $TASKB && PO=$($ttp push --own --detach 2>&1) && echo "$PO" && M=$(marker "$PO") && [ -n "$M" ] || { echo "the task branch is not published: left to the model run"; exit 0; }
n=0; rc=1
while [ $n -lt 80 ]; do rc=0; $ttp push --result "$M" > /dev/null 2>&1 || rc=$?; [ $rc = 1 ] || break; n=$((n + 1)); sleep 30; done
echo "$(now) the task branch's push ended rc $rc (marker $M)"; exit 0
