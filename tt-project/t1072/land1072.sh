#!/bin/bash
# t1072: land the code commit on ltx-rt once the 10 s device job shows the spec's landing gate (step 6): the control
# unchanged (4 steady clips, forwards ddds, latents equal blx04 job 788's on every clip) and the low-res arms warm
# (every arm that ran: 4 steady clips, no trace capture, no program cache miss, the forwards it should have; the two
# plain arms lr1 and lr2 must have run). It fails closed: anything else leaves the landing to the next model run.
#   land1072.sh <worktree> <code commit> [gate]        (gate: print the gate's verdict on the clips on disk and exit)
#   launched with: ttp detach --idle-ok "waits on the blx04 broker" land1072 -- bash land1072.sh <worktree> <commit>
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); W=${1:?worktree}; CODE=${2:?code commit}; MODE=${3:-land}
OUT=${T1072_OUT:-/home/smarton/fasth3/data/t1072/out/a94dc9484370}
SUBJECT="a start or last frame job that asks for low-res first forwards gets them"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
count() { local c; c=$(grep -cs '^l10\.[0-9]* job=' $D/chain1072.results); echo ${c:-0}; }
gate() {
  local j rc; j=$(mktemp) || return 2
  if [ -n "$T1072_JSON" ]; then cat "$T1072_JSON" > $j; else python3 -I $D/table1072.py json $OUT l10 > $j; fi
  rc=0; python3 -I - $j <<'EOF' || rc=$?
import json, sys

try:
    rows = {r["arm"]: r for r in json.load(open(sys.argv[1]))["arms"]}
except Exception as e:
    print(f"gate not met: no table ({e})")
    sys.exit(2)
want = {"ctl": "ddds", "lr1": "Lddd", "lr1c": "Ldds", "lr2": "LLdd", "lr2c": "LLds"}
bad, ok = [], []
for a, kinds in want.items():
    r = rows.get(f"fl4-{a}-10s")
    if r is None:
        if a in ("ctl", "lr1", "lr2"):
            bad.append(f"{a}: no clip")
        continue
    why = []
    if r["clips"] != 4 or r["steady_clips"] != 4:
        why.append(f"{r['steady_clips']} steady of {r['clips']} clips, 4 wanted")
    if r["trace_captures"] or r["cache_misses"]:
        why.append(f"{r['trace_captures']} trace captures, {r['cache_misses']} cache misses")
    if r["forward_kinds"] != [kinds]:
        why.append(f"forwards {r['forward_kinds']}, {kinds} wanted")
    if a == "ctl" and r.get("control_same_as_job788") != "4 of 4":
        why.append(f"latents equal job 788's on {r.get('control_same_as_job788')}")
    if why:
        bad.append(f"{a}: " + ", ".join(why))
    else:
        ok.append(f"{a} {kinds} {r['clip_s']:.2f} s")
if bad:
    print("gate not met: " + "; ".join(bad))
    sys.exit(1)
print("control unchanged (latents equal job 788's on 4 of 4 clips), every arm warm with 0 trace captures and 0 cache misses: " + ", ".join(ok))
EOF
  rm -f $j; return $rc
}
if [ "$MODE" = gate ]; then gate; exit $?; fi

seen=0
while :; do
  lines=$(count)
  if [ "$lines" -gt "$seen" ]; then
    seen=$lines
    if G=$(gate 2>&1); then break; fi
    echo "$(now) after l10 line $seen: $G"
    if grep -qs '^l10\.[0-9]* job=.* exit=0 ' $D/chain1072.results; then echo "the l10 job ended clean and the gate is not met: no landing here"; exit 5; fi
  fi
  if [ -e $D/chain1072.done ] && [ "$(count)" = "$seen" ]; then
    echo "$(now) chain ended, gate not met: no landing here"; exit 3; fi
  sleep 30
done
JOB=$(grep '^l10\.[0-9]* job=' $D/chain1072.results | tail -1 | sed 's/.* job=\([0-9]*\) .*/\1/')
echo "$(now) gate met after blx04 job $JOB: $G"

cd "$W" || exit 6
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "worktree not clean: no landing here"; exit 6; }
git merge-base --is-ancestor "$CODE" HEAD || { echo "$CODE is not in the worktree's head: no landing here"; exit 6; }
git fetch -q origin ltx-rt || { echo "fetch failed: no landing here"; exit 7; }
[ "$(git rev-parse origin/ltx-rt)" = "$(git rev-parse "$CODE~1")" ] || { echo "origin/ltx-rt moved to $(git rev-parse --short=12 origin/ltx-rt): rebase and checks are left to the model run"; exit 7; }
added=$(git diff --numstat origin/ltx-rt..."$CODE" | awk '{ s += $1 } END { print s + 0 }')
[ "$added" -le 400 ] || { echo "$added added lines, over 400: no landing here"; exit 8; }
P=$(ttp push --detach 2>&1); echo "$P"
M=$(echo "$P" | grep -o '/[^ ]*state/pushes/[^ ]*\.json' | head -1)
[ -n "$M" ] || { echo "no push marker: no landing here"; exit 9; }
n=0; rc=1
while [ $n -lt 120 ]; do
  rc=0; ttp push --result "$M" --pushed > /dev/null 2>&1 || rc=$?
  [ $rc = 1 ] || break
  n=$((n + 1)); sleep 30
done
[ $rc = 0 ] || { echo "$(now) push did not land (ttp push --result rc=$rc, marker $M)"; ttp progress report failure --key t1072-landing "push of $CODE did not land: rc=$rc, marker $M" || true; exit 10; }
git fetch -q origin ltx-rt
SHA=$(git log origin/ltx-rt -1 --format=%H --grep="$SUBJECT")
[ -n "$SHA" ] || { echo "pushed, but the commit is not found on origin/ltx-rt by its subject"; exit 11; }
echo "$(now) landed $SHA"
ttp note "landed: $SHA minimax_h3: $SUBJECT (opt-in per request, no default)" || true
ttp note "result: t1072 landed on ltx-rt at $(now): https://github.com/tenstorrent/tt-metal/commit/$SHA. An H3 request with a start frame, or a start and a last frame, that carries MINIMAX_H3_LOWRES_STEPS=1 or 2 with MINIMAX_H3_LOWRES_SCALE=2/3 in its request env runs its first forwards at 896x512 (for a 1344x768 clip); H3_SOL_COUNT_LOWRES=1 beside them counts those forwards as Sol steps. With the pair unset nothing changes, reference jobs stay refused, and no default sets it. Not for users yet: the quality verdict by the rule written first and the user's own look are open. Evidence from blx04 job $JOB (10 s clips): $G." || true
ttp obligation progress o350 "t1072: the per-request low-res switch for start and start + last-frame clips is on ltx-rt at $SHA ($(now)); gate from blx04 job $JOB: $G" || true
ttp progress report result --key t1072-landing "landed $SHA on ltx-rt after blx04 job $JOB" || true
echo "$SHA" > $D/landed.sha
