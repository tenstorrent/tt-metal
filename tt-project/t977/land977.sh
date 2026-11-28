#!/bin/bash
# t977: once the device job on the exact head (chain977b) has ended and passes judge977.py, land the task
# worktree's head on ltx-rt and post its notes the minute it is there (from t966/land966.sh; user msg #1423).
# Run detached from a task run whose run dir holds ponytail.json of the exact head:
#   ttp detach land977 --idle-ok "waits on the blx04 broker, then the push queue and its checks" -- bash tt-project/t977/land977.sh
#   land977.sh [<sha on origin/ltx-rt>]
# A commit that is already on origin/ltx-rt is not pushed again, only its notes are posted: the one named, or the one
# with the head's subject and patch (a review's own `ttp push`, #977's `--land` was refused: it needs a passed review).
# Safe to run twice: a landed commit is kept in $L/landed.sha and each note step that worked leaves $L/sent.<step>.
# T977_DRY=1 prints the note steps instead of running them; T977_LAND and T977_HEAD: another state folder and head (tests).
# Exit 0: landed and notes posted. 3: not ready (says why; nothing pushed). 4: the push ended without landing (its
# output is in this job's log). 5: the device job is still not over after 60 min. 8: landed, a note step failed (do
# the FAILED steps by hand).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t977; T=$P/harness/bin/ttp; D=$W/tt-project/t977
R=/home/smarton/fasth3/data/t977; L=${T977_LAND:-$R/land}; N=chain977b
mkdir -p $L; cd $W || exit 3
no() { echo "[land977] not ready: $*"; exit 3; }
head=${T977_HEAD:-$(git rev-parse HEAD)}
subj=$(git log -1 --format=%s $head)
patch() { git show $1 | git patch-id --stable | cut -d' ' -f1; }
stamp() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d' > $L/landed.when; echo "$1" > $L/landed.sha; }
if [ ! -e $L/landed.sha ] && git fetch -q origin ltx-rt; then
  if [ -n "$1" ]; then
    c=$(git rev-parse --verify -q "$1^{commit}") && git merge-base --is-ancestor $c origin/ltx-rt || no "$1 is not on origin/ltx-rt"
    stamp $c
  else
    for c in $(git log origin/ltx-rt -60 --format=%H -F --grep="$subj"); do
      [ "$(patch $c)" = "$(patch $head)" ] && { stamp $c; break; }
    done
  fi
fi
if [ ! -e $L/landed.sha ]; then
  n=0; until [ -s $D/$N.done ]; do n=$((n + 1)); [ $n -le 180 ] || { echo "[land977] $N not over after 60 min"; exit 5; }; sleep 20; done
  cat $D/$N.results
  [ "$(cat $D/$N.done)" = 0 ] || no "$N ended rc=$(cat $D/$N.done)"
  [ -z "$(git status --porcelain --untracked-files=no)" ] || no "the worktree has uncommitted changes"
  python3 -I -c "import json, sys
d = json.load(open(sys.argv[1])); sys.exit(0 if d.get('verdict') == 'pass' and d.get('head') == sys.argv[2] else 1)" \
    "${TTP_RUN_DIR:?}/ponytail.json" $head || no "$TTP_RUN_DIR/ponytail.json is not a pass for $head"
  grep -q "run977.sh cell ${head:0:12}\$" $D/spec-cell.txt || no "the device job did not run $head"
  [ "$(cat $R/tree-${head:0:12}/COMMIT)" = "$head" ] || no "the tree snapshot is not $head"
  [ -e $R/out/cell/done ] || no "the device job's plan did not finish (no done marker)"
  python3 -I $D/judge977.py > $L/judge.out 2>&1 || { cat $L/judge.out; no "the judge's checks"; }
  cat $L/judge.out
  files=$(git diff --name-only HEAD~1 HEAD)
  git fetch -q origin ltx-rt || no "git fetch failed"
  git merge-base --is-ancestor HEAD~1 origin/ltx-rt || no "the head's base is not on origin/ltx-rt"
  # NOTES' carry rule: a landing since the base that edits one of this change's files needs a rebase and a new
  # device job; one that edits other files does not
  git diff --quiet HEAD~1 origin/ltx-rt -- $files || no "a landing on ltx-rt since the branch's base edits its files"
  out=$($T push --detach 2>&1); rc=$?; echo "$out"
  case $out in *--land*) [ $rc = 0 ] || { out=$($T push --detach --land 2>&1); rc=$?; echo "$out"; } ;; esac
  marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
  [ -n "$marker" ] || { echo "[land977] no push marker (rc=$rc)"; exit 4; }
  echo "$marker" > $L/marker
  while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
  [ $r = 0 ] || { echo "[land977] the push ended without landing (rc=$r)"; $T push --result "$marker" 2>&1 | tail -30; exit 4; }
  git fetch -q origin ltx-rt
  sha=$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1])).get('sha') or '')" "$marker" 2>/dev/null)
  { [ -n "$sha" ] && git merge-base --is-ancestor "$sha" origin/ltx-rt 2>/dev/null; } ||
    sha=$(git log origin/ltx-rt -30 --format='%H %s' | grep -F "$subj" | head -1 | cut -d' ' -f1)
  [ -n "$sha" ] || { echo "[land977] pushed, but no commit with the head's subject on origin/ltx-rt"; exit 4; }
  stamp $sha
fi
sha=$(cat $L/landed.sha); s=${sha:0:12}; now=$(cat $L/landed.when)
# the served clip times of the device job, e.g. "12.92 and 12.79"
walls() { python3 -I -c "import json, sys
w = [json.loads(l) for l in open(sys.argv[1])]
w = ['%.2f' % r['wall_s'] for r in w if r.get('phase') == 'seq' and r.get('kind') == sys.argv[2] and str(r.get('frames')) == sys.argv[3] and 'wall_s' in r]
print(' and '.join(w))" $R/out/cell/results.jsonl $1 $2; }
job=$(python3 -I -c "import json, sys; print([json.loads(l) for l in open(sys.argv[1])][-1].get('job', '?'))" $R/out/cell/results.jsonl)
t10=$(walls text 243); i10=$(walls image 243); t6=$(walls text 158)
# the device job ran the task's head: say so when the landed commit is not that patch (a review's fix on top)
proof="this commit's code"; [ "$(patch $sha)" = "$(patch $head)" ] || proof="${head:0:12}, this change before the review's edits"
text="Please deploy ltx-rt $s (on the branch at $now) and tell us if your worker sets H3_SOL_TAU or H3_SOL_POOLED: either one turns this off. With H3_SOL_ATTN, H3_SOL_TAU and H3_SOL_POOLED all unset, a 10Eros-Max (v1t, v1tm) text job over 6 s up to 10 s now runs Sol at tau 1.97 with the pooled term off: about 9% of attention kept against the preset's 20%. Image and reference jobs, clips of 6 s and shorter and clips over 10 s run as before. Off switches: H3_SOL_ATTN=1 runs the plain preset (tau 1.13) at every length, H3_SOL_ATTN=0 runs dense. Device check on $proof (blx04 job $job; v1t, 1344x768, 8 forwards, one process, a text and an image warm gen at 10 s and a text one at 6 s, then each served twice): text 10 s $t10 s (the preset: 13.43 s in job 077; the first of the two wrote the 8-forward step table, 0.39 s, because our warm gens ran 4 forwards), image 10 s $i10 s, text 6 s $t6 s; sparse step 1.13 s against the preset's 1.29 s; the served requests built 0 programs and captured 0 traces, free L1 stayed flat from the last warm gen on and free DRAM from that table write on. Quality on 5 seeds against dense (#946's clips): VBench subject, background, imaging and motion smoothness all within dense's seed-to-seed spread; audio after export 1.4 LU under dense (the preset: 1.5). Warm-up: the pipeline's own warmup() runs one more forward per rung, to build both variants. With your own warm gens, keep warming every shape you serve with a gen of its own, as today: a 7-10 s text shape that no warm gen covered builds its tau 1.97 programs on its first request. Not measured: Mystic (v1tm) gets the cell too, but the timing and quality runs were on v1t; denoise tracing (quad only) is covered by host tests, not by a device run. [Authored by AI]"
ev="$s on origin/ltx-rt at $now: 10Eros-Max text over 6 s up to 10 s runs Sol tau 1.97, pooled term off, by default; text 10 s $t10 s (blx04 job $job); VBench 4 of 4 within dense's spread on 5 seeds; note to sulphur sent"
bad=0
once() {
  local n=$1; shift
  [ -e $L/sent.$n ] && return 0
  [ -z "$T977_DRY" ] || { printf '[dry] %s:' $n; printf ' %q' "$@"; echo; return 0; }
  if "$@"; then : > $L/sent.$n; else echo "[land977] step $n FAILED"; bad=1; fi
}
once note $T note "landed: $s 10Eros-Max text jobs over 6 s up to 10 s run Sol at tau 1.97 with the pooled term off by default; off: H3_SOL_TAU or H3_SOL_POOLED set, H3_SOL_ATTN=1 = plain preset, H3_SOL_ATTN=0 = dense (blx04 job $job: text 10 s $t10 s)"
once sulphur $T note --to sulphur "$text"
once gap $P/harness/bin/fasth3-gap-row 10pct-kept 0.55 "$sha" 977
once o93 $T obligation progress o93 "$ev"
[ $bad = 0 ] || { echo "[land977] $sha is on ltx-rt ($now); do the FAILED steps by hand"; exit 8; }
echo "[land977] landed $sha at $now; job $job: text 10 s $t10 s, image 10 s $i10 s, text 6 s $t6 s"
