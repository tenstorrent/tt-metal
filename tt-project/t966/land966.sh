#!/bin/bash
# t966: land the task worktree's head on ltx-rt and post its notes the minute it is there (from t960/land960.sh;
# the Update of 04:20 PST 11-28: this task lands its fix itself, re-review 967 reviews the landed commit).
#   land966.sh "<job ids text, e.g. blx04 job 070>"
# Run detached from a task run whose run dir holds ponytail.json of the exact head, after the device job ended:
#   ttp detach land966 --idle-ok "waits on the push queue and its checks" -- bash tt-project/t966/land966.sh "blx04 job <id>"
# It lands only when read966.py says `verdict: land` and the files the branch changes are the ones the device job
# ran (the tree snapshot's commit). Safe to run twice: each note step that worked leaves $L/sent.<step>.
# Exit 0: landed and notes posted. 3: not ready (says why; nothing pushed). 4: the push ended without landing (its
# output is in this job's log). 8: landed, a note step failed (do the FAILED steps by hand).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t966; T=$P/harness/bin/ttp; D=$P/t966
R=/home/smarton/fasth3/data/t966; L=$R/land
JOBS=${1:?job ids text}
mkdir -p $L; cd $W || exit 3
no() { echo "[land966] not ready: $*"; exit 3; }
head=$(git rev-parse HEAD)
if [ ! -e $L/landed.sha ]; then
  [ -z "$(git status --porcelain)" ] || no "the worktree is not clean"
  python3 -I -c "import json, sys
d = json.load(open(sys.argv[1])); sys.exit(0 if d.get('verdict') == 'pass' and d.get('head') == sys.argv[2] else 1)" \
    "${TTP_RUN_DIR:?}/ponytail.json" $head || no "$TTP_RUN_DIR/ponytail.json is not a pass for $head"
  tested=$(cat $R/tree-*/COMMIT | tail -1)
  files=$(git diff --name-only origin/ltx-rt...HEAD)
  [ -n "$files" ] || no "the branch changes nothing against origin/ltx-rt"
  git diff --quiet $tested $head -- $files || no "the head's files differ from the device-tested commit $tested"
  git fetch -q origin ltx-rt
  git diff --quiet HEAD...origin/ltx-rt -- $files || no "a landing on ltx-rt since the branch's base edits its files"
  python3 -I $D/read966.py > $L/read966.out 2>&1 || { cat $L/read966.out; no "the reader's verdict"; }
  cat $L/read966.out
  out=$($T push --detach 2>&1); rc=$?; echo "$out"
  case $out in *--land*) [ $rc = 0 ] || { out=$($T push --detach --land 2>&1); rc=$?; echo "$out"; } ;; esac
  marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
  [ -n "$marker" ] || { echo "[land966] no push marker (rc=$rc)"; exit 4; }
  echo "$marker" > $L/marker
  while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
  [ $r = 0 ] || { echo "[land966] the push ended without landing (rc=$r)"; $T push --result "$marker" 2>&1 | tail -30; exit 4; }
  git fetch -q origin ltx-rt
  subj=$(git log -1 --format=%s $head)
  sha=$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1])).get('sha') or '')" "$marker" 2>/dev/null)
  { [ -n "$sha" ] && git merge-base --is-ancestor "$sha" origin/ltx-rt 2>/dev/null; } ||
    sha=$(git log origin/ltx-rt -30 --format='%H %s' | grep -F "$subj" | head -1 | cut -d' ' -f1)
  [ -n "$sha" ] || { echo "[land966] pushed, but no commit with the head's subject on origin/ltx-rt"; exit 4; }
  TZ=America/Los_Angeles date '+%H:%M PST' > $L/landed.when
  echo "$sha" > $L/landed.sha
fi
sha=$(cat $L/landed.sha); s=${sha:0:12}; now=$(cat $L/landed.when)
num() { sed -n "s/^$1: set-up \([0-9.]*\) -> \([0-9.]*\) s (saves \(-\{0,1\}[0-9.]*\) s)\$/\\$2/p" $L/read966.out | head -1; }
o6=$(num 158 1); n6=$(num 158 2); o10=$(num 243 1); n10=$(num 243 2); saved=$(num 243 3)
text="On ltx-rt since $now: $s. It cuts the set-up of a reference (ref2va) request before its first forward: the token refiner's attention gets the prompt padding cut into 64 fixed windows instead of one. On by default, no switch, nothing to set. Measured on this change on blx04 ($JOBS; 10Eros-Max, 4 forwards, 1344x768): set-up $o6 -> $n6 s at 6 s and $o10 -> $n10 s at 10 s; video and audio are byte-identical with and without it. Warm-up: the refiner builds no program for a new prompt length. A ref2va request whose packed-sequence bucket your warm-up did not cover still builds programs in the denoiser's first forward, as before. [Authored by AI]"
ev="$s on origin/ltx-rt at $now 11-28: ref2va set-up $o6 -> $n6 s at 6 s, $o10 -> $n10 s at 10 s, outputs identical ($JOBS)"
bad=0
once() {
  local n=$1; shift
  [ -e $L/sent.$n ] && return 0
  if "$@"; then : > $L/sent.$n; else echo "[land966] step $n FAILED"; bad=1; fi
}
receipt() { $T obligation receipt o176 "$ev" || $T obligation --task 966 receipt o176 "$ev"; }
once note $T note "landed: $s ref2va set-up fix"
once sulphur $T note --reply 5c02ed0a36330795 "$text"
once gap $P/harness/bin/fasth3-gap-row ref2va-setup "$saved" "$sha" 966
once o176 receipt
[ $bad = 0 ] || { echo "[land966] $sha is on ltx-rt ($now); do the FAILED steps by hand"; exit 8; }
echo "[land966] landed $sha at $now; set-up $o6 -> $n6 s (6 s), $o10 -> $n10 s (10 s); saved $saved s per 10 s clip"
