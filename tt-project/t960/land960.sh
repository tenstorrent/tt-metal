#!/bin/bash
# t960: land the task worktree's head on ltx-rt and post its notes the minute it is there (user msg #1423).
#   land960.sh <mystic|default10> <job ids text> [<file with the 12-shape numbers for sulphur>]
# Run detached from a task run (it needs that run's ponytail.json of the exact head):
#   ttp detach land960-<which> --idle-ok "waits on the push queue and its checks" -- bash tt-project/t960/land960.sh ...
# Exit 0: landed and notes posted; 4: the push ended without landing (its output is in this job's log).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t960; T=$P/harness/bin/ttp; D=$P/t960
WHICH=${1:?which}; JOBS=${2:?job ids}; NUM=${3:-}
case $WHICH in
  mystic) SUBJ='the 10Eros-Max Sol preset covers the Mystic file'; REPLY=1a566cbbf48a9464 ;;
  default10) SUBJ='the 10Eros-Max Sol default covers clips up to 10 s'; REPLY=6033d41d5d68cef7 ;;
  *) echo "which?"; exit 2 ;;
esac
cd $W || exit 3
marker=
if [ -z "${NOPUSH:-}" ]; then   # NOPUSH=1: finish960.sh pushed both commits at once; only find the commit and post
git log -1 --format=%s | grep -qF "$SUBJ" || { echo "the head is not the $WHICH commit: $(git log -1 --format='%h %s')"; exit 3; }
out=$($T push --detach 2>&1); rc=$?; echo "$out"
marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
[ -n "$marker" ] || { echo "no push marker (rc=$rc)"; exit 4; }
echo "$marker" > $D/land960-$WHICH.marker
while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || { echo "the push ended without landing (rc=$r)"; exit 4; }
fi
git fetch -q origin ltx-rt
sha=$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1])).get('sha') or '')" "$marker" 2>/dev/null)
{ [ -n "$sha" ] && git merge-base --is-ancestor "$sha" origin/ltx-rt 2>/dev/null; } ||
  sha=$(git log origin/ltx-rt -30 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -d' ' -f1)
[ -n "$sha" ] || { echo "pushed, but no commit with this subject on origin/ltx-rt"; exit 4; }
s=${sha:0:12}; echo "$sha" > $D/land960-$WHICH.sha
now=$(TZ=America/Los_Angeles date '+%H:%M PST')
if [ $WHICH = mystic ]; then
  $T note "landed: $s Mystic (v1tm) gets the 10Eros-Max Sol preset (tau 1.13, 3 dense steps, sinks); a ref2va pipeline runs Sol only with H3_SOL_ATTN=1 ($JOBS)"
  $T note --reply $REPLY "On ltx-rt since $now: $s. It gives the Mystic file (v1tm) the 10Eros-Max Sol preset: tau 1.13, 3 dense steps, sinks. On a text/image (t2va) pipeline Sol is on by default for it, as for v1t. On a ref2va pipeline, which is what one worker serving text, image and reference jobs is, Sol runs only when you set H3_SOL_ATTN=1; it then covers every length, 15 s too, at 4 and 8 steps. Off switch: H3_SOL_ATTN=0. Device check: blx04 $JOBS, the 12 shapes in one process. The numbers follow with the 10 s default's commit. [Authored by AI]"
else
  $T note "landed: $s the 10Eros-Max Sol default covers clips up to 10 s on a t2va pipeline; over 10 s dense; off switch H3_SOL_ATTN=0 ($JOBS)"
  $T note --reply $REPLY "On ltx-rt since $now: $s. With no switch set, a t2va pipeline of v1t or v1tm now runs Sol (tau 1.13, 3 dense steps) on clips up to 10 s; longer clips run dense. H3_SOL_ATTN=1 runs it at every length (the one way a ref2va pipeline gets it), H3_SOL_ATTN=0 turns it off. $([ -n "$NUM" ] && cat "$NUM") [Authored by AI]"
fi
$T obligation progress o180 "$WHICH commit $s on ltx-rt at $now; device check $JOBS; note to sulphur sent (reply to $REPLY)"
$T obligation progress o188 "$WHICH commit $s posted the minute it landed ($now)"
echo "landed $WHICH $sha at $now"
