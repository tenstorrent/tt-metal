#!/bin/bash
# t1457: on_pass_cmd of the wait on the push that push.sh started (retry_when: push-probe.sh). Note-only context.
# Landed: posts the landed note and the note to sulphur (each once), writes the done hand-off to $TTP_RESULT, exit 0.
# Exit 3: the push ended without landing, or the head is not on ltx-rt. 4: a note was refused. 6: no $TTP_RESULT.
# Any non-zero exit wakes the task to judge. Safe to run twice (landed.noted, sulphur.noted).
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t1457; S=/home/smarton/fasth3/data/t1457
WT=$P/tt-project/worktrees/t1456-land; TTP=$P/tt-project/harness/bin/ttp
REVIEWED=297e7379abb5fa9e4d31004895664834fcf8151a
[ -n "$TTP_RESULT" ] || { echo "no \$TTP_RESULT: this runs as the wait's on_pass_cmd"; exit 6; }
case "$TTP_RESULT" in $P/tt-project/state/runs/*/*) ;; *) echo "\$TTP_RESULT is outside the project's run folder"; exit 6;; esac
[ -s $S/push.marker ] || { echo "no push was started (no $S/push.marker)"; exit 3; }
$TTP push --result "$(cat $S/push.marker)" --pushed; rc=$?
[ $rc = 0 ] || { echo "the push did not land (ttp push --result --pushed rc $rc). If its log ends with the give-up on the ltx-rt push lock (exit 75): the lock is free now, start it again once with: bash $D/push.sh (a run's step; reset the land worktree to $REVIEWED first if the dead push left its rebased twin there), then hand off waiting on push-probe.sh again. Else read its log and judge."; exit 3; }
# The landed commit: the push record's `sha` (it differs from the reviewed head when ttp push rebased); without a
# readable record, the land worktree's head, if origin/ltx-rt holds it.
m=$(cat $S/push.marker); mf=$m; [ -f "$mf" ] || mf=$P/tt-project/state/pushes/$m.json
sha=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(d['sha'] if d.get('status') == 'pushed' and d.get('target') == 'origin/ltx-rt' else '')" "$mf" 2>/dev/null)
if ! echo "$sha" | grep -qE '^[0-9a-f]{40}$'; then
  sha=$(git -C $WT rev-parse HEAD) || exit 3
  tip=$(git -C $WT rev-parse origin/ltx-rt) || exit 3
  git -C $WT merge-base --is-ancestor $sha $tip || { echo "the land worktree's head $sha is not on origin/ltx-rt ($tip)"; exit 3; }
fi
if [ ! -s $S/landed.noted ]; then
  $TTP note "landed: $sha HyperFlow Flash as a model option of its own on ltx-rt (MiniMaxH3FlashPipeline, adopt and release): https://github.com/tenstorrent/tt-metal/commit/$sha" \
    || { echo "the landed note was refused"; exit 4; }
  echo $sha > $S/landed.noted
fi
if [ ! -s $S/sulphur.noted ]; then
  text=$(sed "s/<SHA>/$sha/g" $D/sulphur-note.txt)
  [ ${#text} -le 4000 ] || { echo "the note to sulphur is over 4,000 characters"; exit 4; }
  $TTP note --to sulphur "$text" > $S/sulphur.out 2>&1 || { echo "the note to sulphur was refused:"; tail -5 $S/sulphur.out; exit 4; }
  echo $sha > $S/sulphur.noted
fi
SHA=$sha REVIEWED=$REVIEWED SOUT=$S/sulphur.out python3 - <<'PY' || exit 6
import json, os
sha, rev = os.environ["SHA"], os.environ["REVIEWED"]
url = "https://github.com/tenstorrent/tt-metal/commit/" + sha
moved = "" if sha == rev else f" (`ttp push` rebased the reviewed head {rev[:12]} onto a newer ltx-rt)"
try:
    sent = open(os.environ["SOUT"]).read().strip().splitlines()[-1][:200]
except Exception:
    sent = ""
summary = (
    f"Re-review of task #1456's Flash land head: pass, and it is on ltx-rt as tenstorrent/tt-metal commit {sha[:12]} "
    f"({url}){moved}. Reviewed: the whole diff of ddc859a8060c (my verdict of 22:40 PST 12-07) and the delta to "
    f"{rev[:12]}, one test-side line that gives the AdaLN table tests' stand-in pipeline the base `_timestep_rows`. "
    "On the exact head: the checks passed (run 5506, 4 commands; H3 host tests 750 passed, 3 skipped), task #1456's "
    "swap job (blx04 job 004) read state check ok, H1 bit-identical to H0 and F2 bit-identical to F1, and the lean "
    "lane passed with 3 notes (unused device time_embedder, dead ref2va branches in the device test, two "
    "overlapping adopt/release tests), all held by the task queued for after the push. Told with the push and in "
    "the note to sulphur: tracking-shot hitch 1.75 / 2.05 / 1.60 (mean 1.80) against the line 1.61 and "
    "served 8-step's 1.38, with no seam, double subject or cut by eye; task #1465's background rows on text "
    "requests (speed defaults on over off: 1.337 at seed 42, over the 1.10 line, 1.039 and 0.893 at seeds 43 "
    "and 44, mean 1.09); latent PCC 0.98867 against 0.99; the "
    "S-against-O picture rows miss; swap W2 checked by state only; the device test case "
    "test_flash_end_to_end[blackhole-4x8-fl2va-6fwd-10s] was cut three times (blx04 jobs 777, 992, 997) while "
    "compiling and warming cold, with no failure line, and cannot finish cold inside one 600 s job; the land head "
    "carries one test-side commit made after my diff verdict. The landed note and the note to sulphur are sent"
    + (f" ({sent})" if sent else "") + ". I submitted no device job and propose no follow-up."
)
out = {
    "status": "done", "outcome": "landed", "summary": summary,
    "artifacts": [url, "/home/smarton/fasth3/tt-metal/tt-project/t1457/NOTES.md",
                  "/home/smarton/fasth3/tt-metal/tt-project/t1457/ponytail-297e7379abb5.json",
                  "/home/smarton/fasth3/data/t1456/postw/pairs.json"],
    "metrics": {"landed_commit": sha, "reviewed_head": rev, "added_lines": 880, "lean_lane": "pass, 3 notes",
                "checks_run": 5506, "swap_job": "blx04 004"},
    "followups": [],
}
path = os.environ["TTP_RESULT"]
tmp = path + ".tmp"
json.dump(out, open(tmp, "w"), indent=1)
os.replace(tmp, path)
print("done hand-off written:", path)
PY
