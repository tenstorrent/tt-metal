#!/bin/bash
# finish1530.sh: the on_pass_cmd of task 1530's wait on its blx04 device job (chain c6, label cuts6).
# Reads the device verdict and the checks of the exact head. All equal: saves the evidence here, cleans up
# (blx04 machine change 8235) and writes the final hand-off to $TTP_RESULT. Anything else: one line, exit 3,
# nothing removed, so the task wakes and a worker judges.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; P=$ROOT/tt-project; R=$P/state/runs/5769; D=/home/smarton/fasth3/data/t1489
HEAD=daba1be9758bac4c9dbc739ed0f7f5e4ac4f06f8; BASE=48f9f6a47a132eb8f95c11758282dfad0ab946db
WANT=a995df8917310813ace676948fbdec45285e58ed2f5561995da253b93018698b
T=$P/t1530; O=$D/out/cuts6; E=$O/e2e.json; TTP=$P/harness/bin/ttp
die() { echo "finish1530: $*"; exit 3; }
: "${TTP_RESULT:?finish1530 runs as an on_pass_cmd}"

# 1. The verdicts, read before anything is removed.
[ "$(cat $R/chain1530b.rc 2>/dev/null)" = 0 ] || die "chain rc is '$(cat $R/chain1530b.rc 2>&1)': $(tail -3 $R/chain1530b.log 2>&1 | tr '\n' ' ' | cut -c1-600)"
[ "$(cat $R/checks.rc 2>/dev/null)" = 0 ] || die "checks rc is '$(cat $R/checks.rc 2>&1)'"
[ -e $E ] || die "no verdict file $E"
[ "$(git -C $P/worktrees/t1530 rev-parse HEAD)" = $HEAD ] || die "the worktree's head is no longer $HEAD"
SUMMARY=$(python3 - $E $R/checks.json $HEAD $WANT 2>&1 <<'EOF'
import json, sys
e, c = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
head, want = sys.argv[3], sys.argv[4]
bad = [k for k, ok in (("verdict", e.get("verdict") == "passed"), ("pytest_rc", e.get("pytest_rc") == 0),
                       ("tree", e.get("tree") == head), ("clip_sha256", e.get("clip_sha256") == want),
                       ("checks", c.get("passed") is True and c.get("head") == head)) if not ok]
if bad:
    sys.exit("differs in %s: verdict=%s tree=%s clip_sha256=%s summary=%s checks=%s on %s" % (
        ",".join(bad), e.get("verdict"), e.get("tree"), e.get("clip_sha256"), e.get("summary"), c.get("passed"), c.get("head")))
print(e["summary"].strip("= "))
EOF
) || die "$SUMMARY"
CLIP=$O/home/h3_flash_artifacts/fl2va_flash_1344x768_10s_6fwd.mp4
GOT=$(sha256sum $CLIP 2>/dev/null | cut -d' ' -f1); [ "$GOT" = $WANT ] || die "the clip file hashes to '$GOT', not $WANT"
TIP=$(timeout 30 git -C $ROOT ls-remote origin refs/heads/ltx-rt 2>/dev/null | cut -f1)
[ -z "$TIP" ] || [ "$TIP" = $BASE ] || die "origin/ltx-rt moved to $TIP: the head needs a rebase before its review (nothing removed)"
# No other broker job may still use the data folder.
Q=$(/usr/local/bin/tt-device-mcp status 2>/dev/null | sed '/^RECENT/,$d' | grep -c 't1489/run1489' || true)
[ "$Q" = 0 ] || die "$Q broker job(s) of run1489.sh still queued or running (nothing removed)"
JOB=$(python3 -c "import json,sys; e=json.load(open(sys.argv[1])); print(e.get('job'), e.get('job_seconds'))" $E)

# 2. Evidence that outlives the data folder.
cp $E $T/cuts6-e2e.json && tail -n 120 $O/run.last.log > $T/cuts6-run.last.log || die "could not save the evidence"
SIZE=$(timeout 60 du -xsh $D 2>/dev/null | cut -f1)

# 3. Clean-up: the undo of blx04 machine change 8235.
for w in wt-cuts wt-notes; do
  [ ! -e $D/$w ] || git -C $ROOT worktree remove --force $D/$w || die "could not remove worktree $D/$w"
done
rm -rf /home/smarton/fasth3/data/t1489
[ ! -e $D ] || die "$D is still there"
$TTP machines change close 8235 >/dev/null 2>&1 || die "machine change 8235 did not close (its undo is done)"

# 4. Notes, their commit and the hand-off.
NOW=$(TZ=America/Toronto date +'%H:%M EST')
cat >> $T/NOTES.md <<EOF

## Finished model-free ($NOW, finish1530.sh)
- Device job on daba1be9758b: blx04 job ${JOB% *}, \`$SUMMARY\`, job ${JOB#* } s, clip sha256 $WANT = the base's
  (\`cuts6-e2e.json\`, \`cuts6-run.last.log\` here). Checks passed on the same head (\`runs/5769/checks.json\`).
- Clean-up done: worktrees wt-cuts and wt-notes removed (branches ttp/t1489-cuts and ttp/t1489-notes kept in git),
  /home/smarton/fasth3/data/t1489 removed (${SIZE:-size not read}), blx04 machine change 8235 closed.
- Left: the review lands daba1be9758b; then the note \`landed: <hash> ... on origin/ltx-rt\`.
EOF
$P/harness/bin/tp-commit "tt-project: t1530 device verdict of the rebased head, clean-up done" \
  tt-project/t1530/NOTES.md tt-project/t1530/cuts6-e2e.json tt-project/t1530/cuts6-run.last.log >/dev/null 2>&1 \
  || die "tp-commit failed (clean-up is done)"
$TTP note "device: Flash clip on the rebased cuts head daba1be9758b passed on blx04 (job ${JOB% *}, $SUMMARY), clip sha256 equal to the base's; clean-up done (data folder t1489, worktrees wt-cuts and wt-notes, machine change 8235); the head goes to its review to land" >/dev/null 2>&1 || true

python3 - "$TTP_RESULT" "$SUMMARY" "$JOB" "${SIZE:-size not read}" "$NOW" "${TIP:-not re-read}" <<'EOF'
import json, sys
out, summary, job, size, now, tip = sys.argv[1:7]
job_id, job_s = job.split()
head, base = "daba1be9758bac4c9dbc739ed0f7f5e4ac4f06f8", "48f9f6a47a132eb8f95c11758282dfad0ab946db"
sha = "a995df8917310813ace676948fbdec45285e58ed2f5561995da253b93018698b"
url = "https://github.com/tenstorrent/tt-metal/commit/"
concl = ("The cuts are not on origin/ltx-rt yet: head daba1be9758b (one commit on tip 48f9f6a47a13) is proven and waits "
         "for its review to land it; the Flash clip is byte-equal before and after (sha256 a995df89...698b on the base "
         "and on the exact head).")
json.dump({
 "status": "done",
 "summary": (
  "The Flash after-landing cuts are one commit, [daba1be9758b](%s%s), on origin/ltx-rt's tip [48f9f6a47a13](%s%s), ready for the "
  "review to land (not on origin/ltx-rt yet; `ttp push --land` takes only a reviewed head). origin/ltx-rt moved after the "
  "first device proof (head b633b2b7b0ec on 2ce6e4fc4156: blx04 job 190, 1 passed in 137.16s, clip equal), so the commit was "
  "rebased (one test-file conflict, ltx-rt's lines kept) and proven again on the exact head: 56 CPU tests passed (the 55 plus "
  "ltx-rt's new one), ttp slop clean, ponytail pass, ttp checks passed, and blx04 job %s passed with `%s` (job %s s). "
  "Clip sha256 on the exact head: %s; the base's: %s (equal). Clean-up at %s: worktrees wt-cuts and wt-notes and "
  "/home/smarton/fasth3/data/t1489 (%s) removed, blx04 machine change 8235 closed; the verdict files are kept in "
  "tt-project/t1530/. The note `landed: <hash> ... on origin/ltx-rt` is owed once the review has landed it. " % (
   url, head, url, base, job_id, summary, job_s, sha, sha, now, size)) + "conclusion: " + concl,
 "conclusion": concl,
 "outcome": "kept",
 "artifacts": ["/home/smarton/fasth3/tt-metal/tt-project/t1530/NOTES.md",
               "/home/smarton/fasth3/tt-metal/tt-project/t1530/cuts6-e2e.json",
               "/home/smarton/fasth3/tt-metal/tt-project/t1530/cuts5-e2e.json",
               "/home/smarton/fasth3/tt-metal/tt-project/state/runs/5769/checks.json",
               "/home/smarton/fasth3/tt-metal/tt-project/state/runs/5769/ponytail.json",
               "/home/smarton/fasth3/tt-metal/tt-project/state/runs/5769/cpucuts6.log"],
 "metrics": {"head": head, "base": base, "cpu_tests": "56 passed", "blx04_job": int(job_id), "device_pytest": summary,
             "device_job_s": int(job_s), "clip_sha256_head": sha, "clip_sha256_base": sha,
             "first_proof": "b633b2b7b0ec on 2ce6e4fc4156: job 190, 1 passed, 4 warnings in 137.16s, same sha256",
             "ltx_rt_tip_at_finish": tip},
 "cells": {
  "rebase": "done: daba1be9758b, the cuts commit alone on origin/ltx-rt 48f9f6a47a13 (6 files, +73/-75)",
  "cpu": "done: 56 passed on the exact head (runs/5769/cpucuts6.log): the 55 plus ltx-rt's new keyframes test",
  "device": "done: blx04 job %s on the exact head, %s, clip sha256 %s = the base's (tt-project/t1530/cuts6-e2e.json)" % (job_id, summary, sha),
  "checks": "done: ttp checks --target origin/ltx-rt passed on daba1be9758b (runs/5769/checks.json); ttp slop clean; ponytail pass (runs/5769/ponytail.json)",
  "cleanup": "done: wt-cuts, wt-notes and /home/smarton/fasth3/data/t1489 removed, machine change 8235 closed"},
 "cells_unrunnable": {"landed": "this run cannot land it: `ttp push --land` takes only a head with a passed review of the exact commit, so the review of daba1be9758b lands it"},
 "self_check": (
  "Step 1: fetched, the cuts commit alone on the tip, conflict resolved keeping ltx-rt's lines the cuts do not own, CPU tests "
  "rerun by file at nice 19 through fasth3-cpu (56 passed). Step 2: users-first exited 0 before the submit, one preemptable "
  "600 s job through blx04's broker with task 1489's chain script as it is, verdict passed with the summary line, tree and "
  "clip sha256 checked by finish1530.sh and the clip re-hashed before the folder was removed; no base job was needed. "
  "Step 3: slop, checks and ponytail on the exact head; the landing and its `landed:` note are the review's step and are "
  "not done. Step 4: done after the proof; the clip files are gone, the verdict files and the log tail are kept. No speed "
  "was measured beyond the job's own run time. No raw git push. tp-commit --check listed none of mine."),
 "context_gaps": ["Whether the clean-up was meant before or after the landing: done before it, with the verdict files kept, because this task ends at its hand-off to the review."],
}, open(out, "w"), indent=1)
EOF
[ -s "$TTP_RESULT" ] || die "the hand-off was not written"
echo "finish1530: done hand-off written ($SUMMARY)"
