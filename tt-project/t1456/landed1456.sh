#!/usr/bin/env bash
# Task 1456, last wait stage (on_pass_cmd: the daemon runs it model-free once the Flash pipeline file is
# on origin/ltx-rt): record the landing commit as what carries this task's work and write the final
# hand-off to $TTP_RESULT. Safe to run twice. Exit 3: nothing written; a model run decides.
set -uo pipefail
ROOT=${T1456_ROOT:-/home/smarton/fasth3/tt-metal}
TTP=${T1456_TTP:-$ROOT/tt-project/harness/bin/ttp}
FLASH=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py
TESTS=models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py
cd "$ROOT" || exit 3
stop() { echo "landed1456: $*"; exit 3; }

[ -n "${TTP_RESULT:-}" ] || stop "TTP_RESULT is not set"
# run 5506 (update of 23:20 PST 12-07): the swap job on land head 297e7379abb5 must have ended with its rows as
# expected and the note "ROWS flash land-head fix" sent (swap1456w.sh), and the one-line test fix must be on ltx-rt
SENT=${T1456_SENT:-/home/smarton/fasth3/data/t1456/postw/sent.ok}
[ -e "$SENT" ] || stop "the swap job's rows are not kept and sent: see /home/smarton/fasth3/data/t1456/postw/summary.txt and runs/5506/swap1456w.log"
git grep -q "fake._timestep_rows" origin/ltx-rt -- models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py 2>/dev/null \
  || stop "the AdaLN test fix (land head 297e7379abb5) is not on origin/ltx-rt"
(cd "$ROOT" && tt-project/harness/bin/tp-commit "tt-project: t1456 the swap chain's records" $(ls tt-project/t1456/w1.* tt-project/t1456/spec-w1.txt 2>/dev/null)) >/dev/null 2>&1 || true
git cat-file -e "origin/ltx-rt:$FLASH" 2>/dev/null || stop "$FLASH is not on origin/ltx-rt"
sha=$(git log -1 --format=%H origin/ltx-rt -- "$FLASH" "$TESTS")
[ -n "$sha" ] || stop "no commit on origin/ltx-rt touches $FLASH"
subject=$(git log -1 --format=%s "$sha")
url=https://github.com/tenstorrent/tt-metal/commit/$sha
cmd="ttp task FastH3 superseded 1456 $sha --ref origin/ltx-rt"

# `ttp task superseded` takes a task that is done or in review; while this task still waits it is refused.
if out=$("$TTP" task FastH3 superseded 1456 "$sha" --ref origin/ltx-rt 2>&1); then
    record="recorded as superseded by that commit"
else
    record="the record \`$cmd\` was refused while this task waits ($(printf '%s' "$out" | tail -n 1 | cut -c1-160)); it takes a task that is done or in review, so it is run after this hand-off"
fi
"$TTP" note "task #1456: HyperFlow Flash is on ltx-rt at $url ($subject), pushed by re-review task #1457 from the head of task #1463; $record. This task pushed nothing and needs no review round of its own." >/dev/null 2>&1 || true

SHA=$sha URL=$url SUBJECT=$subject RECORD=$record CMD=$cmd python3 - "$TTP_RESULT" <<'PY'
import json, os, sys

sha, url, subject, record, cmd = (os.environ[k] for k in ("SHA", "URL", "SUBJECT", "RECORD", "CMD"))
refused = "refused" in record
out = {
    "status": "done",
    "summary": (
        f"HyperFlow Flash is on ltx-rt: {url} ({subject}) is the last commit there on the Flash pipeline "
        "file and its CPU tests. It was pushed by re-review task #1457 from this task's land head "
        "297e7379abb5fa9e4d31004895664834fcf8151a (the head task #1463 handed over, ddc859a8060c, plus one commit); "
        "this task pushed nothing. Cells of the 23:20 PST 12-07 update: stub-fix: done (1 file, +1 line in "
        "models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py, the stand-in gets the base _timestep_rows); "
        "cpu-tests: 29 passed, 0 failed (10 AdaLN table tests, 19 Flash tests by id); checks-new-head: ttp checks "
        "pass in run 5506 (4 checks; h3-host-tests 750 passed, 3 skipped; the rerun of the added tests skipped, "
        "the checks collect none of them); swap-new-head: one 600 s preemptable blx04 job on the exact head, the "
        "way back to 8-step HyperFlow with its state check ok, H1 bit-identical to H0, F2 bit-identical to F1, all "
        "four clips identical to job 984 of task #1463 (rows: /home/smarton/fasth3/data/t1456/postw/summary.txt; "
        "note ROWS flash land-head fix sent in 2 parts). This task's fix round (local land head 10155687b2b4, the code side of the "
        "five findings of review task #1455) is inside that head; its on-device two-time mix read 1.1 to 1.7 "
        "grey levels darker than the author's clip and task #1463 replaced it with the host float64 mix. "
        f"Landing record: {record}.\n"
        "why this size: this task's branch holds the fix round's code for one new model option (HyperFlow H3 "
        "Flash, user msg 3774; land head 10155687b2b4: 719 added lines, grids of 4, 6 and 8 forwards, one env "
        "var MINIMAX_H3_FLASH_PATH, no policy file, no preset, no default-on switch) plus notes and drivers; "
        "none of it is pushed from here. The landed head is task #1463's reviewed Flash port (879 added lines on "
        "origin/ltx-rt 9ef37adb150f: the Flash pipeline as a model option of its own, its two-time embedding on the "
        "host, adopt and release, its CPU tests and device test case; order: message id 3774) plus this one commit."
    ),
    "no_push": (
        f"the code reached ltx-rt in {sha[:12]}, pushed by re-review task 1457 from land head 297e7379abb5; this "
        "branch holds notes, drivers and the fix-round commits that head replaced"
    ),
    "outcome": "landed",
    "artifacts": [url, "tt-project/t1456/ff1456.sh", "tt-project/t1456/landed1456.sh"],
    "metrics": {"landing_commit": sha},
    "self_check": (
        "Written by tt-project/t1456/landed1456.sh once the Flash pipeline file and the AdaLN test fix were on "
        "origin/ltx-rt and swap1456w.sh had found every swap row as expected (else it stops and a model run "
        "reads the rows). Accepted gaps told with the push: latent PCC 0.98867 against 0.99, swap W2 by state "
        "only, the device test case that cannot finish cold in one 600 s job (not rerun). Earlier: (land head 10155687b2b4: ttp checks pass in run 5317, CPU "
        "tests 17 + 28 passed, lean lane on that head in run 5353). Both scripts were run against a scratch "
        "repository before the hand-off: not landed yet, landed, run twice, a head task 1463 does not name, "
        "a branch that does not fast-forward, a dirty worktree, a refused record."
    ),
}
if refused:
    out["followups"] = [{
        "title": "Record task 1456 as superseded by the Flash landing commit",
        "kind": "work",
        "spec": (
            f"One command, no model work: in /home/smarton/fasth3/tt-metal run `{cmd}` (task 1456 must be done "
            "or in review; it was refused while the task waited). It records that task 1456's branch "
            f"ttp/t1456-hyperflow-flash-on-ltx-rt-as-a-model-opt landed as {url}, so the local-only check stops "
            "flagging it and no review round starts for it. The coordinator can run it and drop this follow-up."
        ),
    }]
tmp = sys.argv[1] + ".tmp"
with open(tmp, "w") as f:
    json.dump(out, f, indent=1)
os.replace(tmp, sys.argv[1])
PY
rc=$?
[ "$rc" -eq 0 ] || stop "writing the hand-off failed (rc $rc)"
echo "landed1456: hand-off written for landing commit ${sha:0:12}; $record"
exit 0
