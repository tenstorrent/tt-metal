#!/usr/bin/env bash
# retry_when of task #1089 while the Tier 1 dispatch on draft PR 66703 is refused on this host.
# Exit 0 once the gh wrapper's dispatch guard (harness runtime prbabysit.guard) can pass:
#   1. config pr_babysit.dispatch lists models-t1-unit-tests.yaml, and
#   2. the pr-watch schedule is on and has swept without error after SINCE (its sweep writes the
#      owned-PR record the guard reads).
# Exit 1 until then. Read-only, local, no gh call. Run from anywhere.
# Not a retry_when since run 3956 (03:40 PST 2026-12-01): condition 1 is met, but the coordinator keeps
# pr-watch off (a sweep reads every open PR of ours and would queue fix rounds on the stopped LTX
# drafts), so condition 2 does not pass until the harness can record one PR (see NOTES.md, run 3956).
set -u
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
SINCE=${SINCE:-1796123731}   # 03:55 PST 2026-12-01, when the refusal was reported
cd "$ROOT" || { echo "t1089: project root missing"; exit 1; }
if ! "$TTP" config FastH3 pr_babysit 2>/dev/null | grep -q 'models-t1-unit-tests.yaml'; then
    echo "t1089: waits on pr_babysit.dispatch listing models-t1-unit-tests.yaml for tenstorrent/tt-metal"
    exit 1
fi
"$TTP" schedules FastH3 show pr-watch 2>/dev/null | SINCE="$SINCE" python3 -c '
import json, os, sys
try:
    s = json.load(sys.stdin)
except Exception:
    print("t1089: waits on the pr-watch schedule (its record could not be read)"); sys.exit(1)
st = s.get("state") or {}
if not s.get("enabled"):
    print("t1089: waits on the pr-watch schedule being switched on"); sys.exit(1)
if float(st.get("last_run") or 0) <= float(os.environ["SINCE"]):
    print("t1089: waits on the first pr-watch sweep"); sys.exit(1)
if str(st.get("last_status") or "").startswith("error"):
    print("t1089: waits on a pr-watch sweep without error: " + str(st.get("last_status"))[:120]); sys.exit(1)
print("t1089: dispatch entry is in and pr-watch has swept: the Tier 1 dispatch can be retried")
'
