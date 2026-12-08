#!/bin/bash
# vbdone1508.sh: task 1508, on_pass_cmd of the wait on the scoring list (probe: ttp detach --check .../runs/5655/score1508.rc).
# Once the list has ended it (1) appends the VBENCH section to round2/PROPOSAL.txt (once) and (2) writes the done
# hand-off, with the VBench rows in its message, to the $TTP_RESULT the daemon sets. Exit 0 only when that hand-off is
# there with status done. Model-free; starts nothing on a device or a scoring host. Output: round2/vb/vbdone1508.log.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
L=${T1508_LOG:-/home/smarton/fasth3/private/eros-adapters/round2/vb/vbdone1508.log}
if [ -z "${TTP_RESULT:-}" ]; then
    echo "vbdone1508: TTP_RESULT is not set: nowhere to write the hand-off" >&2
    exit 1
fi
{
    date "+%F %T %Z vbdone1508 starts, hand-off to $TTP_RESULT"
    python3 -B tt-project/t1508/handoff1508.py proposal || echo "vbdone1508: the proposal step failed (the hand-off is still written)"
    python3 -B tt-project/t1508/handoff1508.py result
} >> "$L" 2>&1
python3 -B -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("status") == "done" else 1)' "$TTP_RESULT" || {
    echo "vbdone1508: no done hand-off in $TTP_RESULT (see $L)" >&2
    exit 1
}
echo "vbdone1508: done hand-off written to $TTP_RESULT" | tee -a "$L"
exit 0
