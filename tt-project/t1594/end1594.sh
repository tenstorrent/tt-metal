#!/bin/bash
# FastH3 task 1594: the on_pass_cmd of the wait on Quad's chip work (model-free). gate1594.sh passed, so either
#   - Quad's change ledger has a result entry on chip 05:00.0 above the id in $D/gate.ledger: exit 3, a worker reads it
#     (the wait's next_step says how), or
#   - the deadline (09:32 EST 12-09) is over with none: the task ends here, lane set up and not READY, with the
#     follow-up that runs the proof after Quad's fix; the `done` hand-off goes to $TTP_RESULT, exit 0.
H=$(cd "$(dirname "$0")" && pwd)
[ -n "${TTP_RESULT:-}" ] || { echo "end1594: TTP_RESULT is not set (this is the wait's own step)"; exit 1; }
ids=$($H/gate1594.sh ids)
[ -n "${ids// /}" ] && { echo "end1594: Quad's result entries on the chip:$ids. A worker reads them"; exit 3; }
[ "$(date +%s)" -ge "${T1594_GATE_DEADLINE:-1796826730}" ] || { echo "end1594: no result entry and the deadline is not over"; exit 4; }
python3 $H/wait1594.py done "$TTP_RESULT" || { echo "end1594: the hand-off text failed"; exit 5; }
