#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# One AgentX run against the server of serve_r21.sh, set up as run a of 2026-11-29: the context store cleared,
# prefill passes on the 512 grid, verify blocks of up to 4 rows, the scheduler's policy and the rows kept for short
# answers set through the server's /admin calls, then the client (agentx_client.sh: 8 users, 900 s). It touches no
# device and leaves the server running: several runs may follow one another in the same server life.
#
#   AIPERF_PYTHON=<venv>/bin/python run_r21.sh <run name> [port]
#
# Env: PARK (1: park_rows=5, park_short=256, park_max_s=2, as runs a and c; 0: the rule off, as the control run b),
#      GRID (512), and agentx_client.sh's (AIPERF_PYTHON, RUNS, CPUS, DURATION, CONCURRENCY, MAX_CONTEXT, ...).
set -u
[ $# -ge 1 ] || { sed -n '5,14p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=$1; PORT=${2:-18760}
B=http://127.0.0.1:$PORT
RUNS=${RUNS:-${HY4_HOST_ROOT:?set HY4_HOST_ROOT or RUNS}/hy4/serve_runs}
export RUNS
say() { echo "$(date -u +%FT%TZ) $*"; }
stat() { curl -s -m 5 "$B/stats" | python3 -c 'import sys, json; print(json.load(sys.stdin).get(sys.argv[1]))' "$1"; }
post() { curl -s -X POST "$B$1"; echo; }
cleared() {  # every stored conversation forgotten (the server does it once no request is being served)
    curl -s -X POST "$B/admin/clear_store" > /dev/null
    until [ "$(stat kv_conversations)" = 0 ]; do sleep 1; done
}
curl -sf -m 5 "$B/health" > /dev/null || { echo "no healthy server on port $PORT"; exit 1; }

cleared
GRID=${GRID:-512}
if [ "$(stat prefill_grid)" != "$GRID" ]; then
    post "/admin/model?prefill_grid=$GRID"
    n=0
    until [ "$(stat prefill_grid)" = "$GRID" ]; do
        sleep 1; n=$((n + 1))
        [ $n -gt 60 ] && { say "the prefill grid did not change to $GRID; nothing run"; exit 3; }
    done
    cleared
fi
post "/admin/block_max?value=4"
post "/admin/policy?name=guard&k=256&max_wait_s=7&queue=sjf"
post "/admin/model?spin_wait=1&spin_share=0.9&spin_margin_ms=1.0"
if [ "${PARK:-1}" = 1 ]; then
    post "/admin/model?park_rows=5&park_short=256&park_max_s=2"
else
    post "/admin/model?park_rows=0"
fi
sleep 1
say "run $NAME: the store cleared, prefill grid $(stat prefill_grid), policy: $(stat policy)"

"$HERE/agentx_client.sh" "$NAME" "$PORT"; rc=$?
say "client exit $rc; figures of $NAME ($RUNS/$NAME/agentx/profile_export_console.txt):"
grep -aE "Output Token Throughput Per User|E2E Output Token Throughput|Time to First Token|Request Count" \
    "$RUNS/$NAME/agentx/profile_export_console.txt" 2> /dev/null | cut -c1-200
curl -sf -m 5 "$B/health" > /dev/null || say "THE SERVER DOES NOT ANSWER /health after the run"
exit $rc
