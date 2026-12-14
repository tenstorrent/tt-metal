#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# One AgentX run against the server of serve_r30.sh, as the runs of 2026-12-02: the context store cleared, then the
# client (agentx_client.sh: 8 users, 900 s, contexts of up to 1,048,576 tokens). The scheduler's settings are the
# server's from its start (serve_r30.sh); this script reads them from /stats, and sets through /admin only what is
# not what the run asks for (a control run: PARK=0; a server started another way). It touches no device and leaves
# the server running: several runs may follow one another in the same server life.
#
#   AIPERF_PYTHON=<venv>/bin/python run_r30.sh <run name> [port]
#
# Env: PARK (1: park_rows=5, park_short=256, park_max_s=2, as the runs of record; 0: the rule off, a control run),
#      GRID (512), SPIN (unset: the server's as started; 1: /admin/model?spin_wait=1&spin_share=0.9&spin_margin_ms=1.0
#      once more, what the life of record sent before each run), and agentx_client.sh's (AIPERF_PYTHON, RUNS, CPUS,
#      DURATION, CONCURRENCY, MAX_CONTEXT, ...).
set -u
[ $# -ge 1 ] || { sed -n '5,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=$1; PORT=${2:-18760}
B=http://127.0.0.1:$PORT
RUNS=${RUNS:-${HY4_HOST_ROOT:?set HY4_HOST_ROOT or RUNS}/hy4/serve_runs}
export RUNS
say() { echo "$(date -u +%FT%TZ) $*"; }
# stat <field> [<field of it>]: a value of GET /stats
stat() {
    curl -s -m 5 "$B/stats" | python3 -c '
import sys, json
value = json.load(sys.stdin)
for key in sys.argv[1:]:
    value = value.get(key) if isinstance(value, dict) else None
print(value)' "$@"
}
post() { say "POST $1: $(curl -s -X POST "$B$1")"; }
cleared() {  # every stored conversation forgotten (the server does it once no request is being served)
    curl -s -X POST "$B/admin/clear_store" > /dev/null
    until [ "$(stat kv_conversations)" = 0 ]; do sleep 1; done
}
curl -sf -m 5 "$B/health" > /dev/null || { echo "no healthy server on port $PORT"; exit 1; }

cleared
GRID=${GRID:-512}
if [ "$(stat prefill_grid)" != "$GRID" ]; then  # (the grid changes with a clear of the store)
    post "/admin/model?prefill_grid=$GRID"
    n=0
    until [ "$(stat prefill_grid)" = "$GRID" ]; do
        sleep 1; n=$((n + 1))
        [ $n -gt 60 ] && { say "the prefill grid did not change to $GRID; nothing run"; exit 3; }
    done
    cleared
fi
[ "$(stat block_max)" = 4 ] || post "/admin/block_max?value=4"
GUARD="guard(no prefill while an answer of <= 256 tokens decodes, or after 7 s)"
case "$(stat policy)" in "$GUARD"*) [ "$(stat queue)" = sjf ] || post "/admin/policy?name=guard&k=256&max_wait_s=7&queue=sjf" ;;
    *) post "/admin/policy?name=guard&k=256&max_wait_s=7&queue=sjf" ;;
esac
if [ "${PARK:-1}" = 1 ]; then
    [ "$(stat park rows)/$(stat park short)/$(stat park max_s)" = "5/256/2.0" ] ||
        post "/admin/model?park_rows=5&park_short=256&park_max_s=2"
else
    [ "$(stat park rows)" = 0 ] || post "/admin/model?park_rows=0"
fi
[ "${SPIN:-}" = 1 ] && post "/admin/model?spin_wait=1&spin_share=0.9&spin_margin_ms=1.0"
sleep 1
say "run $NAME: the store cleared; prefill grid $(stat prefill_grid), blocks up to $(stat block_max), queue $(stat queue), park $(stat park), policy: $(stat policy)"

"$HERE/agentx_client.sh" "$NAME" "$PORT"; rc=$?
say "client exit $rc; figures of $NAME ($RUNS/$NAME/agentx/profile_export_console.txt):"
grep -aE "Output Token Throughput Per User|E2E Output Token Throughput|Time to First Token|Request Count" \
    "$RUNS/$NAME/agentx/profile_export_console.txt" 2> /dev/null | cut -c1-200
say "walk: $(stat walk)"
curl -sf -m 5 "$B/health" > /dev/null || say "THE SERVER DOES NOT ANSWER /health after the run"
exit $rc
