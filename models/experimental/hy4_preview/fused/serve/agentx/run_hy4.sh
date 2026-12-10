#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# One AgentX run against the tencent/Hy4 server of serve_hy4.sh (DFly2 or plain): the context store cleared, then the
# client (agentx_client.sh: 8 users, 900 s, contexts of up to 1,048,576 tokens, model and tokenizer discovered from
# /v1/models). The scheduler's settings and block_max are the server's from its start (serve_hy4.sh: block_max=7 for
# dfly2, 1 for plain); this script reads them from /stats and sets through /admin only what differs from what the run
# asks for (a control run: PARK=0; an explicit RUN_BLOCK_MAX=N; a server started another way). It touches no device and
# leaves the server running: several runs may follow one another in the same server life.
#
#   AIPERF_PYTHON=<venv>/bin/python run_hy4.sh <run name> [port]
#
# Env: PARK (1: park_rows=5, park_short=PARK_SHORT (256), park_max_s=PARK_MAX_S (2); 0: the rule off), GRID (512), RUN_BLOCK_MAX
#      (unset: keep the server's block_max as started; set: enforce through /admin/block_max; separate from
#      serve_hy4.sh's BLOCK_MAX so an exported launch variable does not override a plain server), SPIN (unset: the
#      server's as started; 1: /admin/model?spin_wait=1&spin_share=0.9&spin_margin_ms=1.0), and agentx_client.sh's
#      (AIPERF_PYTHON, RUNS, CPUS, DURATION, CONCURRENCY, MAX_CONTEXT, MODEL, TOKENIZER, ...).
set -u
[ $# -ge 1 ] || { sed -n '5,18p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=$1; PORT=${2:-18780}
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
if [ -n "${RUN_BLOCK_MAX:-}" ]; then
    [ "$(stat block_max)" = "$RUN_BLOCK_MAX" ] || post "/admin/block_max?value=$RUN_BLOCK_MAX"
fi
GUARD="guard(no prefill while an answer of <= 256 tokens decodes, or after 7 s)"
case "$(stat policy)" in "$GUARD"*) [ "$(stat queue)" = sjf ] || post "/admin/policy?name=guard&k=256&max_wait_s=7&queue=sjf" ;;
    *) post "/admin/policy?name=guard&k=256&max_wait_s=7&queue=sjf" ;;
esac
if [ "${PARK:-1}" = 1 ]; then
    PARK_SHORT=${PARK_SHORT:-256}; PARK_MAX_S=${PARK_MAX_S:-2}
    [ "$(stat park rows)/$(stat park short)/$(stat park max_s)" = "5/$PARK_SHORT/$(printf %.1f "$PARK_MAX_S")" ] ||
        post "/admin/model?park_rows=5&park_short=$PARK_SHORT&park_max_s=$PARK_MAX_S"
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
say "drafts: $(python3 "$HERE/draft_stats.py" --line "$RUNS/$NAME/server/stats_at_end.json" "$RUNS/$NAME/server/stats_at_start.json")"
say "walk: $(stat walk)"
curl -sf -m 5 "$B/health" > /dev/null || say "THE SERVER DOES NOT ANSWER /health after the run"
exit $rc
