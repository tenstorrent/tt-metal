#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The AgentX client against a server that is ALREADY running (server.py --engine board under serve_engine_board.sh,
# which holds the Galaxy lock; this script touches no device). run_agentx.sh's client half.
#   run_agentx_client.sh <run name> <ci|full> <port>
# Env: CPUS (taskset list, default 24-31,56-63), DURATION (seconds, overrides the mode's), RUNS (default
#      $HY4_HOST_ROOT/hy4/serve_runs), CLIENT_TIMEOUT (seconds), NICE (default 0: the server's; at 10 the client starved beside other jobs at 0), CONCURRENCY (client lanes),
#      MAX_CONTEXT (replaces the kit's --max-context-length 1048576: the server's longest context),
#      MODEL (default: first id from /v1/models), TOKENIZER (default: MODEL; set TOKENIZER explicitly if MODEL is an
#      alias). Offline HF cache $RUNS/hf_hub must hold models--<org>--<name> for TOKENIZER (tencent/Hy4 and
#      tencent/Hy4-preview have different tokenizers).
# Writes $RUNS/<run name>/: run.log, agentx.log, agentx/ (the client's artifacts), server/stats_at_end.json.
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
NAME=$1; MODE=$2; PORT=$3
RUNS=${RUNS:-$HY4_HOST_ROOT/hy4/serve_runs}; OUT=$RUNS/$NAME
CPUS=${CPUS:-24-31,56-63}
AGENTX=$HY4_HOST_ROOT/mm/agentx; TTI=$HY4_HOST_ROOT/mm/tt-inference-server; TTIPY=$HY4_HOST_ROOT/mm/ttienv/bin/python
[ -e "$OUT/agentx.log" ] && { echo "$OUT/agentx.log exists"; exit 1; }
curl -sf -m 5 http://127.0.0.1:$PORT/health > /dev/null || { echo "no healthy server on port $PORT"; exit 1; }
if [ -z "${MODEL:-}" ]; then
  MODEL=$(curl -sf -m 5 http://127.0.0.1:$PORT/v1/models | python3 -c 'import json, sys; d = (json.load(sys.stdin) or {}).get("data") or []; print(d[0]["id"] if d and d[0].get("id") else "")' 2>/dev/null || true)
  [ -n "$MODEL" ] || { echo "no model id from /v1/models"; exit 1; }
fi
TOKENIZER=${TOKENIZER:-$MODEL}
TOK_CACHE=$RUNS/hf_hub/models--${TOKENIZER//\//--}
[ -d "$TOK_CACHE" ] || { echo "missing offline tokenizer cache $TOK_CACHE for $TOKENIZER (populate $RUNS/hf_hub or set TOKENIZER)"; exit 1; }
mkdir -p $OUT/server
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUT/run.log; }
log "client only: mode $MODE port $PORT cpus $CPUS concurrency ${CONCURRENCY:-kit default}"
curl -s -m 5 http://127.0.0.1:$PORT/stats > $OUT/server/stats_at_start.json
mapfile -t AX < <(PYTHONPATH=$TTI $TTIPY $AGENTX/agentx_cmd.py $MODE 127.0.0.1:$PORT "$MODEL" "$TOKENIZER" $OUT/agentx ${DURATION:-})
if [ -n "${CONCURRENCY:-}" ]; then for i in "${!AX[@]}"; do [ "${AX[$i]}" = "--concurrency" ] && AX[$((i+1))]=$CONCURRENCY; done; fi
if [ -n "${MAX_CONTEXT:-}" ]; then for i in "${!AX[@]}"; do [ "${AX[$i]}" = "--max-context-length" ] && AX[$((i+1))]=$MAX_CONTEXT; done; fi
log "client: ${AX[*]:2}"
cd $OUT
HF_HOME=$AGENTX/hf HF_HUB_CACHE=$RUNS/hf_hub HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 \
  nice -n ${NICE:-0} taskset -c $CPUS timeout -s INT ${CLIENT_TIMEOUT:-7800} "${AX[@]}" > $OUT/agentx.log 2>&1
log "client exit $?"
curl -s -m 5 http://127.0.0.1:$PORT/stats > $OUT/server/stats_at_end.json
log done
