#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The AgentX client (InferenceX's AIPerf, `aiperf profile --scenario inferencex-agentx-mvp`) against a server that
# is ALREADY running, with the arguments of the runs of 2026-12-02 written out here: what ../run_agentx_client.sh
# gets from a helper of another kit. This script touches no device.
#
#   AIPERF_PYTHON=<venv>/bin/python agentx_client.sh <run name> [port]
#
# Env: AIPERF_PYTHON (required: the python of an environment with AIPerf at the pin tt-inference-server uses for
#      its agentic traces runs), RUNS (default $HY4_HOST_ROOT/hy4/serve_runs), CONCURRENCY (8), DURATION (900 s: the
#      "ci" shape), MAX_CONTEXT (1048576: the kit's own value, and the server's longest context), MODEL (default:
#      first model id from GET /v1/models) and TOKENIZER (default: MODEL; set TOKENIZER explicitly when MODEL is a
#      served alias), CPUS (a taskset list for the client; none by default; the runs of record used 24-31,56-63, away
#      from the server's threads), NICE (0), CLIENT_TIMEOUT (7800 s).
#      The Hugging Face variables (HF_HOME, HF_HUB_OFFLINE, ...) are the caller's: the tokenizer (models--<org>--<name>
#      for TOKENIZER when offline; tencent/Hy4 and tencent/Hy4-preview have different tokenizers) and the public trace
#      dataset are read through them.
# Writes $RUNS/<run name>/: run.log, agentx.log, agentx/ (the client's artifacts; the figures are in
# agentx/profile_export_console.txt), server/stats_at_start.json and stats_at_end.json.
set -u
[ $# -ge 1 ] || { sed -n '5,21p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
: "${AIPERF_PYTHON:?set AIPERF_PYTHON to the python of the environment that has aiperf}"
NAME=$1; PORT=${2:-18760}
RUNS=${RUNS:-${HY4_HOST_ROOT:?set HY4_HOST_ROOT or RUNS}/hy4/serve_runs}; OUT=$RUNS/$NAME
URL=http://127.0.0.1:$PORT
[ -e "$OUT/agentx.log" ] && { echo "$OUT/agentx.log exists"; exit 1; }
curl -sf -m 5 "$URL/health" > /dev/null || { echo "no healthy server on port $PORT"; exit 1; }
if [ -z "${MODEL:-}" ]; then
    MODEL=$(curl -sf -m 5 "$URL/v1/models" | python3 -c '
import json, sys
data = (json.load(sys.stdin) or {}).get("data") or []
print(data[0]["id"] if data and data[0].get("id") else "")' 2>/dev/null || true)
    [ -n "$MODEL" ] || { echo "no model id from $URL/v1/models (set MODEL)"; exit 1; }
fi
TOKENIZER=${TOKENIZER:-$MODEL}
mkdir -p "$OUT/server"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/run.log"; }

AX=("$AIPERF_PYTHON" -m aiperf profile
    --scenario inferencex-agentx-mvp
    --url "$URL" --endpoint /v1/chat/completions --endpoint-type chat
    --model "$MODEL" --tokenizer "$TOKENIZER"
    --concurrency "${CONCURRENCY:-8}"
    --benchmark-duration "${DURATION:-900}"
    --random-seed 42
    --failed-request-threshold 0.1
    --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75
    --warmup-requests-per-lane 3 --warmup-grace-period 600
    --num-dataset-entries 32
    --slice-duration 1.0
    --max-context-length "${MAX_CONTEXT:-1048576}"
    --output-artifact-dir "$OUT/agentx"
    --public-dataset semianalysis_cc_traces_weka_062126
    --record-processor-service-count 8
    --export-outputs-json --streaming --use-server-token-count --no-gpu-telemetry
    --trace-idle-gap-cap-seconds 300)
PIN=()
[ -n "${CPUS:-}" ] && PIN=(taskset -c "$CPUS")

log "client: port $PORT cpus ${CPUS:-any}: ${AX[*]:2}"
curl -s -m 5 "$URL/stats" > "$OUT/server/stats_at_start.json"
cd "$OUT" || exit 1
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 \
    nice -n "${NICE:-0}" "${PIN[@]}" timeout -s INT "${CLIENT_TIMEOUT:-7800}" "${AX[@]}" > "$OUT/agentx.log" 2>&1
rc=$?
log "client exit $rc"
curl -s -m 5 "$URL/stats" > "$OUT/server/stats_at_end.json"
log done
exit $rc
