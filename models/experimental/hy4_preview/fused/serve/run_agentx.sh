#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# One AgentX run against the serving loop with the emulated engine. CPU only: no device, no lock.
#   run_agentx.sh <run name> <ci|full> [FIELD=VALUE ...]        (ServeConfig overrides, e.g. decode_pass_s=0.0263)
# Env: PORT (default 18741), CPUS (taskset list, default 24-31,56-63), DURATION (seconds, overrides the mode's),
#      RUNS (default $HY4_HOST_ROOT/hy4/serve_runs), CLIENT_TIMEOUT (seconds), NICE (default 10),
#      CONCURRENCY (client lanes; replaces the kit's 16 in the argv), MAX_CONTEXT (replaces its --max-context-length).
# The client is the MiMo kit's (read only): $HY4_HOST_ROOT/mm/agentx (venv, InferenceX, HF cache of the traces);
# its argv comes from the kit's agentx_cmd.py. HF is offline; the Hy4 tokenizer is served to the client from a
# local hub cache ($RUNS/hf_hub, tokenizer files copied from the model directory), because the client refuses
# a tokenizer PATH when HF_HUB_OFFLINE is set.
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
NAME=$1; MODE=$2; shift 2
TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)
RUNS=${RUNS:-$HY4_HOST_ROOT/hy4/serve_runs}; OUT=$RUNS/$NAME
PORT=${PORT:-18741}; CPUS=${CPUS:-24-31,56-63}
PY=$HY4_HOST_ROOT/hy4/tt-metal/python_env/bin/python
AGENTX=$HY4_HOST_ROOT/mm/agentx; TTI=$HY4_HOST_ROOT/mm/tt-inference-server; TTIPY=$HY4_HOST_ROOT/mm/ttienv/bin/python
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
ss -ltn | grep -q ":$PORT " && { echo "port $PORT is in use"; exit 1; }
mkdir -p $OUT/server
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUT/run.log; }
SETS=(); for kv in "$@"; do SETS+=(--set "$kv"); done
log "tree $(git -C $TREE rev-parse --short HEAD) mode $MODE port $PORT cpus $CPUS overrides: $*"
cd $TREE
PYTHONPATH=$TREE TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  nice -n ${NICE:-10} taskset -c $CPUS $PY -m models.experimental.hy4_preview.fused.serve.server \
  --port $PORT --out $OUT/server "${SETS[@]}" > $OUT/server/server.out 2>&1 &
SV=$!
trap 'kill -TERM $SV 2>/dev/null; wait $SV 2>/dev/null' EXIT
for i in $(seq 60); do curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null && break; kill -0 $SV 2>/dev/null || { log "server exited"; exit 1; }; sleep 0.5; done
log "server ready: $(head -1 $OUT/server/server.out)"
mapfile -t AX < <(PYTHONPATH=$TTI $TTIPY $AGENTX/agentx_cmd.py $MODE 127.0.0.1:$PORT tencent/Hy4-preview tencent/Hy4-preview $OUT/agentx ${DURATION:-})
if [ -n "${CONCURRENCY:-}" ]; then for i in "${!AX[@]}"; do [ "${AX[$i]}" = "--concurrency" ] && AX[$((i+1))]=$CONCURRENCY; done; fi
if [ -n "${MAX_CONTEXT:-}" ]; then for i in "${!AX[@]}"; do [ "${AX[$i]}" = "--max-context-length" ] && AX[$((i+1))]=$MAX_CONTEXT; done; fi
log "client: ${AX[*]:2}"
cd $OUT
HF_HOME=$AGENTX/hf HF_HUB_CACHE=$RUNS/hf_hub HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 \
  nice -n ${NICE:-10} taskset -c $CPUS timeout -s INT ${CLIENT_TIMEOUT:-7800} "${AX[@]}" > $OUT/agentx.log 2>&1
log "client exit $?"
curl -s -m 5 http://127.0.0.1:$PORT/stats > $OUT/server/stats_at_end.json
kill -TERM $SV; wait $SV 2>/dev/null
trap - EXIT
log done
