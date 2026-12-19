#!/bin/bash
# Launcher that pins the card's setup (temperature 1.0, top_p 1.0, min_p 0.005, reasoning_effort max, network open) and writes
# flags next to each result (config.json in the run dir).
#   BASE_URL=http://127.0.0.1:8000/v1 MODEL=mistralai/NemoChonk-Nano-95B-A7B-Preview ./run_evals.sh gpqa10|gpqa198|swe-smoke|swe-hard|swe-short|swe10|swe100|tb41-poc|tb41|tbsci-poc|tbsci [extra args]
# tb41*/tbsci*: Terminal-Bench 4.1 / Terminal-Bench-Science 0.1 in Harbor with host-side mini-swe-agent (agentic/run_harbor.sh;
#   env TB_N, TB_K, TB_TASKS, TB_TIMEOUT_MULT)
# Env: SWE_OUT (resume a SWE run in that dir: finished instances are skipped), EFFORT (max), CONC (gpqa concurrency, 16), WORKERS (swe agents, 4), MAXTOK (gpqa cap, 131072), TAG (run-name suffix)
set -euo pipefail
E="$(cd "$(dirname "$0")" && pwd)"; PY=/home/ttuser/bringup-nemochonk-claude/evalenv/bin/python
: "${BASE_URL:?}" "${MODEL:?}"; w="${1:?which eval}"; shift
commit=$(git -C "$E" rev-parse --short HEAD); name="$w-$(date -u +%Y%m%dT%H%MZ)-$commit${TAG:+-$TAG}"
out=/home/ttuser/bringup-nemochonk-claude/evaldata/runs/$name
case "$w" in
  gpqa10|gpqa198) exec $PY "$E/gpqa_eval.py" --base-url "$BASE_URL" --model "$MODEL" --set "$w" --effort "${EFFORT:-max}" \
        --concurrency "${CONC:-16}" --max-tokens "${MAXTOK:-131072}" --out "$out" "$@" ;;
  swe-smoke|swe-hard|swe-short|swe10|swe100) exec $PY "$E/run_swe.py" all --base-url "$BASE_URL" --model "$MODEL" --set "$w" \
        --effort "${EFFORT:-max}" --workers "${WORKERS:-4}" --out "${SWE_OUT:-$out}" "$@" ;;
  tb41-poc|tb41|tbsci-poc|tbsci|tb41-stub|tbsci-stub) OUT=$out EFFORT=${EFFORT:-max} exec bash "$E/agentic/run_harbor.sh" "$w" "$@" ;;
  *) echo "unknown eval $w"; exit 2 ;;
esac
