#!/usr/bin/env bash
# tt-inference-server vLLM chat-completions parameter tests (22 tests) against a live server.
# Usage: PORT=8011 SERVED_NAME=google/gemma-4-12B-it ./api_tests.sh [extra pytest args]
# Writes serving/api_results/<tt-metal commit>_<model>_<time>/ with parameter_report_vllm_chat_completions.json,
# pytest.log and summary.txt (suite commit recorded). Venv + suite clone live outside the repo.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=${PORT:-8011}
SERVED_NAME=${SERVED_NAME:?set SERVED_NAME to the served model name}
BASE=${APITEST_HOME:-/home/ttuser/bringup-gemma4-12b-p300/apitests}
COMMIT=${COMMIT:-$(git -C "$HERE" rev-parse --short HEAD)}  # COMMIT: the build served (e.g. a snapshot)
OUT=$HERE/api_results/${COMMIT}_$(echo "$SERVED_NAME" | tr '/' '_')_$(date -u +%Y%m%dT%H%M%S)
mkdir -p "$OUT" "$BASE"
if [ ! -d "$BASE/tt-inference-server" ]; then git clone --depth 1 https://github.com/tenstorrent/tt-inference-server "$BASE/tt-inference-server"; fi
if [ ! -d "$BASE/venv" ]; then uv venv "$BASE/venv" && VIRTUAL_ENV=$BASE/venv uv pip install pytest pytest-asyncio requests pyjwt; fi
SUITE=$(git -C "$BASE/tt-inference-server" rev-parse HEAD)
cd "$BASE/tt-inference-server"
set +e
# a model that thinks by default needs thinking off for message.content checks: pass via CHAT_KWARGS if the suite supports it
PYTHONPATH=$PWD "$BASE/venv/bin/python" -m pytest llm_module/test_vllm_chat_completions.py -q --confcutdir="$PWD" -p no:cacheprovider \
  --endpoint-url="http://127.0.0.1:$PORT/v1/chat/completions" --model-name="$SERVED_NAME" \
  --output-path="$OUT" --task-name=vllm_chat_completions "$@" 2>&1 | tee "$OUT/pytest.log"
RC=${PIPESTATUS[0]}
{ echo "tt-metal commit: $COMMIT  suite commit: $SUITE  model: $SERVED_NAME  port: $PORT  pytest rc: $RC"; tail -n 40 "$OUT/pytest.log" | grep -E "passed|failed|FAILED|PASSED"; } > "$OUT/summary.txt"
cat "$OUT/summary.txt"; echo "results: $OUT"
exit $RC
