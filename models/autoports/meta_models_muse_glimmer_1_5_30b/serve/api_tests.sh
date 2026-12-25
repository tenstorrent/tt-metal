#!/bin/bash
# api_tests.sh [--port N] [pytest args]: tt-inference-server's 22 API parameter tests against a running server.
# Thinking is turned off in the test requests only. Own venv and checkout under $W/work/serve/tis (created if missing).
set -eu
M=$(cd "$(dirname "$0")/.." && pwd); CK=$(cd "$M/../../.." && pwd); W=$(dirname "$CK")
PORT=${PORT:-8000}; [ "${1:-}" = --port ] && { PORT=$2; shift 2; }
COMMIT=b823d3c0b83b8836fdeed6e8a475a9fd9bdf9b5f
D=$W/work/serve/tis; T=$D/tt-inference-server; V=$D/venv
OUT=${OUT:-$W/work/serve/api/$(date -u +%m%d-%H%M%S)}; mkdir -p "$OUT"
[ -d "$T" ] || { git clone -q https://github.com/tenstorrent/tt-inference-server "$T"; git -C "$T" checkout -q $COMMIT; }
[ "$(git -C "$T" rev-parse HEAD)" = $COMMIT ] && [ -z "$(git -C "$T" status --porcelain --untracked-files=no)" ] || {
  echo "api_tests.sh: $T is not the clean pinned commit $COMMIT" >&2; exit 1; }
[ -x "$V/bin/pytest" ] || { "$CK/python_env/bin/uv" venv -q -p 3.12 "$V"
  "$CK/python_env/bin/uv" pip install -q -p "$V/bin/python" pytest pytest-asyncio requests pyjwt; }
cd "$T"
# A placeholder key: without one the suite's client looks for credentials in the environment.
env -u VIRTUAL_ENV -u JWT_SECRET OPENAI_API_KEY=none PYTHONPATH="$T" "$V/bin/python" -m pytest \
  llm_module/test_vllm_chat_completions.py -q -p no:cacheprovider \
  --endpoint-url "http://127.0.0.1:$PORT/v1/chat/completions" --model-name "${MODEL:-meta-models/Muse-Glimmer-1.5-30B}" \
  --output-path "$OUT" --task-name vllm_chat_completions --chat-template-kwargs '{"enable_thinking": false}' "$@" \
  > "$OUT/pytest.log" 2>&1 && rc=0 || rc=$?
grep -E "^(FAILED|ERROR)|passed|failed|error" "$OUT/pytest.log" | cut -c1-300 | tail -30
echo "report: $OUT/parameter_report_vllm_chat_completions.json (pytest exit $rc)"
exit $rc
