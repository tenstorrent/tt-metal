#!/bin/bash
# tt-inference-server's 22 API parameter tests against a running server.   api_tests.sh [--port N] [pytest args]
# Thinking is off in these requests only (chat_template_kwargs); the server's default keeps it on.
set -u
WORK=$(cd "$(dirname "$0")/../../../../../.." && pwd)/work
PORT=8000; [ "${1:-}" = --port ] && { PORT=$2; shift 2; }
SUITE=$WORK/tt-inference-server; VENV=$WORK/venvs/api-tests; OUT=${HY41_API_OUT:-$WORK/serve/$PORT/api}
[ -d "$SUITE" ] || git clone --depth 1 https://github.com/tenstorrent/tt-inference-server "$SUITE" || exit 1
if [ ! -x "$VENV/bin/pytest" ]; then uv venv -q "$VENV" && uv pip install -q --python "$VENV/bin/python" pytest pytest-asyncio requests pyjwt || exit 1; fi
mkdir -p "$OUT"; cd "$SUITE" || exit 1
echo "suite commit $(git rev-parse HEAD), local changes: $(git status --porcelain | wc -l)"
PYTHONPATH=$SUITE "$VENV/bin/python" -m pytest llm_module/test_vllm_chat_completions.py -q -p no:cacheprovider \
  --endpoint-url "http://127.0.0.1:$PORT/v1/chat/completions" --model-name tencent/Hy4.1-flash \
  --output-path "$OUT" --task-name vllm_chat_completions \
  --chat-template-kwargs '{"reasoning_effort":"no_think"}' "$@" >"$OUT/pytest.log" 2>&1
RC=$?; grep -E "^(PASSED|FAILED|ERROR)|passed|failed" "$OUT/pytest.log" | cut -c1-300 | tail -30; echo "log $OUT/pytest.log"; exit $RC
