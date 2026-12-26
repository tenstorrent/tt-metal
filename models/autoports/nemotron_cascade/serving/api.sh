#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
revision=b823d3c0b83b8836fdeed6e8a475a9fd9bdf9b5f
suite=${CASCADE_API_HOME:?set CASCADE_API_HOME to an isolated suite directory}
out=$(realpath -m "${1:?output directory}")
mkdir -p "$out"
if [[ ! -d "$suite/api" ]]; then
    git -c credential.helper= clone --no-checkout https://github.com/tenstorrent/tt-inference-server "$suite/api"
    git -C "$suite/api" checkout --detach "$revision"
    uv venv --python 3.12 "$suite/venv"
    uv pip install --python "$suite/venv/bin/python" pytest==9.2.0 pytest-asyncio==1.5.0 requests==2.34.2 pyjwt==2.15.1
fi
cd "$suite/api"
[[ $(git rev-parse HEAD) == "$revision" ]]
git diff --exit-code HEAD
base=http://127.0.0.1:8394/v1
if [[ ${2:-} == --collect-only ]]; then
    opts=(--collect-only)
else
    opts=()
    curl -fsS "$base/models" | "$suite/venv/bin/python" -c \
        'import sys,json; assert json.load(sys.stdin)["data"][0]["id"] == "nemotron-cascade-3"'
fi
PYTHONPATH=$PWD "$suite/venv/bin/python" -m pytest llm_module/test_vllm_chat_completions.py -q \
    --endpoint-url "$base/chat/completions" --model-name nemotron-cascade-3 \
    --output-path "$out" --task-name vllm_chat_completions --chat-template-kwargs '{"enable_thinking":false}' "${opts[@]}"
