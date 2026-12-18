#!/bin/bash
# tt-inference-server's 22 vLLM API parameter tests against a live server.
# usage: api_tests.sh PORT SERVED_MODEL_NAME OUTDIR [extra pytest args]
# Needs ext2/apitest-venv and ext2/tt-inference-server (clone depth 1; commit recorded in serving/STACK.md).
# A thinking model needs its switch: set CHAT_TEMPLATE_KWARGS in the suite config if the model thinks by default.
set -eu
PORT=$1; NAME=$2; OUT=$3; shift 3
ROOT=/home/ttuser/bringup-nemochonk-claude/ext2
mkdir -p "$OUT"
source $ROOT/apitest-venv/bin/activate
cd $ROOT/tt-inference-server
PYTHONPATH=$PWD:${PYTHONPATH:-} python -m pytest llm_module/test_vllm_chat_completions.py -q -p no:cacheprovider \
  --endpoint-url http://127.0.0.1:$PORT/v1/chat/completions --model-name "$NAME" \
  --output-path "$OUT" --task-name vllm_chat_completions "$@" 2>&1 | tail -80
