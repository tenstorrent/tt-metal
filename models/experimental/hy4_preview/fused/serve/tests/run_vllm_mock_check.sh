#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The engine class (generator_vllm_engine.py) under the REAL `vllm serve` and plugin, without the board: serve_vllm.sh
# on tt-metal's mock mesh (HY4_VLLM_MOCK=1: the plugin's worker opens a simulated 8x4 mesh, no lock) with the stand-in
# pool model (scripted_pool.ScriptedPoolModel), then vllm_check_scripted.py (every greedy request must get exactly
# the tokens its prompt determines), then one SIGTERM. About one minute.
#   run_vllm_mock_check.sh [plain | spec1 | spec3 | deal1 | deal3] [port]
#       plain: no drafts; specK: verify blocks, K drafts a conversation (blocks of up to 1 + K rows);
#       dealK: the row rule of a speculating launch (vllm_check_deal.py: the rows the class deals from the plugin's
#       output budgets against the serving loop's own Scheduler._layout, deal by deal)
# Needs the Python >= 3.11 build with vLLM and the plugin (serve_vllm.sh's HY4_KBUILD). Exit status: the check's.
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
MODE=${1:-plain}; PORT=${2:-18771}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=$(cd "$HERE/../../../../../.." && pwd)
BUILD=${HY4_KBUILD:-$HY4_HOST_ROOT/hy4/kernel/tt-metal-py312}
LOGS=${HY4_LOGS:-$HY4_HOST_ROOT/hy4/logs}
NAME=${NAME:-vllm_mock_check_$MODE}
# (keep_logits: the check's sampled request is to be sampled from the model's logits; a model without them answers
# it with its greedy tokens, and the class then declares greedy_tokens_only to the plugin)
ARGS='{"keep_logits": true, "pass_s": 0.002, "prefill_s": 0.02}'; EXTRA=()
case $MODE in
    plain) ;;
    spec1|spec3)
        K=${MODE#spec}
        ARGS='{"keep_logits": true, "draft_steps": 2, "pass_s": 0.002, "prefill_s": 0.02}'
        EXTRA=(--speculative-config "{\"method\": \"custom_class\", \"model\": \"vllm_tt_plugin.model_owned_drafter\", \"num_speculative_tokens\": $K}") ;;
    deal1|deal3)
        K=${MODE#deal}
        ARGS='{"draft_steps": 2, "pass_s": 0.01, "prefill_s": 0.02}'
        EXTRA=(--speculative-config "{\"method\": \"custom_class\", \"model\": \"vllm_tt_plugin.model_owned_drafter\", \"num_speculative_tokens\": $K}")
        export HY4_VLLM_DEAL_LOG=$LOGS/$NAME.deals.jsonl
        : > "$HY4_VLLM_DEAL_LOG" ;;
    *) echo "plain | spec1 | spec3 | deal1 | deal3"; exit 2 ;;
esac
HY4_VLLM_MOCK=1 HY4_VLLM_CLASS=engine HY4_VLLM_POOL_FRAMES=64 MAX_LEN=131072 HY4_VLLM_MODEL_ARGS=$ARGS \
    HY4_VLLM_MODEL=models.experimental.hy4_preview.fused.serve.scripted_pool:ScriptedPoolModel.on_mesh \
    "$HERE/../serve_vllm.sh" "$NAME" "$PORT" ${EXTRA[@]+"${EXTRA[@]}"} > "$LOGS/$NAME.out" 2>&1 &
SV=$!
until curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null; do
    kill -0 $SV 2>/dev/null || { echo "the server exited before it was ready: $LOGS/$NAME.log"; exit 1; }
    sleep 2
done
cd "$TREE" || exit 2
case $MODE in
    deal*) PYTHONPATH=$TREE "$BUILD/python_env/bin/python" -m models.experimental.hy4_preview.fused.serve.vllm_check_deal --base-url "http://127.0.0.1:$PORT" --deal-log "$HY4_VLLM_DEAL_LOG" ;;
    *) PYTHONPATH=$TREE "$BUILD/python_env/bin/python" -m models.experimental.hy4_preview.fused.serve.vllm_check_scripted --base-url "http://127.0.0.1:$PORT" ;;
esac
rc=$?
kill -TERM $SV; wait $SV
echo "[mock check $MODE] exit=$rc server status=$? log=$LOGS/$NAME.log"
exit $rc
