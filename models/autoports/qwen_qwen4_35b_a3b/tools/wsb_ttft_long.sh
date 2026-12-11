#!/bin/bash
# Workstream B: served long-prompt TTFT (release served config as tools/wsb_c1.sh: 8 seats, max_model_len 524288,
# prefix caching, chunked prefill 8192, KV_LATE + PRESCALE) with needle requests (tools/long_request.py) of
# TTFT_TOKENS (default "32000 120000 240000") user-text tokens, the prefix cache reset before each, then one short
# request. Candidate env passes through (e.g. QSA_PF_SPARSE_MIN). Run from the repo root under devjob (SNAPSHOT=1):
#   bash .../tools/devjob.sh wsb_ttft 5400 bash models/autoports/qwen_qwen4_35b_a3b/tools/wsb_ttft_long.sh <out_dir>
set -u
RES=${1:-/tmp/wsb_ttft}; mkdir -p "$RES"
cd "$(dirname "$0")/../../../.." || exit 1
MD=$(pwd)/models/autoports/qwen_qwen4_35b_a3b
export MAXLEN_REAL=524288 MAXSEQS_REAL=8 HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-1800}
export QWEN4_KV_POOL_TOKENS=${QWEN4_KV_POOL_TOKENS:-563200}  # the release pool (dram_measured.json has no 524288 entry for this layout)
export QSA_PF_KV_LATE=${QSA_PF_KV_LATE:-1} QSA_PF_SDPA_PRESCALE=${QSA_PF_SDPA_PRESCALE:-1}
export EXTRA_SERVER_ARGS='--max-num-batched-tokens 8192'
export OUT=$RES/serve
EV="set -x; for n in ${TTFT_TOKENS:-32000 120000 240000}; do curl -s -X POST http://127.0.0.1:8000/reset_prefix_cache; python $MD/tools/long_request.py --url http://127.0.0.1:8000/v1 --tokens \$n --max-tokens 64 --out $RES/long.jsonl; done; curl -s -X POST http://127.0.0.1:8000/reset_prefix_cache; python $MD/tools/long_request.py --url http://127.0.0.1:8000/v1 --tokens 600 --max-tokens 64 --out $RES/long.jsonl"
export EVAL_CMD="$EV"
echo "[wsb_ttft] candidate env: $(env | grep -E '^(QMK_|QWEN4_|QSA_)' | tr '\n' ' ')"
bash $MD/tools/serve_run.sh --profile qwen4
rc=$?
grep -q -E 'TT_THROW|Timeout detected' $RES/serve/server.log 2>/dev/null && echo DEVJOB_UNCLEAN
exit $rc
