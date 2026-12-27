#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# One immutable set of inputs mounted at the same path on the scheduler and the SC1 worker.
set -euo pipefail
: "${M5_FLASH_CI_ROOT:?Set M5_FLASH_CI_ROOT to a staged Flash input directory}"
: "${PREFILL_SUMMARIES:?Set the Blaze evidence directory}"
[[ "$M5_FLASH_CI_ROOT" = /* ]] || { echo "Flash needs an absolute CI input path" >&2; exit 2; }
cd "$(dirname "$0")/../../../.."
export TT_METAL_HOME="$PWD"
export M5_CHECKPOINT="$M5_FLASH_CI_ROOT/checkpoint"
export PREFILL_TTNN_CACHE="${PREFILL_TTNN_CACHE:-$M5_FLASH_CI_ROOT/ttnn_cache}"
export TT_D_GEN_HOME="$M5_FLASH_CI_ROOT/tt-d-gen"

check_file() {
    [[ -s "$1" ]] || { echo "Missing Flash input $1" >&2; exit 2; }
}
check_file "$M5_CHECKPOINT/config.json"
check_file "$M5_CHECKPOINT/model.safetensors.index.json"
case "${1:-}" in
    blocks)
        [[ $# -eq 1 ]] || { echo "blocks runs on both halves without a variant" >&2; exit 2; }
        [[ -d "$TT_D_GEN_HOME" ]] || { echo "blocks needs the tt-d-gen checkout" >&2; exit 2; }
        mkdir -p "$PREFILL_SUMMARIES/pcc"
        exec bash models/demos/nemochonk_flash_422b_a24b_preview/scripts/verify.sh "$PREFILL_SUMMARIES/pcc/flash-blocks"
        ;;
    accuracy) config=sc1_4x4; tokens=${PREFILL_REQUEST_LEN:-7680} ;;
    perf)
        config=sc1_4x4_perf
        tokens=${PREFILL_REQUEST_LEN:-56320}
        if [[ "$tokens" == 1044480 ]]; then config=sc1_4x4_perf_1020k; fi
        ;;
    *) echo "Expected blocks, accuracy or perf" >&2; exit 2 ;;
esac
shift
[[ "$tokens" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive request length" >&2; exit 2; }
if (( $# != 0 )) && [[ $# != 2 || "$1" != --variant || "${2:-}" != packed ]]; then
    echo "Use --variant packed for F4" >&2; exit 2
fi
export PREFILL_HF_MODEL="$M5_CHECKPOINT"
export PREFILL_TRACE_DIR="$M5_FLASH_CI_ROOT/gold$tokens"
check_file "$PREFILL_TRACE_DIR/metadata.json"
python3 - "$PREFILL_SUMMARIES" "$PREFILL_TRACE_DIR" "$tokens" "$config" <<'PY'
import json
import os
import sys
from pathlib import Path

from models.demos.nemochonk_flash_422b_a24b_preview.tt.validation import check_blaze_inputs

identity = check_blaze_inputs(
    sys.argv[1], sys.argv[2], int(sys.argv[3]), accuracy=sys.argv[4] == "sc1_4x4", checkpoint=os.environ["M5_CHECKPOINT"]
)
output = Path(sys.argv[1]) / "flash-inputs.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(identity, indent=2) + "\n")
print(f"Flash prompt {identity['tokens']} tokens, SHA256 {identity['token_ids_sha256']}")
PY
exec bash models/demos/common/prefill/runners/ci/run_multirank_pcc.sh mistral_5_flash "$config" "$@"
