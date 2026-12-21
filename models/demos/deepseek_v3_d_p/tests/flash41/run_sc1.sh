#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
# Run one SC1 item from the root of the integration checkout. Never reuse results.
set -euo pipefail
if [[ $# != 3 || ! $1 =~ ^(regression|timing|probes|direct|workload|packed)$ || ! $2 =~ ^(eager|trace)$ ]]; then
    echo "Usage: $0 regression|timing|probes|direct|workload|packed eager|trace NEW_RESULT_DIR" >&2
    exit 2
fi
if [[ $1 == packed && $2 != trace ]]; then
    echo "The packed trace job runs its own eager comparison" >&2
    exit 2
fi
: "${DSV41_HF:?set Flash checkpoint}" "${SC1_CACHE:?set prepared cache}" "${DSV41_GOLDEN_CHUNK:?set reference chunk_10}"
if [[ -n ${TT_METAL_MOCK_CLUSTER_DESC_PATH:-} ]]; then
    echo "SC1 hardware tests require a real Galaxy" >&2
    exit 2
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" TT_METAL_HOME="$PWD" HF_HUB_OFFLINE=1
export FLASH_SC1_REQUIRED=1 PYTHONUNBUFFERED=1 TT_METAL_TRACE_ALLOC_TRACKING=1
if [[ $1 == workload ]]; then
    case ${FLASH_SC1_WORKLOAD:-} in
        fresh|turns|resumed|sustained|limit|capacity) ;;
        *) echo "Set FLASH_SC1_WORKLOAD to fresh, turns, resumed, sustained, limit or capacity" >&2; exit 2 ;;
    esac
    test -r "$DSV41_GOLDEN_CHUNK/../../s524288_c2048_o0/metadata.json"
fi
tests=models/demos/deepseek_v3_d_p/tests
unset FLASH_SC1_DIRECT_DIAGNOSTIC
if [[ $1 == probes || $1 == direct ]]; then
    export FLASH_SC1_PROBE_IDS="${FLASH_SC1_PROBE_IDS:-/mnt/models/agentic-prefill-goldens/deepseek-ai/DeepSeek-V4.1-Flash/wikitext-2-raw-v1-train.tokens.safetensors}"
    printf '%s  %s\n' 8dc397f07678eaa1e530718d09fcd6653e7fc0c2d0ca227e245870c5dda194e7 "$FLASH_SC1_PROBE_IDS" | sha256sum --check
fi
case_name=$1
if [[ $1 == direct ]]; then
    export FLASH_SC1_DIRECT_DIAGNOSTIC=1
    case_name=probes
fi
if [[ $1 == workload && ${FLASH_SC1_WORKLOAD:-} == capacity ]]; then
    case_name=capacity
fi
item="$tests/flash41/test_flash41_sc1.py::test_stage_${case_name}[blackhole-mesh_device0-device_params0-${2}]"
mkdir -- "$3"
export FLASH_SC1_METRICS_DIR
FLASH_SC1_METRICS_DIR=$(realpath "$3")
out=$FLASH_SC1_METRICS_DIR
exec > >(tee "$out/run.log") 2>&1
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git rev-parse HEAD
    git status --short
else
    echo "Build revision ${GITHUB_SHA:-unavailable in installed artifact}"
fi
date -u
echo "$item"
free -h
(
    export TT_METAL_MOCK_CLUSTER_DESC_PATH="$PWD/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_galaxy.yaml"
    PREFILL_HF_MODEL="$DSV41_HF" python3 -m models.demos.deepseek_v3_d_p.tt.deepseek_v41.prepare_cache
    python3 "$tests/flash41/check_reference.py"
)
scripts/run_safe_pytest.sh --run-all "$item" -vv -s --durations=0 --junitxml="$out/result.xml"
python3 - "$out/result.xml" <<'PY'
import sys
from xml.etree import ElementTree

cases = ElementTree.parse(sys.argv[1]).findall(".//testcase")
if len(cases) != 1 or any(c.find(tag) is not None for c in cases for tag in ("skipped", "failure", "error")):
    raise SystemExit("Expected exactly one passing Flash SC1 item")
PY
if [[ $1 == workload ]]; then
    test -s "$out/workload.json"
fi
if [[ $1 == timing || $case_name == probes ]]; then
    ci=models/demos/common/prefill/runners/ci
    expected=$(python3 "$tests/flash41/metrics.py" "$case_name")
    read -ra gate <<< "$expected"
    if [[ $1 == probes && ${FLASH_SC1_REQUIRE_BASELINE:-0} == 1 ]]; then
        gate+=(--table "$ci/perf_baselines.json" --model flash41 --config "sc1_$2" --require-baseline 1)
    fi
    python3 "$ci/perf_gate.py" "$out/$2.json" --require 1 "${gate[@]}"
fi
date -u
