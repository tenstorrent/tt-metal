#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# Run on an allocated SC4 with a shared checkout and output directory.
set -eo pipefail
umask 077
case "$#:${1-}" in
    0:) export GLM54_PROMPTS=paris ;;
    1:--all) export GLM54_PROMPTS=all ;;
    *) echo "Usage: $0 [--all]" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
export TT_METAL_HOME=$(git -C "$here" rev-parse --show-toplevel)
cd "$TT_METAL_HOME"
export TT_METAL_RUNTIME_ROOT="$TT_METAL_HOME"
export PYTHONPATH="$TT_METAL_HOME:$TT_METAL_HOME/ttnn${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
unset PYTHONOPTIMIZE
: "${HOSTS:?Set HOSTS to four comma-separated Galaxy hosts}"
IFS=, read -ra nodes <<< "$HOSTS"
if [[ ${#nodes[@]} != 4 || $(printf '%s\n' "${nodes[@]}" | sort -u | wc -l) != 4 ]]; then
    echo "Expected four different Galaxy hosts" >&2
    exit 1
fi
root=/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-Cache
export GLM54_HF_MODEL="${GLM54_HF_MODEL:-$root/checkpoint-cd20088d}"
export PREFILL_TTNN_CACHE="${PREFILL_TTNN_CACHE:-$root/GLM-5.4-Cache-prefill}"
output="${GLM54_OUTPUT:-$TT_METAL_HOME/generated/glm54-capitals}"
mkdir -p "$output"
job=$(mktemp -d "$(realpath "$output")/run.XXXXXX")
echo "Run directory $job" >&2
git rev-parse HEAD > "$job/commit"
cd "$job"
echo "Checking the released checkpoint and fetching both gate projections" >&2
python3 "$here/prepare_reference.py" "$job" > reference.log

mgd="$TT_METAL_HOME/models/demos/common/prefill/runners/topology_configuration/ci/sc4_mgd.textproto"
export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0
echo "Running GLM-5.4 on $HOSTS. Follow progress with tail -f $job/run.log" >&2
timeout --signal=INT --kill-after=120 2100 python3 "$TT_METAL_HOME/ttnn/ttnn/distributed/ttrun.py" \
    --skip-executable-check --force-rediscovery --tcp-interface "${PREFILL_TCP_INTERFACE:-ens5f0np0}" \
    --mesh-graph-descriptor "$mgd" --hosts "$HOSTS" \
    --mpi-args "--bind-to none --tag-output --allow-run-as-root --wdir $TT_METAL_HOME -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x TT_METAL_HOME -x TT_METAL_RUNTIME_ROOT -x GLM54_HF_MODEL -x PREFILL_TTNN_CACHE -x GLM54_PROMPTS" \
    bash "$here/rank.sh" "$job" > run.log 2>&1 || {
        rc=$?
        tail -20 run.log >&2
        exit "$rc"
    }

echo "Checking gate outputs, logits and layer passes" >&2
python3 "$here/control.py" "$job" > control.log
python3 "$here/check_head.py" "$job" > head.log
python3 "$here/verify.py" "$job"
