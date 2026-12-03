#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# tests/test_generator_vllm_plugin.py: the Hy4 vLLM model class driven by the plugin's own code, on the host.
# It needs vLLM and vllm_tt_plugin, which the Hy4 environment does not have: this runs it with the MiMo tree's
# environment (vLLM 0.31.0 "empty" build) and the plugin checkout's sources, with the plugin's ttnn STUB first on the
# path (tests/host-stubs: no real ttnn is imported, no device can be opened), offline.
#   run_plugin_tests.sh [pytest arguments]
# Env: PLUGIN (default $HY4_HOST_ROOT/mm/plugin-dev), PLUGIN_PY (default $HY4_HOST_ROOT/mm/tt-metal/python_env/bin/python)
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=$(cd "$HERE/../../../../../.." && pwd)
PLUGIN=${PLUGIN:-$HY4_HOST_ROOT/mm/plugin-dev}
PY=${PLUGIN_PY:-$HY4_HOST_ROOT/mm/tt-metal/python_env/bin/python}
[ -d "$PLUGIN/tests/host-stubs/ttnn" ] || { echo "no ttnn stub under $PLUGIN/tests/host-stubs" >&2; exit 2; }
cd "$TREE"
exec env -i PATH=/usr/bin:/bin HOME="${TMPDIR:-/tmp}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 \
    NO_PROXY=127.0.0.1,localhost PYTHONPATH="$PLUGIN/tests/host-stubs:$PLUGIN/src:$TREE" \
    "$PY" -m pytest -c /dev/null --noconftest -p no:cacheprovider --rootdir "${TMPDIR:-/tmp}" -q \
    "$HERE/test_generator_vllm_plugin.py" "$@"
