#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# run_gpqa.py with the eval environment's interpreter (openbench, inspect-ai, datasets, httpx).
#   run_gpqa.sh --base-url http://127.0.0.1:18750/v1 --out $HY4_HOST_ROOT/hy4/serve_runs/gpqa_<name> [...]
#   run_gpqa.sh --diff <run dir A> <run dir B>
# Env: EVALENV (default $HY4_HOST_ROOT/mm/evalenv), HF_HOME (the datasets cache that holds nmayorga7/gpqa_diamond;
# default $HY4_HOST_ROOT/datasets/hf). The data is read offline; nothing is downloaded.
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVALENV=${EVALENV:-$HY4_HOST_ROOT/mm/evalenv}
export HF_HOME=${HF_HOME:-$HY4_HOST_ROOT/datasets/hf}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
exec "$EVALENV/bin/python" -I "$HERE/run_gpqa.py" "$@"
