#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# run_gpqa.py with the eval environment's interpreter (openbench, inspect-ai, datasets, httpx).
#   run_gpqa.sh --base-url http://127.0.0.1:18750/v1 --out /mnt/data/zni/hy4/serve_runs/gpqa_<name> [...]
#   run_gpqa.sh --diff <run dir A> <run dir B>
# Env: EVALENV (default /mnt/data/zni/mm/evalenv), HF_HOME (the datasets cache that holds nmayorga7/gpqa_diamond;
# default /mnt/data/zni/datasets/hf). The data is read offline; nothing is downloaded.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVALENV=${EVALENV:-/mnt/data/zni/mm/evalenv}
export HF_HOME=${HF_HOME:-/mnt/data/zni/datasets/hf}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
exec "$EVALENV/bin/python" -I "$HERE/run_gpqa.py" "$@"
