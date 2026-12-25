#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# Builds everything the evals need, pinned: venvs, benchmark checkouts, the drawn tasks, datasets, images.
# Idempotent. Usage: evals/setup.sh   (EVALS_WORK overrides the work folder)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
W=${EVALS_WORK:-$(dirname "$REPO")/work/evals}
UV=${UV:-$REPO/python_env/bin/uv}
export UV_CACHE_DIR=$W/uvcache
# GPQA is gated: huggingface_hub uses the host's own login, wherever HF_HOME points.
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
mkdir -p "$W"/{src,venvs,data,results}

venv() { # name, packages...
    local v=$W/venvs/$1; shift
    [ -x "$v/bin/python" ] || "$UV" venv -q --python 3.12 "$v"
    "$UV" pip install -q --python "$v/bin/python" --exclude-newer 2026-12-22T00:00:00Z "$@"
}
venv harbor harbor==0.31.0 litellm==1.114.2
# mini-swe-agent and litellm here are the versions the task containers install (harbor_agent.py); used by the tests.
venv evals mini-swe-agent==2.4.6 'litellm[mcp]==1.114.2' orjson fastapi aiohttp pandas pyarrow huggingface_hub \
    transformers jinja2 pyyaml

checkout() { # folder, repo, commit
    [ -d "$W/src/$1" ] || git clone -q --filter=blob:none "https://github.com/$2" "$W/src/$1"
    git -C "$W/src/$1" checkout -q "$3"
}
checkout deep-swe datacurve-ai/deep-swe 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea
checkout terminal-bench-2-1 harbor-framework/terminal-bench-2-1 12b7565679ce5006230b820666353673a133db93
checkout SWE-bench_Pro-os scaleapi/SWE-bench_Pro-os 66f92766bba642462d4bbe5479e83f91f9211862

"$W/venvs/evals/bin/python" "$HERE/pick_tasks.py" "$W/src"
"$W/venvs/evals/bin/python" "$HERE/prepare.py" "$W"
