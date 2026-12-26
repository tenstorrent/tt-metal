#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(dirname "$0")
bash "$here/serve.sh" --standin &
server=$!
cleanup() {
    if kill -0 "$server" 2>/dev/null; then
        kill -INT "$server"
        wait "$server" || true
    fi
}
trap cleanup EXIT
for ((i=0;i<180;i++)); do
    kill -0 "$server" 2>/dev/null || { wait "$server"; exit 1; }
    if curl -fs http://127.0.0.1:8394/health >/dev/null; then
        "$TT_METAL_HOME/python_env/bin/python" -m models.autoports.nemotron_cascade.serving.check --served
        "$TT_METAL_HOME/python_env/bin/python" "$here/measure.py" standin "$PWD" "$PWD/standin.jsonl"
        exit
    fi
    sleep 1
done
echo 'Stand-in readiness deadline exceeded' >&2
exit 1
