#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# Run inside job.py's immutable server snapshot. launch.py also supports an
# earlier server revision and reaps our containers after a watchdog kill.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model="$PWD/models/autoports/nemotron_cascade"
python="$TT_METAL_HOME/python_env/bin/python"
read -r server_rev _ < job.log
harness=${CASCADE_HARNESS_REV:-$server_rev}
[[ $server_rev =~ ^[a-f0-9]{40}$ && $harness =~ ^[a-f0-9]{40}$ ]]
cmp "$here/tasks.json" "$model/evals/tasks.json"
(( $# > 0 )) || { echo "Expected at least one suite" >&2; exit 2; }
declare -A users=([gpqa10]=7 [gpqa198]=7 [swe2]=1 [swe30]=6 [terminal]=1 [tau]=6)
for suite in "$@"; do
    case "$suite" in
        gpqa10|gpqa198|swe2|swe30|terminal|tau) ;;
        *) echo "Unknown suite $suite" >&2; exit 2 ;;
    esac
    [[ ! -e "$PWD/$suite" ]]
done
# Check the port before creating the server. Do not use a pre-existing service.
"$python" - <<'PY'
import socket
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 8394))
PY
printf 'server %s\nharness %s\nstarted %s\n' "$server_rev" "$harness" "$(date -u +%FT%TZ)" > evaluator.txt
# The recorder writes buffered event records without new device fences.
export CASCADE_PROFILE_DECODE=1 CASCADE_PROFILE_PREFILL=1 CASCADE_PROFILE_PREFILL_EVENTS=1
suites=("$@")
bash "$model/serving/serve.sh" --prefix &
server=$!
cleanup() {
    rc=$?
    trap - EXIT INT TERM
    if kill -0 "$server" 2>/dev/null; then
        kill -INT "$server" || true
    fi
    shutdown=0
    wait "$server" || shutdown=$?
    printf 'server_exit %d\nfinished %s\n' "$shutdown" "$(date -u +%FT%TZ)" >> evaluator.txt
    if (( shutdown != 0 && shutdown != 130 && rc == 0 )); then rc=$shutdown; fi
    # Parse only after the event stream has flushed. One trace can cover
    # multiple suites, each delimited by its own monotonic timestamps.
    for suite in "${suites[@]}"; do
        if [[ -s "$suite/score.json" ]]; then
            "$python" "$here/accounting.py" "$suite" > "$suite/accounting.json" || rc=1
            "$python" "$here/traffic.py" "$suite" > "$suite/traffic.json" || rc=1
        fi
    done
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
until curl -q -fs --max-time 5 --noproxy '*' http://127.0.0.1:8394/health >/dev/null; do
    kill -0 "$server" 2>/dev/null || exit 1
    sleep 1
done
status=0
for suite in "$@"; do
    kill -0 "$server" 2>/dev/null || exit 1
    echo "Starting $suite with ${users[$suite]} users at $(date -u +%FT%TZ)"
    "$python" "$here/evaluate.py" "$suite" --counts "$PWD/sampling_counts.bin" \
        --users "${users[$suite]}" --out "$PWD/$suite" --harness-git "$harness" \
        2>&1 | tee "$suite.log" || status=1
    if [[ -s "$suite/summary.json" ]]; then
        "$python" "$here/score.py" "$suite" | tee "$suite/score.json" || status=1
        "$python" "$here/progress.py" "$suite" > "$suite/response_summary.json" || status=1
        if [[ $suite == gpqa* ]]; then
            "$python" "$here/review_gpqa.py" "$suite" > "$suite/grading_audit.json" || status=1
        fi
        if [[ $suite == swe* ]]; then
            "$python" "$here/review_swe.py" "$suite" > "$suite/swe_review.json" || status=1
        fi
    else
        status=1
    fi
    echo "Finished $suite at $(date -u +%FT%TZ)"
done
exit "$status"
