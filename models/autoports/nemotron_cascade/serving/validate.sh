#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# job.py starts us in a unique snapshot directory. Keep outputs next to its log.
set -euo pipefail
here=$(dirname "$0")
python="$TT_METAL_HOME/python_env/bin/python"
if (( $# == 0 )); then
    set -- chat point cache api
fi
mode=--prefix
for test_name in "$@"; do
    case "$test_name" in
        chat|point|cache|mixed|quick-sweep|sweep|probe|packed|burst) ;;
        replay)
            [[ $# == 1 && ! -e teacher-plan.jsonl ]] || {
                echo "Run replay alone in a fresh job" >&2
                exit 2
            }
            cp "${CASCADE_REPLAY_PLAN:?set path to the frozen plan}" teacher-plan.jsonl
            mode=--teacher-replay
            ;;
        api) : "${CASCADE_API_HOME:?set to the isolated directory used by api.sh}" ;;
        *) echo "Unknown test $test_name" >&2; exit 2 ;;
    esac
done
bash "$here/serve.sh" "$mode" &
server=$!
shutdown_server() {
    if kill -0 "$server" 2>/dev/null; then
        kill -INT "$server"
        wait "$server"
    fi
}
trap shutdown_server EXIT
until curl -fs http://127.0.0.1:8394/health >/dev/null; do
    kill -0 "$server" 2>/dev/null || { wait "$server"; exit 1; }
    sleep 1
done
status=0
for test_name in "$@"; do
    kill -0 "$server" 2>/dev/null || { wait "$server"; exit 1; }
    cmd=("$python" "$here/measure.py" "$test_name" "$PWD" "$PWD/$test_name.jsonl")
    if [[ -n ${CASCADE_POINT_SEED:-} && $test_name =~ ^(point|quick-sweep|sweep)$ ]]; then
        cmd+=(--prompt-seed "$CASCADE_POINT_SEED")
    fi
    if [[ $test_name == chat ]]; then
        cmd=("$python" -m models.autoports.nemotron_cascade.serving.check_chat)
    elif [[ $test_name == probe && -n ${CASCADE_PROBE_BASELINE:-} ]]; then
        cmd+=(--baseline "$CASCADE_PROBE_BASELINE")
    elif [[ $test_name == burst ]]; then
        cmd=("$python" -m models.autoports.nemotron_cascade.serving.burst_probe run "$PWD")
    elif [[ $test_name == replay ]]; then
        cmd=("$python" -m models.autoports.nemotron_cascade.serving.replay replay)
    elif [[ $test_name == api ]]; then
        cmd=(bash "$here/api.sh" "$PWD/api")
    fi
    date -u
    "$python" "$here/phase.py" "$test_name"
    test_status=0
    "${cmd[@]}" 2>&1 | tee "$test_name.log" || test_status=$?
    if (( test_status != 0 )); then status=1; fi
    "$python" "$here/phase.py" "$test_name" "$test_status"
    date -u
done
if [[ ${CASCADE_COMPARE_GENERATOR:-0} == 1 && -f probe.jsonl ]]; then
    shutdown_server
    trap - EXIT
    # The outer runner inspects job.log only after this script exits.
    # Do the same forced-worker check before opening the fabric again.
    "$python" - <<'CHECK'
from pathlib import Path
from models.autoports.nemotron_cascade.job import check, unclean

if unclean(0, Path("job.log")):
    raise SystemExit("EngineCore was killed before TT teardown. Returning to the device runner.")
check()
CHECK
    "$python" -m models.autoports.nemotron_cascade.serving.check_generator "$PWD/probe.jsonl" 2>&1 | tee generator.log || status=1
fi
exit "$status"
