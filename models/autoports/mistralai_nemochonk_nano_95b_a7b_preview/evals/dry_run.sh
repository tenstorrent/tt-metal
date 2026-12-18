#!/bin/bash
# End-to-end dry run against the local stub (no model, no device): GPQA-10, then SWE smoke task with the gold patch applied by the stub agent.
set -euo pipefail
E="$(cd "$(dirname "$0")" && pwd)"; PY=/home/ttuser/bringup-nemochonk-claude/evalenv/bin/python; R=/home/ttuser/bringup-nemochonk-claude/evaldata/runs
$PY "$E/stub_server.py" --port 8099 --truncate-every 7 & s1=$!
$PY "$E/stub_server.py" --port 8098 --swe-gold --latency 0.1 & s2=$!
trap 'kill $s1 $s2' EXIT; sleep 3
$PY "$E/gpqa_eval.py" --base-url http://127.0.0.1:8099/v1 --model stub-model --set gpqa10 --out $R/dry-gpqa10-$$ | tail -5
$PY "$E/run_swe.py" all --base-url http://127.0.0.1:8098/v1 --model stub-model --set swe-smoke --workers 1 --out $R/dry-swe-$$ | tail -12
