#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Soak ttnn.experimental.tile_hash on every chip of a host at once, one process per chip.
# usage: run_tile_hash_soak.sh [hashes per chip] [output dir]; run it from a built checkout with its venv active
set -uo pipefail
ITERATIONS=${1:-10000000}
OUT=${2:-generated/tile_hash_soak}
TEST=tests/ttnn/unit_tests/operations/experimental/test_tile_hash.py::test_tile_hash_is_deterministic
CHIPS=$(find /dev/tenstorrent -maxdepth 1 -name '[0-9]*' | wc -l)
export TT_METAL_HOME=${TT_METAL_HOME:-$PWD} PYTHONPATH=${PYTHONPATH:-$PWD}
export TT_METAL_OPERATION_TIMEOUT_SECONDS=60 OMP_NUM_THREADS=1 TILE_HASH_SOAK_ITERATIONS=$ITERATIONS
mkdir -p "$OUT"
# Local disk: parallel kernel builds into one shared cache fail.
LOCAL=$(mktemp -d)
trap 'rm -rf "$LOCAL"' EXIT

pids=()
for ((chip = 0; chip < CHIPS; chip++)); do
    mkdir -p "$LOCAL/$chip"
    TT_VISIBLE_DEVICES=$chip TT_METAL_CACHE=$LOCAL/$chip/cache TT_METAL_LOGS_PATH=$LOCAL/$chip \
        TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS=localhost:$((51000 + chip)) \
        pytest -p no:cacheprovider --timeout=0 --junitxml="$LOCAL/$chip/junit.xml" "$TEST" >"$OUT/chip$chip.log" 2>&1 &
    pids+=($!)
done

failed=0
for ((chip = 0; chip < CHIPS; chip++)); do
    wait "${pids[chip]}" && status=PASS || { status=FAIL; failed=$((failed + 1)); }
    echo "chip $chip $status $(grep -aoE '[0-9]+/[0-9]+ hashes, .*' "$OUT/chip$chip.log" | tail -1)"
done
echo "$((CHIPS - failed))/$CHIPS chips passed, logs in $OUT"
[ "$CHIPS" -gt 0 ] && [ "$failed" = 0 ]
