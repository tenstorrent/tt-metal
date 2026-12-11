#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Noise band: 1.0 against 1.0 (identical A and B) on a matmul, an SDPA-sized op, an eltwise and a layernorm, after a
# board reset, interleaved A B A B with REPEATS per side, ROUNDS rounds; then `timing.py band`.
# Usage: noise_band.sh OUT_DIR [COMPILER] (inside `regen board run`; PYTHON=python with ttnn; ROUNDS=3 REPEATS=5)
set -eu
OUT=${1:?usage: noise_band.sh OUT_DIR [COMPILER]}
COMPILER=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
C=$HERE/../compare/cases/examples.py
mkdir -p "$OUT"
"$PY" "$HERE/timing.py" kernel --switch '' ${COMPILER:+--compiler "$COMPILER"} --rounds "${ROUNDS:-3}" \
  --repeats "${REPEATS:-5}" --iters "${ITERS:-3}" --out-dir "$OUT" \
  --case "$C:matmul" --case "$C:sdpa" --case "$C:add" --case "$C:layernorm"
"$PY" "$HERE/timing.py" band --in "$OUT/matmul.json" "$OUT/sdpa.json" "$OUT/add.json" "$OUT/layernorm.json" \
  --out "$OUT/noise_band.json"
