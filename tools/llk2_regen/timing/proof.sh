#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Proof of the timing tool: the 1.0-vs-1.0 noise band (noise_band.sh), then two A-vs-B measurements that do differ
# (kernel level: ttnn.matmul HiFi4 vs LoFi through a stand-in env switch; op level: the harness matmul kernel HiFi4
# vs HiFi2 through generic_op), each interleaved A B A B after a reset.
# Usage: proof.sh OUT_DIR [COMPILER]   (inside `regen board run`; PYTHON=python with ttnn)
set -eu
OUT=${1:?usage: proof.sh OUT_DIR [COMPILER]}
COMPILER=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
C=$HERE/../compare/cases/examples.py
"$HERE/noise_band.sh" "$OUT/noise" "$COMPILER"
"$PY" "$HERE/timing.py" kernel ${COMPILER:+--compiler "$COMPILER"} --case "$C:matmul_fidelity" \
  --switch REGEN_DEMO_FIDELITY --b-env REGEN_DEMO_FIDELITY=LoFi --out "$OUT/kernel_matmul_hifi4_vs_lofi.json"
"$PY" "$HERE/timing.py" op ${COMPILER:+--compiler "$COMPILER"} --spec "$HERE/../compare/specs/matmul_bf16.json" \
  --b '{"math_fidelity": "HiFi2"}' --out "$OUT/op_matmul_hifi4_vs_hifi2.json"
