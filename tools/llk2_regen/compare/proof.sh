#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Proof of the compare harness: 1.0 against itself passes bit-exact, known-bad variants fail at the default
# tolerances, and a legitimate small difference (HiFi4 vs HiFi2 matmul) is reported with sensible metrics.
# Usage: proof.sh OUT_DIR   (run inside `regen board run`; needs ttnn on PYTHON, default python3)
set -u
OUT=${1:?usage: proof.sh OUT_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
CMP="$PY $HERE/compare.py"
S=$HERE/specs
C=$HERE/cases/examples.py
mkdir -p "$OUT"
fails=0
# expect NAME EXPECTED_RC CMD...: run, compare the exit status (0 pass, 1 fail, 2 error) with the expectation
expect() {
  local name=$1 want=$2
  shift 2
  echo "=== $name (expect rc $want)"
  "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  grep -E '^(  failed|\[out|[a-z_0-9]+: (PASS|FAIL|ERROR)|note:|wrote)' "$OUT/$name.log"
  if [ "$rc" = "$want" ] || { [ "$want" = "0|1" ] && [ "$rc" -le 1 ]; }; then echo "OK   $name rc=$rc"; else echo "BAD  $name rc=$rc want=$want"; fails=$((fails + 1)); fi
  echo "$name rc=$rc want=$want" >> "$OUT/summary.txt"
}
: > "$OUT/summary.txt"
BIT='{"bit_exact": true, "pcc": 0.9999, "max_rel": 0.01, "ulp": 0, "nonfinite": 0}'
# 1. 1.0 vs itself: bit exact (op level)
expect op_sub_self 0 $CMP op --spec $S/eltwise_sub_bf16.json --tol "$BIT" --out $OUT/op_sub_self.json
expect op_matmul_self 0 $CMP op --spec $S/matmul_bf16.json --tol "$BIT" --out $OUT/op_matmul_self.json
expect op_mul_bfp8_special_self 0 $CMP op --spec $S/eltwise_mul_bfp8.json --tol "$BIT" --out $OUT/op_mul_bfp8_special_self.json
expect op_reduce_row_self 0 $CMP op --spec $S/reduce_row_bf16.json --tol "$BIT" --out $OUT/op_reduce_row_self.json
# 2. negative controls at the default op tolerances
expect neg_sub_swapped_operands 1 $CMP op --spec $S/eltwise_sub_bf16.json \
  --b '{"defines": {"OP_SUB": "1", "SWAP_OPERANDS": "1"}}' --out $OUT/neg_sub_swapped_operands.json
expect neg_matmul_lofi 1 $CMP op --spec $S/matmul_bf16.json --b '{"math_fidelity": "LoFi"}' --out $OUT/neg_matmul_lofi.json
expect neg_sub_vs_add 1 $CMP op --spec $S/eltwise_sub_bf16.json --b '{"defines": {"OP_SUB": null, "OP_ADD": "1"}}' \
  --out $OUT/neg_sub_vs_add.json
# 3. a small legitimate difference: reported with its metrics; pass or fail both accepted (no crash)
expect op_matmul_hifi4_vs_hifi2 '0|1' $CMP op --spec $S/matmul_bf16.json --b '{"math_fidelity": "HiFi2"}' \
  --out $OUT/op_matmul_hifi4_vs_hifi2.json
# 4. kernel level: a real ttnn op, switch toggled in one process
expect kernel_matmul_switch_noop 0 $CMP kernel --case $C:matmul_fidelity --tol "$BIT" --out $OUT/kernel_matmul_switch_noop.json
expect kernel_matmul_hifi4_vs_hifi2 '0|1' $CMP kernel --case $C:matmul_fidelity --switch REGEN_DEMO_FIDELITY \
  --b-env REGEN_DEMO_FIDELITY=HiFi2 --out $OUT/kernel_matmul_hifi4_vs_hifi2.json
expect neg_kernel_matmul_lofi 1 $CMP kernel --case $C:matmul_fidelity --switch REGEN_DEMO_FIDELITY \
  --b-env REGEN_DEMO_FIDELITY=LoFi --out $OUT/neg_kernel_matmul_lofi.json
echo "proof: $fails unexpected result(s)" | tee -a "$OUT/summary.txt"
exit $((fails > 0))
