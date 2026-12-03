#!/bin/bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# elfcmp.sh <arch> <node-file> <tree-a> <tree-b> <out-dir>
# Build one perf test node on two tt-metal trees (compile only, asserts off, L1_TO_L1), disassemble
# the three TRISC ELFs and compare their .text. Each tree needs tt_metal/tt-llk/tests set up
# (sfpi + venv). Compare the .dis files with fdiff.py.
set -u
arch=$1 node=$(cat "$2") A=$3 B=$4 O=$5
mkdir -p "$O"
for t in "$A" "$B"; do
  n=$(basename "$t")
  ( export CHIP_ARCH=$arch TT_LLK_DISABLE_ASSERTS=1 LLK_PERF_RUN_TYPES=L1_TO_L1 RUNNER_TEMP=$O/build-$n
    cd "$t/tt_metal/tt-llk/tests/python_tests" && pytest -q --compile-producer -p no:cacheprovider "$node" > "$O/build-$n.log" 2>&1
    echo "rc=$?" >> "$O/build-$n.log" )
done
OD=$(ls "$A"/tt_metal/tt-llk/tests/sfpi/compiler/bin/*objdump | head -1); OC=${OD%objdump}objcopy
for e in unpack math pack; do
  for t in "$A" "$B"; do
    n=$(basename "$t"); f=$(find "$O/build-$n" -path "*sources*" -name $e.elf | head -1)
    "$OD" -d -C "$f" > "$O/$n.$e.dis"; "$OC" -O binary --only-section=.text "$f" "$O/$n.$e.text"
  done
  cmp -s "$O/$(basename "$A").$e.text" "$O/$(basename "$B").$e.text" && r=same || r=DIFF
  echo "$e .text $r" | tee -a "$O/summary.txt"
done
