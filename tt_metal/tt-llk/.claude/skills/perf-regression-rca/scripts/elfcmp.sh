#!/bin/bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# elfcmp.sh <arch> <node-file> <tree-a> <tree-b> <out-dir>
# Build one perf test node on two tt-metal trees (compile only, asserts off, L1_TO_L1), disassemble
# the three TRISC ELFs and compare their .text. <node-file> holds exactly one pytest node id. Each
# tree needs tt_metal/tt-llk/tests set up (sfpi + tests/.venv). Compare the .dis files with fdiff.py.
# This calls pytest --compile-producer directly, not run-test: run-test has no compile-only mode
# that keeps the build directory.
set -euo pipefail
arch=$1 nodefile=$2 A=$3 B=$4
mkdir -p "$5"
O=$(cd "$5" && pwd)
[ "$(grep -c . "$nodefile")" = 1 ] || { echo "elfcmp: $nodefile must hold exactly one node id" >&2; exit 2; }
node=$(grep . "$nodefile")
for side in a b; do
  [ $side = a ] && t=$A || t=$B
  t=$(cd "$t" && pwd)
  rm -rf "$O/build-$side"
  rc=0
  ( export CHIP_ARCH=$arch TT_LLK_DISABLE_ASSERTS=1 LLK_PERF_RUN_TYPES=L1_TO_L1 \
      LLK_HOME="$t/tt_metal/tt-llk" RUNNER_TEMP="$O/build-$side"
    cd "$t/tt_metal/tt-llk/tests/python_tests"
    ../.venv/bin/python -m pytest -q --compile-producer -p no:cacheprovider "$node" ) > "$O/build-$side.log" 2>&1 || rc=$?
  [ $rc = 0 ] || { echo "elfcmp: build $side failed (rc=$rc), see $O/build-$side.log" >&2; exit 1; }
done
OD=$(ls "$A"/tt_metal/tt-llk/tests/sfpi/compiler/bin/*objdump | head -1); OC=${OD%objdump}objcopy
for e in unpack math pack; do
  for side in a b; do
    f=$(find "$O/build-$side" -path "*sources*" -name "$e.elf")
    [ "$(grep -c . <<< "$f")" = 1 ] || { echo "elfcmp: build $side needs exactly one $e.elf, found: $f" >&2; exit 1; }
    "$OD" -d -C "$f" > "$O/$side.$e.dis"; "$OC" -O binary --only-section=.text "$f" "$O/$side.$e.text"
  done
  cmp -s "$O/a.$e.text" "$O/b.$e.text" && r=same || r=DIFF
  echo "$e .text $r" | tee -a "$O/summary.txt"
done
