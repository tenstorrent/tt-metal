#!/bin/bash
# oqie.22 claim (d): local-memory (LDM) use of every sparse_sdpa reader ELF in a variant's JIT cache.
# Usage: oqie22/reader_ldm.sh <jit-cache-dir> [<worktree>]
# Blackhole NCRISC local memory: 8 KiB at 0xffb00000 (MEM_NCRISC_LOCAL_SIZE), stack minimum 256 B
# (MEM_NCRISC_STACK_MIN_SIZE). The stack takes what is left above __ldm_bss_end.
set -uo pipefail
JIT=$1
WT=${2:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
BIN=$WT/runtime/sfpi/compiler/bin
for e in $(find "$JIT" -path "*sparse_sdpa_reader*" -name ncrisc.elf | sort); do
  sym() { "$BIN/riscv-tt-elf-nm" "$e" | awk -v s="$1" '$3 == s {print $1}'; }
  bss0=$((16#$(sym __ldm_bss_start))) bss1=$((16#$(sym __ldm_bss_end))) stack=$((16#$(sym __stack_base)))
  top=$((0xffb00000 + 8192))
  text=$("$BIN/riscv-tt-elf-readelf" -SW "$e" | awk '{for (i = 1; i <= NF; i++) if ($i == ".text") print strtonum("0x" $(i + 4))}')
  echo "== $e"
  echo "   text ${text} B; firmware globals $((bss0 - 0xffb00000)) B; kernel bss $((bss1 - bss0)) B;" \
       "stack $((top - stack)) B (min 256): headroom $((top - stack - 256)) B"
  "$BIN/riscv-tt-elf-nm" -S -n "$e" | awk '$3 == "b" || $3 == "B" || $3 == "d" {print}' | grep -v "noc_" | c++filt \
    | awk '{printf "     %6d B %s\n", strtonum("0x" $2), substr($0, index($0, $4))}'
done
