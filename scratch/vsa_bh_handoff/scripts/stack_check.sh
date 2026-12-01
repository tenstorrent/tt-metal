#!/usr/bin/env bash
# Mock-cluster compile of sparse_ring_sdpa with the sum-zone profiler on, then worst-case stack depth per kernel ELF.
# No hardware is touched. Run from the tt-metal root with the python env active, AFTER applying sum_zones_profiling.patch.
#   ARCH_NAME=wormhole_b0 MOCK_DESC=<cluster yaml> bash stack_check.sh <out_dir>
# Defaults: WH 6U Galaxy descriptor. For Blackhole set ARCH_NAME=blackhole and MOCK_DESC to a Blackhole Galaxy descriptor
# under tt_metal/third_party/tt-cluster-descriptors/, and change the local-memory tops below (WH: TRISC 0xffb00800,
# BRISC/NCRISC 0xffb01000) to Blackhole's from tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?usage: stack_check.sh <out_dir>}
mkdir -p "$OUT/cache"
export TT_METAL_HOME=${TT_METAL_HOME:-$PWD}
export ARCH_NAME=${ARCH_NAME:-wormhole_b0}
export TT_METAL_MOCK_CLUSTER_DESC_PATH=${MOCK_DESC:-$TT_METAL_HOME/tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_cluster_desc/6u_cluster_desc.yaml}
export TT_METAL_CACHE=$OUT/cache PYTHONPATH=$TT_METAL_HOME
export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_SUM=1
# UC6 15 s per-device shape on the WH 4x8: 30080 rows, 512-key pieces, ~1 % kept, block counts on, no pooled route.
export GRID_COLS=${GRID_COLS:-7} GRID_ROWS=${GRID_ROWS:-9}
export MODE=sparse ROWS=${ROWS:-30080} KCHUNK=${KCHUNK:-512} DENSITY=0.01 NUM_LINKS=${NUM_LINKS:-4} POOLED=0 COUNTS=1
timeout 1500 python3 "$HERE/mock_compile.py" "$HERE/repro_sparse_ring.py" > "$OUT/mock_run.log" 2>&1 || true
grep -E "RESULT|error:|overflows" "$OUT/mock_run.log" | sort -u | head -5
RE=$TT_METAL_HOME/runtime/sfpi/compiler/bin/riscv-tt-elf-readelf
for e in $(find "$OUT/cache" -path "*sparse_ring*" -name "*.elf" ! -name "*.xip.elf" | sort); do
  k=$(echo "$e" | sed 's|.*/kernels/||; s|/[0-9]*/|/|; s|/[a-z0-9]*\.elf||')
  case $e in *trisc*) top=${TRISC_TOP:-$((0xffb00800))};; *) top=${RISC_TOP:-$((0xffb01000))};; esac
  end=$($RE -S -W "$e" | sed 's/\[ */[/' | awk '$2 ~ /^\.(data|bss)$/ {e=strtonum("0x"$4)+strtonum("0x"$6); if(e>m)m=e} END{print m}')
  d=$(python3 "$HERE/stack_depth.py" "$e" | awk '{print $1}')
  echo "$k chain=$d usable=$((top-end)) spare=$((top-end-d))"
done | sort -u
