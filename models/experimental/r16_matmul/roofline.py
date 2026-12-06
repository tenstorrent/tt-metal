# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Roofline model for matmul on Wormhole B0.

Three per-core limits, all in useful FLOPs (2 per multiply-accumulate of the final product):
  - FPU:    one MVMUL per cycle, 2048 multiply-accumulates each, one MVMUL per fidelity phase.
  - Unpack: L1 -> SrcA/SrcB at 64 B/cycle; the kernel's rows-per-MVMUL sets the demand.
  - NoC:    the A strip arrives on one NoC and the B strip on the other; the larger stream bounds.
Hardware numbers are from tt-isa-documentation (WormholeB0: MatrixUnit.md, UNPACR_Regular.md, L1.md,
NoC/README.md). The multicast rates are measured on an n150 with perf/bench.py.

    python models/experimental/r16_matmul/roofline.py --m 1024 --n 1024 --k 1024 --cores 64
"""

import argparse

CLOCK_HZ = 1e9
MAC_PER_MVMUL = 8 * 16 * 16
FLOP_PER_MVMUL = 2 * MAC_PER_MVMUL
UNPACK_BYTES_PER_CYCLE = 64
NOC_LINK_BYTES_PER_CYCLE = 32
# Multicast over a row or column of 8 cores. Unlinked packets each reserve their route first.
MCAST_LINKED_BYTES_PER_CYCLE = 25
MCAST_UNLINKED_BYTES_PER_CYCLE = 16
SRC_ROW_DATUMS = 16
TILE_DIM = 32

PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
DATUM_BYTES = {"bfloat16": 2.0, "bfloat8_b": 1.0, "bfloat4_b": 0.5}

# Src rows unpacked per MVMUL (one phase).
ROWS_PER_MVMUL = {
    "stock_tile_pair": 8.0,  # both 64-row tiles reloaded per 16 MVMUL
    "stock_reuse": 4.0,  # one tile held, one reloaded per 16 MVMUL
    # R16 stream schedule with c B slabs per A slab: 64 * (1 + c) rows per 32 * c MVMUL.
    "r16_c4": 2.5,
    "r16_c2": 3.0,
    "r16_c1": 4.0,
    # R16 reuse schedule: 4 slabs per 4 combos.
    "r16_reuse": 2.0,
}


def fpu_peak_tflops(fidelity):
    """Per-core FPU limit in TFLOP/s."""
    return FLOP_PER_MVMUL * CLOCK_HZ / PHASES[fidelity] / 1e12


def unpack_bound_tflops(fidelity, kernel="r16_c4", dtype="bfloat16"):
    """Per-core limit from the unpacker L1 read rate."""
    bytes_per_mvmul = ROWS_PER_MVMUL[kernel] * SRC_ROW_DATUMS * DATUM_BYTES[dtype]
    # Unpack cost is per Src load, independent of phase count; each phase reuses the loaded rows.
    mvmul_per_cycle = min(1.0, UNPACK_BYTES_PER_CYCLE * PHASES[fidelity] / bytes_per_mvmul)
    return mvmul_per_cycle * fpu_peak_tflops(fidelity)


def noc_bound_tflops(
    region_row_tiles, region_col_tiles, bytes_per_cycle=MCAST_LINKED_BYTES_PER_CYCLE, dtype="bfloat16"
):
    """Per-core limit from operand delivery. Per k tile a core needs region_rows tiles of A on one
    NoC and region_cols tiles of B on the other, and does rows * cols tile products with them."""
    # Block-float tiles also carry one exponent byte per 16-datum row.
    exponent_bytes = 0 if dtype == "bfloat16" else TILE_DIM * TILE_DIM // SRC_ROW_DATUMS
    tile_bytes = TILE_DIM * TILE_DIM * DATUM_BYTES[dtype] + exponent_bytes
    stream_bytes_per_k_tile = max(region_row_tiles, region_col_tiles) * tile_bytes
    flops_per_k_tile = 2.0 * (region_row_tiles * TILE_DIM) * (region_col_tiles * TILE_DIM) * TILE_DIM
    return flops_per_k_tile / stream_bytes_per_k_tile * bytes_per_cycle * CLOCK_HZ / 1e12


def roofline(fidelity, region_row_tiles, region_col_tiles, cores, kernel="r16_c4", dtype="bfloat16"):
    bounds = {
        "fpu": fpu_peak_tflops(fidelity),
        "unpack": unpack_bound_tflops(fidelity, kernel, dtype),
        "noc": noc_bound_tflops(region_row_tiles, region_col_tiles, dtype=dtype),
    }
    limiter = min(bounds, key=bounds.get)
    return {
        "per_core": bounds,
        "limiter": limiter,
        "chip_tflops": bounds[limiter] * cores,
        "chip_fpu_tflops": bounds["fpu"] * cores,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--cores", type=int, default=64)
    parser.add_argument("--dtype", choices=sorted(DATUM_BYTES), default="bfloat16")
    args = parser.parse_args()

    from models.experimental.r16_matmul.r16_matmul import make_plan

    plan = make_plan(args.m, args.n, args.k, args.cores, sharded=True)
    rows, cols = plan.region_rows, plan.region_cols
    kernel = "r16_reuse" if plan.reuse else f"r16_c{plan.c_dim}"
    print(
        f"{args.m}x{args.n}x{args.k} {args.dtype}: {plan.num_cores} cores, region {rows}x{cols} tiles, kernel {kernel}"
    )
    print(f"{'fidelity':8s} {'FPU':>7s} {'unpack':>7s} {'NoC':>7s}  limiter  chip TFLOP/s (target / FPU roof)")
    for fidelity in PHASES:
        r = roofline(fidelity, rows, cols, plan.num_cores, kernel, args.dtype)
        b = r["per_core"]
        print(
            f"{fidelity:8s} {b['fpu']:7.3f} {b['unpack']:7.3f} {b['noc']:7.3f}  {r['limiter']:7s}  "
            f"{r['chip_tflops']:6.1f} / {r['chip_fpu_tflops']:6.1f}"
        )


if __name__ == "__main__":
    main()
