# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_arange program descriptor — R-TILE / R-RM (op_design.md → Blocking Model).

One data-movement kernel source, run on BOTH data-movement RISCs of every used core (BRISC /
NoC1 and NCRISC / NoC0); no compute kernel. The `elem` axis is grouped into column units of
UNIT_ELEMS elements, dealt to cores as contiguous unit ranges by split_work_to_cores(row_wise=True);
each core's range is cut into two contiguous halves, BRISC the first ceil(n/2) units, NCRISC the
rest (Perf 1: the kernel is RISC-V-bound, so two RISCs halve it — perf_experiments/split_dm_riscs).
Each RISC walks its half in blocks of `block_units` units through its own `staging_depth_eff`
slots of `cb_value_staging`.
"""

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- Fixed geometry (not tuning knobs) ----
UNIT_ELEMS = 32  # one tile column (TILE) / one 128-B run (ROW_MAJOR)
ELEM_BYTES = 4  # float32 / uint32
UNIT_STAGE_BYTES = UNIT_ELEMS * ELEM_BYTES  # 128 B staged unit
FACE_ELEMS = 16 * 16  # one 16x16 face
FACE_BYTES = FACE_ELEMS * ELEM_BYTES  # face-1 row 0 offset inside a tile page

# ---- Blocking-model knobs (single source of truth) ----
MAX_BLOCK_UNITS = 16  # block_units clamp; small blocks let writes drain while the next block is made (Perf 1)
STAGING_DEPTH = 2  # staging slots; effective depth = min(STAGING_DEPTH, max_blocks_per_core)
MIN_UNITS_PER_CORE = 1  # grid-synchronization lamp: cores_used = ceil(tensor_units / this)
NUM_DM_RISCS = 2  # BRISC + NCRISC share each core's unit range (contiguous halves)

# ---- CT flags (regime selection) ----
STORE_TILE = 0
STORE_ROW_MAJOR = 1
ENCODE_FLOAT32 = 0
ENCODE_UINT32 = 1

CB_VALUE_STAGING = 0

# BB-07: descriptors memoized per program shape; only common RT args change per call.
_DESCRIPTOR_CACHE = {}


def _ceil_div(a, b):
    return -(-a // b)


def _work_grid(grid, tensor_units):
    total = grid.x * grid.y
    cores_used = min(total, _ceil_div(tensor_units, MIN_UNITS_PER_CORE))
    if cores_used >= total:
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    return ttnn.num_cores_to_corerangeset(cores_used, grid, True)


def _device_key(device):
    try:
        return device.id()
    except Exception:  # noqa: BLE001
        return id(device)


def _split_word64(value):
    bits = value & 0xFFFFFFFFFFFFFFFF
    return bits & 0xFFFFFFFF, bits >> 32


def create_program_descriptor(output_tensor, start, step, n, device) -> ttnn.ProgramDescriptor:
    tensor_units = _ceil_div(n, UNIT_ELEMS)
    grid = device.compute_with_storage_grid_size()
    key = (
        _device_key(device),
        (grid.x, grid.y),
        tensor_units,
        output_tensor.dtype,
        output_tensor.layout,
        (MAX_BLOCK_UNITS, STAGING_DEPTH, MIN_UNITS_PER_CORE, NUM_DM_RISCS),
    )
    cached = _DESCRIPTOR_CACHE.get(key)
    if cached is None:
        cached = _build(output_tensor, tensor_units, grid)
        _DESCRIPTOR_CACHE[key] = cached
    kernels, cb = cached

    start_lo, start_hi = _split_word64(start)
    step_lo, step_hi = _split_word64(step)
    common = [output_tensor.buffer_address(), start_lo, start_hi, step_lo, step_hi, n]
    for kernel in kernels:
        kernel.common_runtime_args = common
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])


def _build(output_tensor, tensor_units, grid):
    is_tile = output_tensor.layout == ttnn.TILE_LAYOUT
    expected_pages = tensor_units if is_tile else 1
    assert (
        output_tensor.buffer_num_pages() == expected_pages
    ), f"g6_arange: output has {output_tensor.buffer_num_pages()} pages, expected {expected_pages}"

    (
        _num_cores,
        all_cores,
        core_group_1,
        core_group_2,
        units_per_core_g1,
        units_per_core_g2,
    ) = ttnn.split_work_to_cores(_work_grid(grid, tensor_units), tensor_units, row_wise=True)

    # Per-core contiguous ranges, each cut into NUM_DM_RISCS contiguous halves.
    per_risc = [ttnn.RuntimeArgs() for _ in range(NUM_DM_RISCS)]
    first_unit = 0
    max_units_per_risc = 0
    for group, per_core in ((core_group_1, units_per_core_g1), (core_group_2, units_per_core_g2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            f = first_unit
            for r in range(NUM_DM_RISCS):
                share = _ceil_div(per_core - (f - first_unit), NUM_DM_RISCS - r)
                per_risc[r][core.x][core.y] = [f, share]
                max_units_per_risc = max(max_units_per_risc, share)
                f += share
            assert f == first_unit + per_core
            first_unit += per_core
    assert first_unit == tensor_units

    block_units = min(max_units_per_risc, MAX_BLOCK_UNITS)
    max_blocks_per_risc = _ceil_div(max_units_per_risc, block_units)
    staging_depth_eff = min(STAGING_DEPTH, max_blocks_per_risc)

    cb = ttnn.CBDescriptor(
        total_size=NUM_DM_RISCS * staging_depth_eff * block_units * UNIT_STAGE_BYTES,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_VALUE_STAGING,
                data_format=output_tensor.dtype,
                page_size=UNIT_STAGE_BYTES,
            )
        ],
    )

    accessor_ct = ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
    configs = [ttnn.WriterConfigDescriptor(), ttnn.ReaderConfigDescriptor()]  # BRISC/NoC1, NCRISC/NoC0
    kernels = []
    for r in range(NUM_DM_RISCS):
        ct = [
            CB_VALUE_STAGING,
            UNIT_ELEMS,
            block_units,
            staging_depth_eff,
            STORE_TILE if is_tile else STORE_ROW_MAJOR,
            ENCODE_FLOAT32 if output_tensor.dtype == ttnn.float32 else ENCODE_UINT32,
            FACE_BYTES,
            ELEM_BYTES,
            r * staging_depth_eff,  # this RISC's first staging slot
        ]
        ct.extend(accessor_ct)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_arange_writer.cpp"),
                core_ranges=all_cores,
                compile_time_args=ct,
                runtime_args=per_risc[r],
                common_runtime_args=[0] * 6,
                config=configs[r],
            )
        )
    return kernels, cb
