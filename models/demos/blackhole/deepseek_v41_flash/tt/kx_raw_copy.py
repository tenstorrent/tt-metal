# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Raw page copy on device (generic_op over paged_kernels/row_copy_raw_v2.cpp): dst[ids[c0 + i] + base_offset] = src[c0 + i], ids SKIP = leave.

rel7: ``row_copy_raw`` verbatim from tt/two_node_zc_writer.py of ssinghal/dsv4p1-kx 32aa7275258 (the 2-node zero-copy writer itself is not part of the
single-node release); used by the fast key hand-off (DSV41_KX_FAST=1, ``Model._kx_fast`` in tt/dsv41_model.py)."""
import os

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paged_kernels")
SKIP = 0xFFFFFFFF


def _acc(t):
    import ttnn

    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def row_copy_raw(dst, src, ids, n, c0=0, base_offset=0, n_cores=64, g=8, dst_page_b=None, row_b=None):
    """In place: dst[ids[c0 + i] + base_offset] = src[c0 + i] for i < n (bytes as they are; ids SKIP = leave). src / dst ROW_MAJOR with the same row size
    (src.shape[-1] * element size == dst row bytes); ids uint32 [1, NT] per device. Program cached per (n, NT, row size, dtypes): c0 is a runtime argument.
    ``row_b`` (optional) = the source page size in bytes: a TILE source (e.g. bfloat8_b tiles, 1088 B) is copied tile page by tile page (with ``dst_page_b`` = the same).
    """
    import ttnn

    md = dst.device()
    src_b = int(src.shape[-1]) * (1 if src.dtype in (ttnn.fp8_e4m3, ttnn.uint8) else 2)
    row_b = src_b if row_b is None else int(row_b)
    if dst_page_b is None:  # ROW_MAJOR dst: page = one row; TILE dst: page = one 32 x 32 tile
        el = 1 if dst.dtype in (ttnn.fp8_e4m3, ttnn.uint8) else 2
        dst_page_b = 32 * 32 * el if dst.layout == ttnn.TILE_LAYOUT else int(dst.shape[-1]) * el
    assert dst_page_b % row_b == 0, f"dst page {dst_page_b} B is not a multiple of the staged row {row_b} B"
    assert ids.dtype == ttnn.uint32
    NT = int(ids.shape[-1])
    n_cores = max(1, min(n_cores, n))
    cores = [ttnn.CoreCoord(i % 8, i // 8) for i in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    total = ((n * 4 + 63) // 64) * 64 + g * row_b
    cb = ttnn.CBDescriptor(
        total_size=total,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=total)],
    )
    ct = [n, n_cores, 0, row_b, g, NT, int(dst_page_b)] + _acc(src) + _acc(ids) + _acc(dst)
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i]
    k = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/row_copy_raw_v2.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[
            src.buffer_address(),
            ids.buffer_address(),
            dst.buffer_address(),
            int(base_offset),
            int(c0),
        ],
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
    prog.custom_program_hash = (0x2C7 << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
    return ttnn.generic_op([src, ids, dst], prog)
