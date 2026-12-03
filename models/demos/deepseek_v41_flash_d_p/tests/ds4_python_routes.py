# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DS.4 (rule 21): the Python ProgramDescriptor routes of the four programs ported to native C++ ops, kept for the parity
test only (tests/test_ds4_native_ports.py; NATIVE_PORT_RULES.md: the Python route reachable for its test only). Copied
unchanged from the tree before DS.4 (5773b543f62): ttnn/ttnn/bringup/ds41/bfp_pack/ckv_bfp4.py (ckv_bfp4, bfp_round),
tt/tail_send.py (TailSend), tt/packed_glued.py (ChipRows). Nothing in the model imports this file."""

from __future__ import annotations

from pathlib import Path

import ttnn
from models.demos.deepseek_v41_flash_d_p.tt.packed_glued import (
    BATCH_BYTES,
    COPY_CORES,
    SEG_BYTES,
    TABLE_WORDS,
    _layout_geo,
)
from models.demos.deepseek_v41_flash_d_p.tt.window_send import _torus, segments

# ------------------------------------------------------------------------------------- ckv_bfp4 / bfp_round

# ckv_bfp4's and bfp_round's kernels (the Python routes' own; ckv_bfp4_rows is the C++ op with its kernels beside it)
KERNELS = Path(ttnn.__file__).parent / "bringup/ds41/bfp_pack/device/kernels"
_RD = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_interleaved_start_id.cpp"
WIDTH, ROW_BYTES, GROUP = 512, 320, 16
# bfloat8_b window blocks (blocks=True; sparse_sdpa window_block_*): 32 rows a page, [their exponents | 32 B | the same
# | to 64 B | their values]
BLOCK_EXP2 = 32 * 32 + 32
BLOCK_DATA = (BLOCK_EXP2 + 32 * 32 + 63) // 64 * 64
BLOCK_BYTES = BLOCK_DATA + 32 * WIDTH
CB_IN, CB_ROWS, CB_ROUNDED = 0, 16, 17
_FMT = {}  # dtype -> (record bytes, magnitude bits); filled lazily (ttnn dtypes are hashable enum values)


def _fmt(dtype):
    if not _FMT:
        _FMT.update({ttnn.bfloat4_b: (ROW_BYTES, 3), ttnn.bfloat8_b: (64 + WIDTH, 7)})
    assert dtype in _FMT, f"dtype must be bfloat4_b or bfloat8_b (got {dtype})"
    return _FMT[dtype]


def _crs(cores, compact: bool = False):
    """The cores' CoreRangeSet: one single-core range each (default, the fork's original program), or ``compact``
    (option, P.12): merged into rectangles (whole rows of the grid + the rest of the last row), the same cores, kernels
    and runtime args - the device program is the same, the host dispatch walks a few ranges instead of one per core."""
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
    return crs.merge(crs) if compact else crs  # (merge: CoreRangeSet::merge_ranges, the bound name)


def _grid(device, max_grid=None) -> tuple[int, int]:
    """The compute grid the op uses: the device's, cut to ``max_grid`` (option, deepseek_v41_flash_d_p FIX.15, agent
    rule 18: at most 110 Tensix cores an op on a Galaxy; default None = the whole grid)."""
    g = device.compute_with_storage_grid_size()
    if max_grid is None:
        return g.x, g.y
    mx, my = (max_grid.x, max_grid.y) if hasattr(max_grid, "x") else tuple(max_grid)
    return max(1, min(g.x, mx)), max(1, min(g.y, my))


def _cores(device, bands: int, max_grid=None):
    gx, gy = _grid(device, max_grid)
    n = max(1, min(bands, gx * gy))
    return [(i % gx, i // gx) for i in range(n)]


def _common_defines(device, compact: bool, max_grid=None):
    """compact: the grid width the kernels' row-wise core index needs (ckv_share.hpp)."""
    return [("CKV_COMMON_GX", str(_grid(device, max_grid)[0]))] if compact else []


def _reader(src: ttnn.Tensor, prefix: ttnn.Tensor | None, unit: int, compact: bool, max_grid=None):
    """(kernel source, compile-time args, defines) of the reader: the stock reader_unary_interleaved_start_id by
    default; the fork's ckv_bfp4_reader.cpp for the options prefix (two sources) and compact (common args)."""
    acc = list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
    if prefix is None and not compact:
        return _RD, acc, []
    split = prefix.shape[-2] // 32 * (WIDTH // 32) if prefix is not None else 0
    ct = [unit, split] + (list(ttnn.TensorAccessorArgs(prefix).get_compile_time_args()) if prefix is not None else [])
    defines = ([("CKV_PREFIX", "1")] if prefix is not None else []) + _common_defines(src.device(), compact, max_grid)
    return str(KERNELS / "ckv_bfp4_reader.cpp"), ct + acc, defines


def program(
    ckv: ttnn.Tensor,
    rows: ttnn.Tensor,
    row0: int,
    rounded: ttnn.Tensor | None,
    dtype=None,
    blocks: bool = False,
    prefix: ttnn.Tensor | None = None,
    compact: bool = False,
    max_grid=None,
) -> ttnn.ProgramDescriptor:
    dtype = dtype or ttnn.bfloat4_b
    row_bytes, mbits = _fmt(dtype)
    page_bytes = BLOCK_BYTES if blocks else 32 * row_bytes
    npre = prefix.shape[-2] if prefix is not None else 0
    n = npre + ckv.shape[-2]
    bands, tpb = n // 32, WIDTH // 32
    cores = _cores(ckv.device(), bands, max_grid)
    crs = _crs(cores, compact)
    per, extra = divmod(bands, len(cores))
    src = [ckv.buffer_address()] if prefix is None else [prefix.buffer_address(), ckv.buffer_address()]
    out_addr = [rounded.buffer_address()] if rounded is not None else []
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rd_c, cp_c, wr_c = [], [], []
    if compact:  # every split from the common args (ckv_share.hpp); no per-core args, row0 a common arg
        rd_c, cp_c, wr_c = src + [per, extra], [per, extra], [rows.buffer_address(), per, extra, row0] + out_addr
    else:
        b0 = 0
        for i, (x, y) in enumerate(cores):
            nb = per + (i < extra)
            rd[x][y] = src + [nb * tpb, b0 * tpb]
            cp[x][y] = [nb]
            wr[x][y] = [rows.buffer_address(), b0, nb, row0] + out_addr
            b0 += nb
    t_bf16 = ttnn.tile_size(ttnn.bfloat16)

    def cb(idx, dtype, page, pages):
        return ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
        )

    # a band's 16 input tiles at once (full-sync DEST holds them), double-buffered; the packer writes a band's 32
    # records into one cb_rows page (its format is the packer's output format, bfloat4_b)
    cbs = [cb(CB_IN, ttnn.bfloat16, t_bf16, 2 * tpb), cb(CB_ROWS, dtype, page_bytes, 2)]
    defines = [("CKV_BLOCKS", "1")] if blocks else []
    block_defines = [("CKV_BLOCK_EXP2", str(BLOCK_EXP2)), ("CKV_BLOCK_DATA", str(BLOCK_DATA))] if blocks else []
    fmt_defines = [] if dtype == ttnn.bfloat4_b else [("CKV_MBITS", str(mbits)), ("CKV_ROW_BYTES", str(row_bytes))]
    if rounded is not None:
        cbs.append(cb(CB_ROUNDED, ttnn.bfloat16, t_bf16, 2 * tpb))
        defines = [("CKV_ROUNDED_OUT", "1")]
    wr_ct = [CB_ROWS, CB_ROUNDED, tpb, BLOCK_BYTES if blocks else row_bytes] + list(
        ttnn.TensorAccessorArgs(rows).get_compile_time_args()
    )
    if rounded is not None:
        wr_ct += list(ttnn.TensorAccessorArgs(rounded).get_compile_time_args())
    rd_src, rd_ct, rd_def = _reader(ckv, prefix, tpb, compact, max_grid)
    common = _common_defines(ckv.device(), compact, max_grid)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=rd_src,
            core_ranges=crs,
            compile_time_args=rd_ct,
            defines=rd_def,
            runtime_args=rd,
            common_runtime_args=rd_c,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "ckv_bfp4_writer.cpp"),
            core_ranges=crs,
            compile_time_args=wr_ct,
            defines=defines + common,
            runtime_args=wr,
            common_runtime_args=wr_c,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "ckv_bfp4_compute.cpp"),
            core_ranges=crs,
            compile_time_args=[CB_IN, CB_ROWS, CB_ROUNDED],
            defines=defines + block_defines + fmt_defines + common + [("CKV_PACK_PRECISE", "1")],
            runtime_args=cp,
            common_runtime_args=cp_c,
            # full-sync DEST holds a band's 16 tiles; precise pack: the packer reads DEST as bf16, the format the row
            # pack's strides are set for (no bfloat8_b step). CKV_PACK_PRECISE only gives the binary its own cache key:
            # ComputeKernel::config_hash() leaves bfp8_pack_precise out (WH/BH).
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, dst_full_sync_en=True, bfp8_pack_precise=True),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def ckv_bfp4_py(
    ckv: ttnn.Tensor,
    rows: ttnn.Tensor,
    row0: int = 0,
    *,
    rounded: bool = False,
    dtype=None,
    blocks: bool = False,
    memory_config=None,
    prepared: bool = False,
    prefix: ttnn.Tensor | None = None,
    compact: bool = False,
    max_grid=None,
    dynamic_row0: bool = False,
) -> ttnn.Tensor | None:
    """ckv [1, 1, n, 512] bf16 TILE (n % 32 == 0; on a mesh, the same program on every chip) -> rows [row0, row0 + n)
    of ``rows`` ([1, 1, R, 320] uint8 ROW_MAJOR, written in place). ``rounded``: also return the rounded values as a new
    [1, 1, n, 512] bf16 TILE tensor (else None). ``dtype``: bfloat4_b (default, 320 B records) or bfloat8_b (576 B
    records: [32 exponents | the same 32 | 512 sign-magnitude bytes]). ``blocks`` (bfloat8_b only): ``rows`` is
    [1, 1, R / 32, BLOCK_BYTES], 32 consecutive rows a page (the sparse_sdpa window: two NoC reads a block), row0 % 32
    == 0. ``prepared``: retired (deepseek_v41_flash_d_p P1.8, the prepared-program mechanism removed): accepted and
    ignored; every call builds its descriptor and runs it through ttnn.generic_op. ``prefix`` (option, default
    None; not with ``rounded``): a second bf16 TILE input [1, 1, m, 512] (m % 32 == 0) whose rows go first - one call
    writes [prefix | ckv] at [row0, row0 + m + n), the same records as two calls (prefix at row0, ckv at row0 + m).
    ``compact`` (option, default False): the program's cores as merged rectangles instead of one range per core (the
    same cores, kernels and runtime args; less host dispatch work a call). ``max_grid`` (option, default None = the
    device's whole compute grid; deepseek_v41_flash_d_p FIX.15): a ttnn.CoreCoord or (x, y); the program's cores are
    taken from the rectangle (0, 0) .. (max_grid - 1) of the grid (a Galaxy's 110-core cap). ``dynamic_row0`` (option,
    default False; with ``compact``): row0 is the writer's common arg (generic_op's program cache keys the structure
    only, so every row0 hits one program; deepseek_v41_flash_d_p PB.9X). The same bytes."""
    if dynamic_row0:
        assert compact, "dynamic_row0: with compact=True"
    if prefix is not None:
        assert not rounded, "prefix: no rounded output"
        assert prefix.dtype == ttnn.bfloat16 and prefix.layout == ttnn.TILE_LAYOUT, (prefix.dtype, prefix.layout)
        assert prefix.shape[-1] == WIDTH and prefix.shape[-2] % 32 == 0, prefix.shape
    n = ckv.shape[-2] + (prefix.shape[-2] if prefix is not None else 0)
    row_bytes = _fmt(dtype or ttnn.bfloat4_b)[0]
    if blocks:
        assert dtype == ttnn.bfloat8_b and row0 % 32 == 0, (dtype, row0)
        row_bytes = BLOCK_BYTES
    assert ckv.dtype == ttnn.bfloat16 and ckv.layout == ttnn.TILE_LAYOUT, (ckv.dtype, ckv.layout)
    assert ckv.shape[-1] == WIDTH and n % 32 == 0, ckv.shape
    assert rows.dtype == ttnn.uint8 and rows.layout == ttnn.ROW_MAJOR_LAYOUT and rows.shape[-1] == row_bytes, (
        rows.dtype,
        rows.layout,
        rows.shape,
    )
    assert 0 <= row0 and row0 + n <= rows.shape[-2] * (32 if blocks else 1), (row0, n, rows.shape)
    out = None
    if rounded:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(ckv.shape)),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            ckv.device(),
            memory_config or ttnn.DRAM_MEMORY_CONFIG,
        )
    io = ([prefix] if prefix is not None else []) + [ckv, rows] + ([out] if out is not None else [])
    ttnn.generic_op(io, program(ckv, rows, row0, out, dtype, blocks, prefix, compact, max_grid))
    return out


BLOCK = 16  # tiles per full-sync DEST block


def _vol(t: ttnn.Tensor) -> int:
    v = 1
    for d in t.padded_shape:
        v *= d
    return v


def round_program(
    x: ttnn.Tensor, out: ttnn.Tensor, page0: int, compact: bool = False, max_grid=None
) -> ttnn.ProgramDescriptor:
    nt = _vol(x) // 1024
    gx, gy = _grid(x.device(), max_grid)
    ncores = max(1, min(nt, gx * gy))  # every core (the SFPU round is the cost); blocks of up to BLOCK tiles
    cores = [(i % gx, i // gx) for i in range(ncores)]
    crs = _crs(cores, compact)
    per, extra = divmod(nt, ncores)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rd_c, cp_c, wr_c = [], [], []
    if compact:  # every split from the common args (ckv_share.hpp); no per-core args, page0 a common arg
        rd_c, cp_c = [x.buffer_address(), per, extra], [per, extra]
        wr_c = [out.buffer_address(), per, extra, page0]
    else:
        t0 = 0
        for i, (cx, cy) in enumerate(cores):
            n = per + (i < extra)
            rd[cx][cy] = [x.buffer_address(), n, t0]
            cp[cx][cy] = [n]
            wr[cx][cy] = [out.buffer_address(), n, t0, page0]
            t0 += n
    cbs = [
        ttnn.CBDescriptor(
            total_size=ttnn.tile_size(dt) * 2 * BLOCK,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ttnn.tile_size(dt))],
        )
        for i, dt in ((CB_IN, ttnn.bfloat16), (CB_ROWS, out.dtype))
    ]
    mbits = _fmt(out.dtype)[1]
    rd_src, rd_ct, rd_def = _reader(x, None, 1, compact, max_grid)
    common = _common_defines(x.device(), compact, max_grid)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=rd_src,
            core_ranges=crs,
            compile_time_args=rd_ct,
            defines=rd_def,
            runtime_args=rd,
            common_runtime_args=rd_c,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "bfp_round_writer.cpp"),
            core_ranges=crs,
            compile_time_args=[CB_ROWS, BLOCK] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
            defines=common,
            runtime_args=wr,
            common_runtime_args=wr_c,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "bfp_round_compute.cpp"),
            core_ranges=crs,
            compile_time_args=[CB_IN, CB_ROWS, BLOCK],
            # precise pack: one conversion of the bf16 DEST at the group's exponent (exact on the grid); the define
            # gives the binary its own cache key (config_hash leaves bfp8_pack_precise out)
            defines=[("CKV_MBITS", str(mbits)), ("CKV_PACK_PRECISE", "1")] + common,
            runtime_args=cp,
            common_runtime_args=cp_c,
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, dst_full_sync_en=True, bfp8_pack_precise=True),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def bfp_round_py(
    x: ttnn.Tensor,
    dtype=None,
    *,
    out: ttnn.Tensor | None = None,
    row0: int = 0,
    memory_config=None,
    prepared: bool = False,
    compact: bool = False,
    max_grid=None,
) -> ttnn.Tensor:
    """x bf16 TILE (any rank, its tiles in order) -> its values rounded to nearest even onto the ``dtype`` grid
    (bfloat4_b default, or bfloat8_b; one exponent per 16 values of a tile's face row), as a new TILE tensor of x's
    shape, or written in place into ``out`` (TILE, ``dtype``, x's width) at row ``row0`` (a multiple of 32) of its
    flattened rows; returns that tensor. On a mesh, the same program on every chip. ``prepared``: retired (P1.8), accepted
    and ignored (as ckv_bfp4's). ``compact``, ``max_grid``: as ckv_bfp4's."""
    dtype = dtype or (out.dtype if out is not None else ttnn.bfloat4_b)
    _fmt(dtype)
    assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT, (x.dtype, x.layout)
    w = x.shape[-1]
    page0 = 0
    if out is None:
        assert row0 == 0, row0
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(x.shape)), dtype, ttnn.TILE_LAYOUT, x.device(), memory_config or ttnn.DRAM_MEMORY_CONFIG
        )
    else:
        assert out.dtype == dtype and out.layout == ttnn.TILE_LAYOUT and out.shape[-1] == w, (out.dtype, out.shape)
        rows_x, rows_out = _vol(x) // w, _vol(out) // w
        assert row0 % 32 == 0 and 0 <= row0 and row0 + rows_x <= rows_out, (row0, rows_x, rows_out)
        page0 = row0 // 32 * (w // 32)
    ttnn.generic_op([x, out], round_program(x, out, page0, compact, max_grid))
    return out


# ------------------------------------------------------------------------------------------------ TailSend


_TAIL_KERNEL = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;

constexpr uint32_t PAGE = get_compile_time_arg_val(0);    // bytes a page (a tile)
constexpr uint32_t SEG = get_compile_time_arg_val(1);     // bytes a packet (whole 64 B lines)
constexpr uint32_t NSEG = get_compile_time_arg_val(2);    // packets a page
constexpr uint32_t FABRIC = get_compile_time_arg_val(3);  // 1: this core's pieces go over the fabric
constexpr auto i_args = TensorAccessorArgs<4>();
constexpr auto o_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();

inline void route_to(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
#error "the tail send needs a 2D fabric (agent rule 4)"
#endif
}

void kernel_main() {
    size_t a = 0;
    const uint32_t src = get_arg_val<uint32_t>(a++);
    const uint32_t dst = get_arg_val<uint32_t>(a++);
    const uint32_t sem = get_arg_val<uint32_t>(a++);     // the arrival counter (same address on every chip)
    const uint32_t px = get_arg_val<uint32_t>(a++);      // its core (NoC coordinates, the same on every chip)
    const uint32_t py = get_arg_val<uint32_t>(a++);
    const uint32_t expect = get_arg_val<uint32_t>(a++);  // pieces arriving on this chip (core (0, 0) only)
    const uint32_t nsend = get_arg_val<uint32_t>(a++);
    const size_t sends = a;  // nsend x (first source page, first destination page, pages, mesh id, chip id)
    a += 5 * nsend;
    const auto I = TensorAccessor(i_args, src, PAGE);
    const auto O = TensorAccessor(o_args, dst, PAGE);
    cb_reserve_back(0, 1);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;  // 64 B aligned, as the DRAM pages
    if constexpr (FABRIC) {
        auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();
        conn.open();
        const uint64_t arrival = get_noc_addr(px, py, sem);
        for (uint32_t j = 0; j < nsend; ++j) {
            const uint32_t s0 = get_arg_val<uint32_t>(sends + 5 * j);
            const uint32_t d0 = get_arg_val<uint32_t>(sends + 5 * j + 1);
            const uint32_t np = get_arg_val<uint32_t>(sends + 5 * j + 2);
            const uint16_t mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(sends + 5 * j + 3));
            const uint16_t chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(sends + 5 * j + 4));
            route_to(hdr, chip_id, mesh_id);
            const uint32_t total = np * NSEG;
            uint32_t k = 0;
            for (uint32_t p = 0; p < np; ++p) {
                for (uint32_t s = 0; s < NSEG; ++s) {
                    const uint32_t off = s * SEG;
                    const uint32_t bytes = (PAGE - off) < SEG ? (PAGE - off) : SEG;
                    noc_async_read(I.get_noc_addr(s0 + p, off), buf, bytes);
                    noc_async_read_barrier();
                    const uint64_t to = O.get_noc_addr(d0 + p, off);  // the receiver's buffer (same address)
                    if (++k == total) {
                        hdr->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{to, arrival, 1, true}, bytes);
                    } else {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{to}, bytes);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(buf, bytes, reinterpret_cast<uint32_t>(hdr));
                    noc_async_writes_flushed();  // the payload and the header left L1 before they are rewritten
                }
            }
        }
        conn.close();
    } else {
        for (uint32_t j = 0; j < nsend; ++j) {  // local pieces: NoC copies on this chip
            const uint32_t s0 = get_arg_val<uint32_t>(sends + 5 * j);
            const uint32_t d0 = get_arg_val<uint32_t>(sends + 5 * j + 1);
            const uint32_t np = get_arg_val<uint32_t>(sends + 5 * j + 2);
            for (uint32_t p = 0; p < np; ++p) {
                noc_async_read(I.get_noc_addr(s0 + p, 0), buf, PAGE);
                noc_async_read_barrier();
                noc_async_write(buf, O.get_noc_addr(d0 + p, 0), PAGE);
                noc_async_write_barrier();
            }
        }
    }
    if (expect) {
        volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
        noc_semaphore_wait_min(arrived, expect);
        noc_semaphore_inc(get_noc_addr(sem), 0u - expect);
        noc_async_atomic_barrier();
    }
}
"""

_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096}


class TailSendPy:
    """Rows [a, a + n) (n <= 4 tile rows' worth of chunk rows, a 32-aligned) of a [1, 1, src_rows, width] TILE tensor ->
    rows [0, n) of the tail layout, [1, 1, dst_rows, width] TILE (module docstring). ``__call__(src, dst, a, n)``."""

    def __init__(self, mesh, src_rows: int, dst_rows: int, width: int, dtype):
        from models.demos.deepseek_v41_flash_d_p.tt.mesh_plan import mesh_plan

        self.mesh, self.dtype = mesh, dtype
        assert dtype in _TILE_BYTES, f"tail send: {dtype} pages not supported"
        assert src_rows % 32 == 0 and dst_rows % 32 == 0, (src_rows, dst_rows)
        self.src_rows, self.dst_rows = int(src_rows), int(dst_rows)
        self.wt = -(-int(width) // 32)  # tiles a tile row (the padded width)
        self.page = _TILE_BYTES[dtype]
        self.seg, self.nseg = segments(self.page, int(ttnn.get_tt_fabric_max_payload_size_bytes()))
        self.R, self.C = tuple(mesh.shape)
        self.torus = _torus(mesh)
        self.chips, _, self.wraps = mesh_plan(mesh, 1, self.torus)
        cc = ttnn.CoreCoord(0, 0)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(cc, cc)])
        # (load time: an L1_SMALL counter on core (0, 0), left at 0 after every call)
        self.sem = ttnn.create_global_semaphore(mesh, crs, 0, ttnn.BufferType.L1_SMALL)
        self.sem_addr = int(ttnn.get_global_semaphore_address(self.sem))
        v = mesh.worker_core_from_logical_core(cc)
        self.pxy = (int(v.x), int(v.y))
        self._pp = {}  # (a, pieces) -> (prepared program, patched slots)

    def pieces(self, a: int, n: int) -> list[tuple[tuple[int, int], int, tuple[int, int], int]]:
        """[(source chip, its tile row, destination chip, its tile row)] of rows [a, a + n)."""
        assert a % 32 == 0 and 0 < n, (a, n)
        out = []
        for p in range(-(-n // 32)):
            q, u = divmod(a + 32 * p, self.src_rows)
            qd, ud = divmod(32 * p, self.dst_rows)
            assert q < self.R * self.C and qd < self.R * self.C, (a, n, q, qd)
            out.append((divmod(q, self.C), u // 32, divmod(qd, self.C), ud // 32))
        return out

    def _build(self, src, dst, a: int, n: int):
        from models.demos.deepseek_v41_flash_d_p.tt.mesh_plan import route

        node = lambda ch: self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(*ch))  # noqa: E731
        work = {}  # chip -> {first hop direction or "local": [(src page, dst page, pages, dst chip)]}
        expect = {}
        for s, tr, d, trd in self.pieces(a, n):
            item = (tr * self.wt, trd * self.wt, self.wt, d)
            if s == d:
                work.setdefault(s, {}).setdefault("local", []).append(item)
                continue
            hops = route(s, d, self.R, self.C, self.wraps[0], self.wraps[1], 0)
            assert hops and hops[0][0] == s, (s, d, hops)
            work.setdefault(s, {}).setdefault(hops[0][1], []).append(item)
            expect[d] = expect.get(d, 0) + 1
        slot = -(-self.seg // 64) * 64
        ct0 = [self.page, self.seg, self.nseg]
        io_ct = list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
        io_ct += list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
        md = ttnn.MeshProgramDescriptor()
        cores = 0
        for r in range(self.R):
            for c in range(self.C):
                chip = (r, c)
                groups = list(work.get(chip, {}).items())
                if not groups:
                    groups = [("local", [])]  # (core (0, 0): only the wait for arrivals, or nothing)
                prog = ttnn.ProgramDescriptor()
                kernels, cbs = [], []
                for gi, (port_dir, items) in enumerate(groups):
                    cc = ttnn.CoreCoord(gi, 0)
                    crs = ttnn.CoreRangeSet([ttnn.CoreRange(cc, cc)])
                    fabric = port_dir != "local"
                    cbs.append(
                        ttnn.CBDescriptor(
                            total_size=(slot if fabric else self.page) + 64,
                            core_ranges=crs,
                            format_descriptors=[
                                ttnn.CBFormatDescriptor(0, ttnn.uint8, (slot if fabric else self.page) + 64)
                            ],
                        )
                    )
                    args = [0, 0, self.sem_addr, self.pxy[0], self.pxy[1], expect.get(chip, 0) if gi == 0 else 0]
                    args.append(len(items))
                    for s0, d0, np_, d in items:
                        dn = node(d)
                        args += [s0, d0, np_, int(dn.mesh_id), int(dn.chip_id)]
                    if fabric:
                        port = self.chips[chip][port_dir]
                        args += list(
                            ttnn.setup_fabric_connection(
                                self.mesh, node(chip), node(port["peer"]), port["links"][0], prog, cc
                            )
                        )
                    rt = ttnn.RuntimeArgs()
                    rt[cc.x][cc.y] = [int(src.buffer_address()), int(dst.buffer_address())] + args[2:]
                    kernels.append(
                        ttnn.KernelDescriptor(
                            kernel_source=_TAIL_KERNEL,
                            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                            core_ranges=crs,
                            compile_time_args=ct0 + [int(fabric)] + io_ct,
                            runtime_args=rt,
                            config=ttnn.DataMovementConfigDescriptor(
                                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
                            ),
                        )
                    )
                    cores += 1
                prog.cbs = cbs
                prog.kernels = kernels
                rng = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))
                md[rng] = prog
        return md, cores

    def __call__(self, src: ttnn.Tensor, dst: ttnn.Tensor, a: int, n: int) -> None:
        assert src.layout == ttnn.TILE_LAYOUT and dst.layout == ttnn.TILE_LAYOUT, (src.layout, dst.layout)
        assert src.dtype == self.dtype and dst.dtype == self.dtype, (src.dtype, dst.dtype, self.dtype)
        assert int(src.padded_shape[-2]) == self.src_rows and int(dst.padded_shape[-2]) == self.dst_rows, (
            src.shape,
            dst.shape,
        )
        key = (int(a), -(-int(n) // 32), int(src.buffer_address()), int(dst.buffer_address()))
        md = self._pp.get(key)
        if md is None:
            if len(self._pp) >= 64:
                self._pp.pop(next(iter(self._pp)))
            md = self._pp[key] = self._build(src, dst, int(a), int(n))[0]
        ttnn.generic_op([src, dst], md)


# ------------------------------------------------------------------------------------------------ ChipRows
_ROWS_KERNEL = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t PAGE = get_compile_time_arg_val(0);     // bytes a page
constexpr uint32_t PPU = get_compile_time_arg_val(1);      // pages a unit (a row: 1; a tile row: its tiles)
constexpr uint32_t B = get_compile_time_arg_val(2);        // pieces a NoC barrier
constexpr uint32_t NC = get_compile_time_arg_val(3);       // cores
constexpr uint32_t NBLK = get_compile_time_arg_val(4);     // blocks (the dims before the rows)
constexpr uint32_t SSTRIDE = get_compile_time_arg_val(5);  // source pages a block
constexpr uint32_t DSTRIDE = get_compile_time_arg_val(6);  // destination pages a block
constexpr uint32_t SEGB = get_compile_time_arg_val(7);     // bytes a piece of a page (a multiple of 64, <= PAGE)
constexpr auto s_args = TensorAccessorArgs<8>();
constexpr auto c_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
constexpr auto d_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t cst = get_arg_val<uint32_t>(1);
    const uint32_t dst = get_arg_val<uint32_t>(2);
    const uint32_t k = get_arg_val<uint32_t>(3);       // this core's index of NC
    const uint32_t toff = get_arg_val<uint32_t>(4);    // this call's table: byte offset in the chip's table page
    const uint32_t cbytes = get_arg_val<uint32_t>(5);  // bytes copied of each page (its prefix; PAGE: whole)
    const uint32_t cpage = get_arg_val<uint32_t>(6);   // bytes of the table page
    const auto S = TensorAccessor(s_args, src, PAGE);
    const auto C = TensorAccessor(c_args, cst, cpage);
    const auto D = TensorAccessor(d_args, dst, PAGE);
    cb_reserve_back(0, 1);
    const uint32_t tab = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t buf = tab + 128;
    noc_async_read(C.get_noc_addr(0, toff), tab, 128);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab);
    const uint32_t np = w[0] < 8 ? w[0] : 8;
    uint32_t units = 0;
    for (uint32_t p = 0; p < np; ++p) {
        units += w[3 + 3 * p];
    }
    const uint32_t nb_bytes = cbytes < PAGE ? cbytes : PAGE;
    const uint32_t nseg = (nb_bytes + SEGB - 1) / SEGB;
    const uint32_t per_blk = units * PPU * nseg;
    const uint32_t total = NBLK * per_blk;
    const uint32_t lo = static_cast<uint32_t>((static_cast<uint64_t>(total) * k) / NC);
    const uint32_t hi = static_cast<uint32_t>((static_cast<uint64_t>(total) * (k + 1)) / NC);
    uint64_t daddr[B];
    uint32_t dlen[B];
    uint32_t g = lo;
    while (g < hi) {
        uint32_t nb = 0;
        for (; nb < B && g < hi; ++nb, ++g) {
            const uint32_t blk = g / per_blk, rem = g % per_blk;
            const uint32_t pg = rem / nseg, sg = rem % nseg;
            const uint32_t u = pg / PPU, pp = pg % PPU;
            uint32_t base = 0, su = 0, du = 0;
            for (uint32_t p = 0; p < np; ++p) {
                const uint32_t s0 = w[1 + 3 * p], d0 = w[2 + 3 * p], cnt = w[3 + 3 * p];
                if (u < base + cnt) {
                    su = s0 + (u - base);
                    du = d0 + (u - base);
                    break;
                }
                base += cnt;
            }
            const uint32_t off = sg * SEGB;
            const uint32_t len = (nb_bytes - off) < SEGB ? (nb_bytes - off) : SEGB;
            dlen[nb] = len;
            daddr[nb] = D.get_noc_addr(blk * DSTRIDE + du * PPU + pp, off);
            noc_async_read(S.get_noc_addr(blk * SSTRIDE + su * PPU + pp, off), buf + nb * SEGB, len);
        }
        noc_async_read_barrier();
        for (uint32_t t = 0; t < nb; ++t) {
            noc_async_write(buf + t * SEGB, daddr[t], dlen[t]);
        }
        noc_async_write_barrier();
    }
}
"""


class ChipRowsPy:
    """One program: pages of ``src`` -> ``dst`` by a per-chip table of row pieces (ChipTables), every block (the dims
    before the rows) alike. Data movement only, COPY_CORES a chip. Not on the shipped path (PACKED_GLUED_DYNAMIC=off
    with several ring calls a layer, NC.7 BREADCRUMBS): P1.8 runs its descriptor through main's ttnn.generic_op (built a call, the
    table offset and byte count in its runtime args; the program cache keys its structure only)."""

    def __init__(self, mesh, src: ttnn.Tensor, dst: ttnn.Tensor, cst: ttnn.Tensor):
        self.mesh = mesh
        self.page, self.ppu, self.unit, self.blocks, self.sstride = _layout_geo(src)
        page, ppu, unit, blocks, self.dstride = _layout_geo(dst)
        assert (page, ppu, unit, blocks) == (self.page, self.ppu, self.unit, self.blocks), (src.shape, dst.shape)
        self.segb = min(-(-self.page // 64) * 64, SEG_BYTES)
        self.batch = max(1, min(32, BATCH_BYTES // self.segb))
        x, y = COPY_CORES
        self.cores = [(i, j) for j in range(y) for i in range(x)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))])
        self.cpage = int(cst.shape[-1]) * 4
        self._pp = None

    def _build(self, src, cst, dst, toff: int = 0, nb: int = 0):
        ct = [self.page, self.ppu, self.batch, len(self.cores), self.blocks, self.sstride, self.dstride, self.segb]
        for t in (src, cst, dst):
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        size = 64 + 128 + self.batch * self.segb
        prog = ttnn.ProgramDescriptor()
        prog.cbs = [
            ttnn.CBDescriptor(
                total_size=size, core_ranges=self.crs, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint8, size)]
            )
        ]
        rt = ttnn.RuntimeArgs()
        a = [int(src.buffer_address()), int(cst.buffer_address()), int(dst.buffer_address())]
        for k, (cx, cy) in enumerate(self.cores):
            rt[cx][cy] = a + [k, int(toff), int(nb), self.cpage]
        prog.kernels = [
            ttnn.KernelDescriptor(
                kernel_source=_ROWS_KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=self.crs,
                compile_time_args=ct,
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
                ),
            )
        ]
        sp, tp = tuple(self.mesh.shape)
        md = ttnn.MeshProgramDescriptor()
        md[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(sp - 1, tp - 1))] = prog
        return md

    def __call__(self, src: ttnn.Tensor, dst: ttnn.Tensor, cst: ttnn.Tensor, table: int, cbytes=None) -> None:
        io = [src, cst, dst]
        nb = self.page if cbytes is None else max(64, min(self.page, -(-int(cbytes) // 64) * 64))
        ttnn.generic_op(io, self._build(src, cst, dst, int(table) * TABLE_WORDS * 4, nb))  # (P1.8: main's generic_op)
