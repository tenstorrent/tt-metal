# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""unified_routed_expert_moe as a ttnn.generic_op op, table-addressed weights only (gpt-oss's routed prefill, TP mode).

Host-side port of ttnn.experimental.deepseek_prefill.unified_routed_expert_moe (ttnn main + PR #67196: the wrapper
unified_routed_expert_ffn.cpp, the device op's validation, and unified_routed_expert_ffn_program_factory.cpp), running
the same device kernels from ./kernels. Only the configuration gpt-oss calls is supported, and every other input is
rejected with an assertion:
  * weight_pages + gate_up_weight_source + down_weight_source (up_weight_source optional), empty projection lists;
  * activation SwiGluOai with gate / up / down biases (one per local expert);
  * dispatched_buffer ROW_MAJOR bf16 in DRAM, x_row_index given, output_row_major=True;
  * the default compute config (LoFi, bf16 DEST, exact SFPU: the only one the C++ accepts either).

The returned tensor is a new [x_row_index length, H] bf16 ROW_MAJOR DRAM tensor, as the C++ wrapper allocates it.

Caching: the program (kernels, circular buffers, semaphores) depends only on the call's shapes, dtypes, memory layouts
and scalars, never on buffer addresses: those are the kernels' common runtime args. _PROGRAMS maps a cheap key of
those (see _key) to the built descriptors and a program hash (ProgramDescriptor.custom_program_hash, so generic_op
does not re-walk the descriptor per call); a call on a known key only allocates the output, writes the addresses and
dispatches. Validation (the C++ validate_on_program_cache_miss) runs on a key miss only, as in the C++.
"""

import math
import os
from types import SimpleNamespace

import ttnn

from . import plan as P
from . import program

UINT32_MAX = P.UINT32_MAX

# Physical L1 per worker core (C++ device->l1_size_per_core(): the SoC descriptor's worker_l1_size). Not exposed to
# Python; the values of the SoC descriptors.
_L1_SIZE_PER_CORE = {"blackhole": 1572864, "wormhole_b0": 1499136}

# key (_key) -> SimpleNamespace(kernels, cbs, sems, phash, plan)
_PROGRAMS = {}


def _tile_bytes(dtype):
    return {
        ttnn.bfloat16: P.TILE_BYTES_BF16,
        ttnn.bfloat8_b: P.TILE_BYTES_BF8,
        ttnn.bfloat4_b: P.TILE_BYTES_BF4,
    }[dtype]


def _is_dram_interleaved(t):
    mc = t.memory_config()
    return mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _layout_key(t):
    mc = t.memory_config()
    return (mc.buffer_type, mc.memory_layout)


def _l1_size_per_core(device):
    if ttnn.device.is_blackhole(device):
        return _L1_SIZE_PER_CORE["blackhole"]
    if ttnn.device.is_wormhole_b0(device):
        return _L1_SIZE_PER_CORE["wormhole_b0"]
    raise AssertionError(f"unified_routed_expert_moe: unknown L1 size of {device.arch()}")


def _aligned_size_per_bank(t, dram_banks):
    """Buffer::aligned_size_per_bank of a DRAM tensor: ceil(pages / banks) * aligned page (interleaved), one shard's
    pages * aligned page (sharded: num_dev_pages = pages per shard * nodes with data, spread over those nodes)."""
    page = t.buffer_aligned_page_size()
    mc = t.memory_config()
    if mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        return -(-t.buffer_num_pages() // dram_banks) * page
    spec = mc.shard_spec
    assert spec is not None, f"weight source: a sharded source needs a (legacy) shard spec, got {mc}"
    h, w = spec.shape
    if t.layout == ttnn.TILE_LAYOUT:
        th, tw = t.tile.tile_shape
        pages = (h // th) * (w // tw)
    else:
        pages = h  # ROW_MAJOR: one page per shard row
    return pages * page


def _validate_compute_kernel_config(cfg):
    """validate_compute_kernel_config: the kernels run LoFi, a bf16 DEST and exact SFPU whatever is asked."""
    if cfg is None:
        return
    assert cfg.math_fidelity == ttnn.MathFidelity.LoFi, "unified_routed_expert_ffn runs at LoFi only"
    assert not cfg.fp32_dest_acc_en, "unified_routed_expert_ffn needs fp32_dest_acc_en=False (bf16 DEST)"
    assert not cfg.math_approx_mode, "unified_routed_expert_ffn needs math_approx_mode=False"


def _key(
    device,
    x,
    x_row_index,
    counts,
    idx,
    start,
    pages,
    gu_src,
    up_src,
    d_src,
    gate_biases,
    down_biases,
    m_tiles,
    l1_end,
    zero_output_row,
    min_active_tokens,
    max_active_tokens,
    gate_up_k_stride,
    down_k_stride,
    weights_n_gate_up,
    weights_n_down,
    weights_k_gate_up,
    weights_k_down,
    weights_dtype,
    transposed,
):
    """Everything the program depends on. Shapes, dtypes and layouts of every tensor whose accessor or size goes into
    the program; the memory layouts of the per-call tensors (the persistent weight sources, table and biases are
    validated on a miss and assumed to keep their memory configs for a given shape / dtype)."""
    gb, db = gate_biases[0], down_biases[0]
    grid = device.compute_with_storage_grid_size()
    return (
        # the device, and what of it sizes the program (a reopened device may reuse the id with another L1 layout)
        (device.id(), grid.x, grid.y, ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)),
        tuple(x.shape),
        x.dtype,
        x.layout,
        _layout_key(x),
        tuple(x_row_index.shape),
        x_row_index.dtype,
        _layout_key(x_row_index),
        tuple(counts.shape),
        _layout_key(counts),
        tuple(idx.shape),
        _layout_key(idx),
        tuple(start.shape),
        _layout_key(start),
        tuple(pages.shape),
        tuple(gu_src.shape),
        gu_src.dtype,
        None if up_src is None else (tuple(up_src.shape), up_src.dtype),
        tuple(d_src.shape),
        d_src.dtype,
        len(gate_biases),
        gb.dtype,
        tuple(gb.shape),
        tuple(db.shape),
        m_tiles,
        l1_end,
        zero_output_row,
        min_active_tokens,
        max_active_tokens,
        gate_up_k_stride,
        down_k_stride,
        weights_n_gate_up,
        weights_n_down,
        weights_k_gate_up,
        weights_k_down,
        weights_dtype,
        transposed,
        os.environ.get("DS_NO_WRITER_MCAST") is None,  # kWriterMcastsIn1 (read by the C++ factory per build)
    )


def _validate(device, x, x_row_index, counts, idx, start, pages, sources, biases, out, s):
    """The C++ wrapper / prim / validate_on_program_cache_miss checks that apply to the supported configuration."""
    TILE = P.TILE
    E = s.experts_per_chip
    did = device.id()
    # x (validate_on_program_cache_miss)
    assert x.dtype == ttnn.bfloat16, f"x must be BFLOAT16 when x_is_row_major, got {x.dtype}"
    assert _is_dram_interleaved(x), "x must be DRAM-interleaved"
    xs = list(x.shape)
    assert len(xs) >= 2, f"x must have rank >= 2, got rank {len(xs)}"
    assert all(d == 1 for d in xs[:-2]), f"x leading dims must be 1, got {xs}"
    xp = list(x.padded_shape)
    assert xp[-2] % TILE == 0, f"x M ({xp[-2]}) must be tile-aligned"
    assert s.m_tiles > 0, "m_tiles must be > 0"
    out_rows = list(out.padded_shape)[-2]
    assert s.m_tiles <= out_rows // TILE, f"m_tiles ({s.m_tiles}) must be <= the buffer capacity ({out_rows // TILE})"

    # weight_pages (validate_weight_pages)
    n_gu, n_d, k_gu, k_d = s.weights_n_gate_up, s.weights_n_down, s.weights_k_gate_up, s.weights_k_down
    assert n_gu > 0 and n_d > 0 and k_gu > 0 and k_d > 0, (
        f"weight_pages needs weights_n_gate_up, weights_n_down, weights_k_gate_up and weights_k_down > 0 (got {n_gu}, "
        f"{n_d}, {k_gu}, {k_d})"
    )
    assert s.weights_dtype in (
        ttnn.bfloat4_b,
        ttnn.bfloat8_b,
        ttnn.bfloat16,
    ), f"weights_dtype must be BFLOAT4_B, BFLOAT8_B or BFLOAT16, got {s.weights_dtype}"
    row_words = 2 * (2 * n_gu + n_d)
    assert pages.dtype == ttnn.uint32, f"weight_pages must be UINT32, got {pages.dtype}"
    assert pages.layout == ttnn.ROW_MAJOR_LAYOUT, "weight_pages must be ROW_MAJOR"
    assert pages.memory_config().buffer_type == ttnn.BufferType.DRAM, "weight_pages must be in DRAM"
    assert pages.device().id() == did, "weight_pages must be on the same mesh device as x"
    ps = list(pages.shape)
    assert len(ps) >= 2 and ps[-1] == row_words and math.prod(ps) == E * row_words, (
        f"weight_pages must be [experts_per_chip = {E}, {row_words}] (2 * (2 * weights_n_gate_up + weights_n_down) "
        f"uint32 per expert), got shape {ps}"
    )
    assert (
        pages.buffer_page_size() == row_words * 4
    ), f"weight_pages must hold one expert row per page ({row_words * 4} B), got {pages.buffer_page_size()} B pages"
    tile_bytes = _tile_bytes(s.weights_dtype)
    for name, src, k_stride, k_tiles, bank_bytes in sources:
        assert src.memory_config().buffer_type == ttnn.BufferType.DRAM, f"{name} must be in DRAM"
        assert src.device().id() == did, f"{name} must be on the same mesh device as x"
        assert k_stride >= tile_bytes and k_stride % s.dram_align == 0, (
            f"{name}: k stride ({k_stride} B) must be >= the {s.weights_dtype} tile size ({tile_bytes} B) and a "
            f"multiple of the DRAM alignment ({s.dram_align} B)"
        )
        span = (k_tiles - 1) * k_stride + tile_bytes
        assert span <= bank_bytes, (
            f"{name}: one column spans {span} B ({k_tiles} tiles at a {k_stride} B stride), more than the source's "
            f"allocation per DRAM bank ({bank_bytes} B)"
        )
    # weight dims vs x
    assert xp[-1] == k_gu * TILE, f"x's last dim {xp[-1]} must match gate/up's K dim ({k_gu * TILE})"
    assert n_gu * TILE == k_d * TILE, f"gate/up N ({n_gu * TILE}) must equal down K ({k_d * TILE})"
    assert n_d * TILE == xp[-1], f"down N ({n_d * TILE}) must equal x K ({xp[-1]})"

    # counts / global_expert_idx_table
    for name, a in (("counts", counts), ("global_expert_idx_table", idx)):
        assert a.dtype == ttnn.uint32, f"{name} must be UINT32"
        assert a.layout == ttnn.ROW_MAJOR_LAYOUT, f"{name} must be ROW_MAJOR layout, got {a.layout}"
        assert _is_dram_interleaved(a), f"{name} must be DRAM-interleaved"
        assert list(a.shape)[-1] <= P.MAX_GLOBAL_EXPERTS, (
            f"{name} length ({list(a.shape)[-1]}) exceeds the maximum supported number of experts "
            f"({P.MAX_GLOBAL_EXPERTS})"
        )
    assert E <= list(idx.shape)[-1], f"experts_per_chip ({E}) must be <= idx_table size ({list(idx.shape)[-1]})"
    assert E <= P.MAX_LOCAL_EXPERTS, f"experts_per_chip ({E}) must be <= {P.MAX_LOCAL_EXPERTS}"
    assert s.min_active_tokens <= s.max_active_tokens, (
        f"unified_routed_expert_ffn: active-token band is inverted: min_active_tokens {s.min_active_tokens} > "
        f"max_active_tokens {s.max_active_tokens}"
    )

    # expert_region_offsets
    ss = list(start.shape)
    assert start.dtype == ttnn.uint32, "expert_region_offsets must be UINT32"
    assert start.layout == ttnn.ROW_MAJOR_LAYOUT, f"expert_region_offsets must be ROW_MAJOR layout, got {start.layout}"
    assert _is_dram_interleaved(start), "expert_region_offsets must be DRAM-interleaved"
    assert len(ss) == 1 or (
        len(ss) == 2 and ss[0] == 1
    ), f"expert_region_offsets must be 1D or 2D with first dimension == 1, got shape {ss}"
    assert ss[-1] <= P.MAX_GLOBAL_EXPERTS, f"expert_region_offsets length ({ss[-1]}) exceeds {P.MAX_GLOBAL_EXPERTS}"
    assert (
        ss[-1] == list(counts.shape)[-1]
    ), f"expert_region_offsets length ({ss[-1]}) must equal counts length ({list(counts.shape)[-1]})"

    # output (allocated here, as the C++ wrapper does)
    os_ = list(out.shape)
    assert os_[-1] % TILE == 0, f"a ROW_MAJOR output needs a tile-aligned row width, got {os_[-1]}"
    assert (
        s.zero_output_row == UINT32_MAX or s.zero_output_row < os_[-2]
    ), f"zero_output_row ({s.zero_output_row}) is outside the output's {os_[-2]} rows"
    assert out_rows % TILE == 0, f"output M ({out_rows}) must be tile-aligned"

    # x_row_index
    assert x_row_index.device().id() == did, "x_row_index must be on the same mesh device as x"
    assert x_row_index.dtype == ttnn.uint32, f"x_row_index must be UINT32, got {x_row_index.dtype}"
    assert x_row_index.layout == ttnn.ROW_MAJOR_LAYOUT, "x_row_index must be ROW_MAJOR"
    assert _is_dram_interleaved(x_row_index), "x_row_index must be DRAM-interleaved"
    ishape = list(x_row_index.shape)
    assert ishape[-1] == math.prod(ishape), f"x_row_index must be a single row (leading dims 1), got shape {ishape}"
    assert ishape[-1] >= out_rows, f"x_row_index length ({ishape[-1]}) must cover every output row ({out_rows})"

    # biases
    gate_biases, up_biases, down_biases = biases
    assert len(gate_biases) == E and len(up_biases) == E and len(down_biases) == E, (
        f"bias lists must have one entry per local expert ({E}), got "
        f"({len(gate_biases)}, {len(up_biases)}, {len(down_biases)})"
    )
    dtype0 = gate_biases[0].dtype
    for e in range(E):
        for name, b, n in (
            ("gate_bias", gate_biases[e], n_gu * TILE),
            ("up_bias", up_biases[e], n_gu * TILE),
            ("down_bias", down_biases[e], n_d * TILE),
        ):
            assert b.layout == ttnn.TILE_LAYOUT, f"{name}[{e}] must be TILE layout"
            assert _is_dram_interleaved(b), f"{name}[{e}] must be DRAM-interleaved"
            ls = list(b.shape)
            assert (
                ls[-1] == n and math.prod(ls) == n
            ), f"{name}[{e}] logical shape {ls} must be a single row of its projection N ({n})"
            assert list(b.padded_shape)[-1] == n, f"{name}[{e}] padded last dim must match its projection N ({n})"
            assert b.dtype == dtype0, "all gate/up/down biases must share one dtype"


def unified_routed_expert_moe(
    dispatched_buffer,
    expert_region_offsets,
    expert_token_counts,
    global_expert_idx_table,
    gate_projs,
    up_projs,
    down_projs,
    max_dispatched_tokens_per_expert,
    compute_kernel_config=None,
    activation=None,
    gate_biases=None,
    up_biases=None,
    down_biases=None,
    min_active_tokens=0,
    max_active_tokens=UINT32_MAX,
    l1_end=0,
    x_row_index=None,
    output_row_major=False,
    zero_output_row=UINT32_MAX,
    weight_pages=None,
    gate_up_weight_source=None,
    down_weight_source=None,
    up_weight_source=None,
    gate_up_k_stride=0,
    down_k_stride=0,
    weights_n_gate_up=0,
    weights_n_down=0,
    weights_k_gate_up=0,
    weights_k_down=0,
    weights_dtype=None,
    weights_tile=None,
):
    """ttnn.experimental.deepseek_prefill.unified_routed_expert_moe, table-addressed weights (module doc). Returns the
    [x_row_index length, H] bf16 ROW_MAJOR DRAM output; rows outside every expert region are left uninitialized except
    zero_output_row, which is zeroed."""
    x = dispatched_buffer
    # the supported configuration (module doc); anything else would need a code path this port does not have
    assert not gate_projs and not up_projs and not down_projs, "only table-addressed weights: projection lists empty"
    assert (
        weight_pages is not None and gate_up_weight_source is not None and down_weight_source is not None
    ), "weight_pages, gate_up_weight_source and down_weight_source are required"
    assert weights_dtype is not None, "weight_pages needs weights_dtype (the weight tiles' data format)"
    assert activation == ttnn.RoutedExpertActivation.SwiGluOai, f"only SwiGluOai is supported, got {activation}"
    assert (
        gate_biases is not None and up_biases is not None and down_biases is not None
    ), "gate / up / down biases are required"
    assert len(gate_biases) > 0 and len(gate_biases) == len(up_biases) == len(down_biases), "bias list lengths"
    assert x_row_index is not None, "x_row_index is required"
    assert output_row_major, "only output_row_major=True is supported"
    assert x.layout == ttnn.ROW_MAJOR_LAYOUT, "dispatched_buffer must be ROW_MAJOR"
    _validate_compute_kernel_config(compute_kernel_config)
    transposed = False
    if weights_tile is not None:
        transposed = bool(weights_tile.transpose_within_face)
    m_tiles = (max_dispatched_tokens_per_expert + 31) // 32
    device = x.device()

    key = _key(
        device,
        x,
        x_row_index,
        expert_token_counts,
        global_expert_idx_table,
        expert_region_offsets,
        weight_pages,
        gate_up_weight_source,
        up_weight_source,
        down_weight_source,
        gate_biases,
        down_biases,
        m_tiles,
        l1_end,
        zero_output_row,
        min_active_tokens,
        max_active_tokens,
        gate_up_k_stride,
        down_k_stride,
        weights_n_gate_up,
        weights_n_down,
        weights_k_gate_up,
        weights_k_down,
        weights_dtype,
        transposed,
    )
    xs, rows = key[1], key[5][-1]  # (x shape, x_row_index shape[-1]: the output has one row per index entry)
    out_shape = list(xs[:-2]) + [rows, xs[-1]]
    out = ttnn.empty.function(
        out_shape,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    entry = _PROGRAMS.get(key)
    if entry is None:
        entry = _build(
            key,
            device,
            x,
            x_row_index,
            expert_token_counts,
            global_expert_idx_table,
            expert_region_offsets,
            weight_pages,
            gate_up_weight_source,
            up_weight_source,
            down_weight_source,
            (gate_biases, up_biases, down_biases),
            out,
            weights_tile,
            SimpleNamespace(
                m_tiles=m_tiles,
                l1_end=l1_end,
                zero_output_row=zero_output_row,
                min_active_tokens=min_active_tokens,
                max_active_tokens=max_active_tokens,
                gate_up_k_stride=gate_up_k_stride,
                down_k_stride=down_k_stride,
                weights_n_gate_up=weights_n_gate_up,
                weights_n_down=weights_n_down,
                weights_k_gate_up=weights_k_gate_up,
                weights_k_down=weights_k_down,
                weights_dtype=weights_dtype,
                weights_tile_transposed=transposed,
                writer_mcasts_in1=key[-1],
            ),
        )
        _PROGRAMS[key] = entry

    # Per call: only the buffer addresses (common runtime args; the program hash ignores their values).
    up_src = gate_up_weight_source if up_weight_source is None else up_weight_source
    start_addr = expert_region_offsets.buffer_address()
    weights = [
        gate_up_weight_source.buffer_address(),
        up_src.buffer_address(),
        down_weight_source.buffer_address(),
        weight_pages.buffer_address(),
    ]
    kernels = entry.kernels
    kernels[0].common_runtime_args = (
        [
            x.buffer_address(),
            expert_token_counts.buffer_address(),
            global_expert_idx_table.buffer_address(),
            start_addr,
        ]
        + weights
        + [b.buffer_address() for b in gate_biases]
        + [b.buffer_address() for b in up_biases]
        + [b.buffer_address() for b in down_biases]
        + [x_row_index.buffer_address()]
    )
    kernels[1].common_runtime_args = [out.buffer_address(), start_addr] + weights
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=entry.sems, cbs=entry.cbs)
    desc.custom_program_hash = entry.phash
    io = [x, expert_token_counts, global_expert_idx_table, expert_region_offsets, gate_up_weight_source]
    if up_weight_source is not None:
        io.append(up_weight_source)
    io += [down_weight_source, weight_pages, x_row_index, out]
    ttnn.generic_op.function(io, desc)
    return out


def _build(key, device, x, x_row_index, counts, idx, start, pages, gu_src, up_src, d_src, biases, out, weights_tile, s):
    """Validate the call (the C++ checks of a program-cache miss) and build its program descriptors."""
    if weights_tile is not None:
        assert list(weights_tile.tile_shape) == [P.TILE, P.TILE] and bool(weights_tile.transpose_within_face) == bool(
            weights_tile.transpose_of_faces
        ), f"weights_tile must be a 32x32 tile, transposed or not, got {weights_tile}"
    gate_biases, up_biases, down_biases = biases
    s.experts_per_chip = len(gate_biases)
    row_words = 2 * (2 * s.weights_n_gate_up + s.weights_n_down)
    assert math.prod(list(pages.shape)) == s.experts_per_chip * row_words, (
        f"weight_pages {list(pages.shape)} must hold one {row_words}-word row per local expert "
        f"({s.experts_per_chip} biases given)"
    )
    s.dram_align = ttnn.get_dram_alignment(device)
    dram_banks = device.dram_grid_size().x
    up_or_gu = gu_src if up_src is None else up_src
    gu_bank = _aligned_size_per_bank(gu_src, dram_banks)
    up_bank = _aligned_size_per_bank(up_or_gu, dram_banks)
    d_bank = _aligned_size_per_bank(d_src, dram_banks)
    sources = [
        ("gate_up_weight_source", gu_src, s.gate_up_k_stride, s.weights_k_gate_up, gu_bank),
        ("up_weight_source", up_or_gu, s.gate_up_k_stride, s.weights_k_gate_up, up_bank),
        ("down_weight_source", d_src, s.down_k_stride, s.weights_k_down, d_bank),
    ]
    _validate(device, x, x_row_index, counts, idx, start, pages, sources, biases, out, s)

    _, grid_x, grid_y, l1_reserved = key[0]
    has_zero_row = s.zero_output_row != UINT32_MAX
    bias_dtype = gate_biases[0].dtype
    p = P.plan(
        grid_x=grid_x,
        grid_y=grid_y,
        m_tiles=s.m_tiles,
        experts_per_chip=s.experts_per_chip,
        k_gate_tiles=list(x.padded_shape)[-1] // P.TILE,
        n_gate_tiles=s.weights_n_gate_up,
        k_down_tiles=s.weights_k_down,
        n_down_tiles=s.weights_n_down,
        weight_tile_bytes=_tile_bytes(s.weights_dtype),
        bias_tile_bytes=_tile_bytes(bias_dtype),
        pages_page_bytes=pages.buffer_aligned_page_size(),
        has_zero_row=has_zero_row,
        l1_size_per_core=_l1_size_per_core(device),
        l1_reserved=l1_reserved,
        l1_end=s.l1_end,
        dram_align=s.dram_align,
    )
    sat = lambda v: min(v, UINT32_MAX)  # noqa: E731  (bank_bytes saturates to uint32)
    t = SimpleNamespace(
        x=x,
        counts=counts,
        idx=idx,
        start=start,
        pages=pages,
        gate_bias=gate_biases[0],
        up_bias=up_biases[0],
        down_bias=down_biases[0],
        x_row_index=x_row_index,
        out=out,
        experts_per_chip=s.experts_per_chip,
        x_rows=x.buffer_num_pages(),
        x_row_index_len=list(x_row_index.shape)[-1],
        counts_entries=list(counts.shape)[-1],
        idx_entries=list(idx.shape)[-1],
        counts_page_bytes=counts.buffer_aligned_page_size(),
        idx_page_bytes=idx.buffer_aligned_page_size(),
        start_page_bytes=start.buffer_aligned_page_size(),
        dst_M_tiles=list(out.padded_shape)[-2] // P.TILE,
        gate_up_k_stride=s.gate_up_k_stride,
        down_k_stride=s.down_k_stride,
        gu_bank_bytes=sat(gu_bank),
        up_bank_bytes=sat(up_bank),
        d_bank_bytes=sat(d_bank),
        bias_dtype=bias_dtype,
        bias_tile_bytes=_tile_bytes(bias_dtype),
        has_zero_row=has_zero_row,
        zero_output_row=s.zero_output_row,
        min_active_tokens=s.min_active_tokens,
        max_active_tokens=s.max_active_tokens,
        weights_dtype=s.weights_dtype,
        weights_tile_transposed=s.weights_tile_transposed,
    )
    kernels, cbs, sems = program.build(p, device, t, s.writer_mcasts_in1)
    phash = hash(("models.demos.gpt_oss.routed_ffn", repr(key))) & ((1 << 64) - 1)
    return SimpleNamespace(kernels=kernels, cbs=cbs, sems=sems, phash=phash, plan=p)
