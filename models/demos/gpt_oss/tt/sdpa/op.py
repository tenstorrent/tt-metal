# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Chunked (paged, resumed-prefill) causal SDPA with a K split, as a ttnn.generic_op op (gpt-oss's resumed prefill,
attention/prefill.py under DFLASH_RESUME_SDPA_MAP with a split count s > 1).

Host-side port of the chunked K split of PR #69609 (tt-metal b9507206 plus cf4a5c2c8e): SDPAOperation's
SDPAProgramFactory::create_descriptor (ttnn/cpp/ttnn/operations/transformer/sdpa/device/sdpa_program_factory.cpp) for
the one kind of call that takes the K split, running copies of its kernels from ./kernels. With
SDPAProgramConfig.k_splits = s > 1, s adjacent cores share each (batch, head, Q chunk) unit, each over a disjoint
slice of the unit's K chunks; the last core of the group (the reducer, which holds the diagonal chunk) pulls the
others' raw (max, sum, out) states over the NoC (two semaphores: "state ready" bits and an ack), merges and normalizes
them. The grid holds num_cores // s such groups; group g runs a contiguous, balanced run of the units. ttnn main
ignores k_splits, so these programs exist only here.

Only the configuration gpt-oss reaches is ported, and _validate asserts it:
  * ttnn.transformer.chunked_scaled_dot_product_attention with chunk_start_idx_tensor (the flexible form: the start
    is read on device from an int32 [1] tensor), a paged K / V cache and an int32 ROW_MAJOR page table;
  * causal (always, chunked), no attention mask, no sliding window, no MLA, no paged-cache geometry override;
  * streaming compute (fp32_dest_acc_en off), so the K split applies; any math fidelity / approx mode;
  * tile-layout interleaved Q, K, V and output; an optional attention sink (gpt-oss passes its sinks);
  * SDPAProgramConfig with k_splits > 1, no sub_core_grids, no min_blocked_pack_tiles, the device's full grid or a
    smaller one.
Derived and fixed by these: no K/V chains (kv_chain_mode 0, chunked), no K/V retention, no zigzag, no GQA Q-head
crossing, no pair distribution, q_buffer_factor 1, two K/V slots, the lightweight causal mask (2 bf16 tiles).

chunked_scaled_dot_product_attention below is what the model calls: a call whose program config asks for a K split
and that ttnn's ksplit_eligible would accept (k_splits > 1, fp32_dest_acc_en off, no sliding window, at least two
cores) runs here; every other call goes to ttnn.transformer.chunked_scaled_dot_product_attention unchanged (with
k_splits > 1 on an ineligible call ttnn runs without a split, as here).

One kernel change (marked "model-local change" in the copies): the reader reads the seven buffer addresses from common
runtime args 0..6 instead of its per-core args 0..6 (dropped), and the writer reads the output address from common
runtime arg 0 (its per-core arg 0 stays, unused). Nothing else in the kernels differs; the output is bit-identical to
the patched ttnn op (tests/unit/test_sdpa_ksplit_custom_op.py).

Caching: the program depends only on the call's tensor specs, the program config, the compute config and the scale
(see _key); buffer addresses are the only per-call values, and they are common runtime args. _PROGRAMS maps the key
to one ProgramDescriptor (with custom_program_hash, so generic_op does not re-walk it) built and validated on the
first call; a later call allocates the output and calls generic_op with a MeshProgramDescriptor holding the
descriptor with the call's eight buffer addresses in the reader's and writer's common runtime args (up to
_MESHES_PER_PROGRAM of them per program, by address; a new address set writes the addresses in place and copies the
descriptor into a new one). generic_op's cache hit then copies the runtime args into the cached program.

Host time (Blackhole, 2026-12-16): ~88 us a call on an idle device (generic_op ~62, _key ~14, the output ~5), and
100-390 us while the device still runs earlier calls; ttnn's own op takes ~20 us and 57-120 us. The gap is generic_op's
cache hit: a ProgramDescriptor from Python carries no buffer bindings (emplace_runtime_args / get_dynamic_runtime_args
are C++-only), so every hit takes the adapter's slow path, copying the descriptor and re-applying every core's runtime
args. Making that cheaper needs a ttnn change.
"""

import math
import struct
from pathlib import Path
from types import SimpleNamespace

import ttnn

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
READER_KERNEL = str(KERNEL_DIR / "dataflow" / "reader_interleaved.cpp")
WRITER_KERNEL = str(KERNEL_DIR / "dataflow" / "writer_interleaved.cpp")
COMPUTE_KERNEL = str(KERNEL_DIR / "compute" / "sdpa.cpp")

TILE = 32
MAX_K_SPLIT = 8  # the factory's kMaxChunkedKSplit
INACTIVE_CB = 0xFFFFFFFF  # sdpa_cb::CBIds::inactive
# tt::tile_size of a 32 x 32 tile per data type
TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.float32: 4096,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat4_b: 576,
    ttnn.int32: 4096,
    ttnn.uint32: 4096,
}
SUBBLOCKS = (
    (2, 4), (4, 2), (1, 8), (8, 1), (1, 7), (7, 1), (2, 3), (3, 2), (1, 6), (6, 1),
    (1, 5), (5, 1), (2, 2), (1, 4), (4, 1), (1, 3), (3, 1), (1, 2), (2, 1), (1, 1),
)  # fmt: skip

_PROGRAMS = {}  # _key -> SimpleNamespace(desc, reader, writer, meshes, mesh_range, out_shape, out_dtype, plan)
_MESHES_PER_PROGRAM = 16  # MeshProgramDescriptors kept per program, by their eight buffer addresses
_ROUTES = {}  # route key -> True when the call takes the K split (this op)


def chunked_scaled_dot_product_attention(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    page_table_tensor,
    *,
    chunk_start_idx_tensor,
    program_config,
    compute_kernel_config=None,
    sliding_window_size=None,
    attention_sink=None,
    scale=None,
    memory_config=None,
):
    """ttnn.transformer.chunked_scaled_dot_product_attention (flexible form): this module's K-split op when the call
    takes the K split (module doc), else ttnn's."""
    if program_config is not None and program_config.k_splits > 1:
        fp32 = compute_kernel_config is not None and compute_kernel_config.fp32_dest_acc_en
        grid = program_config.compute_with_storage_grid_size
        if not fp32 and not sliding_window_size and grid.x * grid.y >= 2:
            return chunked_sdpa_ksplit(
                input_tensor_q,
                input_tensor_k,
                input_tensor_v,
                page_table_tensor,
                chunk_start_idx_tensor,
                program_config,
                compute_kernel_config,
                attention_sink=attention_sink,
                scale=scale,
                memory_config=memory_config,
            )
    return ttnn.transformer.chunked_scaled_dot_product_attention(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        page_table_tensor,
        chunk_start_idx_tensor=chunk_start_idx_tensor,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        sliding_window_size=sliding_window_size,
        attention_sink=attention_sink,
        scale=scale,
        memory_config=memory_config,
    )


def chunked_sdpa_ksplit(
    q, k, v, page_table, chunk_start_idx, program_config, compute_kernel_config, attention_sink=None, scale=None,
    memory_config=None,
):  # fmt: skip
    """The K-split chunked SDPA (module doc), whatever the routing says. Returns a new [B, NQH, Sq, DH] TILE tensor of
    q's dtype in memory_config (DRAM interleaved by default, as ttnn)."""
    out_mem = ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config
    # every call, before the cache lookup (the key holds q's device only): the program runs on q's device and reads the
    # other operands by buffer address alone
    device = q.device()
    did = device.id()
    for name, t in (("k", k), ("v", v), ("page_table", page_table), ("chunk_start_idx", chunk_start_idx),
                    ("attention_sink", attention_sink)):  # fmt: skip
        if t is not None:
            d = t.device()
            assert d is not None and d.id() == did, f"{name} must be on q's device"
    key = _key(
        device, q, k, v, page_table, chunk_start_idx, attention_sink, program_config, compute_kernel_config, scale,
        out_mem,
    )  # fmt: skip
    entry = _PROGRAMS.get(key)
    if entry is None:
        entry = _PROGRAMS[key] = _build(
            key, q, k, v, page_table, chunk_start_idx, attention_sink, program_config, compute_kernel_config, scale,
            out_mem,
        )  # fmt: skip
    out = ttnn.empty(entry.out_shape, dtype=entry.out_dtype, layout=ttnn.TILE_LAYOUT, device=device,
                     memory_config=out_mem)  # fmt: skip
    sink_addr = attention_sink.buffer_address() if attention_sink is not None else 0
    addrs = (
        q.buffer_address(),
        k.buffer_address(),
        v.buffer_address(),
        0,  # no mask
        page_table.buffer_address(),
        sink_addr,
        chunk_start_idx.buffer_address(),
        out.buffer_address(),
    )
    io = [q, k, v, page_table, chunk_start_idx] + ([attention_sink] if attention_sink is not None else []) + [out]
    mesh_program = entry.meshes.get(addrs)
    if mesh_program is None:
        # generic_op copies a plain ProgramDescriptor into a MeshProgramDescriptor on every call (~17 us here), so
        # keep a few with their addresses written in, as combine/fused_rs.py does
        entry.reader.common_runtime_args = list(addrs[:7])
        entry.writer.common_runtime_args = [addrs[7]]
        mesh_program = ttnn.MeshProgramDescriptor()
        mesh_program[entry.mesh_range] = entry.desc
        if len(entry.meshes) >= _MESHES_PER_PROGRAM:
            entry.meshes.pop(next(iter(entry.meshes)))
        entry.meshes[addrs] = mesh_program
    return ttnn.generic_op(io, mesh_program)


# ---------------------------------------------------------------------------------------------------------------- key


def _tensor_key(t):
    # no padded shape (1.6 us a tensor): the logical shape, the layout and the tile shape determine it
    if t is None:
        return None
    mc = t.memory_config()
    return (tuple(t.shape), t.dtype, t.layout, tuple(t.tile.tile_shape), mc.buffer_type, mc.memory_layout)


def _key(device, q, k, v, page_table, csi, sink, pc, ckc, scale, out_mem):
    grid = pc.compute_with_storage_grid_size
    ck = (
        None
        if ckc is None
        else (ckc.math_fidelity, ckc.math_approx_mode, ckc.fp32_dest_acc_en, ckc.packer_l1_acc, ckc.dst_full_sync_en)
    )
    return (
        (device.id(), grid.x, grid.y),
        _tensor_key(q),
        _tensor_key(k),
        _tensor_key(v),
        _tensor_key(page_table),
        _tensor_key(csi),
        _tensor_key(sink),
        (pc.q_chunk_size, pc.k_chunk_size, pc.exp_approx_mode, pc.k_splits, pc.sub_core_grids is None,
         pc.min_blocked_pack_tiles),
        ck,
        scale,
        (out_mem.buffer_type, out_mem.memory_layout),
    )  # fmt: skip


# --------------------------------------------------------------------------------------------------------- validation


def _interleaved(t):
    return t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _validate(q, k, v, page_table, csi, sink, pc, ckc, out_mem):
    """The device op's chunked-mode validation for this call, plus this op's scope (module doc)."""
    for name, t in (("q", q), ("k", k), ("v", v), ("page_table", page_table), ("chunk_start_idx", csi)):
        assert t.storage_type() == ttnn.StorageType.DEVICE, f"{name} must be on device"
        assert _interleaved(t), f"{name} must be interleaved (sharded SDPA operands are not supported)"
    for name, t in (("q", q), ("k", k), ("v", v)):
        assert t.layout == ttnn.TILE_LAYOUT, f"{name} must be tilized"
        assert tuple(t.tile.tile_shape) == (TILE, TILE), f"{name} must use 32 x 32 tiles"
        assert t.dtype in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b), f"{name}: unsupported dtype {t.dtype}"
        assert len(t.shape) == 4, f"{name} must be rank 4"
    assert ckc is not None, "a compute_kernel_config is required (the model always passes one)"
    assert not ckc.fp32_dest_acc_en, "fp32_dest_acc_en selects the non-streaming kernel, which has no K split"
    assert pc.k_splits > 1, "k_splits must be > 1 (k_splits == 1 is ttnn's program)"
    assert pc.sub_core_grids is None, "sub_core_grids is not ported"
    assert pc.min_blocked_pack_tiles is None, "min_blocked_pack_tiles is not ported"
    dgrid = q.device().compute_with_storage_grid_size()
    grid = pc.compute_with_storage_grid_size
    assert 2 <= grid.x * grid.y <= dgrid.x * dgrid.y, f"grid {grid.x}x{grid.y} on a {dgrid.x}x{dgrid.y} device"
    assert out_mem.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, "the output must be interleaved"
    # chunk_start_idx tensor: int32 [1]
    assert csi.dtype == ttnn.int32, f"chunk_start_idx tensor must be int32, got {csi.dtype}"
    assert list(csi.shape) == [1], f"chunk_start_idx tensor must have shape [1], got {list(csi.shape)}"
    # page table: int32 ROW_MAJOR [B, pages]
    assert page_table.layout == ttnn.ROW_MAJOR_LAYOUT, "page table must be row major"
    assert page_table.dtype == ttnn.int32, "page table must be int32"
    qs, ks, vs = list(q.shape), list(k.shape), list(v.shape)
    B, nqh, _, dh = qs
    assert ks[2] == vs[2], f"K page size must match V page size: {ks[2]} vs {vs[2]}"
    assert ks[2] % TILE == 0, f"block size {ks[2]} must be a multiple of {TILE}"
    assert list(page_table.shape)[0] == B, f"page table batch {list(page_table.shape)[0]} != {B}"
    assert ks[3] == dh and vs[3] == dh, f"head dims: Q {dh}, K {ks[3]}, V {vs[3]}"
    assert dh % TILE == 0, f"head dim {dh} must be a multiple of {TILE}"
    assert nqh % ks[1] == 0 and nqh % vs[1] == 0, f"GQA: {nqh} Q heads over {ks[1]} K / {vs[1]} V heads"
    assert pc.q_chunk_size % TILE == 0 and pc.k_chunk_size % TILE == 0, "chunk sizes must be multiples of 32"
    # only the sequence may be padded (validate_padding)
    for name, t in (("q", q), ("k", k), ("v", v)):
        s, p = list(t.shape), list(t.padded_shape)
        assert s[0] == p[0] and s[1] == p[1] and s[3] == p[3], f"{name}: only the sequence dim may be padded"
    if sink is not None:
        assert sink.storage_type() == ttnn.StorageType.DEVICE and _interleaved(sink), "sink must be interleaved"
        assert sink.layout == ttnn.TILE_LAYOUT, "attention sink must be tilized"
        ss = list(sink.shape)
        assert ss[0] == 1 and ss[1] == nqh and ss[2] == 1 and ss[3] == 1, f"attention sink must be [1, {nqh}, 1, 1]"
        assert sink.memory_config().buffer_type == ttnn.BufferType.DRAM, "attention sink must be in DRAM"


# ---------------------------------------------------------------------------------------------------- program helpers


def _accessor(t):
    """TensorAccessorArgs(buffer).get_compile_time_args(); [0, 0] for an absent tensor (ArgConfig::None, page 0)."""
    if t is None:
        return [0, 0]
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _largest_subblock(h, w, dst, max_h=0xFFFFFFFF, max_w=0xFFFFFFFF):
    """detail::determine_largest_subblock_size."""
    for sh, sw in SUBBLOCKS:
        if sh * sw > dst or sh > max_h or sw > max_w or h % sh or w % sw:
            continue
        return sh, sw
    return 1, 1


def _granularity(count, max_g):
    """detail::find_valid_granularity."""
    g = min(count, max_g)
    while g > 1 and count % g:
        g -= 1
    return g


def _dht_granularity(dht, vdht, dst):
    """compute_dht_granularity."""
    g = min(dht, vdht, dst)
    while g > 1 and (dht % g or vdht % g):
        g -= 1
    return g


def _streaming_qktv_h(sub_h, sub_w, dst, sq_chunk_t):
    """ttnn::transformer::sdpa::streaming_qktv_h (kernels/sdpa_streaming_qktv.hpp)."""
    return 2 if (sub_h == 1 and 2 * sub_w <= dst and sq_chunk_t >= 2) else sub_h


def plan(B, nqh, num_cores, q_num_chunks, k_splits):
    """The factory's K-split work split: ksplit_count and each core's (global_q_start, global_q_count, slice) in
    i = y * grid_x + x order (global_q_range_for_core under ksplit)."""
    s = min(k_splits, MAX_K_SPLIT, num_cores)
    total = B * nqh * q_num_chunks
    groups = num_cores // s
    base, rem = total // groups, total % groups
    ranges = []
    for i in range(num_cores):
        g = i // s
        if g >= groups:
            ranges.append((0, 0, i % s))
        else:
            ranges.append((g * base + min(g, rem), base + (1 if g < rem else 0), i % s))
    return SimpleNamespace(ksplit_count=s, groups=groups, total_q_chunks=total, ranges=ranges)


def _build(key, q, k, v, page_table, csi, sink, pc, ckc, scale, out_mem):
    """Validate the call and build its ProgramDescriptor (create_descriptor for this configuration)."""
    _validate(q, k, v, page_table, csi, sink, pc, ckc, out_mem)
    device = q.device()
    grid = pc.compute_with_storage_grid_size
    gx, gy = grid.x, grid.y
    num_cores = gx * gy

    qs, ks, vs = list(q.shape), list(k.shape), list(v.shape)
    B, NQH, Sq, DH = qs
    NKH, NVH, block_size = ks[1], vs[1], ks[2]
    if scale is None:
        scale = 1.0 / math.sqrt(float(list(q.padded_shape)[-1]))
    q_chunk, k_chunk = pc.q_chunk_size, pc.k_chunk_size

    # flexible chunked: Sk = Sq + the page table's width in tokens
    max_blocks = list(page_table.padded_shape)[1]
    Sk = Sq + max_blocks * block_size
    padded_Sq = -(-Sq // q_chunk) * q_chunk
    padded_Sk = -(-Sk // k_chunk) * k_chunk
    Skt = padded_Sk // TILE
    DHt = vDHt = DH // TILE
    valid_Sqt = -(-Sq // TILE)
    valid_Skt = -(-Sk // TILE)
    Sq_chunk_t, Sk_chunk_t = q_chunk // TILE, k_chunk // TILE
    q_num_chunks, k_num_chunks = padded_Sq // q_chunk, padded_Sk // k_chunk
    block_size_t = block_size // TILE
    page_table_stick_size = max_blocks * 4
    assert page_table_stick_size % 32 == 0, "page table stick size must be a multiple of 32"

    p = plan(B, NQH, num_cores, q_num_chunks, pc.k_splits)
    s = p.ksplit_count
    assert s > 1

    fidelity, approx, fp32, dst_full_sync = (
        ckc.math_fidelity, ckc.math_approx_mode, ckc.fp32_dest_acc_en, ckc.dst_full_sync_en,
    )  # fmt: skip
    assert not fp32
    exp_approx = True if pc.exp_approx_mode is None else bool(pc.exp_approx_mode)
    dst_size = 8  # fp32_dest_acc_en off
    use_sink = sink is not None

    qk_sub_h, qk_sub_w = _largest_subblock(Sq_chunk_t, Sk_chunk_t, dst_size)
    out_sub_h, out_sub_w = _largest_subblock(Sq_chunk_t, vDHt, dst_size, max_h=2)  # streaming: at most 2 rows
    assert Sq_chunk_t % out_sub_h == 0
    qk_in0_num_subblocks, qk_in1_num_subblocks = Sq_chunk_t // qk_sub_h, Sk_chunk_t // qk_sub_w
    out_in0_num_subblocks, out_in1_num_subblocks = Sq_chunk_t // out_sub_h, vDHt // out_sub_w
    out0_t = 2 * _streaming_qktv_h(out_sub_h, out_sub_w, dst_size, Sq_chunk_t) * vDHt

    stats_g = _granularity(Sq_chunk_t, dst_size)
    sub_exp_g = _granularity(Sk_chunk_t, dst_size)
    dht_g = _dht_granularity(DHt, vDHt, dst_size)
    reduce_g = _granularity(Sq_chunk_t, dst_size // 2)

    q_tiles = Sq_chunk_t * DHt  # q_buffer_factor 1 under the K split
    kv_slots = 2  # kv_chain_mode 0
    k_tiles, v_tiles = Sk_chunk_t * DHt * kv_slots, Sk_chunk_t * vDHt * kv_slots
    qk_tiles = Sq_chunk_t * Sk_chunk_t
    out_im_tiles = Sq_chunk_t * vDHt
    stats_tiles = Sq_chunk_t
    mask_tiles = 2  # lightweight causal mask: neginf + causal diagonal

    # ---- circular buffers, in the factory's allocation order (index = position)
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    cbs = []

    def cb(page_size, num_pages, dtype):
        idx = len(cbs)
        cbs.append(
            ttnn.CBDescriptor(
                total_size=page_size * num_pages,
                core_ranges=core_grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page_size)],
            )
        )
        return idx

    def tile_cb(num_tiles, dtype):
        return cb(TILE_BYTES[dtype], num_tiles, dtype)

    bf16 = ttnn.bfloat16
    scalar_dt = ttnn.float32 if q.dtype == ttnn.float32 else bf16
    c = SimpleNamespace()
    c.q_in = tile_cb(q_tiles, q.dtype)
    c.k_in = tile_cb(k_tiles, k.dtype)
    c.v_in = tile_cb(v_tiles, v.dtype)
    c.kv_fwd_ctrl = c.q_in
    c.mask_in = tile_cb(mask_tiles, bf16)
    # setup_windowed_cbs (not windowed): fallback ids
    c.cu_window_seqlens = c.windowed_q_offset = c.windowed_cu_reader = c.q_in
    c.windowed_k_range = cb(16, 2, ttnn.int32)  # the K split's slice ctrl CB
    c.identity_scale_in = tile_cb(1, scalar_dt)
    c.col_identity = tile_cb(1, scalar_dt)
    c.page_table = cb(page_table_stick_size, 1, ttnn.int32)
    c.mask_block_map = INACTIVE_CB
    c.csi_compute = cb(32, 1, ttnn.int32)
    c.csi_writer = cb(32, 1, ttnn.int32)
    c.attention_sink = tile_cb(1, sink.dtype) if use_sink else INACTIVE_CB
    c.recip_scratch = tile_cb(1, bf16)
    c.qk_im = tile_cb(qk_tiles, bf16)
    c.out_im_A = tile_cb(out_im_tiles, bf16)
    c.out_im_B = tile_cb(out_im_tiles, bf16)
    c.max_A = tile_cb(stats_tiles, bf16)
    c.max_B = tile_cb(stats_tiles, bf16)
    c.sum_A = tile_cb(stats_tiles, bf16)
    c.sum_B = tile_cb(stats_tiles, bf16)
    c.exp_max_diff = tile_cb(stats_tiles, bf16)
    c.out = tile_cb(out0_t, q.dtype)
    c.ksplit_max_in = tile_cb(stats_tiles, bf16)
    c.ksplit_sum_in = tile_cb(stats_tiles, bf16)
    c.ksplit_prev_out = tile_cb(out_im_tiles, bf16)
    c.ksplit_signal = cb(16, 1, ttnn.int32)

    # ---- semaphores: no K/V chain semaphores (causal, chunked); the K split's two
    ksplit_sem, ksplit_ack_sem = 0, 1
    sems = [ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=core_grid, initial_value=0)
            for i in (ksplit_sem, ksplit_ack_sem)]  # fmt: skip
    named = sorted(
        {
            "ksplit_count": s,
            "ksplit_sem_id": ksplit_sem,
            "ksplit_ack_sem_id": ksplit_ack_sem,
            "cb_ksplit_max_in": c.ksplit_max_in,
            "cb_ksplit_sum_in": c.ksplit_sum_in,
            "cb_ksplit_prev_out": c.ksplit_prev_out,
            "cb_ksplit_signal": c.ksplit_signal,
            "cb_ksplit_max_A": c.max_A,
            "cb_ksplit_sum_A": c.sum_A,
            "cb_ksplit_out_im_A": c.out_im_A,
        }.items()
    )

    # ---- compile-time args
    reader_ct = [
        B, NQH, NKH, NVH, Skt, valid_Sqt, valid_Skt, DHt, vDHt, Sq_chunk_t, q_num_chunks, Sk_chunk_t, k_num_chunks,
        num_cores,
        1,  # causal
        0, 0, 0,  # provided mask, broadcast batch / heads
        0,  # generated padding mask (causal: none)
        1,  # chunked
        block_size_t, page_table_stick_size,
        int(use_sink),
        0, 0,  # MLA
        qk_sub_h,
        0,  # sliding window
        1,  # streaming compute
        0, 0, 0, 0,  # chain semaphores (none), mcast off
        0,  # zigzag (off under the K split)
        0,  # windowed mode None
        0,  # kv_chain_mode
        0,  # mask block map
        kv_slots,
        0,  # fwd_done semaphore
        0,  # kv_retain
    ]  # fmt: skip
    assert len(reader_ct) == 39
    reader_ct += _accessor(q) + _accessor(k) + _accessor(v) + _accessor(None) + _accessor(page_table)
    reader_ct += _accessor(sink) + _accessor(csi) + _accessor(None) + _accessor(None) + _accessor(None)
    reader_ct += [
        c.q_in, c.k_in, c.v_in, c.mask_in, c.attention_sink, c.page_table, c.csi_compute, c.csi_writer,
        c.windowed_cu_reader, c.windowed_k_range, c.mask_block_map, c.kv_fwd_ctrl,
    ]  # fmt: skip

    identity_packed = 0x3F803F80  # pack_two_bfloat16_into_uint32(1.0, 1.0)
    writer_ct = [
        B, NQH, valid_Sqt, Sk, vDHt, Sq_chunk_t, q_num_chunks, Sk_chunk_t, k_num_chunks, identity_packed, num_cores,
        1,  # causal
        0, 0,  # provided mask, generated padding mask
        1,  # chunked
        0,  # sliding window
        1,  # lightweight mask
        1,  # streaming compute
        out_sub_h,
        0,  # K partial col
        0,  # zigzag
        0,  # windowed mode
        0,  # output_concat_heads
        0, 0, 0, 0, 0,  # chain semaphores, kv_chain_mode
        1, 1,  # gqa_pack, gqa_pack_sqt
    ]  # fmt: skip
    assert len(writer_ct) == 30

    scale_packed = struct.unpack("<I", struct.pack("<f", scale))[0]
    compute_ct = [
        Skt, DHt, vDHt, Sq_chunk_t, q_num_chunks, Sk_chunk_t, k_num_chunks,
        DHt,  # qk_in0_block_w
        qk_sub_w, qk_sub_h, qk_in0_num_subblocks, qk_in1_num_subblocks,
        Sk_chunk_t,  # out_in0_block_w
        out_sub_w, out_sub_h, out_in0_num_subblocks, out_in1_num_subblocks,
        1,  # causal
        0, 0,  # provided mask (windowed off), generated padding mask
        1,  # chunked
        scale_packed,
        0,  # sliding window
        int(use_sink),
        1,  # streaming compute
        valid_Skt,
        0,  # K partial col
        0,  # zigzag
        1,  # K-range ctrl CB (the K split)
        0,  # kv_retain
    ]  # fmt: skip
    assert len(compute_ct) == 30
    compute_ct += [
        c.q_in, c.k_in, c.v_in, c.mask_in, c.attention_sink, c.identity_scale_in, c.col_identity, c.csi_compute,
        c.recip_scratch, c.out, c.qk_im, c.out_im_A, c.out_im_B, c.max_A, c.max_B, c.sum_A, c.sum_B, c.exp_max_diff,
        c.windowed_k_range,
    ]  # fmt: skip

    # the output (its accessor goes into the writer's and the compute's compile-time args)
    out_shape = [B, NQH, Sq, DH]
    probe = ttnn.empty(out_shape, dtype=q.dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=out_mem)
    out_acc = _accessor(probe)
    ttnn.deallocate(probe)
    writer_ct += out_acc + _accessor(None) + _accessor(None)
    writer_ct += [
        c.mask_in, c.identity_scale_in, c.col_identity, c.csi_writer, c.out, c.cu_window_seqlens, c.windowed_q_offset,
        c.kv_fwd_ctrl,
    ]  # fmt: skip
    compute_ct += out_acc

    defines = sorted(
        {
            "STATS_GRANULARITY": str(stats_g),
            "SUB_EXP_GRANULARITY": str(sub_exp_g),
            "DHT_GRANULARITY": str(dht_g),
            "REDUCE_GRANULARITY": str(reduce_g),
            "EXP_APPROX_MODE": str(int(exp_approx)),
        }.items()
    )

    # ---- runtime args, i = y * grid_x + x
    reader_rt, writer_rt, compute_rt = [], [], []
    full = p.groups * s
    for i, (gq_start, gq_count, slc) in enumerate(p.ranges):
        core = ttnn.CoreCoord(i % gx, i // gx)
        # reader: (addresses: common args) num_phases, chunked_q_chunk_offset (flexible: 0), read_offset,
        # global_q_start, global_q_count, the 4-slot windowed tail (unused), the K split slice
        reader_rt.append((core, [1, 0, 0, gq_start, gq_count, 0, 0, 0, 0, slc]))
        w = [0, 1, 1, 0, 0, 0, 0, gq_start, gq_count, 0, 0, 0, 0, slc]
        if i < full:
            first = i - slc
            partners = [first + s - 1] if slc + 1 < s else [first + j for j in range(s - 1)]
            for idx in partners:
                phys = device.worker_core_from_logical_core(ttnn.CoreCoord(idx % gx, idx // gx))
                w += [phys.x, phys.y]
        writer_rt.append((core, w))
        compute_rt.append((core, [1, 1, 0, 0, gq_start, gq_count, slc]))

    reader = ttnn.KernelDescriptor(
        kernel_source=READER_KERNEL,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        named_compile_time_args=named,
        defines=defines,
        runtime_args=reader_rt,
        common_runtime_args=[0] * 7,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=WRITER_KERNEL,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        named_compile_time_args=named,
        defines=defines,
        runtime_args=writer_rt,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=COMPUTE_KERNEL,
        core_ranges=core_grid,
        compile_time_args=compute_ct,
        named_compile_time_args=named,
        defines=defines,
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fidelity, math_approx_mode=approx, fp32_dest_acc_en=fp32, dst_full_sync_en=dst_full_sync
        ),
    )
    desc = ttnn.ProgramDescriptor()
    desc.kernels = [reader, writer, compute]
    desc.cbs = cbs
    desc.semaphores = sems
    desc.custom_program_hash = hash(("models.demos.gpt_oss.sdpa.ksplit", repr(key))) & ((1 << 64) - 1)
    kernels = desc.kernels  # references into desc: the per-call address updates go through these
    return SimpleNamespace(
        desc=desc,
        reader=kernels[0],
        writer=kernels[1],
        meshes={},
        mesh_range=ttnn.MeshCoordinateRange(device.shape),
        out_shape=out_shape,
        out_dtype=q.dtype,
        plan=p,
        num_cbs=len(cbs),
    )
