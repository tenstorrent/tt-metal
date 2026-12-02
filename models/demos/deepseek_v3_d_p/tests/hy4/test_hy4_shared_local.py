# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ONE chip, no fabric: the chip-local part of a sliced MoE layer (``tt/hy4/shared_experts.py``) with every input a
real partner would deliver written by the host: the chunk's x, picks and weights (the golden prompt of
``tests/pcc/test_hy4_moe.py`` at a layer), the per-chunk offsets as offset_cumsum computes them, and the chip's
slice of the layer's experts in the shared order (slice ``HY4_SHARE_SLICE`` of the busiest column group).

    row index (kernels/shared_index.cpp)        == the host's, exactly
    row gather (kernels/shared_gather.cpp)      == x's rows at those rows, exactly
    unified_routed_expert_moe on the 64 views, untilize, row-indexed post_combine_reduce
                                                the chip's partial [S, 6144] against torch (BFP4-rounded weights)
Each stage is timed (wall, launch to synchronize, program cache warm). Log lines start with HY4_G50S."""

from __future__ import annotations

import os
import time

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.pcc import test_hy4_moe as base
from models.demos.deepseek_v3_d_p.tt.hy4.shared_experts import SharedExpertTensors, TtSlicedRoutedExperts
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import COMPUTE_KERNEL_CONFIG_LOFI

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
LAYER = int(os.environ.get("HY4_SHARE_LAYER", "1"))
SLICE = int(os.environ.get("HY4_SHARE_SLICE", "2"))
# HY4_SHARE_FUSED="gx,gy": also time moe_fused_swiglu (the op the hybrid split gives the lightly loaded experts) on the
# same 64 views with that core grid. It has no ClampedSiluGlu: run with Silu, so TIMING and a PCC without the clamp.
FUSED = [int(v) for v in os.environ.get("HY4_SHARE_FUSED", "").split(",") if v]
# HY4_SHARE_TRIMS=1: also the untilize of the rows in use (kernels/used_untilize_*.cpp) against the stock untilize, on
# the op's output and on x, and the row gather that skips tokens with no local pick; HY4_SHARE_TOKENS=<n>: only the
# first n tokens are real (the others carry the gate's sentinel pick, as a padded chunk does)
TRIMS = os.environ.get("HY4_SHARE_TRIMS", "0") == "1"
TOKENS = int(os.environ.get("HY4_SHARE_TOKENS", "0"))
# HY4_SHARE_VARIANT=xidx | fused (a build with the ops' additions: HY4_KBUILD): the routed op reading x by row index,
# or moe_fused_swiglu with the clamp, timed and compared with the unified op on the dispatch buffer
VARIANT = os.environ.get("HY4_SHARE_VARIANT", "")
CFG = base.CFG
SP, LOCAL, E, K = 8, 64, 256, 8


def host_offsets(picks, base_id, chunk):
    """offset_cumsum with experts_per_chip = 64 for the chip's group: (counts [E], region offsets [E],
    per source chunk offsets [SP, E]); zero outside the group."""
    counts = torch.zeros(E, dtype=torch.long)
    regions = torch.zeros(E, dtype=torch.long)
    per_chunk = torch.zeros(SP, E, dtype=torch.long)
    # (a padded token's pick is the sentinel E: counted in a bin of its own and dropped)
    hist = torch.stack(
        [torch.bincount(picks[r * chunk : (r + 1) * chunk].flatten(), minlength=E + 1)[:E] for r in range(SP)]
    )
    at = 0
    for e in range(base_id, base_id + LOCAL):
        counts[e] = hist[:, e].sum()
        regions[e] = at
        per_chunk[:, e] = at + torch.cumsum(hist[:, e], 0) - hist[:, e]
        at += -(-int(counts[e]) // 32) * 32
    return counts, regions, per_chunk, at


def host_row_index(picks, per_chunk, base_id, chunk, cap):
    out = torch.full(picks.shape, cap, dtype=torch.long)
    for r in range(SP):
        ctr = per_chunk[r].clone()
        for t in range(r * chunk, (r + 1) * chunk):
            for k in range(K):
                e = int(picks[t, k])
                if base_id <= e < base_id + LOCAL and ctr[e] < cap:
                    out[t, k] = ctr[e]
                    ctr[e] += 1
    return out


def timed(device, label, fn, repeats=3, keep=None):
    out = fn()
    ttnn.synchronize_device(device)
    if MOCK:
        return out, 0.0
    times = []
    for _ in range(repeats):
        for t in out if isinstance(out, tuple) else (out,):
            ttnn.deallocate(t)
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(device)
        times.append((time.perf_counter() - t0) * 1e3)
    logger.info(f"HY4_G50S local {label}: {min(times):.2f} ms min of {repeats} ({[round(t, 2) for t in times]})")
    return out, min(times)


def test_sliced_layer_chip_local(device):
    from models.experimental.hy4_preview.fused.moe import layout as L
    from models.experimental.hy4_preview.fused.moe import prepare

    golden = base._golden(LAYER)
    ckpt = base._ckpt()
    p = f"model.layers.{LAYER}.mlp."
    gate_up, down = ckpt._read(p + "experts.gate_up_proj"), ckpt._read(p + "experts.down_proj")
    x = golden["hn"].to(torch.bfloat16).float()
    picks, weights = golden["topk_idx"].long(), golden["topk_w"].to(torch.bfloat16).float()
    S, H = x.shape
    chunk = S // SP
    if TOKENS:
        picks = picks.clone()
        picks[TOKENS:] = E  # the sentinel: outside every group
    group = int(torch.bincount(picks.flatten() // LOCAL, minlength=5)[:4].argmax())  # (not the sentinel's)
    base_id = group * LOCAL

    # the object's chip-local methods, on one chip (no mesh, no collectives)
    op = object.__new__(TtSlicedRoutedExperts)
    op.mesh_device, op.sp, op.local, op.topk, op.chunk, op.tokens, op.emb_dim = device, SP, LOCAL, K, chunk, S, H
    op.num_routed_experts = E
    op.trims = frozenset()
    op.cap = -(-(4 * S + 32 * (LOCAL - 1)) // 32) * 32
    grid = device.compute_with_storage_grid_size()
    op.grid = (grid.x, grid.y)
    dram = ttnn.DRAM_MEMORY_CONFIG
    rm = lambda t, dtype: ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram
    )
    op.local_ids = rm((base_id + torch.arange(LOCAL)).to(torch.int32), ttnn.uint32)

    counts, regions, per_chunk, used = host_offsets(picks, base_id, chunk)
    assert used <= op.cap
    want_index = host_row_index(picks, per_chunk, base_id, chunk, op.cap)
    logger.info(
        f"HY4_G50S local: layer {LAYER}, group {group} slice {SLICE}: {int(counts.sum())} of {S * K} pairs local "
        f"({counts.sum() / S:.2f} S), {used} buffer rows used of {op.cap}; grid {op.grid}"
    )

    idx_rm = rm(picks.reshape(1, 1, S, K).to(torch.int32), ttnn.uint16)
    w_rm = rm(weights.reshape(1, 1, S, K), ttnn.bfloat16)
    all_offsets = rm(per_chunk.to(torch.int32), ttnn.uint32)
    x_rm = rm(x.reshape(1, S, H), ttnn.bfloat16)

    row_index, _ = timed(device, "row index", lambda: op.row_index(idx_rm, all_offsets))
    buffers = {}
    for n in (1, 2):  # the gather on one and on both data-movement processors of a core
        buffers[n], _ = timed(
            device, f"row gather, {n} processor(s) a core", lambda: op.gather_rows(x_rm, row_index, processors=n)
        )
    buffer = buffers[2]
    if TRIMS:
        op.trims = frozenset({"skip"})
        buffers["2, tokens with no local pick not read"], _ = timed(
            device, "row gather, 2 processors, tokens with no local pick not read",
            lambda: op.gather_rows(x_rm, row_index, processors=2),
        )  # fmt: skip
        op.trims = frozenset()
        # the trim "xg": x in TILES, untilized and dispatched by one program: the same rows in the buffer
        x_tiles = ttnn.from_torch(
            x.reshape(1, 1, S, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        )
        buffers["untilize and gather in one program (xg)"], _ = timed(
            device, "untilize and row gather in one program (xg)", lambda: op.untilize_gather_rows(x_tiles, row_index)
        )
        # with the trim on, row_index() launches nothing: the gather program that follows writes the index itself
        # (the kernel-agent line's 9d292fc51e0). The index it writes must be the index program's, and its rows too.
        op.trims = frozenset({"xg"})

        def index_and_gather():  # (both calls every time: the pair is what a layer runs)
            index = op.row_index(idx_rm, all_offsets)
            assert getattr(op, "_row_index_pending", None) is not None, "row_index() did not defer with the trim xg"
            rows = op.untilize_gather_rows(x_tiles, index)
            assert getattr(op, "_row_index_pending", None) is None, "the gather did not take the deferred row index"
            return rows, index

        (buffers["untilize and gather that writes the row index (xg)"], deferred_index), _ = timed(
            device, "row index + untilize and row gather, the index written by the gather (xg)", index_and_gather
        )
        op.trims = frozenset()
        same = bool(torch.equal(ttnn.to_torch(deferred_index), ttnn.to_torch(row_index)))
        logger.info(f"HY4_G50S local: the row index written by the gather program equals the index program's: {same}")
        assert same, "the row index written by the untilize + gather program differs from the index program's"

    # the chip's slice of the group's experts, shared order
    chip = SLICE * 4 + group
    gate, up, dn = prepare.chip_weights(gate_up, down, "tp8g4", chip, routed=E)
    share = L.tp_share(8)
    shared = SharedExpertTensors(
        L.to_device_shared(device, L.gate_up_stream(gate, up, share, order="shared")),
        L.to_device_shared(device, L.down_stream(dn, share, order="shared")),
        routed=LOCAL,
    )
    g_views, u_views, d_views = shared.views(H)
    u32 = lambda v: rm(v.reshape(1, E).to(torch.int32), ttnn.uint32)
    counts_tt, regions_tt = u32(counts), u32(regions)
    mask = torch.full((E + 1,), -1, dtype=torch.int32)
    mask[base_id : base_id + LOCAL] = 0
    mask_tt = rm(mask, ttnn.int32)

    y, _ = timed(
        device,
        "routed experts (64 views)",
        lambda: ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            buffer,
            regions_tt,
            counts_tt,
            op.local_ids,
            g_views,
            u_views,
            d_views,
            max_dispatched_tokens_per_expert=S,
            compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI,
            activation=ttnn.RoutedExpertActivation.ClampedSiluGlu,
        ),
    )
    y_fused = None
    if FUSED:
        from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import _fused_compute_config

        y_fused = ttnn.empty(
            buffer.shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        )

        # the op takes rank-2 weights: the views reshaped (no copy: the address must stay the view's)
        r2 = lambda views: [ttnn.reshape(v, (v.shape[-2], v.shape[-1])) for v in views]
        g2, u2, d2 = r2(g_views), r2(u_views), r2(d_views)
        if os.environ.get("HY4_SHARE_FUSED_OWN", "0") == "1":
            # the same weights as 64 x 3 tensors of their own (not views of the shared tensor): is it the views?
            own = lambda w: ttnn.from_torch(
                w.T.contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
            )
            g2 = [own(gate[e]) for e in range(LOCAL)]
            u2 = [own(up[e]) for e in range(LOCAL)]
            d2 = [own(dn[e]) for e in range(LOCAL)]
            logger.info(f"HY4_G50P local moe_fused_swiglu on tensors of its own: {g2[0].shape} {d2[0].shape}")
        logger.info(
            f"HY4_G50P local rank-2 views: addresses {[v.buffer_address() for v in g2[:3]]} against the views' "
            f"{[v.buffer_address() for v in g_views[:3]]}; {g2[1].shape} {g2[1].memory_config().memory_layout}"
        )
        if os.environ.get("HY4_SHARE_FUSED_OWN", "0") != "1":
            assert all(
                a.buffer_address() == b.buffer_address() for a, b in zip(g2 + u2 + d2, g_views + u_views + d_views)
            )

        def fused():
            ttnn.experimental.deepseek_prefill.moe_fused_swiglu(
                buffer,
                g2,
                u2,
                d2,
                counts_tt,
                op.local_ids,
                input_m_tiles=S // 32,
                core_grid=ttnn.CoreCoord(FUSED[0], FUSED[1]),
                compute_kernel_config=_fused_compute_config(COMPUTE_KERNEL_CONFIG_LOFI),
                activation=ttnn.RoutedExpertActivation.Silu,
                output=y_fused,
                expert_region_offsets=regions_tt,
                read_x_at_offset=True,
            )

        fused()
        ttnn.synchronize_device(device)
        if not MOCK:
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                fused()
                ttnn.synchronize_device(device)
                times.append((time.perf_counter() - t0) * 1e3)
            logger.info(
                f"HY4_G50P local moe_fused_swiglu (64 views, grid {FUSED}, Silu): {min(times):.2f} ms min of 5 "
                f"({[round(t, 2) for t in times]})"
            )
    y_var = None
    if VARIANT:
        op.gate_views, op.up_views, op.down_views = g_views, u_views, d_views
        op.compute_kernel_config, op.activation = COMPUTE_KERNEL_CONFIG_LOFI, ttnn.RoutedExpertActivation.ClampedSiluGlu
        op.trims, by_index, source = frozenset({VARIANT}), {}, buffer
        op.shared = shared  # (the unit program reads the two tensors itself)
        if VARIANT == "xidx":
            (row_index2, row_tokens), _ = timed(
                device, "row index with its inverse", lambda: op.row_index(idx_rm, all_offsets, inverse=True),
                keep=True,
            )  # fmt: skip
            if not MOCK:
                inv = ttnn.to_torch(row_tokens).reshape(-1).long()
                want_inv = torch.full((op.cap,), -1, dtype=torch.long)
                tk = torch.arange(S)[:, None].expand(S, K)
                want_inv[want_index[want_index < op.cap]] = tk[want_index < op.cap]
                given = want_inv >= 0
                bad = int((inv[given] != want_inv[given]).sum())
                logger.info(
                    f"HY4_G50P local row-to-token index: {bad} of {int(given.sum())} given rows differ from the host's"
                )
                assert bad == 0
                assert int((ttnn.to_torch(row_index2).reshape(S, K).long() != want_index).sum()) == 0
            by_index, source = dict(x_row_index=row_tokens), x_rm
        y_var, _ = timed(
            device, f"routed experts, variant {VARIANT}", lambda: op.routed(source, regions_tt, counts_tt, by_index),
            repeats=5,
        )  # fmt: skip
        op.trims = frozenset()
    y_rm, _ = timed(device, "untilize expert output", lambda: ttnn.untilize(y, memory_config=dram))
    y_used = x_stock = x_new = None
    if TRIMS:
        y_used, _ = timed(
            device,
            f"untilize expert output, the {used} rows in use",
            lambda: op.untilize_used(y, counts_tt, regions_tt),
        )
        x_tile = ttnn.from_torch(
            x.reshape(1, 1, S, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        )
        x_stock, _ = timed(device, "untilize x (stock)", lambda: ttnn.untilize(x_tile, memory_config=dram))
        x_new, _ = timed(device, "untilize x (batched reads)", lambda: op.untilize_used(x_tile))
    part, _ = timed(
        device,
        "weighted sum of the local picks",
        lambda: ttnn.experimental.deepseek_prefill.post_combine_reduce(
            y_rm,
            w_rm,
            idx_rm,
            mask_tt,
            expert_dim=3,
            combine_row_index=row_index,
            skip_row=op.cap,
            output_memory_config=dram,
        ),
    )
    if MOCK:
        logger.info("HY4_G50S local: built (mock)")
        return

    if TRIMS:
        # the rows of the pairs, [region, region + count) of every local expert: the rows that pad a region to a
        # multiple of 32 are read by nobody (post_combine_reduce reads by the row index), are not reproducible on
        # the routed op itself (they take what L1 held) and are not written by the untilize of the rows in use
        pairs = torch.zeros(op.cap, dtype=torch.bool)
        for e in range(base_id, base_id + LOCAL):
            pairs[int(regions[e]) : int(regions[e]) + int(counts[e])] = True
        a, b = (
            ttnn.to_torch(y_rm).float().reshape(op.cap, H)[pairs],
            ttnn.to_torch(y_used).float().reshape(op.cap, H)[pairs],
        )
        bad = int((a != b).any(dim=1).sum())
        logger.info(
            f"HY4_G50P local untilize of the rows in use: {bad} of {int(pairs.sum())} rows of the pairs differ from "
            f"the stock untilize's ({used} buffer rows in use with the regions' padding)"
        )
        assert bad == 0
        a, b = ttnn.to_torch(x_stock).float().reshape(S, H), ttnn.to_torch(x_new).float().reshape(S, H)
        bad = int((a != b).any(dim=1).sum())
        logger.info(f"HY4_G50P local untilize of x: {bad} of {S} rows differ from the stock untilize's")
        assert bad == 0
    got_index = ttnn.to_torch(row_index).reshape(S, K).long()
    wrong = int((got_index != want_index).sum())
    logger.info(f"HY4_G50S local row index: {wrong} of {S * K} entries differ from the host's")
    assert wrong == 0
    local = want_index < op.cap
    tok = torch.arange(S)[:, None].expand(S, K)
    for n, b in buffers.items():
        got_buffer = ttnn.to_torch(b).float().reshape(op.cap, H)
        bad = int((got_buffer[want_index[local]] != x[tok[local]]).any(dim=1).sum())
        logger.info(f"HY4_G50S local row gather, {n} processor(s): {bad} of {int(local.sum())} rows differ from x's")
        assert bad == 0

    # HY4_SHARE_Y_FILE: the routed op's output rows in use and the chip's partial, saved by the first job that names
    # the file and compared BIT FOR BIT by a later one (another build, or a switch of the op's factory such as
    # HY4_URE_K_RUNS, which a process cannot change between two calls: the program is cached)
    y_file = os.environ.get("HY4_SHARE_Y_FILE", "")
    if y_file:
        mine = {
            "y": ttnn.to_torch(y_rm).float().reshape(op.cap, H)[:used].to(torch.bfloat16),
            "part": ttnn.to_torch(part).float().reshape(S, H).to(torch.bfloat16),
        }
        if os.path.exists(y_file):
            ref = torch.load(y_file)
            for name in ("y", "part"):
                differ = ref[name].view(torch.int16) != mine[name].view(torch.int16)
                logger.info(
                    f"HY4_PF local routed op against {y_file}, {name}: {int(differ.sum())} of {differ.numel()} values "
                    f"differ in a bit ({int(differ.any(dim=1).sum())} rows; K runs "
                    f"{'on' if os.environ.get('HY4_URE_K_RUNS') else 'off'})"
                )
                assert not bool(differ.any()), f"{name}: not the saved run's in every bit"
        else:
            os.makedirs(os.path.dirname(y_file), exist_ok=True)
            torch.save(mine, y_file)
            logger.info(f"HY4_PF local routed op: {used} output rows and the partial saved to {y_file}")

    q = lambda w: L.bfp4_round(w.transpose(1, 2)).transpose(1, 2)
    qg, qu, qd = q(gate), q(up), q(dn)
    want = torch.zeros(S, H, dtype=torch.float64)
    for e in range(LOCAL):
        sel = picks == base_id + e
        rows = sel.any(dim=1).nonzero().flatten()
        if len(rows):
            wt = (weights * sel)[rows].sum(dim=1, keepdim=True).double()
            xe = x[rows].double()
            want[rows] += (L.swiglu(xe @ qg[e].double().T, xe @ qu[e].double().T) * wt) @ qd[e].double().T
    got = ttnn.to_torch(part).float().reshape(S, H)
    pcc = base._pcc(want.float(), got)
    err = (want.float() - got).abs()
    logger.info(
        f"HY4_G50S local partial [S, {H}] of the chip against torch on BFP4-rounded weights: PCC {pcc:.5f}, max abs "
        f"error {err.max():.4f} (rms of the golden {want.pow(2).mean().sqrt():.4f})"
    )
    assert pcc > 0.99
    if y_var is not None:
        v_rm = ttnn.untilize(y_var, memory_config=dram)
        v_part = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            v_rm, w_rm, idx_rm, mask_tt, expert_dim=3, combine_row_index=row_index, skip_row=op.cap,
            output_memory_config=dram,
        )  # fmt: skip
        v_got = ttnn.to_torch(v_part).float().reshape(S, H)
        v_pcc = base._pcc(want.float(), v_got)
        logger.info(
            f"HY4_G50P local variant {VARIANT} partial: PCC {v_pcc:.5f} against torch, {base._pcc(got, v_got):.6f} "
            f"against the unified op's on the dispatch buffer; largest difference to it {(got - v_got).abs().max():.4f}; "
            f"rows equal in every value {int((got == v_got).all(dim=1).sum())} of {S}"
        )
        assert v_pcc > 0.99
        if VARIANT == "unit":
            # the unit program is the op's arithmetic: its output rows in use and the chip's partial in every bit
            a = ttnn.to_torch(y_rm).float().reshape(op.cap, H).to(torch.bfloat16).view(torch.int16)
            b = ttnn.to_torch(v_rm).float().reshape(op.cap, H).to(torch.bfloat16).view(torch.int16)
            valid = torch.zeros(op.cap, dtype=torch.bool)
            for e in range(base_id, base_id + LOCAL):
                valid[int(regions[e]) : int(regions[e]) + int(counts[e])] = True
            differ = (a != b)[valid]
            part_differ = got.to(torch.bfloat16).view(torch.int16) != v_got.to(torch.bfloat16).view(torch.int16)
            logger.info(
                f"HY4_PF local unit program against the routed op: output rows in use: {int(differ.sum())} of "
                f"{differ.numel()} values differ in a bit ({int(differ.any(dim=1).sum())} of {int(valid.sum())} rows); the "
                f"chip's partial: {int(part_differ.sum())} of {part_differ.numel()} values ({int(part_differ.any(dim=1).sum())} rows)"
            )
            assert not bool(differ.any()) and not bool(part_differ.any()), "the unit program is not the op in every bit"
    if y_fused is not None:
        f_rm = ttnn.untilize(y_fused, memory_config=dram)
        f_part = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            f_rm,
            w_rm,
            idx_rm,
            mask_tt,
            expert_dim=3,
            combine_row_index=row_index,
            skip_row=op.cap,
            output_memory_config=dram,
        )
        f_got = ttnn.to_torch(f_part).float().reshape(S, H)
        logger.info(
            f"HY4_G50P local moe_fused_swiglu partial: PCC {base._pcc(want.float(), f_got):.5f} against torch (with "
            f"the clamp), {base._pcc(got, f_got):.5f} against the unified op's; max abs difference to the unified op's "
            f"{(got - f_got).abs().max():.4f}"
        )
