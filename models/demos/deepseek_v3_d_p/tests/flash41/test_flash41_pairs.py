# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Trace Flash pair writes, slot selection and causal attention indices on Galaxy."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.flash41.payload import gather_rows, read_shards
from models.demos.deepseek_v3_d_p.tests.measure.trace import recorded_call
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.history import History, HistoryScratch, gather_projection, rank_pairs
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.ring_score import RingScore
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import DEPTH, SlotStorage
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import declared_seq_shard_factor
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController
from tt_py_test_utils_common.flash_bfp4_reference import encode_rows


def _pair_ends(mesh, width):
    return ttnn.from_torch(
        torch.arange(1, 2 * width, 2, dtype=torch.float32).reshape(1, 1, 1, width),
        device=mesh,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
    )


def select_pairs(metadata, scores, ends, positions, rank_length, indices, slots, *, two_level_indices=None):
    # Synthetic scores and the noncausal reference scorer lack RingScore's future-key mask.
    # Supply that producer contract here, including its per-row masked block maxima.
    width = scores.shape[-1]
    pos = ttnn.to_layout(ttnn.reshape(positions, [1, 1, 160, 1]), ttnn.TILE_LAYOUT)
    visible = ttnn.le(ends, ttnn.typecast(pos, ttnn.float32))
    tiled = ttnn.where(ttnn.typecast(visible, ttnn.bfloat16), ttnn.to_layout(scores, ttnn.TILE_LAYOUT), -float("inf"))
    scores = ttnn.to_layout(tiled, ttnn.ROW_MAJOR_LAYOUT)
    ranked = rank_pairs(scores, rank_length)
    ttnn.experimental.deepseek_prefill.compose_flash_indices(metadata, scores, ranked, indices, slots)
    if two_level_indices is not None:
        blocks = ttnn.reshape(tiled, [1, 160, width // 32, 32])
        maxima = ttnn.reshape(ttnn.max(blocks, dim=-1, keepdim=True), [1, 1, 160, width // 32])
        ranked = ttnn.experimental.topk_large_indices(
            scores,
            k=2048,
            valid_length_tensor=rank_length,
            block_max_tensor=ttnn.to_layout(maxima, ttnn.ROW_MAJOR_LAYOUT),
            two_level_cutover=65537,
        )
        ttnn.experimental.deepseek_prefill.compose_flash_indices(metadata, scores, ranked, two_level_indices, slots)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(trace_region_size=64 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
@pytest.mark.parametrize("delivery", ["serial", "overlap", "dispatch"])
def test_pair_history(mesh_device, delivery):
    mesh = mesh_device
    storage = SlotStorage(mesh, 2, 15360)  # Last slab is only half populated.
    scratch = HistoryScratch(storage, dispatch_from=5120 if delivery == "dispatch" else None)
    assert declared_seq_shard_factor(scratch.kv_shard) == 32
    assert declared_seq_shard_factor(scratch.key_shard) == 32
    if delivery == "overlap":
        scratch.enable_overlap("auto")
    try:
        _check_pair_history(mesh, History(storage, 2, scratch), delivery == "dispatch")
    finally:
        scratch.release_overlap()


def _check_pair_history(mesh, cache, dispatch):
    def record(slot, start, end):
        return ttnn.from_torch(
            torch.tensor([slot, start, end]).reshape(1, 1, 1, 3),
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def addresses(start, end):
        rows = torch.arange(start, start + 5120).reshape(1, -1)
        rows[rows >= end // 64 * 64] = 2**32 - 1
        return ttnn.from_torch(rows, dtype=ttnn.uint32, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))

    meta = ttnn.to_device(record(0, 0, 5120), mesh)
    positions = ttnn.to_device(addresses(0, 5120), mesh)

    def payload(seed, valid=2560):
        x = torch.randn(1, 1, 2560, 512, generator=torch.Generator().manual_seed(seed)).bfloat16()
        x[:, :, valid:] = -999  # Uncommitted input must never reach the slot.
        return x, ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2))

    _, host = payload(0)
    x = ttnn.to_device(host, mesh)
    score_width = cache.capacity + 5120
    ends = _pair_ends(mesh, score_width)
    scores = ttnn.zeros((1, 1, 160, score_width), device=mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    indices = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 160, 640]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )

    score = RingScore(mesh, num_links=cache.scratch.num_links)
    generator = torch.Generator().manual_seed(112)

    def tiled(*shape):
        host = torch.randn(shape, generator=generator).bfloat16()
        host[..., 0, :] = 0  # One row of ties per chip.
        return ttnn.from_torch(host, layout=ttnn.TILE_LAYOUT, device=mesh)

    q, weights = tiled(1, 32, 160, 128), tiled(1, 1, 160, 32)
    selected = ttnn.empty_like(indices)
    control = ttnn.empty_like(indices)
    if dispatch:
        compact_ids = ttnn.empty_like(indices)

    def run():
        keys, scales = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
            gather_projection(x[..., :128], 80, 128), round_scale_to_power_of_two=False
        )
        cache.write(gather_projection(x, 80, 512), keys, scales, meta)
        assert declared_seq_shard_factor(cache.scratch.kv_shard) == 32
        assert declared_seq_shard_factor(cache.active_keys) == 32
        select_pairs(meta, scores, ends, positions, cache.scratch.rank_length, indices, 2)
        logits = score(q, cache.active_keys, weights, meta)
        ranked = cache.scratch.rank_history(logits, gather=True)
        ttnn.experimental.deepseek_prefill.compose_flash_indices(meta, logits, ranked, selected, 2, striped=True)
        if dispatch:
            cache.scratch.dispatch(meta, logits, ranked, compact_ids, 2)
        return logits

    def reference_scores(prefix):
        keys = torch.zeros((1, 1, score_width, 128), dtype=torch.bfloat16)
        keys[0, 0, : len(prefix)] = prefix
        full = ttnn.to_layout(ttnn.from_torch(keys, device=mesh), ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
        return ttnn.experimental.indexer_score_dsa(q, full, weights, chunk_start_idx=cache.capacity)

    for _ in range(2):
        run()
    # The eager reference also populates the device program cache. Warm it
    # before capturing so those persistent buffers cannot alias the trace.
    expected = torch.zeros((2, 32 * cache.stride, 128), dtype=torch.bfloat16)
    packed = torch.zeros((2, 32 * cache.stride, 320), dtype=torch.uint8)
    select_pairs(meta, reference_scores(expected[0, :0]), ends, positions, cache.scratch.rank_length, control, 2)
    poison = ttnn.from_torch(
        torch.full((1, 1, 32 * cache.stride, 320), 0xA5, dtype=torch.uint8),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    trace = cache.scratch.controller or SubDeviceTraceController(mesh)
    trace.begin_capture()
    try:
        traced = run()
        trace.end_capture()
        assert trace.num_segments == (3 if cache.scratch.overlap else 1)
        plan = (
            (0, 0, 5120),
            (1, 0, 2536),
            (1, 2464, 6072),  # Rewind halfway into a 32-pair stripe.
            (0, 5120, 10240),
            (0, 10240, 15360),
            (1, 0, 31),
        )
        for seed, (slot, start, end) in enumerate(plan):
            cap = end // 64 * 64
            n = max(0, (cap - start) // 2)
            values, host = payload(seed + 1, n)
            ttnn.copy_host_to_device_tensor(host, x)
            ttnn.copy_host_to_device_tensor(record(slot, start, end), meta)
            ttnn.copy_host_to_device_tensor(addresses(start, end), positions)
            # Each chip's stride past the last requested slab must stay untouched.
            ttnn.copy_host_to_device_tensor(poison, cache.active_kv)
            trace.replay()
            from models.demos.deepseek_v3_d_p.tt.deepseek_v41.bfp4 import rounded_index_rows

            keys, scale = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
                ttnn.from_torch(values[..., :128].contiguous(), device=mesh), round_scale_to_power_of_two=False
            )
            decoded = ttnn.experimental.deepseek_prefill.per_token_cast_back(keys, scale, output_dtype=ttnn.float32)
            rounded = rounded_index_rows(ttnn.to_layout(decoded, ttnn.TILE_LAYOUT), magnitude_bits=7)
            rows = ttnn.to_torch(ttnn.get_device_tensors(ttnn.from_device(rounded))[0])
            expected[slot, start // 2 : start // 2 + n] = rows[0, 0, :n]
            packed[slot, start // 2 : start // 2 + n] = encode_rows(values[0, 0, :n])
            for dst, active, target in ((cache.kv, cache.active_kv, packed), (cache.keys, cache.active_keys, expected)):
                w = target.shape[-1]
                shards = ttnn.get_device_tensors(ttnn.from_device(dst))
                assert len(shards) == 32
                for rank, shard in enumerate(shards):
                    rows = target.reshape(2, -1, 32, 32, w)[:, :, rank]
                    assert torch.equal(ttnn.to_torch(shard).reshape_as(rows), rows)
                for rank, replica in enumerate(ttnn.get_device_tensors(ttnn.from_device(active))):
                    got = ttnn.to_torch(replica).reshape(-1, w)
                    pairs = torch.arange(cap // 2)
                    if active is cache.active_keys:
                        pairs = pairs[pairs // 32 % 32 == rank]
                    else:
                        got = got.reshape(32, -1, 32, w).transpose(0, 1).reshape(-1, w)
                        moved = max(1, (cap // 2 + 1023) // 1024) * 1024
                        assert (got[moved:] == 0xA5).all()
                    assert torch.equal(got[: len(pairs)], target[slot, pairs])
            got = read_shards(indices).reshape(5120, 640)
            p = torch.arange(start, start + 5120)[:, None]
            # The former replicated path uses a trailing guard to keep every
            # real pair visible to the downstream selector. Q is repeated across
            # chips, so one reference shard covers every live score.
            ref = reference_scores(expected[slot, : cap // 2])
            select_pairs(meta, ref, ends, positions, cache.scratch.rank_length, control, 2)
            want = read_shards(control).long()
            live_pair = (want >= 2 * DEPTH) & (want != 2**32 - 1)
            if dispatch:
                # The window and padding are unchanged. Compact IDs must name
                # the exact selected rows, without duplicates or stale routes.
                mapped = read_shards(compact_ids)
                assert torch.equal(mapped[~live_pair], want[~live_pair])
                landed = ttnn.get_device_tensors(ttnn.from_device(cache.scratch.compact))
                unique = []
                for rank, shard in enumerate(landed):
                    absolute = want[rank, live_pair[rank]] - 2 * DEPTH
                    pages = mapped[rank, live_pair[rank]] - 2 * DEPTH
                    rows = ttnn.to_torch(shard).reshape(-1, 320)
                    assert ((pages >= 0) & (pages < len(rows))).all()
                    count = absolute.unique().numel()
                    assert torch.equal(pages.unique(), torch.arange(count))
                    assert torch.equal(rows[pages], packed[slot, absolute])
                    unique.append(count)
                print(f"Flash dispatch slot={slot} start={start} end={end} distinct_rows={unique}", flush=True)
            ids = want[live_pair] - 2 * DEPTH
            want[live_pair] = 2 * DEPTH + ids // 32 % 32 * cache.stride + ids // 1024 * 32 + ids % 32
            assert torch.equal(read_shards(selected), want)
            if cap:
                eager = score(q, cache.active_keys, weights, meta)
                actual = gather_rows(traced)[:, : cap // 2]
                assert torch.equal(actual, gather_rows(eager)[:, : cap // 2])
                reference = ttnn.to_torch(ttnn.get_device_tensors(ref)[0]).reshape(160, -1)[:, : cap // 2]
                visible = torch.arange(cap // 2) < (p + 1) // 2
                assert torch.equal(actual, reference.repeat(32, 1).masked_fill(~visible, -torch.inf))
                del eager
            # Eager checks allocate after capture. Release their device
            # tensors before the next replay reuses the temporary space.
            del ref
            col = torch.arange(640)
            count = (p + 1).clamp(max=128)
            pair = col - count
            window = slot * DEPTH + (p + 1 - count + col) % DEPTH
            valid = pair < ((p + 1) // 2).clamp(max=512)
            live = torch.where(pair < 0, window, torch.where(valid, 2 * DEPTH + pair, 2**32 - 1))
            pad = torch.where(col == 0, slot * DEPTH + start % DEPTH, 2**32 - 1)
            assert torch.equal(got, torch.where(p < cap, live, pad))
    finally:
        trace.abort_capture()
        trace.release()

    # Reuse the compiled selector with new buffers and signed scores. For
    # query 5119 exactly 2560 pairs are visible. Ties must prefer earlier rows.
    row = (torch.arange(score_width) % 11 - 5).bfloat16()
    values = row.expand(1, 1, 160, -1).contiguous()
    # Shared top-k treats both signs of BF16 zero and subnormals alike.
    values[0, 0, -2] = (
        torch.tensor([0, -32768, 1, -32767], dtype=torch.int16).view(torch.bfloat16).repeat(score_width // 4)
    )
    fresh_scores = ttnn.from_torch(values, device=mesh)
    fresh_indices = ttnn.zeros((1, 1, 160, 640), device=mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    fresh_meta = ttnn.to_device(record(1, 0, 5120), mesh)
    fresh_positions = ttnn.to_device(addresses(0, 5120), mesh)
    entries = mesh.num_program_cache_entries()
    fresh_bound = ttnn.to_device(_rank_length(mesh, 5120), mesh)
    select_pairs(fresh_meta, fresh_scores, ends, fresh_positions, fresh_bound, fresh_indices, 2)
    assert entries > 0 and mesh.num_program_cache_entries() == entries
    rows = read_shards(fresh_indices).reshape(5120, 640)
    assert torch.equal(rows[-2, 128:], 2 * DEPTH + torch.arange(512))
    selected = rows[-1]
    expected = row[:2560].argsort(descending=True, stable=True)[:512].sort().values
    assert selected[0] == DEPTH + 5120 - 128
    assert torch.equal(selected[128:], 2 * DEPTH + expected)


def _rank_length(mesh, end):
    return ttnn.from_torch(
        torch.tensor([max(1, end // 64 * 32)]).reshape(1, 1, 1, 1),
        dtype=ttnn.uint32,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _pair_inputs(mesh, start, end):
    record = ttnn.from_torch(
        torch.tensor([1, start, end]).reshape(1, 1, 1, 3),
        dtype=ttnn.uint32,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    rows = torch.arange(start, start + 5120).reshape(1, -1)
    rows[rows >= end // 64 * 64] = 2**32 - 1
    return record, ttnn.from_torch(rows, dtype=ttnn.uint32, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(trace_region_size=64 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_two_level_pair_ids(mesh_device):
    """Compare complete Flash lists across a traced cutover, including partial blocks and padding."""
    mesh = mesh_device
    width = 133120
    ends = _pair_ends(mesh, width)
    values = torch.randn(1, 1, 160, width, generator=torch.Generator().manual_seed(41)).bfloat16()
    values[0, 0, 0].fill_(-5)  # The tie is clipped by both candidate counts.
    values[0, 0, 1] = (torch.arange(width) % 11 - 5).bfloat16()
    values[0, 0, 2] = torch.tensor([0, -32768, 1, -32767], dtype=torch.int16).view(torch.bfloat16).repeat(width // 4)
    # For chip zero at start 131072, row 3 sees 65538 pairs. The next key is stale.
    values[0, 0, 3, 65537:65539] = torch.tensor([100, 200])
    scores = ttnn.from_torch(values, device=mesh)
    control, trial = [
        ttnn.zeros((1, 1, 160, 640), device=mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT) for _ in range(2)
    ]

    meta, positions = [ttnn.to_device(x, mesh) for x in _pair_inputs(mesh, 0, 5120)]

    bound = ttnn.to_device(_rank_length(mesh, 5120), mesh)

    def run():
        select_pairs(meta, scores, ends, positions, bound, control, 2, two_level_indices=trial)

    for _ in range(2):
        run()
    with recorded_call(mesh, run) as (trace, _):
        for start, end in ((0, 5120), (131072, 136192), (260096, 265119), (0, 31)):
            ttnn.copy_host_to_device_tensor(_rank_length(mesh, end), bound)
            record, rows = _pair_inputs(mesh, start, end)
            ttnn.copy_host_to_device_tensor(record, meta)
            ttnn.copy_host_to_device_tensor(rows, positions)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            got = read_shards(trial).reshape(5120, 640)
            assert torch.equal(got, read_shards(control).reshape_as(got))
            if start:
                for row in (0, 1, 2, 3, 159):
                    visible = (start + row + 1) // 2
                    x = values[0, 0, row, :visible].float()
                    x[x.abs() < torch.finfo(torch.bfloat16).tiny] = 0
                    expected = x.argsort(descending=True, stable=True)[:512].sort().values
                    assert torch.equal(got[row, 128:], 2 * DEPTH + expected)
            padding = got[end // 64 * 64 - start :]
            assert (padding[:, 0] == DEPTH + start % DEPTH).all()
            assert (padding[:, 1:] == 2**32 - 1).all()


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(trace_region_size=64 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_ring_two_level_pair_ids(mesh_device):
    """Compare all 512 absolute winners from real ring scores, including partial causal blocks."""
    mesh = mesh_device
    width = 522240
    generator = torch.Generator().manual_seed(41)
    cases = ((517120, 522240), (522240, 527360), (1039360, 1044479))
    # On row 1 only the first key of the last 32-pair block is visible.
    # Make it win and put an even larger key immediately outside the mask.
    keys = torch.randn(width, 128, generator=generator).bfloat16()
    for start, _ in cases:
        keys[start // 2].fill_(8)
        keys[start // 2 + 1].fill_(16)
    stripes = keys.reshape(-1, 32, 32, 128).transpose(0, 1).reshape(1, 1, width, 128)
    local = ttnn.from_torch(stripes, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2))
    query = torch.randn(1, 32, 160, 128, generator=generator).bfloat16()
    query[:, :, 1].fill_(1)
    q = ttnn.from_torch(query, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh)
    weights = ttnn.from_torch(torch.ones(1, 1, 160, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=mesh)
    score = RingScore(mesh)
    maxima = ttnn.zeros((1, 1, 160, width // 32), device=mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    direct, two_level = [
        ttnn.zeros((1, 1, 160, 512), device=mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT) for _ in range(2)
    ]
    meta, positions = [ttnn.to_device(x, mesh) for x in _pair_inputs(mesh, *cases[0])]

    bound = ttnn.to_device(_rank_length(mesh, cases[0][1]), mesh)

    def run():
        for block_max, result in ((None, direct), (maxima, two_level)):
            scores = score(q, local, weights, meta, block_max=block_max)
            ranked = rank_pairs(scores, bound, block_max=block_max)
            ttnn.experimental.deepseek_prefill.compose_flash_indices(meta, scores, ranked, result, 2)

    for _ in range(2):
        run()
    with recorded_call(mesh, run) as (trace, _):
        for start, end in cases:
            ttnn.copy_host_to_device_tensor(_rank_length(mesh, end), bound)
            record, rows = _pair_inputs(mesh, start, end)
            ttnn.copy_host_to_device_tensor(record, meta)
            ttnn.copy_host_to_device_tensor(rows, positions)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            got = read_shards(two_level).reshape(5120, 512)
            assert torch.equal(got, read_shards(direct).reshape_as(got))
            assert got[1, -1] == start // 2
            live = got[: end // 64 * 64 - start]
            assert (live[:, 1:] > live[:, :-1]).all()
            assert (live[:, -1] < (torch.arange(len(live)) + start + 1) // 2).all()


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
def test_native_narrow_pair_winners(mesh_device):
    _check_native_narrow_pair_winners(mesh_device)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [dict(fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)], indirect=True)
def test_native_narrow_pair_winners_with_gather(mesh_device):
    scratch = HistoryScratch(SlotStorage(mesh_device, 1, 1044480))
    scratch.enable_overlap("auto")
    try:
        _check_native_narrow_pair_winners(mesh_device, scratch)
    finally:
        scratch.release_overlap()


def _check_native_narrow_pair_winners(mesh, scratch=None):
    """Exercise odd source chunk count, a cutoff plateau and sentinel output on the 1M gather route."""
    width, live = 522240, 513 * 512
    # Exactly one winner in each of 512 distinct blocks, including the final live key.
    short = 66560
    short_winners = torch.arange(short - 1024, short, 2)
    winners = short + torch.arange(512) * 352 + 31
    winners[-1] = live - 1
    values = torch.full((1, 1, 160, width), -float("inf"), dtype=torch.bfloat16)
    values[:, :, :, short_winners] = 1
    values[:, :, :, winners] = 2
    values[0, 0, 1, :live] = 1
    values[0, 0, 2].fill_(-float("inf"))
    values[0, 0, 2, [55, 901]] = 3
    maxima = values.reshape(1, 1, 160, -1, 32).amax(-1)
    scores, block_max = [ttnn.from_torch(x, device=mesh) for x in (values, maxima)]
    bound = ttnn.to_device(_rank_length(mesh, 2 * short), mesh)

    # This reuses one 522240-wide program across the metadata switch. 66560 keys
    # leave two K512 chunks in the last segment of the pre-cutover schedule.
    def rank(length):
        if scratch is None:
            return rank_pairs(scores, bound, block_max=block_max)
        scratch.block_max, scratch.rank_length = block_max, bound
        ttnn.copy_host_to_device_tensor(_rank_length(mesh, 2 * (length - 1024)), scratch.prefix)
        return scratch.rank_history(scores, gather=True)

    short_rank = rank(short)
    host_rank = ttnn.to_torch(ttnn.get_device_tensors(ttnn.from_device(short_rank))[0]).long().reshape(160, 512)
    assert torch.equal(host_rank[0].sort().values, short_winners)
    assert (host_rank[3:].sort(dim=-1).values == short_winners).all()
    ttnn.copy_host_to_device_tensor(_rank_length(mesh, 2 * live), bound)
    meta, _ = _pair_inputs(mesh, 2 * live, 2 * live + 5120)
    ranked = rank(live)
    out = ttnn.zeros((1, 1, 160, 640), device=mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn.experimental.deepseek_prefill.compose_flash_indices(
        ttnn.to_device(meta, mesh), scores, ranked, out, 2, striped=True, native_ties=True
    )

    def first_chip(x):
        return ttnn.to_torch(ttnn.get_device_tensors(ttnn.from_device(x))[0]).long().reshape(160, -1)

    picked, result = first_chip(ranked), first_chip(out)[:, 128:]

    def address(ids):
        return 2 * DEPTH + ids // 32 % 32 * (width // 32) + ids // 1024 * 32 + ids % 32

    assert torch.equal(result[0], address(winners))
    assert (result[3:] == address(winners)).all()
    plateau = picked[1].sort().values
    assert plateau.unique().numel() == 512 and plateau.min() >= 0 and plateau.max() < live
    assert torch.equal(result[1], address(plateau))
    assert torch.equal(result[2, :2], address(torch.tensor([55, 901])))
    assert (result[2, 2:] == 2**32 - 1).all()
