# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Verify F1 and F4 traces against eager execution on disjoint user slots."""

import os
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.common.prefill.prefill_chunk import (
    CHUNK_BYTES,
    EMPTY_CHUNK,
    INVALID_SLOT,
    PrefillChunk,
    forward_metadata_words,
    pad_chunks,
)
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import _upload_ids
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layer_state import live_table
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import check_worker_l1, stage_mesh, stage_params
from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import (
    STAGE_LENGTHS,
    boundary_requests,
    input_row,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tt import decoder
from models.demos.nemochonk_flash_422b_a24b_preview.tt.indexer import SPARSE_DISPATCH_FROM
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache


def _observe_tagged_acks(mesh, monkeypatch, *, width, traced):
    """Compile the real Blaze D2H op on the mock mesh. Observe submissions only."""
    from models.demos.common.prefill.runners import prefill_runner

    # F4 sends 104 records before a reader exists. Match the worker's
    # actual FIFO reservation even though the mock never moves those bytes.
    with monkeypatch.context() as startup:
        startup.setattr(prefill_runner, "ADAPTER", get_adapter("mistral_5_flash"))
        startup.setattr(prefill_runner, "FORWARD_CHUNKS", width)
        size = prefill_runner._layer_ack_fifo_bytes(26, traced)
    if traced:
        assert size >= 26 * width * prefill_runner.LAYER_ACK_RECORD_BYTES
    service = ttnn.D2HStreamService(
        mesh,
        global_spec=None,
        fifo_size_bytes=size,
        worker_cores=ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0)),
        metadata_size_bytes=CHUNK_BYTES + 2 * 4,
        metadata_ring=True,
    )
    api = ttnn.experimental.deepseek_prefill
    send = api.outbound_socket_service_sync
    submissions = []

    def observe(actual, *, metadata, ack_layer):
        assert actual is service
        submissions.append((ack_layer, metadata.buffer_address()))
        return send(actual, metadata=metadata, ack_layer=ack_layer)

    monkeypatch.setattr(api, "outbound_socket_service_sync", observe)
    return service, submissions


def _allocation(mesh):
    ttnn.synchronize_device(mesh)
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return (view.total_bytes_allocated_per_bank, view.total_bytes_free_per_bank, mesh.num_program_cache_entries())


def read(t):
    return torch.stack([ttnn.to_torch(c) for c in ttnn.get_device_tensors(t)])


@contextmanager
def resident_stack(
    mesh, monkeypatch, users, *, full_rank=None, readback=True, width=1, packed_trace=False, d2h_service=None
):
    check_worker_l1(mesh)
    monkeypatch.setenv("PREFILL_HF_MODEL", os.environ["M5_CHECKPOINT"])
    adapter = get_adapter("mistral_5_flash")
    cfg = adapter.load_hf_config()
    folder = adapter.weight_cache_path(tuple(mesh.shape))
    p = replace(
        stage_params(0 if full_rank is None else full_rank, width),
        use_trace=width == 1 or packed_trace,
        num_users=users,
        weight_cache_path=folder if full_rank is not None else None,
    )
    if full_rank is None:
        # Keep the normal cache layout. The first four layers span GDP, dense, DSA and MoE.
        layer_init = decoder.FlashLayer

        def first_four(m, c, s, i, w, **options):
            return layer_init(m, c, s, i, w, **options) if i < 4 else None

        monkeypatch.setattr(decoder, "FlashLayer", first_four)
    rt = adapter.build_runtime(mesh_device=mesh, hf_config=cfg, params=p)
    if full_rank is None:
        rt.model.layers = rt.model.layers[:4]
        # The constructor skips the remaining layers. Bind the cache only
        # after removing their placeholders from the abbreviated stack.
        if folder is not None:
            rt.model.set_routed_cache(claim_routed_cache(folder, rt.ref.ckpt, mesh.arch()))
    try:
        for layer in rt.model.layers:
            if not layer.dsa:
                assert layer.attention.scan.compact_gdp
                assert layer.attention.scan.parallel_summary_paths
                grid = mesh.compute_with_storage_grid_size()
                single = (grid.x, grid.y) == (12, 10)
                assert layer.attention.scan._affine_relay.heads_per_relay_core == (1 if single else 2)
        state = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=cfg, params=p)
        read_state = live_table(mesh, rt.model.stage, state, rt.ref.cfg) if readback else None
        if d2h_service is not None:
            rt.set_d2h_ack_service(d2h_service)
        rt.compile(state)
        assert rt._prefixes is state.live_prefixes and not state.live_prefixes
        yield rt, state, read_state
    finally:
        rt.release_trace()
        release_blocks(mesh)
        rt.ref.ckpt.close()


def _capture_records(rt, acks, monkeypatch):
    """Keep startup records apart from commands recorded in a trace."""
    capture = rt._capture_into
    captured = {}

    def observe(controller, forward):
        offset = len(acks)
        programs = rt.mesh_device.num_program_cache_entries()
        result = capture(controller, forward)
        assert rt.mesh_device.num_program_cache_entries() == programs
        captured[id(controller)] = acks[offset:]
        del acks[offset:]
        return result

    monkeypatch.setattr(rt, "_capture_into", observe)
    return captured


def _record_replays(controller, key, replays, monkeypatch):
    replay = controller.replay

    def record_replay(**kwargs):
        replays.append(key)
        return replay(**kwargs)

    monkeypatch.setattr(controller, "replay", record_replay)


def _capture_packed(rt, state, monkeypatch):
    """Kimi's compact RMSNorm check, scoped to the current model on a shared mesh."""
    ccl = rt.model.layers[0].before.distributed.tt_ccl
    get_resources = ccl.get_fused_rmsnorm_resources
    resources_by_rows = {}

    def track_resources(x, *args, **kwargs):
        pair = get_resources(x, *args, **kwargs)
        resources_by_rows.setdefault(x.shape[2], set()).add(id(pair))
        return pair

    with monkeypatch.context() as patch:
        patch.setattr(ccl, "get_fused_rmsnorm_resources", track_resources)
        rt.capture_trace(state)

    live_counts = range(1, rt.config.forward_chunks + 1)
    assert rt.capture_new_programs == dict.fromkeys(live_counts, 0)
    rows = CHUNK // rt.mesh_device.shape[0]
    assert set(resources_by_rows) == {live * rows for live in live_counts}
    pair_ids = resources_by_rows[rows]
    assert len(pair_ids) == 2
    assert all(ids == pair_ids for ids in resources_by_rows.values())


def _eager_control(rt, state, x, chunks, metadata):
    # A program compiled after capture can allocate persistent buffers in
    # trace scratch. Catch it before the next replay overwrites those buffers.
    programs = rt.mesh_device.num_program_cache_entries()
    result = rt._run(x, state, chunks, None, metadata)
    assert rt.mesh_device.num_program_cache_entries() == programs, chunks
    return result


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(1800)
def test_trace(mesh_device, device_params, monkeypatch):
    mesh = mesh_device
    events = []
    generator = torch.Generator().manual_seed(37881)
    silicon = not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    with resident_stack(mesh, monkeypatch, users=4, readback=silicon) as (rt, state, read_state):
        vocab_size = rt.ref.cfg["vocab_size"]
        meta = _metadata_msg(mesh, (0, 0, CHUNK))
        eager_meta = _metadata_msg(mesh, (2, 0, CHUNK))
        rt.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: events.append(args)))
        rt.capture_trace(state)
        assert bool(rt._tail_traces) == rt._use_tail_trace
        assert not events
        for slot, start, length in [
            (1, 0, CHUNK),
            (0, 0, CHUNK),
            (1, CHUNK, CHUNK),
            (0, CHUNK, 32),
            (0, CHUNK + 32, CHUNK),
            (0, 2 * CHUNK + 32, 17),
            (1, 2 * CHUNK, CHUNK - 1),
            (0, 0, 1),
            (0, 0, 159),
            (0, 0, 128),
            (0, 0, 193),
            (0, 0, 1360),
            (1, 0, CHUNK),
            (0, 0, CHUNK),
        ]:
            end = start + length
            ids = input_row(torch.randint(2, vocab_size, (length,), generator=generator).tolist())

            def x():
                return rt.make_forward_input([ids], [start])

            events.clear()
            # Supply the eager worker's socket page so partial MoEs do not
            # allocate a separate persistent metadata table after capture.
            ttnn.copy(_metadata_msg(mesh, (slot + 2, start, end)), eager_meta)
            control = _eager_control(rt, state, x(), [PrefillChunk(slot + 2, start, end)], eager_meta)
            if silicon:
                expected = read(control)
            del control
            assert events == [(i, i + 1, slot + 2, start, end) for i in range(4)]
            events.clear()
            ttnn.copy(_metadata_msg(mesh, (slot, start, end)), meta)
            got = rt.prefill_chunk(x(), state, slot_id=slot, actual_start=start, actual_end=end, metadata_msg=meta)
            assert events == [(i, i + 1, slot, start, end) for i in range(4)]
            if not silicon:
                continue
            values = read(got)
            print(f"Flash trace slot={slot} start={start} length={length} exact={torch.equal(expected,values)}")
            torch.testing.assert_close(values, expected, rtol=0, atol=0)
            for layer in rt.model.layers:

                def parts(user):
                    return read_state(layer.layer, user, end)

                torch.testing.assert_close(parts(slot), parts(slot + 2), rtol=0, atol=0)


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(3600)
def test_f1_tail_dispatch(mesh_device, device_params, monkeypatch):
    """Compare the short dispatch replay with eager on the same prefix, including a recycled slot."""
    mesh = mesh_device
    silicon = not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    generator = torch.Generator().manual_seed(9821)
    with resident_stack(mesh, monkeypatch, users=2, readback=silicon) as (rt, state, read_state):
        meta = _metadata_msg(mesh, (0, 0, CHUNK))
        rt.capture_trace(state)
        assert rt._full_layers_from == SPARSE_DISPATCH_FROM and set(rt._tail_traces) == {False, True}
        replays = []
        _record_replays(rt._tail_traces[True], "dispatch", replays, monkeypatch)
        programs = mesh.num_program_cache_entries()

        def submit(slot, start, end, ids, *, eager=False):
            ttnn.copy(_metadata_msg(mesh, (slot, start, end)), meta)
            x = rt.make_forward_input([ids], [start])
            if eager:
                return _eager_control(rt, state, x, [PrefillChunk(slot, start, end)], meta)
            return rt.prefill_chunk(x, state, slot_id=slot, actual_start=start, actual_end=end, metadata_msg=meta)

        # First populate both slots through 1M. On reuse, leave stale data
        # immediately after the first valid token of the first dispatch.
        for stop in (DEPTH, SPARSE_DISPATCH_FROM + 1):
            for start in range(0, stop, CHUNK):
                end = min(stop, start + CHUNK)
                ids = input_row(
                    torch.randint(2, rt.ref.cfg["vocab_size"], (end - start,), generator=generator).tolist()
                )
                if end < stop:
                    for slot in (0, 1):
                        submit(slot, start, end, ids)
                    continue

                control = submit(0, start, end, ids, eager=True)
                if silicon:
                    expected = read(control)
                del control
                result = submit(1, start, end, ids)
                assert replays == ["dispatch"] and rt._prefixes == {0: stop, 1: stop}
                replays.clear()
                assert mesh.num_program_cache_entries() == programs
                if silicon:
                    torch.testing.assert_close(read(result), expected, rtol=0, atol=0)
                    for layer in rt.model.layers:
                        # Include the raw FP8 padding, decoded BFP8_B index
                        # padding and the final GDP carry and conv taps.
                        a, b = (read_state(layer.layer, slot, end, start=start) for slot in (0, 1))
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                del result
                print(f"Flash F1 dispatch start={start} stop={stop} silicon={silicon}", flush=True)


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(1800)
def test_packed_trace(mesh_device, device_params, monkeypatch):
    """Replay four full lanes, inactive lanes and short tails against eager disjoint slots."""
    mesh = mesh_device
    silicon = not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    with resident_stack(mesh, monkeypatch, users=8, width=4, packed_trace=True, readback=silicon) as (
        rt,
        state,
        read_state,
    ):
        # Like the socket, allocate the receive page before capture. A fresh
        # device page at replay time could occupy the trace's scratch space.
        record = _metadata_msg(mesh, forward_metadata_words([PrefillChunk(0, 0, CHUNK)], 4))
        eager_record = _metadata_msg(mesh, forward_metadata_words([PrefillChunk(4, 0, CHUNK)], 4))
        _capture_packed(rt, state, monkeypatch)
        assert set(rt._controllers_by_real_count) == {1, 2, 3}
        if rt._dispatch_captures is not None:
            assert set(rt._dispatch_captures[1]) == {1, 2, 3}
        assert len({r.buffer_address() for r in rt._packed_ack_records}) == 4
        generator = torch.Generator().manual_seed(37882)
        # The inactive lane must leave the previous fourth user's history intact.
        lengths = {}
        for slots, start, tail in (
            ([0, 1, 2, 3], 0, CHUNK),
            ([0, 0, 1], CHUNK, CHUNK),
            ([3], CHUNK, CHUNK),
            ([1, 1, 1, 1], 0, CHUNK),
            ([0, 0, 2, 2], 0, CHUNK),
            ([0, 2], 2 * CHUNK, 32),
            ([2], 2 * CHUNK + 32, CHUNK),
            ([0], 3 * CHUNK, 1),
            ([2, 3, 0, 1], 0, CHUNK),
            ([3, 3, 3, 3], 0, CHUNK - 1),
            ([1, 1, 1, 1], 0, 1360),
            ([1, 1, 1], 0, 159),
            ([0, 1], 0, 128),
            ([0], 0, 1360),
            ([3, 3, 3, 1], 0, CHUNK),
            ([0, 0, 2, 3], 0, CHUNK),
        ):
            chunks, ids = [], []
            for lane, slot in enumerate(slots):
                length = tail if lane == len(slots) - 1 else CHUNK
                offset = start + CHUNK * slots[:lane].count(slot)
                lengths[slot] = offset + length
                chunks.append(PrefillChunk(slot, offset, offset + length))
                tokens = torch.randint(2, rt.ref.cfg["vocab_size"], (length,), generator=generator)
                ids.append(input_row(tokens.tolist()))
            while len(chunks) < 4:
                chunks.append(EMPTY_CHUNK)
                ids.append(input_row([]))

            def tokens_in():
                return rt.make_forward_input(ids, [c.actual_start for c in chunks])

            def message(batch):
                return _metadata_msg(mesh, forward_metadata_words(batch, 4))

            eager = [
                EMPTY_CHUNK if c.is_empty else PrefillChunk(c.slot_id + 4, c.actual_start, c.actual_end) for c in chunks
            ]
            ttnn.copy(message(eager), eager_record)
            control = _eager_control(rt, state, tokens_in(), eager, eager_record)
            if silicon:
                expected = read(control)
            del control
            ttnn.copy(message(chunks), record)
            result = rt.prefill_forward(tokens_in(), state, chunks, metadata_msg=record)
            assert all(rt._prefixes[s] == end for s, end in lengths.items())
            if silicon:
                live = len(slots) * CHUNK // 4
                torch.testing.assert_close(read(result)[..., :live, :], expected[..., :live, :], rtol=0, atol=0)
                for layer in rt.model.layers:
                    for slot, end in lengths.items():
                        torch.testing.assert_close(
                            read_state(layer.layer, slot, end), read_state(layer.layer, slot + 4, end), rtol=0, atol=0
                        )
            print(f"Flash packed trace slots={slots} start={start} tail={tail} silicon={silicon}", flush=True)


def _mixed_inputs(mesh, *, check_wire, rank=0):
    batches = boundary_requests(1, STAGE_LENGTHS)
    # Allocate before capture. Use the same stable receive buffer and stage
    # metadata ahead of each prefill, as in the common request loop. The pad
    # word is UINT32_MAX on the wire, not token zero.
    queued = []
    for (chunk,), rows in batches:
        words = torch.from_numpy(rows.view("int32"))
        ids = _upload_ids(words, mesh, tuple(mesh.shape), 0) if rank == 0 else None
        if check_wire and chunk.slot_id == 12:
            # Both the full input and its continuation must retain every
            # wire bit on all TP columns, including the sentinel.
            torch.testing.assert_close(read(ids).int().reshape(4, 4, 640), words.expand(4, 4, 640), rtol=0, atol=0)
        meta = _metadata_msg(mesh, (chunk.slot_id, chunk.actual_start, chunk.actual_end))
        queued.append((chunk, ids, meta))
    assert queued[16][0] == PrefillChunk(12, CHUNK, CHUNK + 1)
    return queued


def _mixed_prefills(rt, state, queued):
    claimed = rt.claim_persistent_input()
    assert claimed is not None
    rt.capture_trace(state)
    for i, (c, ids, meta) in enumerate(queued):
        if ids is not None:
            ttnn.copy(ids, claimed)
        rt.stage_metadata(meta)
        print(f"Flash mixed forward {i} {c}", flush=True)
        out = rt.prefill_chunk(
            claimed,
            state,
            slot_id=c.slot_id,
            actual_start=c.actual_start,
            actual_end=c.actual_end,
            metadata_msg=meta,
        )
        yield i, c, out


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.skipif(not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"), reason="Compile-only mock mesh regression")
@pytest.mark.timeout(1800)
def test_mock_mixed_trace_buffers(mesh_device, device_params, monkeypatch):
    """Inspect addresses and cache reuse only. A mock device executes no firmware."""
    mesh = mesh_device
    queued = _mixed_inputs(mesh, check_wire=False)
    head = ttnn.experimental.moe_block.moe_head
    partials = []

    def observe(x, w, **kwargs):
        meta = kwargs.get("metadata")
        if meta is not None:
            assert meta.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            addresses = [t.buffer_address() for t in (x, kwargs["shared_input"], meta)]
            assert len(set(addresses)) == 3
            partials.append((addresses[-1], kwargs["arena"].buffer_address()))
        return head(x, w, **kwargs)

    monkeypatch.setattr(ttnn.experimental.moe_block, "moe_head", observe)
    with resident_stack(mesh, monkeypatch, users=16, readback=False) as (rt, state, _):
        # The eager head and the requested tail warm-up precede every capture.
        tails = rt._use_tail_trace
        assert len(partials) == 1 + int(tails)
        partials.clear()
        rt.capture_trace(state)
        assert bool(rt._tail_traces) == tails
        captured = len(rt._tail_traces or {})
        assert len(partials) == captured
        baseline = _allocation(mesh)
        submissions = []
        for i, c, out in _mixed_prefills(rt, state, queued):
            submissions.append((out.buffer_address(), mesh.num_program_cache_entries(), len(partials)))
        assert len(submissions) == 21
        assert _allocation(mesh)[:2] == baseline[:2]
        assert len({address for address, _, _ in submissions}) == 1
        if tails:
            # There are no eager MoE head calls on aligned continuations.
            assert all(n == captured for _, _, n in submissions)
        else:
            # Five full chunks replay the trace between the two eager paths.
            assert [n for _, _, n in submissions[10:18]] == [11] * 6 + [12, 13]
        assert submissions[16][1] == submissions[10][1]
        assert {meta for meta, _ in partials} == {rt._trace_metadata_msg.buffer_address()}
        print("Flash mock trace", submissions, "metadata and L1 arena", partials)


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(1800)
def test_mixed_first_continuation(mesh_device, device_params, monkeypatch):
    """Isolate the first one-token return after five full traces without sockets or acknowledgments."""
    mesh = mesh_device
    queued = _mixed_inputs(mesh, check_wire=True)
    with resident_stack(mesh, monkeypatch, users=16) as (rt, state, read_state):
        pending = {}
        lengths = {}
        for i, c, out in _mixed_prefills(rt, state, queued):
            lengths[c.slot_id] = c.actual_end
            # No intervening readback on the full -> one-token transition.
            if i in (16, len(queued) - 1):
                pending[i] = read(out)
                print(f"Flash mixed retired through {i} {c}", flush=True)
        assert len(lengths) == 16

        def snapshot():
            return {
                (layer.layer, slot): read_state(layer.layer, slot, length)
                for layer in rt.model.layers
                for slot, length in lengths.items()
            }

        actual = snapshot()
        # Reuse the same slots from position zero. The eager path packs its
        # own padding metadata and does not depend on any staged socket record.
        for i, (c, ids, _) in enumerate(queued):
            expected = rt._run(ids, state, [c], None, None)
            if i in pending:
                torch.testing.assert_close(pending[i], read(expected), rtol=0, atol=0)
        torch.testing.assert_close(actual, snapshot(), rtol=0, atol=0)


def _rotated_restart():
    # Recycle slot zero, resume on a 32-token boundary inside a TP stripe,
    # append a partial, then exercise a short reset and a full replay.
    return [
        PrefillChunk(0, start, end)
        for start, end in ((0, 32), (32, CHUNK + 32), (CHUNK + 32, CHUNK + 49), (0, 1360), (0, CHUNK))
    ]


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.skipif(not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"), reason="Compile-only mock mesh regression")
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.timeout(5400)
def test_mock_resident_trace_depth(mesh_device, device_params, monkeypatch, rank):
    """Compile a full resident stage, then cover both trace paths and 16 terminal partials twice.

    Count submissions, host prefixes and allocations only. There are no socket
    peers or actual data movement on a mock device.
    """
    mesh = mesh_device

    users = 16
    # F1 allows registration on either side of compile. Only capture's
    # warm pass may emit records that the startup drain has to consume.
    service, acks = None, []
    if rank == 0:
        service, acks = _observe_tagged_acks(mesh, monkeypatch, width=1, traced=True)
    with resident_stack(mesh, monkeypatch, users, full_rank=rank, readback=False, d2h_service=service) as (
        rt,
        state,
        _,
    ):
        assert len(rt.model.layers) == 26
        assert not acks
        queued = _mixed_inputs(mesh, check_wire=False, rank=rank)
        if rank == 1:
            service, acks = _observe_tagged_acks(mesh, monkeypatch, width=1, traced=True)
            rt.set_d2h_ack_service(service)
        captured = _capture_records(rt, acks, monkeypatch)
        rt.capture_trace(state)
        tags = [(layer, rt._trace_metadata_msg.buffer_address()) for layer in range(rank * 26, (rank + 1) * 26)]
        assert rt.warmup_ack_count() == len(tags) and acks == tags
        acks.clear()
        tails = rt._use_tail_trace
        assert bool(rt._tail_traces) == tails
        assert rt._dispatch_captures and len(captured) == (4 if tails else 2)
        replays = []
        for dispatch, full in enumerate((rt._controller, rt._dispatch_captures[0])):
            assert captured[id(full)] == tags
            _record_replays(full, (bool(dispatch), False), replays, monkeypatch)
            if tails:
                tail = rt._tail_traces[bool(dispatch)]
                assert captured[id(tail)] == tags
                _record_replays(tail, (bool(dispatch), True), replays, monkeypatch)

        def check_submission(start, end):
            tail = end - start < CHUNK
            if start % CHUNK or (tail and not tails):
                assert not replays and acks == tags
            else:
                assert replays == [(start >= SPARSE_DISPATCH_FROM, tail)] and not acks
            replays.clear()
            acks.clear()

        print(f"Flash mock F1 rank={rank} tails={tails} trace_bytes={rt._controller.trace_bytes()}", flush=True)
        samples = []
        for _, chunk, output in _mixed_prefills(rt, state, queued):
            assert (output is None) == bool(rank)
            check_submission(chunk.actual_start, chunk.actual_end)
            samples.append(_allocation(mesh))
        assert len(samples) == 21 and samples[10] == samples[15] == samples[16]
        # The Blaze socket owns its receive page before capture. Rewrite a
        # preallocated page so the lifetime checker also covers every replay.
        meta = queued[0][2]
        del queued

        claimed = rt.claim_persistent_input()
        assert claimed is not None and rt._dispatch_captures is not None
        assert rt._full_layers_from == SPARSE_DISPATCH_FROM
        for layer in rt.model.layers:
            if layer.dsa:
                planner = layer.attention._dispatch
                assert planner.builds and planner._inbox
                assert not planner._plans and not planner._replay
        seen = []
        for iteration in range(2):
            short = "tail" if tails else "eager"
            counts = {"gather": 0, "dispatch": 0, short: 0}
            snapshots = {}
            for start in range(0, DEPTH, CHUNK):
                end = min(DEPTH, start + CHUNK)
                for slot in range(users):
                    ttnn.copy(_metadata_msg(mesh, (slot, start, end)), meta)
                    rt.stage_metadata(meta)
                    rt.prefill_chunk(
                        claimed, state, slot_id=slot, actual_start=start, actual_end=end, metadata_msg=meta
                    )
                    check_submission(start, end)
                    if end - start < CHUNK:
                        counts[short] += 1
                    else:
                        counts["dispatch" if rt._replays_dispatching(start) else "gather"] += 1
                if end in (CHUNK, SPARSE_DISPATCH_FROM, SPARSE_DISPATCH_FROM + CHUNK, DEPTH // CHUNK * CHUNK, DEPTH):
                    snapshots[end] = _allocation(mesh)
            print(
                f"Flash mock depth rank={rank} pass={iteration} {counts} allocated/free per bank and programs {snapshots}"
            )
            assert counts == {"gather": 1008, "dispatch": 5536, short: 16}
            assert rt._prefixes == dict.fromkeys(range(users), DEPTH)
            # The first long partial used to compile scalar plan and dispatch
            # programs. All five positions must match, including the tail.
            assert len(snapshots) == 5 and len(set(snapshots.values())) == 1
            seen.append(snapshots[DEPTH])
        # Repeating through all terminal partials must not grow the program
        # cache or resident storage.
        assert seen[0] == seen[1]
        for chunk in _rotated_restart():
            start, end = chunk.actual_start, chunk.actual_end
            ttnn.copy(_metadata_msg(mesh, (0, start, end)), meta)
            rt.stage_metadata(meta)
            rt.prefill_chunk(claimed, state, slot_id=0, actual_start=start, actual_end=end, metadata_msg=meta)
            check_submission(start, end)
            assert rt._prefixes == {**dict.fromkeys(range(users), DEPTH), 0: end}
            assert _allocation(mesh) == seen[1], chunk


@stage_mesh
@pytest.mark.skipif(not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"), reason="Compile-only mock mesh regression")
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.timeout(5400)
def test_mock_resident_packed_boundaries(mesh_device, device_params, monkeypatch, rank):
    """Use the producer's F4 schedule and check every live lane's completion on one full stage.

    This checks submissions and host notifications. The socket contents,
    device acknowledgments and numerical outputs need a Galaxy run.
    """
    mesh = mesh_device
    requests = boundary_requests(4, STAGE_LENGTHS)
    assert len(requests) == 6 and all(len(batch) == 4 for batch, _ in requests)
    assert sum(not c.is_empty for batch, _ in requests for c in batch) == 21
    users = len(STAGE_LENGTHS)
    with resident_stack(mesh, monkeypatch, users, full_rank=rank, readback=False, width=4) as (rt, state, _):
        assert len(rt.model.layers) == 26
        observed = []
        rt.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: observed.append(args)))
        # Use the saved wire rows on the embedding rank. Stage 1 gets the
        # runtime's normal packed seam shape without an actual socket peer.
        queued = [
            (
                batch,
                (
                    _upload_ids(torch.from_numpy(rows.view("int32")), mesh, tuple(mesh.shape), 0)
                    if rank == 0
                    else rt.make_placeholder_activation()
                ),
                _metadata_msg(mesh, forward_metadata_words(batch, 4)),
            )
            for batch, rows in requests
        ]
        snapshots = []
        for iteration in range(2):
            observed.clear()
            expected = []
            for batch, x, meta in queued:
                out = rt.prefill_forward(x, state, batch, metadata_msg=meta)
                assert (out is None) == bool(rank)
                del out
                expected.extend(
                    (layer, layer + 1, c.slot_id, c.actual_start, c.actual_end)
                    for layer in range(rank * 26, (rank + 1) * 26)
                    for c in batch
                    if not c.is_empty
                )
                assert observed == expected
            assert state.live_prefixes == dict(enumerate(STAGE_LENGTHS))
            snapshots.append(_allocation(mesh))
            print(
                f"Flash mock F4 rank={rank} pass={iteration} forwards={len(queued)} callbacks={len(observed)} "
                f"allocated/free per bank and programs {snapshots[-1]}"
            )
        assert snapshots[0] == snapshots[1]

        # Compile the same schedule through the device transport. Check
        # global layer tags and which persistent 12-byte page each op reads.
        rt.set_layer_completion_sink(None)
        service, acks = _observe_tagged_acks(mesh, monkeypatch, width=4, traced=False)
        rt._ensure_packed_ack_records()
        pages = [t.buffer_address() for t in rt._packed_ack_records]
        assert len(set(pages)) == 4
        for batch, x, meta in queued:
            rt.prefill_forward(x, state, batch, d2h_service=service, metadata_msg=meta)
            assert acks == [
                (layer, pages[lane])
                for layer in range(rank * 26, (rank + 1) * 26)
                for lane, chunk in enumerate(batch)
                if not chunk.is_empty
            ]
            acks.clear()
        assert rt._prefixes == dict(enumerate(STAGE_LENGTHS))
        ttnn.synchronize_device(mesh)


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.skipif(not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"), reason="Compile-only mock mesh regression")
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.timeout(5400)
def test_mock_resident_packed_trace_depth(mesh_device, device_params, monkeypatch, rank):
    """Check F4 capture selection, page binding and program lifetime. No firmware or readback."""
    mesh = mesh_device
    users, width = 16, 4
    layers = range(rank * 26, (rank + 1) * 26)
    with resident_stack(mesh, monkeypatch, users, full_rank=rank, width=width, readback=False, packed_trace=True) as (
        rt,
        state,
        _,
    ):
        service, acks = _observe_tagged_acks(mesh, monkeypatch, width=width, traced=True)
        rt.set_d2h_ack_service(service)
        pages = [t.buffer_address() for t in rt._packed_ack_records]
        assert len(set(pages)) == width
        claimed = rt.claim_persistent_input()
        assert claimed is not None
        record = _metadata_msg(mesh, forward_metadata_words([PrefillChunk(0, 0, CHUNK)], width))

        def tags(live):
            return [(layer, page) for layer in layers for page in pages[:live]]

        captured = _capture_records(rt, acks, monkeypatch)
        _capture_packed(rt, state, monkeypatch)
        assert acks == tags(width) and rt.warmup_ack_count() == len(acks)
        acks.clear()
        assert rt._dispatch_captures and len(captured) == 2 * width
        replays = []

        for dispatch, (full, prefixes) in enumerate(
            ((rt._controller, rt._controllers_by_real_count), rt._dispatch_captures)
        ):
            assert set(prefixes) == {1, 2, 3}
            for live, controller in {**prefixes, width: full}.items():
                assert captured[id(controller)] == tags(live)
                _record_replays(controller, (bool(dispatch), live), replays, monkeypatch)
        staged = []
        words = rt._ack_record_words

        def observe_words(chunk):
            data = words(chunk)
            staged.append(tuple(data.flatten().tolist()))
            return data

        monkeypatch.setattr(rt, "_ack_record_words", observe_words)
        baseline = _allocation(mesh)
        print(
            f"Flash mock packed captured rank={rank} trace_bytes={rt._controller.trace_bytes()} baseline={baseline}",
            flush=True,
        )

        def run(chunks):
            live = [c for c in chunks if not c.is_empty]
            ttnn.copy(_metadata_msg(mesh, forward_metadata_words(chunks, width)), record)
            output = rt.prefill_forward(claimed, state, chunks, d2h_service=service, metadata_msg=record)
            assert (output is None) == bool(rank)
            assert staged == [
                (INVALID_SLOT, 0, 0) if c.is_empty else (c.slot_id, c.actual_start, c.actual_end) for c in chunks
            ]
            dispatch = max(c.actual_start for c in live) >= SPARSE_DISPATCH_FROM
            if all(c.actual_start % CHUNK == 0 for c in live):
                assert replays == [(dispatch, len(live))] and not acks
            else:
                assert not replays and acks == tags(len(live))
            staged.clear()
            acks.clear()
            replays.clear()
            assert mesh.num_program_cache_entries() == baseline[2], chunks

        for chunks, _ in boundary_requests(width, STAGE_LENGTHS):
            run(chunks)
        assert rt._prefixes == dict(enumerate(STAGE_LENGTHS))
        assert _allocation(mesh) == baseline
        for iteration in range(2):
            for slot in range(users):
                # Change the leading live count to exercise every graph on
                # either side of the dispatch threshold and every final count.
                start = 0
                while start < DEPTH:
                    n = 1 + slot % width if start in (0, SPARSE_DISPATCH_FROM) else width
                    stop = min(start + n * CHUNK, DEPTH)
                    if start < SPARSE_DISPATCH_FROM:
                        stop = min(stop, SPARSE_DISPATCH_FROM)
                    chunks = [PrefillChunk(slot, i, min(i + CHUNK, stop)) for i in range(start, stop, CHUNK)]
                    run(pad_chunks(chunks, width))
                    start = stop
                assert rt._prefixes[slot] == DEPTH
            assert rt._prefixes == dict.fromkeys(range(users), DEPTH)
            assert _allocation(mesh) == baseline
            print(
                f"Flash mock packed depth rank={rank} pass={iteration} allocated/free per bank and programs {baseline}",
                flush=True,
            )
        for chunk in _rotated_restart():
            run(pad_chunks([chunk], width))
            assert rt._prefixes == {**dict.fromkeys(range(users), DEPTH), 0: chunk.actual_end}
            assert _allocation(mesh) == baseline, chunk
