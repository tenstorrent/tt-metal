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
from models.demos.common.prefill.prefill_chunk import CHUNK_BYTES, EMPTY_CHUNK, PrefillChunk, forward_metadata_words
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import _upload_ids
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layer_state import live_table
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh, stage_params
from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import BOUNDARY_LENGTHS, boundary_requests
from models.demos.nemochonk_flash_422b_a24b_preview.tt import decoder
from models.demos.nemochonk_flash_422b_a24b_preview.tt.indexer import SPARSE_DISPATCH_FROM
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache


def _observe_tagged_acks(mesh, monkeypatch):
    """Compile the real Blaze D2H op on the mock mesh. Observe submissions only."""
    service = ttnn.D2HStreamService(
        mesh,
        global_spec=None,
        fifo_size_bytes=4096,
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
def resident_stack(mesh, monkeypatch, users, *, full_rank=None, readback=True, width=1, packed_trace=False):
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
            if layer.dsa:
                assert layer.attention.gathered_qkv is None
            else:
                assert layer.attention.compact_state == (width == 1)
                grid = mesh.compute_with_storage_grid_size()
                single = width == 1 and (grid.x, grid.y) == (12, 10)
                assert layer.attention.placement == ("single" if single else "standard")
                assert layer.attention.scan._affine_relay.heads_per_relay_core == (1 if single else 2)
        state = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=cfg, params=p)
        read_state = live_table(mesh, rt.model.stage, state, rt.ref.cfg) if readback else None
        rt.compile(state)
        yield rt, state, read_state
    finally:
        rt.release_trace()
        release_blocks(mesh)
        rt.ref.ckpt.close()


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(1800)
def test_trace(mesh_device, device_params, monkeypatch):
    mesh = mesh_device
    events = []
    generator = torch.Generator().manual_seed(37881)
    with resident_stack(mesh, monkeypatch, users=4) as (rt, state, read_state):
        vocab_size = rt.ref.cfg["vocab_size"]
        meta = _metadata_msg(mesh, (0, 0, CHUNK))
        eager_meta = _metadata_msg(mesh, (2, 0, CHUNK))
        rt.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: events.append(args)))
        rt.capture_trace(state)
        assert not events
        for slot, start, length in [
            (1, 0, CHUNK),
            (0, 0, CHUNK),
            (1, CHUNK, CHUNK),
            (0, CHUNK, 32),
            (0, CHUNK + 32, CHUNK),
            (0, 2 * CHUNK + 32, 17),
            (1, 0, CHUNK),
            (0, 0, CHUNK),
        ]:
            end = start + length
            ids = torch.randint(2, vocab_size, (length,), generator=generator).tolist() + [0] * (CHUNK - length)

            def x():
                return rt.make_forward_input([ids], [start])

            events.clear()
            # Supply the eager worker's socket page so partial MoEs do not
            # allocate a separate persistent metadata table after capture.
            ttnn.copy(_metadata_msg(mesh, (slot + 2, start, end)), eager_meta)
            expected = read(rt._run(x(), state, [PrefillChunk(slot + 2, start, end)], None, eager_meta))
            assert events == [(i, i + 1, slot + 2, start, end) for i in range(4)]
            events.clear()
            ttnn.copy(_metadata_msg(mesh, (slot, start, end)), meta)
            got = rt.prefill_chunk(x(), state, slot_id=slot, actual_start=start, actual_end=end, metadata_msg=meta)
            values = read(got)
            print(f"Flash trace slot={slot} start={start} length={length} exact={torch.equal(expected,values)}")
            assert events == [(i, i + 1, slot, start, end) for i in range(4)]
            torch.testing.assert_close(values, expected, rtol=0, atol=0)
            for layer in rt.model.layers:

                def parts(user):
                    return read_state(layer.layer, user, end)

                torch.testing.assert_close(parts(slot), parts(slot + 2), rtol=0, atol=0)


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
        rt.capture_trace(state)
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
        ):
            chunks, ids = [], []
            for lane, slot in enumerate(slots):
                length = tail if lane == len(slots) - 1 else CHUNK
                offset = start + CHUNK * slots[:lane].count(slot)
                lengths[slot] = offset + length
                chunks.append(PrefillChunk(slot, offset, offset + length))
                tokens = torch.randint(2, rt.ref.cfg["vocab_size"], (length,), generator=generator)
                ids.append(tokens.tolist() + [0] * (CHUNK - length))
            while len(chunks) < 4:
                chunks.append(EMPTY_CHUNK)
                ids.append([0] * CHUNK)

            def tokens_in():
                return rt.make_forward_input(ids, [c.actual_start for c in chunks])

            def message(batch):
                return _metadata_msg(mesh, forward_metadata_words(batch, 4))

            if silicon:
                eager = [
                    EMPTY_CHUNK if c.is_empty else PrefillChunk(c.slot_id + 4, c.actual_start, c.actual_end)
                    for c in chunks
                ]
                expected = read(rt._run(tokens_in(), state, eager, None, message(eager)))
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
    batches = boundary_requests(1)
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
        # This padded head must have compiled before either trace.
        assert len(partials) == 1
        partials.clear()
        rt.capture_trace(state)
        baseline = _allocation(mesh)
        submissions = []
        for i, c, out in _mixed_prefills(rt, state, queued):
            submissions.append((out.buffer_address(), mesh.num_program_cache_entries(), len(partials)))
        assert len(submissions) == 21
        assert _allocation(mesh)[:2] == baseline[:2]
        assert len({address for address, _, _ in submissions}) == 1
        # Five full chunks replay the trace between the two eager paths.
        assert [n for _, _, n in submissions[10:18]] == [11] * 6 + [12, 13]
        assert submissions[16][1] == submissions[10][1]
        assert {meta for meta, _ in partials} == {rt._trace_metadata_msg.buffer_address()}
        print("Flash mock trace", submissions, "metadata and L1 arena", partials)


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(1800)
def test_mixed_first_continuation(mesh_device, device_params, monkeypatch):
    """Isolate the worker's first eager return after five full traces without sockets or acknowledgments."""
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
    with resident_stack(mesh, monkeypatch, users, full_rank=rank, readback=False) as (rt, state, _):
        assert len(rt.model.layers) == 26
        queued = _mixed_inputs(mesh, check_wire=False, rank=rank)
        service, acks = _observe_tagged_acks(mesh, monkeypatch)
        rt.set_d2h_ack_service(service)
        rt.capture_trace(state)
        tags = [(layer, rt._trace_metadata_msg.buffer_address()) for layer in range(rank * 26, (rank + 1) * 26)]
        # One warm pass and the two captured paths. Only the warm pass
        # queues records on hardware before the first request.
        assert rt.warmup_ack_count() == len(tags) and acks == tags * 3
        acks.clear()
        samples = []
        for _, chunk, output in _mixed_prefills(rt, state, queued):
            assert (output is None) == bool(rank)
            # Full chunks use the device commands recorded at capture.
            assert acks == ([] if chunk.actual_end - chunk.actual_start == CHUNK else tags)
            acks.clear()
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
            counts = {"gather": 0, "dispatch": 0, "eager": 0}
            snapshots = {}
            for start in range(0, DEPTH, CHUNK):
                end = min(DEPTH, start + CHUNK)
                for slot in range(users):
                    ttnn.copy(_metadata_msg(mesh, (slot, start, end)), meta)
                    rt.stage_metadata(meta)
                    rt.prefill_chunk(
                        claimed, state, slot_id=slot, actual_start=start, actual_end=end, metadata_msg=meta
                    )
                    if end - start < CHUNK:
                        counts["eager"] += 1
                    else:
                        counts["dispatch" if rt._replays_dispatching(start) else "gather"] += 1
                if end in (CHUNK, SPARSE_DISPATCH_FROM, SPARSE_DISPATCH_FROM + CHUNK, DEPTH // CHUNK * CHUNK, DEPTH):
                    snapshots[end] = _allocation(mesh)
            print(
                f"Flash mock depth rank={rank} pass={iteration} {counts} allocated/free per bank and programs {snapshots}"
            )
            assert counts == {"gather": 1008, "dispatch": 5536, "eager": 16}
            assert acks == tags * counts["eager"]
            acks.clear()
            assert rt._prefixes == dict.fromkeys(range(users), DEPTH)
            assert len(snapshots) == 5 and len({v for k, v in snapshots.items() if k < DEPTH}) == 1
            # A partial dispatch may compile new programs, but it must not
            # leave any plan buffers in the captured trace's scratch space.
            assert snapshots[CHUNK][:2] == snapshots[DEPTH][:2]
            seen.append(snapshots[DEPTH])
        # The first terminal partial may compile new programs. Repeating the
        # full sequence must not grow the program cache or resident storage.
        assert seen[0] == seen[1]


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
    requests = boundary_requests(4)
    assert len(requests) == 6 and all(len(batch) == 4 for batch, _ in requests)
    assert sum(not c.is_empty for batch, _ in requests for c in batch) == 21
    users = len(BOUNDARY_LENGTHS)
    with resident_stack(mesh, monkeypatch, users, full_rank=rank, readback=False, width=4) as (rt, state, _):
        assert len(rt.model.layers) == 26
        observed = []
        rt.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: observed.append(args)))
        # Use the saved wire rows on the embedding rank. Stage 1 gets the
        # runtime's normal packed seam shape without an actual socket peer.
        queued = [
            (
                batch,
                _upload_ids(torch.from_numpy(rows.view("int32")), mesh, tuple(mesh.shape), 0)
                if rank == 0
                else rt.make_placeholder_activation(),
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
            assert rt._prefixes == dict(enumerate(BOUNDARY_LENGTHS))
            snapshots.append(_allocation(mesh))
            print(
                f"Flash mock F4 rank={rank} pass={iteration} forwards={len(queued)} callbacks={len(observed)} "
                f"allocated/free per bank and programs {snapshots[-1]}"
            )
        assert snapshots[0] == snapshots[1]

        # Compile the same schedule through the device transport. Check
        # global layer tags and which persistent 12-byte page each op reads.
        rt.set_layer_completion_sink(None)
        service, acks = _observe_tagged_acks(mesh, monkeypatch)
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
        assert rt._prefixes == dict(enumerate(BOUNDARY_LENGTHS))
        ttnn.synchronize_device(mesh)
