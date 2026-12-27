# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""LayerAckService on a galaxy: real D2H ack records through the device-side ack op, labelled with
their global layer and pushed into a layer-completion ring this test consumes."""

import os
import time

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch, skip_with_llk_assert
from ttnn._experimental.layer_completion import LayerCompletionQueue

pytestmark = [
    skip_for_slow_dispatch(),
    skip_with_llk_assert("D2HStreamService fails to pin host DMA buffers. Issue: #47909"),
    pytest.mark.skipif(
        ttnn.cluster.get_cluster_type() != ttnn.cluster.ClusterType.BLACKHOLE_GALAXY,
        reason="D2HStreamService runs on Blackhole Galaxy clusters only (#47750)",
    ),
]

RECORD_BYTES = 12  # {slot_id, pos_start, pos_end}
FIRST_RECORD = 3  # second rank of a hybrid stack with three KV-writing layers per rank
RECORD_COUNT = 3
LAYER_IDS = [15, 19, 23]
INVALID_SLOT = 0xFFFFFFFF  # an empty packed position's record


def _unlink(shm_name: str) -> None:
    try:
        os.remove(f"/dev/shm/{shm_name.lstrip('/')}")
    except FileNotFoundError:
        pass


def _d2h_service(mesh_device, record_bytes=RECORD_BYTES):
    return ttnn.D2HStreamService(
        mesh_device,
        global_spec=None,
        fifo_size_bytes=4 * 64,
        worker_cores=ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0)),
        metadata_size_bytes=record_bytes,
        metadata_ring=True,
    )


def _record(mesh_device, slot: int, start: int, end: int):
    return ttnn.from_torch(
        torch.tensor([slot, start, end], dtype=torch.int64).reshape(1, 1, 1, 3),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _fire(d2h, record, times: int) -> None:
    for _ in range(times):
        ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(d2h, metadata=record)


def _pop(ring, n: int, timeout_s: float = 60.0) -> list:
    out = []
    deadline = time.monotonic() + timeout_s
    while len(out) < n and time.monotonic() < deadline:
        m = ring.try_pop()
        if m is None:
            time.sleep(0.005)
            continue
        out.append(m)
    assert len(out) == n, f"got {len(out)} of {n} messages"
    return out


def test_messages_carry_the_record_identity_and_the_mapped_layer(mesh_device):
    ring_name = f"/tt_lcq_ack_{os.getpid()}"
    _unlink(ring_name)
    ring = LayerCompletionQueue.create(
        ring_name, RECORD_COUNT
    )  # this test is the consumer; the ring must exist before start()
    d2h = _d2h_service(mesh_device)
    service = ttnn.LayerAckService(
        d2h, ring_name, first_record=FIRST_RECORD, record_count=RECORD_COUNT, layer_ids=LAYER_IDS
    )
    service.start()
    try:
        chunks = [(0, 0, 128), (1, 128, 256), (0, 256, 384), (2, 0, 512)]
        records = [_record(mesh_device, *c) for c in chunks]
        ttnn.synchronize_device(mesh_device)
        for rec in records:
            _fire(d2h, rec, RECORD_COUNT)
        msgs = _pop(ring, len(chunks) * RECORD_COUNT)
        for i, chunk in enumerate(chunks):
            for j in range(RECORD_COUNT):
                slot_id, pos_start, pos_end, layer_start, layer_end, host_timestamp_ns = msgs[i * RECORD_COUNT + j]
                assert (slot_id, pos_start, pos_end) == chunk
                assert (layer_start, layer_end) == (LAYER_IDS[j], LAYER_IDS[j] + 1)
                assert host_timestamp_ns > 0
        service.check()
    finally:
        service.stop()
        ring.shutdown()


@pytest.mark.parametrize("device_params", [{"trace_region_size": 8 << 20}], indirect=True)
@pytest.mark.parametrize("width", [1, 4])
def test_tagged_acks_check_layer_after_warmup_and_cache_reuse(mesh_device, device_params, width):
    """Each warm-up and trace consumes a sequence number even for an empty packed lane."""
    layers = range(26, 52)
    chunks = [(12, 2560, 2561)] if width == 1 else [(12, 0, 2560), (12, 2560, 2561), (9, 0, 227)]
    ring_name = f"/tt_lcq_tagged_{os.getpid()}"
    _unlink(ring_name)
    ring = LayerCompletionQueue.create(ring_name, len(layers))
    d2h = _d2h_service(mesh_device, record_bytes=20)
    service = ttnn.LayerAckService(
        d2h, ring_name, first_record=layers.start, record_count=len(layers), open_chunks=width
    )
    records = [_record(mesh_device, *c) for c in chunks + [(INVALID_SLOT, 0, 0)] * (width - len(chunks))]
    send = ttnn.experimental.deepseek_prefill.outbound_socket_service_sync

    def forward():
        for layer in layers:
            for record in records:
                send(d2h, metadata=record, ack_layer=layer)

    trace = None
    try:
        forward()
        for _ in range(width * len(layers)):
            d2h.read_metadata()
        service.start(first_sequence=width * len(layers))
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        forward()
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
        expected = [(*c, layer, layer + 1) for layer in layers for c in chunks]
        for _ in range(2):
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            assert [m[:5] for m in _pop(ring, len(expected))] == expected
        # Reusing a writer with a fresh claim cannot retire the following layer.
        for layer in (26, 26, 27, 28):
            send(d2h, metadata=records[0], ack_layer=layer)
        assert _pop(ring, 1)[0][3:5] == (26, 27)
        ttnn.synchronize_device(mesh_device)
        with pytest.raises(RuntimeError, match="invalid D2H layer"):  # allow-pytest.raises: host-side error
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                service.check()
                time.sleep(0.005)
        assert ring.try_pop() is None
    finally:
        if trace is not None:
            ttnn.release_trace(mesh_device, trace)
        service.stop()
        ring.shutdown()


def test_empty_position_records_are_skipped(mesh_device):
    """Packed chunks interleave a layer at a time, with an empty position's record (slot INVALID_SLOT) on every
    layer: those records never reach the ring and do not shift the layer labels."""
    ring_name = f"/tt_lcq_ack_empty_{os.getpid()}"
    _unlink(ring_name)
    ring = LayerCompletionQueue.create(ring_name, RECORD_COUNT)
    d2h = _d2h_service(mesh_device)
    service = ttnn.LayerAckService(
        d2h, ring_name, first_record=FIRST_RECORD, record_count=RECORD_COUNT, layer_ids=LAYER_IDS, open_chunks=3
    )
    service.start()
    try:
        chunks = [(0, 0, 128), (1, 0, 64)]
        records = [_record(mesh_device, *c) for c in chunks] + [_record(mesh_device, INVALID_SLOT, 0, 0)]
        ttnn.synchronize_device(mesh_device)
        for _ in range(RECORD_COUNT):
            for rec in records:
                _fire(d2h, rec, 1)
        msgs = _pop(ring, len(chunks) * RECORD_COUNT)
        for j in range(RECORD_COUNT):
            for i, chunk in enumerate(chunks):
                slot_id, pos_start, pos_end, layer_start, layer_end, _ = msgs[j * len(chunks) + i]
                assert (slot_id, pos_start, pos_end) == chunk
                assert (layer_start, layer_end) == (LAYER_IDS[j], LAYER_IDS[j] + 1)
        ttnn.synchronize_device(mesh_device)
        time.sleep(0.2)
        assert ring.try_pop() is None
        service.check()
    finally:
        service.stop()
        ring.shutdown()


def test_a_lost_record_is_reported_and_the_fifo_keeps_draining(mesh_device):
    """Chunk A sends two of its three records (one 'lost'); chunk B then starts while A is short,
    which the service reports through check() and stop() while still draining the D2H FIFO."""
    ring_name = f"/tt_lcq_ack_desync_{os.getpid()}"
    _unlink(ring_name)
    ring = LayerCompletionQueue.create(ring_name, RECORD_COUNT)
    d2h = _d2h_service(mesh_device)
    service = ttnn.LayerAckService(
        d2h, ring_name, first_record=FIRST_RECORD, record_count=RECORD_COUNT, layer_ids=LAYER_IDS
    )
    service.start()
    try:
        chunk_a = _record(mesh_device, 0, 0, 128)
        chunk_b = _record(mesh_device, 1, 128, 256)
        ttnn.synchronize_device(mesh_device)
        _fire(d2h, chunk_a, RECORD_COUNT - 1)
        _fire(d2h, chunk_b, RECORD_COUNT)
        _fire(d2h, chunk_b, RECORD_COUNT)  # more records after the desync: must be drained, never emitted
        ttnn.synchronize_device(mesh_device)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and any(s.has_data() for s in d2h.get_sockets()):
            time.sleep(0.01)
        assert not any(s.has_data() for s in d2h.get_sockets()), "the service stopped draining the D2H FIFO"
        with pytest.raises(RuntimeError, match="a D2H ack record was lost"):  # allow-pytest.raises: host-side error
            service.check()
        assert len(_pop(ring, RECORD_COUNT - 1)) == RECORD_COUNT - 1  # chunk A's records went out
        assert ring.try_pop() is None  # nothing after the desync
    finally:
        service.stop()  # the error was already taken by check(), so this does not raise
        ring.shutdown()
