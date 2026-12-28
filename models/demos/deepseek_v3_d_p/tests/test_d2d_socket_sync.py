# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Op test for ``ttnn.experimental.deepseek_prefill.outbound_socket_service_sync`` (the D2D sender op).

Splits the 8x4 Galaxy into a 4x4 sender stage (rows 0-3) and a 4x4 receiver stage (rows
4-7) and streams one sharded activation chunk between them over tt-fabric: per-chip shard
[640 tokens, 1792 hidden] uint32 ROW_MAJOR DRAM ([2560, 7168] total). ``create_pair`` runs
in OWN mode; ``outbound_socket_service_sync`` pushes it (non-blocking, 2x2 worker grid) and the native
``inbound_socket_service_sync`` (D2DStreamServiceReceiver overload) drains it. Asserts each receiver
shard equals its wired sender shard (coord (r,c)->(r,c)) bit-exact, plus metadata; a 2nd
iteration checks the program cache (input address is a per-dispatch BufferBinding).

uint32 is a V0 wire-format stand-in for the real bf16 activation.
"""

import gc
import os

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    model_fabric_payload,
    torus_xy_device_params,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases import TWO_STAGE_MODELS, get_case

_TOKENS_PER_ROW = 640  # tokens of the chunk carried per mesh row (the realistic knob)
_HIDDEN = 7168  # DeepSeek-V3 / Kimi-K2 hidden size, sharded across the mesh columns
# 2x2 producer/consumer worker grid -> the 640 backing pages split 160/core (multi-worker path).
_WORKER_CORES = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))
# Socket FIFO must hold >= one per-shard page. Per-shard page = (7168/4 cols) * 4 B = 7168 B.
_FIFO_SIZE_BYTES = 16384


def _shard_mapper(mesh):
    # SP x TP layout: shard tokens (tensor dim 2) across mesh rows and hidden (dim 3)
    # across mesh columns. create_pair wires shard (r,c) -> (r,c).
    return ttnn.create_mesh_mapper(
        mesh, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(2), ttnn.PlacementShard(3)])
    )


def _replicate_mapper(mesh):
    # The tiny metadata blob is replicated to every chip.
    return ttnn.create_mesh_mapper(
        mesh, ttnn.MeshMapperConfig(placements=[ttnn.PlacementReplicate(), ttnn.PlacementReplicate()])
    )


def _to_device(torch_u32, mesh, mapper):
    return ttnn.from_torch(
        torch_u32,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )


@pytest.mark.parametrize("metadata_words", [None, [7, 128, 256, 1]], ids=["no_metadata", "metadata"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
        # 4-chip QuietBox variant: 2 rows -> 1 sender row + 1 receiver row, 2 cols. Per-shard
        # page = (7168/2)*4 = 14336 B (< the 16384 B FIFO), so the same op path runs on a
        # small multi-card box (no 32-chip Galaxy needed).
        pytest.param(
            (2, 2),
            fabric2d_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 2), topology="mesh-2x2"),
            id="fabric2d-2x2",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_d2d_socket_sync(mesh_device, metadata_words):
    if not is_blackhole():
        pytest.skip("D2DStreamService needs Blackhole (or UBB Galaxy) service cores")
    rows_total, cols = mesh_device.shape[0], mesh_device.shape[1]
    if rows_total < 2 or rows_total % 2 != 0:
        pytest.skip(f"need an even row count to split into sender/receiver halves, got {mesh_device.shape}")
    if _HIDDEN % cols != 0:
        pytest.skip(f"hidden {_HIDDEN} must shard evenly across {cols} columns")

    # Top half = sender stage, bottom half = receiver stage. create_pair requires equal
    # shapes and wires chip (r,c) on the sender 1:1 to chip (r,c) on the receiver.
    half = rows_total // 2
    sender_mesh = mesh_device.create_submesh(ttnn.MeshShape(half, cols), offset=ttnn.MeshCoordinate(0, 0))
    receiver_mesh = mesh_device.create_submesh(ttnn.MeshShape(half, cols), offset=ttnn.MeshCoordinate(half, 0))

    sender_mesh.enable_program_cache()
    receiver_mesh.enable_program_cache()

    g_tokens = half * _TOKENS_PER_ROW  # full per-stage chunk length (e.g. 4 * 640 = 2560)
    global_spec = ttnn.TensorSpec(
        shape=ttnn.Shape([1, 1, g_tokens, _HIDDEN]),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )

    metadata_size_bytes = 0 if metadata_words is None else len(metadata_words) * 4

    sender, receiver = ttnn.D2DStreamService.create_pair(
        sender_mesh=sender_mesh,
        receiver_mesh=receiver_mesh,
        global_spec=global_spec,
        mapper=_shard_mapper(sender_mesh),
        fifo_size_bytes=_FIFO_SIZE_BYTES,
        sender_worker_cores=_WORKER_CORES,
        receiver_worker_cores=_WORKER_CORES,
        socket_buffer_type=ttnn.BufferType.L1,
        metadata_size_bytes=metadata_size_bytes,
        share_fabric_links=False,  # OWN mode: forward without host wait/release_fabric_links
    )

    numel = g_tokens * _HIDDEN
    cache_after_first = None

    try:
        for it in range(2):
            torch_in = (torch.arange(numel, dtype=torch.int32) + it * 100_000).reshape(1, 1, g_tokens, _HIDDEN)
            tt_in = _to_device(torch_in, sender_mesh, _shard_mapper(sender_mesh))

            md_tensor = None
            if metadata_words is not None:
                md_torch = torch.tensor(metadata_words, dtype=torch.int32).reshape(1, 1, 1, -1)
                md_tensor = _to_device(md_torch, sender_mesh, _replicate_mapper(sender_mesh))

            # non-blocking push of the sharded activation
            ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(sender, tt_in, metadata=md_tensor)

            # drain on the receiver
            drained = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(
                receiver, metadata_size_bytes=metadata_size_bytes
            )
            recv = drained[0]
            recv_md = drained[1] if metadata_words is not None else None

            # compare
            in_shards = ttnn.get_device_tensors(tt_in)
            out_shards = ttnn.get_device_tensors(recv)
            assert len(in_shards) == len(out_shards), f"shard count {len(in_shards)} != {len(out_shards)}"
            for k, (a, b) in enumerate(zip(in_shards, out_shards)):
                ta = ttnn.to_torch(a).to(torch.int32)
                tb = ttnn.to_torch(b).to(torch.int32)
                assert torch.equal(ta, tb), f"iter {it}: shard {k} round-trip mismatch"

            if metadata_words is not None:
                for dev_md in ttnn.get_device_tensors(recv_md):
                    got_md = ttnn.to_torch(dev_md).flatten().to(torch.int64).tolist()
                    assert got_md == metadata_words, f"iter {it}: metadata mismatch {got_md} != {metadata_words}"

            ttnn.deallocate(tt_in)
            if md_tensor is not None:
                ttnn.deallocate(md_tensor)

            # Program cache: built once on iter 0, reused on iter 1 (input addr is a BufferBinding)
            n_cached = getattr(sender_mesh, "num_program_cache_entries", lambda: None)()
            print(f"[d2d cache] iter {it}: sender program-cache entries = {n_cached}")
            if it == 0:
                cache_after_first = n_cached
            elif n_cached is not None:
                assert (
                    n_cached == cache_after_first
                ), "outbound_socket_service_sync should hit the program cache on iter 2 (no rebuild)"
    finally:
        del receiver
        del sender


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
        pytest.param(
            (2, 2),
            fabric2d_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 2), topology="mesh-2x2"),
            id="fabric2d-2x2",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("warm", [False, True], ids=["cold_cache", "warm_cache"])
def test_d2d_socket_sync_rejects_an_aliased_backing(mesh_device, warm, expect_error):
    """The op binds each base address to the tensor slot that held it when the program was built, so a call that
    passes the sender's own backing as its input would cache a program that patches the backing from the input.
    Rejected on a miss (cold) and on a hit after a valid call (warm)."""
    if not is_blackhole():
        pytest.skip("D2DStreamService needs Blackhole (or UBB Galaxy) service cores")
    rows_total, cols = mesh_device.shape[0], mesh_device.shape[1]
    half = rows_total // 2
    sender_mesh = mesh_device.create_submesh(ttnn.MeshShape(half, cols), offset=ttnn.MeshCoordinate(0, 0))
    receiver_mesh = mesh_device.create_submesh(ttnn.MeshShape(half, cols), offset=ttnn.MeshCoordinate(half, 0))
    sender_mesh.enable_program_cache()
    receiver_mesh.enable_program_cache()
    global_spec = ttnn.TensorSpec(
        shape=ttnn.Shape([1, 1, half * _TOKENS_PER_ROW, _HIDDEN]),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )
    sender, receiver = ttnn.D2DStreamService.create_pair(
        sender_mesh=sender_mesh,
        receiver_mesh=receiver_mesh,
        global_spec=global_spec,
        mapper=_shard_mapper(sender_mesh),
        fifo_size_bytes=_FIFO_SIZE_BYTES,
        sender_worker_cores=_WORKER_CORES,
        receiver_worker_cores=_WORKER_CORES,
        socket_buffer_type=ttnn.BufferType.L1,
        metadata_size_bytes=4,
        share_fabric_links=False,
    )
    backing = sender.get_backing_tensor()
    record = _to_device(
        torch.tensor([7], dtype=torch.int32).reshape(1, 1, 1, -1), sender_mesh, _replicate_mapper(sender_mesh)
    )
    try:
        if warm:  # a valid call first, so the aliased one is a cache hit
            torch_in = torch.arange(half * _TOKENS_PER_ROW * _HIDDEN, dtype=torch.int32).reshape(1, 1, -1, _HIDDEN)
            tt_in = _to_device(torch_in, sender_mesh, _shard_mapper(sender_mesh))
            ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(sender, tt_in, metadata=record)
            ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(receiver, metadata_size_bytes=4)
            ttnn.synchronize_device(sender_mesh)
            ttnn.synchronize_device(receiver_mesh)
            ttnn.deallocate(tt_in)
        entries = sender_mesh.num_program_cache_entries()
        with expect_error(RuntimeError, "more than one tensor slot"):
            ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(sender, backing, metadata=record)
        # Nothing was built for the rejected call. Warm, it has the valid call's specs and attributes, so it maps to
        # that call's entry and the cache-hit validator rejects it.
        assert sender_mesh.num_program_cache_entries() == entries
        assert not warm or entries > 0
    finally:
        ttnn.deallocate(record)
        del backing
        del receiver
        del sender
        # Expected exceptions can retain the sender through a traceback until after mesh teardown.
        gc.collect()


def _bf16_tile_to_device(torch_bf16, mesh, mapper):
    return ttnn.from_torch(
        torch_bf16,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )


def _assert_shards_equal(sent, received, what):
    in_shards = ttnn.get_device_tensors(sent)
    out_shards = ttnn.get_device_tensors(received)
    assert len(in_shards) == len(out_shards), f"{what}: shard count {len(in_shards)} != {len(out_shards)}"
    for k, (a, b) in enumerate(zip(in_shards, out_shards)):
        assert (a.dtype, a.layout, a.shape) == (
            b.dtype,
            b.layout,
            b.shape,
        ), f"{what}: shard {k} spec {(b.dtype, b.layout, b.shape)} != sent {(a.dtype, a.layout, a.shape)}"
        assert torch.equal(ttnn.to_torch(a), ttnn.to_torch(b)), f"{what}: shard {k} round-trip mismatch"


@pytest.mark.parametrize("metadata_words", [None, [7, 128, 256, 1]], ids=["no_metadata", "metadata"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (2, 2),
            fabric2d_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 2), topology="mesh-2x2"),
            id="fabric2d-2x2",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_d2d_socket_sync_multi_tensor(mesh_device, metadata_words):
    """Three tensors on one socket: the sharded uint32 activation, a sharded bf16 TILE
    tensor, and replicated uint32 ROW_MAJOR token ids with an odd page count. Each drains
    into its own output bit-exact, metadata last, and iteration 2 hits the program cache
    on both sides."""
    if not is_blackhole():
        pytest.skip("D2DStreamService needs Blackhole (or UBB Galaxy) service cores")
    rows_total, cols = mesh_device.shape[0], mesh_device.shape[1]
    if rows_total < 2 or rows_total % 2 != 0:
        pytest.skip(f"need an even row count to split into sender/receiver halves, got {mesh_device.shape}")

    half = rows_total // 2
    sender_mesh = mesh_device.create_submesh(ttnn.MeshShape(half, cols), offset=ttnn.MeshCoordinate(0, 0))
    receiver_mesh = mesh_device.create_submesh(ttnn.MeshShape(half, cols), offset=ttnn.MeshCoordinate(half, 0))
    sender_mesh.enable_program_cache()
    receiver_mesh.enable_program_cache()

    g_tokens = half * _TOKENS_PER_ROW
    act_shape = [1, 1, g_tokens, _HIDDEN]
    tile_shape = [1, 1, half * 64, cols * 96]
    ids_shape = [1, 1, 3, 32]

    def spec(shape, dtype, layout):
        return ttnn.TensorSpec(shape=ttnn.Shape(shape), dtype=dtype, layout=layout, buffer_type=ttnn.BufferType.DRAM)

    metadata_size_bytes = 0 if metadata_words is None else len(metadata_words) * 4
    sender, receiver = ttnn.D2DStreamService.create_pair(
        sender_mesh=sender_mesh,
        receiver_mesh=receiver_mesh,
        global_spec=spec(act_shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
        mapper=_shard_mapper(sender_mesh),
        fifo_size_bytes=_FIFO_SIZE_BYTES,
        sender_worker_cores=_WORKER_CORES,
        receiver_worker_cores=_WORKER_CORES,
        socket_buffer_type=ttnn.BufferType.L1,
        metadata_size_bytes=metadata_size_bytes,
        share_fabric_links=False,
        extra_tensors=[
            (spec(tile_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT), _shard_mapper(sender_mesh)),
            (spec(ids_shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), _replicate_mapper(sender_mesh)),
        ],
    )
    assert len(sender.get_backing_tensors()) == 3
    assert len(receiver.get_backing_tensors()) == 3

    cache_after_first = None
    # Inputs stay alive until the end so iteration 2 allocates at new addresses and
    # the program-cache hit has to patch every segment's input binding.
    kept_inputs = []
    try:
        for it in range(2):
            torch.manual_seed(it)
            torch_act = (torch.arange(g_tokens * _HIDDEN, dtype=torch.int32) + it * 100_000).reshape(act_shape)
            torch_tile = torch.randn(tile_shape, dtype=torch.bfloat16)
            torch_ids = torch.randint(0, 2**31 - 1, ids_shape, dtype=torch.int32)
            tt_act = _to_device(torch_act, sender_mesh, _shard_mapper(sender_mesh))
            tt_tile = _bf16_tile_to_device(torch_tile, sender_mesh, _shard_mapper(sender_mesh))
            tt_ids = _to_device(torch_ids, sender_mesh, _replicate_mapper(sender_mesh))

            md_tensor = None
            if metadata_words is not None:
                md_torch = torch.tensor(metadata_words, dtype=torch.int32).reshape(1, 1, 1, -1)
                md_tensor = _to_device(md_torch, sender_mesh, _replicate_mapper(sender_mesh))

            backings = ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(
                sender, [tt_act, tt_tile, tt_ids], metadata=md_tensor
            )
            assert len(backings) == 3

            drained = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(
                receiver, metadata_size_bytes=metadata_size_bytes
            )
            assert len(drained) == (4 if metadata_words is not None else 3)
            assert drained[1].dtype == ttnn.bfloat16 and drained[1].layout == ttnn.TILE_LAYOUT
            assert drained[2].dtype == ttnn.uint32

            _assert_shards_equal(tt_act, drained[0], f"iter {it} activation")
            _assert_shards_equal(tt_tile, drained[1], f"iter {it} bf16 tile")
            _assert_shards_equal(tt_ids, drained[2], f"iter {it} ids")
            for dev_ids in ttnn.get_device_tensors(drained[2]):
                assert torch.equal(ttnn.to_torch(dev_ids).to(torch.int32), torch_ids), f"iter {it}: ids mismatch"
            if metadata_words is not None:
                for dev_md in ttnn.get_device_tensors(drained[3]):
                    got_md = ttnn.to_torch(dev_md).flatten().to(torch.int64).tolist()
                    assert got_md == metadata_words, f"iter {it}: metadata mismatch {got_md} != {metadata_words}"

            kept_inputs += [t for t in (tt_act, tt_tile, tt_ids, md_tensor) if t is not None]

            n_cached = (sender_mesh.num_program_cache_entries(), receiver_mesh.num_program_cache_entries())
            if it == 0:
                cache_after_first = n_cached
            else:
                assert n_cached == cache_after_first, f"program cache grew on iter 2: {cache_after_first} -> {n_cached}"
    finally:
        for t in kept_inputs:
            ttnn.deallocate(t)
        del receiver
        del sender


# 7168 is the model width; at 128 a per-shard page is 128 B, so the primary packs 4 pages per
# packet and the last group splits so the fused increment rides alone.
@pytest.mark.parametrize("hidden", [_HIDDEN, 128], ids=["model_pages", "packed_pages"])
@pytest.mark.parametrize("extras", [False, True], ids=["one_tensor", "extra_tensors"])
@pytest.mark.parametrize("relay", [False, True], ids=["direct", "relay"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            fabric2d_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="fabric2d-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_d2d_socket_sync_shared_links(mesh_device, relay, extras, hidden):
    """Share mode (as in the prefill runner): 3 transfers, checked bit for bit.
    With relay=True only the row-3 chips send across, like cable chips on a pod.
    With extras=True a sharded bf16 TILE tensor and replicated uint32 ids (odd page
    count) ride along, so the relays split pages of different sizes across lanes.
    """
    if not is_blackhole():
        pytest.skip("D2DStreamService needs Blackhole (or UBB Galaxy) service cores")
    rows_total, cols = mesh_device.shape[0], mesh_device.shape[1]
    half = rows_total // 2
    sender_mesh = mesh_device.create_submesh(ttnn.MeshShape(half, cols), offset=ttnn.MeshCoordinate(0, 0))
    receiver_mesh = mesh_device.create_submesh(ttnn.MeshShape(half, cols), offset=ttnn.MeshCoordinate(half, 0))

    g_tokens = half * _TOKENS_PER_ROW
    global_spec = ttnn.TensorSpec(
        shape=ttnn.Shape([1, 1, g_tokens, hidden]),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )
    metadata_words = [7, 128, 256, 1]
    metadata_size_bytes = len(metadata_words) * 4
    tile_shape = [1, 1, half * 64, cols * 96]
    ids_shape = [1, 1, 3, 32]

    def spec(shape, dtype, layout):
        return ttnn.TensorSpec(shape=ttnn.Shape(shape), dtype=dtype, layout=layout, buffer_type=ttnn.BufferType.DRAM)

    extra_tensors = []
    if extras:
        extra_tensors = [
            (spec(tile_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT), _shard_mapper(sender_mesh)),
            (spec(ids_shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), _replicate_mapper(sender_mesh)),
        ]

    sender, receiver = ttnn.D2DStreamService.create_pair(
        sender_mesh=sender_mesh,
        receiver_mesh=receiver_mesh,
        global_spec=global_spec,
        mapper=_shard_mapper(sender_mesh),
        fifo_size_bytes=_FIFO_SIZE_BYTES,
        sender_worker_cores=_WORKER_CORES,
        receiver_worker_cores=_WORKER_CORES,
        socket_buffer_type=ttnn.BufferType.L1,
        metadata_size_bytes=metadata_size_bytes,
        share_fabric_links=True,
        relay=relay,
        extra_tensors=extra_tensors,
    )

    numel = g_tokens * hidden
    try:
        # 3 transfers: the relay slots and credits must be reused correctly after the first.
        for it in range(3):
            torch_in = (torch.arange(numel, dtype=torch.int32) + it * 100_000).reshape(1, 1, g_tokens, hidden)
            tt_in = _to_device(torch_in, sender_mesh, _shard_mapper(sender_mesh))
            md_torch = torch.tensor(metadata_words, dtype=torch.int32).reshape(1, 1, 1, -1) + it
            md_tensor = _to_device(md_torch, sender_mesh, _replicate_mapper(sender_mesh))
            sent = [tt_in]
            if extras:
                torch.manual_seed(it)
                torch_tile = torch.randn(tile_shape, dtype=torch.bfloat16)
                torch_ids = torch.randint(0, 2**31 - 1, ids_shape, dtype=torch.int32)
                sent += [
                    _bf16_tile_to_device(torch_tile, sender_mesh, _shard_mapper(sender_mesh)),
                    _to_device(torch_ids, sender_mesh, _replicate_mapper(sender_mesh)),
                ]

            # Same order as prefill_runner.py: push, then grant the links on both sides.
            ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(
                sender, sent if extras else tt_in, metadata=md_tensor
            )
            sender.release_fabric_links()
            receiver.release_fabric_links()
            drained = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(
                receiver, metadata_size_bytes=metadata_size_bytes
            )
            recv, recv_md = drained[0], drained[-1]
            sender.wait_for_fabric_links()
            receiver.wait_for_fabric_links()

            in_shards = ttnn.get_device_tensors(tt_in)
            out_shards = ttnn.get_device_tensors(recv)
            assert len(in_shards) == len(out_shards)
            for k, (a, b) in enumerate(zip(in_shards, out_shards)):
                ta = ttnn.to_torch(a).to(torch.int32)
                tb = ttnn.to_torch(b).to(torch.int32)
                assert torch.equal(ta, tb), f"relay={relay} iter {it}: shard {k} mismatch"
            for dev_md in ttnn.get_device_tensors(recv_md):
                got_md = ttnn.to_torch(dev_md).flatten().to(torch.int64).tolist()
                want = [w + it for w in metadata_words]
                assert got_md == want, f"relay={relay} iter {it}: metadata {got_md} != {want}"
            if extras:
                assert len(drained) == 4
                _assert_shards_equal(sent[1], drained[1], f"relay={relay} iter {it} bf16 tile")
                _assert_shards_equal(sent[2], drained[2], f"relay={relay} iter {it} ids")
            print(
                f"[d2d shared-links] relay={relay} extras={extras} hidden={hidden} iter {it}: {len(out_shards)} shards bit-exact"
            )

            for t in sent:
                ttnn.deallocate(t)
            ttnn.deallocate(md_tensor)
    finally:
        del receiver
        del sender


@pytest.mark.parametrize(
    "mesh_device, device_params, relay, shared, planes, chunks, pages",
    [
        pytest.param(
            (8, 4),
            fabric2d_device_params() if shared else torus_xy_device_params(),
            relay,
            shared,
            planes,
            chunks,
            pages,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id=f"{mode}-{planes}planes-{chunks}chunks-{pages}pages",
        )
        for mode, relay, shared in (("direct", False, False), ("shared", False, True), ("relay", True, True))
        for planes, chunks, pages in ([(1, 3, 3), (5, 4, 3)] if not shared else [(1, 3, 1), (2, 4, 1), (5, 4, 3)])
    ],
    indirect=["mesh_device", "device_params"],
)
def test_d2d_packed_plane_prefix(mesh_device, device_params, relay, shared, planes, chunks, pages):
    """Change the live count on the same socket. Each chip's planes retain their full stride."""
    from models.demos.common.prefill.runners.runner_utils import activation_global_spec

    src, dst = (mesh_device.create_submesh(ttnn.MeshShape(4, 4), offset=ttnn.MeshCoordinate(row, 0)) for row in (0, 4))
    # Odd plane counts split a plane across lanes. One page per chunk with a
    # single live chunk can leave the second lane empty. Even planes split exactly.
    rows = 4 * chunks * ttnn.TILE_SIZE
    width = 4 * pages * ttnn.TILE_SIZE
    # A single-plane model may also carry e.g. packed indexer indices.
    shape = (1, 1, chunks * 4, 32)
    extras = []
    if planes == 1:
        spec = ttnn.TensorSpec(
            shape=ttnn.Shape(shape), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, buffer_type=ttnn.BufferType.DRAM
        )
        extras = [(spec, _shard_mapper(src))]
    sender, receiver = ttnn.D2DStreamService.create_pair(
        sender_mesh=src,
        receiver_mesh=dst,
        global_spec=activation_global_spec(rows, width, planes),
        mapper=_shard_mapper(src),
        fifo_size_bytes=256,
        sender_worker_cores=_WORKER_CORES,
        receiver_worker_cores=_WORKER_CORES,
        metadata_size_bytes=4,
        share_fabric_links=shared,
        relay=relay,
        packed_chunks=chunks,
        extra_tensors=extras,
    )
    try:
        # Initialize all planes, then check that each transfer updates just the active rows.
        # Control records outside 1..chunks transfer the full buffer.
        for step, live in enumerate([chunks, 1, chunks - 1, 1, 0, chunks + 1, -1, chunks]):
            host = torch.randn((1, planes, rows, width), dtype=torch.bfloat16)
            data = _bf16_tile_to_device(host, src, _shard_mapper(src))
            md = _to_device(torch.tensor([[[[live]]]], dtype=torch.int32), src, _replicate_mapper(src))
            if extras:
                aux = _to_device(torch.randint(0, 2**31 - 1, shape, dtype=torch.int32), src, _shard_mapper(src))
            ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(
                sender, [data, aux] if extras else data, metadata=md
            )
            if shared:
                sender.release_fabric_links()
                receiver.release_fabric_links()
            result, *extra_results, received = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(
                receiver, metadata_size_bytes=4
            )
            if shared:
                sender.wait_for_fabric_links()
                receiver.wait_for_fabric_links()
            assert ttnn.to_torch(ttnn.get_device_tensors(received)[0]).view(torch.int32).item() == live
            assert len(extra_results) == len(extras)
            if extras:
                _assert_shards_equal(aux, extra_results[0], f"auxiliary segment, step {step}")
            count = live if 1 <= live <= chunks else chunks
            source = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(data)]
            if step == 0:
                expected = source
            for ref, actual, sent in zip(expected, ttnn.get_device_tensors(result), source, strict=True):
                ref[:, :, : count * ttnn.TILE_SIZE] = sent[:, :, : count * ttnn.TILE_SIZE]
                assert torch.equal(ttnn.to_torch(actual), ref)
    finally:
        del receiver
        del sender


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
        )
    ],
    indirect=["mesh_device", "device_params"],
)
def test_d2d_packed_metadata(mesh_device, device_params, expect_error):
    """Reject stale counts and conflicting gate fields before enqueuing a transfer."""
    from models.demos.common.prefill.runners.runner_utils import activation_global_spec

    src, dst = (mesh_device.create_submesh(ttnn.MeshShape(4, 4), offset=ttnn.MeshCoordinate(row, 0)) for row in (0, 4))
    rows, width = 512, 128  # Four single-tile chunks per chip.

    def create_pair(stage_gate=None, metadata_size_bytes=12):
        return ttnn.D2DStreamService.create_pair(
            sender_mesh=src,
            receiver_mesh=dst,
            global_spec=activation_global_spec(rows, width),
            mapper=_shard_mapper(src),
            fifo_size_bytes=256,
            sender_worker_cores=_WORKER_CORES,
            receiver_worker_cores=_WORKER_CORES,
            metadata_size_bytes=metadata_size_bytes,
            share_fabric_links=False,
            stage_gate=stage_gate,
            packed_chunks=4,
        )

    with expect_error(RuntimeError, "Packed D2D requires whole metadata words"):
        create_pair(metadata_size_bytes=5)
    for offsets in ((0, 4), (4, 0)):
        with expect_error(RuntimeError, "reserve metadata word 0"):
            create_pair(ttnn.D2DStageGateConfig(1, *offsets))

    sender, receiver = create_pair(ttnn.D2DStageGateConfig(1, 4, 8))
    send = ttnn.experimental.deepseek_prefill.outbound_socket_service_sync
    try:
        for live in (1, 4):
            host = torch.full((1, 1, rows, width), live, dtype=torch.bfloat16)
            data = _bf16_tile_to_device(host, src, _shard_mapper(src))
            if live == 4:
                # The previous count is still 1 in sender L1. Neither rejected call may advance the socket.
                with expect_error(RuntimeError, "packed D2D requires the full metadata record"):
                    send(sender, data)
                short = _to_device(torch.tensor([[[[live]]]], dtype=torch.int32), src, _replicate_mapper(src))
                with expect_error(RuntimeError, "packed D2D requires the full metadata record"):
                    send(sender, [data], metadata=short)
            # Slot -1 bypasses the gate. The count and gate fields occupy distinct words.
            record = torch.tensor([[[[live, -1, 0]]]], dtype=torch.int32)
            md = _to_device(record, src, _replicate_mapper(src))
            send(sender, data, metadata=md)
            result, received = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(
                receiver, metadata_size_bytes=12
            )
            assert torch.equal(ttnn.to_torch(ttnn.get_device_tensors(received)[0]).view(torch.int32), record)
            if live == 4:
                _assert_shards_equal(data, result, "full payload after rejected sends")
    finally:
        del receiver
        del sender
        gc.collect()


@pytest.mark.skipif(
    os.getenv("PREFILL_MODEL") not in TWO_STAGE_MODELS or not os.getenv("PREFILL_MANIFEST"),
    reason="Launch both 4x4 ranks with run_4x4_stage_tests.sh --both and a registered stage manifest",
)
def test_d2d_stage_handoff():
    """Check the actual rank binding, pipeline endpoints and transfer credits under the selected manifest."""
    from models.demos.common.prefill.packed_activations import live_chunks
    from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk, forward_metadata_words
    from models.demos.common.prefill.runners import prefill_runner as runner
    from models.demos.common.prefill.runners.runner_utils import open_mesh_device
    from models.demos.common.prefill.runners.stage_layout import StageLayout

    spec = get_case(runner.ADAPTER.name).STAGE
    assert runner.FORWARD_CHUNKS in spec.widths
    assert runner.NUM_LAYERS == sum(spec.layers)
    hidden = runner.MODEL_CFG.EMB_SIZE
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    assert int(ttnn.distributed_context_get_size()) == 2
    rank = int(ttnn.distributed_context_get_rank())
    width = runner.FORWARD_CHUNKS
    rows = 2560 * width
    assert runner.MAX_SEQ_LEN == 1064960
    assert runner.ADAPTER.fabric_payload_size() == spec.payload and runner._L1_SMALL_SIZE == spec.small_l1
    assert runner._FABRIC_PAYLOAD_SIZE == model_fabric_payload(spec.name)
    mesh = open_mesh_device((4, 4), runner._FABRIC_PAYLOAD_SIZE, runner._L1_SMALL_SIZE)
    try:
        planes = runner.ADAPTER.pipeline_activation_planes(spec.layers[0])
        assert planes == spec.planes
        incoming, outgoing = runner.build_d2d_pipeline_endpoints(
            mesh, StageLayout.single_host(2), rank, rows, hidden, planes, planes
        )
        inbound = runner.D2DBoundary(incoming)
        outbound = runner.D2DBoundary(outgoing)
        # Reuse credits and staging buffers with different metadata and bytes on every transfer.
        slot = min(spec.slots - 1, 15)
        batches = (
            [PrefillChunk(slot, 0, 2560) for slot in (1, 2, 3, 4)],
            [PrefillChunk(slot, 672, 3232), PrefillChunk(slot, 3232, 3297), PrefillChunk(0, 0, 123), EMPTY_CHUNK],
            [PrefillChunk(0, 1048575, 1048576), EMPTY_CHUNK, EMPTY_CHUNK, EMPTY_CHUNK],
        )
        gen = torch.Generator().manual_seed(317)
        for index, batch in enumerate(batches):
            meta = runner._meta_from_words(forward_metadata_words(batch[:width], width))
            sent = torch.randint(-127, 128, (1, planes, rows, hidden), dtype=torch.int8, generator=gen).bfloat16()
            ttnn.distributed_context_barrier()
            runner._lease_grant_receive(inbound)
            if rank == 0:
                x = ttnn.from_torch(
                    sent,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    dtype=ttnn.bfloat16,
                )
                runner._d2d_send(outgoing, x, rank, meta)
                outgoing.release_fabric_links()
            else:
                activation, extras, received = runner._d2d_recv(incoming, runner.SocketBuffers(None))
            runner._lease_reclaim(inbound, outbound)
            ttnn.synchronize_device(mesh)
            valid = True
            if rank == 1:
                result = ttnn.to_torch(
                    activation, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
                )
                # As in test_d2d_packed_plane_prefix, a shorter pack leaves
                # the previous tail of each SP shard and plane untouched.
                live = live_chunks(meta["chunks"])
                if live == width:
                    expected = sent
                else:
                    expected.view(planes, 4, width, -1)[:, :, :live] = sent.view(planes, 4, width, -1)[:, :, :live]
                valid = not extras and received == meta and torch.equal(result, expected)
            # Both ranks must leave the loop on a failed comparison before another receive is granted.
            assert all(ttnn.distributed_context_allgather_int(int(valid))), f"Transfer {index} mismatch"
            if rank == 1:
                print(f"{spec.name} D2D {live} live of {width} chunks exact transfer={index}")
    finally:
        ttnn.distributed_context_barrier()
        # Each D2D service enqueues its shutdown while the mesh queues are live.
        inbound = outbound = incoming = outgoing = None
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
