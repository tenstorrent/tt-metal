# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device tests for ttnn.experimental.deepseek_prefill.read_padded_kv_cache, the read mirror of update_padded_kv_cache.

A chunk's TP-deduped write (``update_padded_kv_cache(cluster_axis=0, tp_axis=1)``) stores ``chunk / (sp * tp)`` rows
per chip at a per-chip offset. ``read_padded_kv_cache`` returns those rows for a layer range, and writing them into
a second cache with ``update_padded_kv_cache`` in complete-mesh mode (``cluster_axis=None``, one layer at a time by
``input_row_offset`` / ``input_rows``) at the same slot / start / end must reproduce the first cache bit for bit over
the read layers. This is how a pipeline stage forwards a chunk's stored KV rows to a downstream copy of the cache.

- Round trip, per cache format (scaled FP8 read as its bytes, BF16 row-major): one schedule of chunks over two user
  slots covers chunk-aligned starts, a 32-row-aligned start that is not chunk-aligned (rotated per-chip offsets) and
  partial ends; reads into a fresh output and into a caller's output; and fresh metadata tensors half way, so
  program-cache hits must patch the new metadata and output addresses. The layer the read skips must stay untouched in
  the copy, and the read's output carries the cache's topology.
- Determinism: repeated eager reads and trace replays return identical rows (check_determinism).
- Rejections: each validated precondition, as one mutation of a call that passes, fails with its message.

The op's fabric path (one whole-mesh program with a chip table) is not reached here: these meshes open no fabric. Its
device time at GLM-5.4's handoff read is gated in test_deepseek_prefill_read_padded_kv_cache_perf.py.

All tests share one mesh per shape (the module-scoped mesh_device below); each frees the device memory it allocates,
which the autouse fixture below checks.
"""

import gc
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests import _reuse
from models.demos.deepseek_v3_d_p.tests.attn_res.assertions import assert_bit_identical
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_mla_kv_cache
from tt_py_test_utils_common.device_params import get_updated_device_params

NUM_USERS = 2
NUM_LAYERS = 3
FIRST_READ_LAYER, NUM_READ_LAYERS = 1, 2  # layer 0 is written but never read
# Scaled FP8 is GLM-5.4's cache and is read as its bytes (UINT8 rows); BF16 row-major is read as itself.
CACHE_FORMATS = {
    "fp8": (MlaKvCacheFormat.SCALED_FP8, ttnn.uint8),
    "bf16": (MlaKvCacheFormat.BF16_RM, ttnn.bfloat16),
}

MESHES = pytest.mark.parametrize(
    "mesh_device",
    [
        # SP 2 x TP 4: the LoudBox op leg.
        pytest.param(
            (2, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"), id="2x4"
        ),
        # SP 4 x TP 4 with SP on mesh axis 0: a Galaxy tray half (run_4x4_stage_tests.sh), the GLM-5.4 stage layout.
        pytest.param(
            (4, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"), id="4x4-sp0"
        ),
    ],
    indirect=True,
)


@pytest.fixture(scope="module")
def mesh_device(request, silicon_arch_name):
    """One mesh per shape for the whole module: pytest runs a shape's tests together and closes its mesh before the
    next shape opens. No fabric; traces are allocated dynamically (trace_region_size 0). Requesting silicon_arch_name
    parametrizes the tests by --tt-arch, as the root mesh_device does."""
    _reuse.close_all()  # a mesh DS_PREFILL_REUSE_MODEL kept open: the process holds one open mesh at a time
    request.node.pci_ids = ttnn.get_pcie_device_ids()  # the root conftest resets these chips after a timeout
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(*request.param), **get_updated_device_params({"trace_region_size": 0})
    )
    yield mesh
    for submesh in mesh.get_submeshes():
        ttnn.close_mesh_device(submesh)
    ttnn.close_mesh_device(mesh)


def _allocated_bytes_per_bank(mesh_device) -> dict:
    return {
        buffer_type: ttnn.get_memory_view(mesh_device, buffer_type).total_bytes_allocated_per_bank
        for buffer_type in (ttnn.BufferType.DRAM, ttnn.BufferType.L1)
    }


@pytest.fixture(autouse=True)
def _frees_what_it_allocates(mesh_device):
    """The mesh outlives each test, so a test must leave its DRAM and L1 as it found them. Cached programs keep their
    kernel binaries in DRAM, so both sides are counted with the program cache emptied."""
    mesh_device.clear_program_cache()
    before = _allocated_bytes_per_bank(mesh_device)
    yield
    ttnn.synchronize_device(mesh_device)
    mesh_device.clear_program_cache()
    after = _allocated_bytes_per_bank(mesh_device)
    assert after == before, f"bytes allocated per bank before {before}, after {after}: the test leaked device memory"


def _chunk(chips: int) -> int:
    """A chunk of 4 tiles per chip."""
    return 4 * ttnn.TILE_SIZE * chips


def _schedule(chunk: int) -> list:
    """(slot, start, end) chunks in execution order. Slot 1 resumes at 96, 32-aligned but not chunk-aligned, so its
    chunks' per-chip offsets rotate; ends at 96 and inside a chunk are partial."""
    return [
        (0, 0, chunk),
        (1, 0, 96),
        (0, chunk, 2 * chunk),
        (1, 96, 96 + chunk),
        (0, 2 * chunk, 2 * chunk + 3 * ttnn.TILE_SIZE + 5),
        (1, 96 + chunk, 96 + chunk + chunk // 2),
    ]


def _scalar(mesh_device, value: int, memory_config=ttnn.DRAM_MEMORY_CONFIG, **overrides) -> ttnn.Tensor:
    spec = dict(dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, shape=(1, 1, 1, 1)) | overrides
    return ttnn.from_torch(
        torch.full(spec["shape"], value, dtype=torch.int64),
        device=mesh_device,
        dtype=spec["dtype"],
        layout=spec["layout"],
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _set(dst: ttnn.Tensor, value: int) -> None:
    host = ttnn.from_torch(
        torch.tensor([value], dtype=torch.int64).reshape(tuple(dst.shape)),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(dst.device()),
    )
    ttnn.copy_host_to_device_tensor(host, dst)


def _chip_bytes(t: ttnn.Tensor) -> list[torch.Tensor]:
    """Each chip's host copy as raw bytes, in mesh order (single-device to_torch rejects FP8)."""
    mesh = t.device()
    whole = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
    return [c.contiguous().view(torch.uint8) for c in torch.chunk(whole, mesh.get_num_devices(), dim=0)]


def _cache(mesh_device, cache_format: MlaKvCacheFormat, seq_len: int, bank_aligned: bool = True) -> ttnn.Tensor:
    """A TP-deduped KVPE cache with SP on mesh axis 0 and TP on axis 1."""
    return init_mla_kv_cache(
        cache_format=cache_format,
        hf_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=list(mesh_device.shape),
        sp_axis=0,
        num_kvpe_cache_layers=NUM_LAYERS,
        num_users=NUM_USERS,
        tp_axis=1,
        bank_aligned=bank_aligned,
    ).storage


def _write_chunk(cache, meta, chunk: int, generator) -> None:
    """Random rows for every layer of the chunk `meta` names, written as the prefill writes them: rows over SP,
    replicated over TP, one copy of each row kept (tp_axis)."""
    mesh_device = cache.device()
    rows_mapper = ttnn.create_mesh_mapper(
        mesh_device, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(2), ttnn.PlacementReplicate()])
    )
    width = int(cache.shape[-1])
    for layer in range(NUM_LAYERS):
        rows = torch.randn(1, 1, chunk, width, generator=generator).to(torch.bfloat16)
        bf16 = ttnn.from_torch(
            rows, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rows_mapper
        )
        update = ttnn.typecast(bf16, cache.dtype) if cache.dtype != ttnn.bfloat16 else bf16
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache,
            update,
            meta[0],
            meta[1],
            layer_idx=layer,
            num_layers=NUM_LAYERS,
            cluster_axis=0,
            valid_global=meta[2],
            tp_axis=1,
        )
        ttnn.deallocate(bf16)
        if update is not bf16:
            ttnn.deallocate(update)


def _read(cache, slot_idx, kv_actual_global, chunk_size_global: int, **overrides) -> ttnn.Tensor:
    """The read the tests make, with any keyword argument overridden."""
    kwargs = dict(
        first_layer=FIRST_READ_LAYER,
        num_read_layers=NUM_READ_LAYERS,
        num_layers=NUM_LAYERS,
        chunk_size_global=chunk_size_global,
        cluster_axis=0,
        tp_axis=1,
        output=None,
    )
    kwargs |= overrides
    return ttnn.experimental.deepseek_prefill.read_padded_kv_cache(cache, slot_idx, kv_actual_global, **kwargs)


def _output(mesh_device, rows: int, width: int, dtype) -> ttnn.Tensor:
    return ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            shape=ttnn.Shape([1, 1, rows, width]),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            buffer_type=ttnn.BufferType.DRAM,
        ),
        mesh_device,
    )


@MESHES
@pytest.mark.parametrize("cache_format", list(CACHE_FORMATS))
@pytest.mark.timeout(600)
def test_read_padded_kv_cache_round_trip(mesh_device, cache_format):
    storage_format, read_dtype = CACHE_FORMATS[cache_format]
    if storage_format == MlaKvCacheFormat.SCALED_FP8 and not is_blackhole():
        pytest.skip("FP8_E4M3 is Blackhole-only")
    mesh_device.enable_program_cache()
    sp, tp = tuple(mesh_device.shape)
    chunk = _chunk(sp * tp)
    schedule = _schedule(chunk)
    rows_per_chip = chunk // (sp * tp)
    seq_len = 8192  # a multiple of the chunk and of 8192 (bank-aligned slots)
    assert seq_len % chunk == 0 and max(end for _, _, end in schedule) <= seq_len
    source, copy = _cache(mesh_device, storage_format, seq_len), _cache(mesh_device, storage_format, seq_len)
    width = int(source.shape[-1])
    assert source.dtype == storage_format.storage_dtype

    caller_output = _output(mesh_device, NUM_READ_LAYERS * rows_per_chip, width, read_dtype)
    meta = [_scalar(mesh_device, 0) for _ in range(3)]  # slot, start, end
    generator = torch.Generator().manual_seed(27)
    warm_entries = None
    for n, (slot, start, end) in enumerate(schedule):
        if n == len(schedule) // 2:
            meta = [_scalar(mesh_device, 0) for _ in range(3)]  # fresh addresses on a program-cache hit
        for dst, value in zip(meta, (slot, start, end)):
            _set(dst, value)
        _write_chunk(source, meta, chunk, generator)
        fresh_output = n % 2 == 1
        read = _read(source, meta[0], meta[1], chunk, output=None if fresh_output else caller_output)
        assert read.dtype == read_dtype, f"a {source.dtype} cache is read as {read_dtype}, got {read.dtype}"
        assert list(read.shape) == [1, 1, NUM_READ_LAYERS * rows_per_chip, width]
        # Each chip's rows are its slice of the chunk, distributed as the cache's sequence dim: the topology
        # complete-mesh mode checks the rows against below.
        assert (
            read.tensor_topology() == source.tensor_topology()
        ), f"read topology {read.tensor_topology()} differs from the cache's {source.tensor_topology()}"
        for k in range(NUM_READ_LAYERS):
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                copy,
                read,
                meta[0],
                meta[1],
                layer_idx=FIRST_READ_LAYER + k,
                num_layers=NUM_LAYERS,
                cluster_axis=None,
                valid_global=meta[2],
                input_row_offset=k * rows_per_chip,
                input_rows=rows_per_chip,
            )
        if fresh_output:
            ttnn.deallocate(read)
        if n == 1:
            warm_entries = mesh_device.num_program_cache_entries()  # both output modes compiled
    ttnn.synchronize_device(mesh_device)
    assert mesh_device.num_program_cache_entries() == warm_entries, "a later chunk compiled a new program"

    for chip, (a, b) in enumerate(zip(_chip_bytes(source), _chip_bytes(copy))):
        for entry in range(NUM_USERS * NUM_LAYERS):
            layer = entry % NUM_LAYERS
            if FIRST_READ_LAYER <= layer < FIRST_READ_LAYER + NUM_READ_LAYERS:
                assert torch.count_nonzero(a[entry]) > 0, f"chip {chip} entry {entry}: nothing written"
                assert_bit_identical(a[entry], b[entry], name=f"chip {chip} entry {entry} copy")
            else:
                assert torch.count_nonzero(b[entry]) == 0, f"chip {chip} entry {entry}: unread layer was written"


@MESHES
@pytest.mark.timeout(600)
def test_read_padded_kv_cache_determinism(mesh_device):
    """10 eager reads, 10 replays of a traced read and the first replay against the first eager read return
    identical rows, compared on device. The chunk starts at 96, so every chip's rows come from a rotated offset; it
    lies inside the cache, so every output row is written."""
    sp, tp = tuple(mesh_device.shape)
    chunk = _chunk(sp * tp)
    cache = _cache(mesh_device, MlaKvCacheFormat.BF16_RM, 8192)
    meta = [_scalar(mesh_device, value) for value in (1, 96, 96 + chunk)]
    _write_chunk(cache, meta, chunk, torch.Generator().manual_seed(5))

    def step():
        return _read(cache, meta[0], meta[1], chunk)

    failure = check_determinism(mesh_device, step, lambda: TracedStep(mesh_device, step))
    assert failure is None, failure


# A 1-element tensor ND-sharded onto DRAM bank 0: the one sharded metadata tensor a caller could pass.
_ONE_BANK_SHARDED_DRAM = ttnn.MemoryConfig(
    buffer_type=ttnn.BufferType.DRAM,
    nd_shard_spec=ttnn.NdShardSpec(
        shard_shape=[1, 1, 1, 1],
        grid=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))]),
    ),
)

# case id -> (mutation of the valid call, expected message fragment). A mutation takes the valid call's arguments (those
# of _read: cache, slot_idx, kv_actual_global, chunk_size_global and any keyword override) and returns them with one
# thing changed.
# `c` is the context: the mesh, the chunk, the cache's rows per chip and width, the read's rows per chip, and
# other_mesh(), a different MeshDevice in the same process.
REJECTIONS = {
    "host-cache": (
        lambda a, c: a | {"cache": ttnn.from_device(a["cache"])},
        "Device Operations expect device tensors as inputs",
    ),
    "cache-not-entries-1-rows-width": (
        lambda a, c: a | {"cache": ttnn.reshape(a["cache"], [NUM_USERS * NUM_LAYERS // 2, 2, c.cache_rows, c.width])},
        r"cache must be \[entries, 1, rows, width\]",
    ),
    "tile-cache": (
        lambda a, c: a | {"cache": ttnn.to_layout(a["cache"], ttnn.TILE_LAYOUT)},
        "supports ROW_MAJOR caches only",
    ),
    "zero-layers": (lambda a, c: a | {"num_layers": 0}, r"must be a multiple of num_layers \(0\)"),
    "entries-not-a-multiple-of-layers": (
        lambda a, c: a | {"num_layers": 4},
        r"cache entries \(6\) must be a multiple of num_layers \(4\)",
    ),
    "zero-read-layers": (lambda a, c: a | {"num_read_layers": 0}, r"must be a non-empty range inside num_layers"),
    "layers-past-the-last": (
        lambda a, c: a | {"first_layer": 2, "num_read_layers": 2},
        r"layers \[2, 2 \+ 2\) must be a non-empty range inside num_layers 3",
    ),
    "first-layer-wraps": (
        lambda a, c: a | {"first_layer": 2**32 - 1, "num_read_layers": 1},
        r"layers \[4294967295, 4294967295 \+ 1\) must be a non-empty range inside num_layers 3",
    ),
    "cluster-axis-2": (lambda a, c: a | {"cluster_axis": 2, "tp_axis": None}, "cluster_axis must be 0, 1, or None"),
    "tp-axis-without-cluster-axis": (
        lambda a, c: a | {"cluster_axis": None},
        "tp_axis requires an explicit cluster_axis",
    ),
    "tp-axis-equals-cluster-axis": (lambda a, c: a | {"tp_axis": 0}, r"must be 0 or 1 and differ from cluster_axis"),
    "tp-axis-2": (lambda a, c: a | {"tp_axis": 2}, r"must be 0 or 1 and differ from cluster_axis"),
    "zero-chunk": (lambda a, c: a | {"chunk_size_global": 0}, r"chunk_size_global \(0\) must be positive"),
    "chunk-not-whole-tiles-per-chip": (
        lambda a, c: a | {"chunk_size_global": c.chunk + c.chips},
        "whole number of 32-row tiles",
    ),
    "cache-rows-not-a-multiple-of-the-chunk": (
        lambda a, c: a | {"chunk_size_global": 3 * ttnn.TILE_SIZE * c.chips},
        r"must be a multiple of the per-chip chunk \(96\)",
    ),
    "host-slot": (
        lambda a, c: a | {"slot_idx": ttnn.from_device(a["slot_idx"])},
        "Device Operations expect device tensors as inputs",
    ),
    "slot-sharded": (
        lambda a, c: a | {"slot_idx": _scalar(c.mesh, 0, memory_config=_ONE_BANK_SHARDED_DRAM)},
        "metadata tensor slot_idx must not be sharded",
    ),
    "slot-not-uint32": (
        lambda a, c: a | {"slot_idx": _scalar(c.mesh, 0, dtype=ttnn.int32)},
        "metadata tensor slot_idx must be UINT32",
    ),
    "slot-tile": (
        lambda a, c: a | {"slot_idx": _scalar(c.mesh, 0, layout=ttnn.TILE_LAYOUT)},
        "metadata tensor slot_idx must be ROW_MAJOR",
    ),
    "start-two-elements": (
        lambda a, c: a | {"kv_actual_global": _scalar(c.mesh, 0, shape=(1, 1, 1, 2))},
        r"metadata tensor kv_actual_global must be a single element \(got 2\)",
    ),
    "start-in-l1-slot-in-dram": (
        lambda a, c: a | {"kv_actual_global": _scalar(c.mesh, 0, memory_config=ttnn.L1_MEMORY_CONFIG)},
        "metadata tensors with different memory configs are not supported",
    ),
    "slot-on-another-mesh": (
        lambda a, c: a | {"slot_idx": _scalar(c.other_mesh(), 0)},
        "metadata tensor slot_idx must be on the same device as cache",
    ),
    "host-output": (
        lambda a, c: a
        | {"output": ttnn.from_device(_output(c.mesh, NUM_READ_LAYERS * c.read_rows, c.width, ttnn.bfloat16))},
        "Device Operations expect device tensors as inputs",
    ),
    "output-on-another-mesh": (
        lambda a, c: a | {"output": _output(c.other_mesh(), NUM_READ_LAYERS * c.read_rows, c.width, ttnn.bfloat16)},
        "output must be allocated on the cache's device",
    ),
    "output-too-many-rows": (
        lambda a, c: a | {"output": _output(c.mesh, NUM_READ_LAYERS * c.read_rows + 32, c.width, ttnn.bfloat16)},
        r"output spec .* does not match the read's spec",
    ),
    "output-wrong-dtype": (
        lambda a, c: a | {"output": _output(c.mesh, NUM_READ_LAYERS * c.read_rows, c.width, ttnn.float32)},
        r"output spec .* does not match the read's spec",
    ),
    # One slot, one layer, cache rows == the per-chip chunk: the cache's spec is the read's output spec.
    "output-is-the-cache": (
        lambda a, c: a
        | {"cache": (t := _output(c.mesh, c.read_rows, c.width, ttnn.bfloat16)), "output": t}
        | {"num_layers": 1, "first_layer": 0, "num_read_layers": 1},
        "output must not alias the cache",
    ),
}


@MESHES
@pytest.mark.parametrize("case", list(REJECTIONS))
def test_read_padded_kv_cache_rejects_invalid_call(mesh_device, case, expect_error):
    """The valid call reads; the same call with one argument changed is refused with that guard's message."""
    mutate, message = REJECTIONS[case]
    sp, tp = tuple(mesh_device.shape)
    chunk = _chunk(sp * tp)
    cache = _cache(mesh_device, MlaKvCacheFormat.BF16_RM, 2 * chunk, bank_aligned=False)
    context = SimpleNamespace(
        mesh=mesh_device,
        chips=sp * tp,
        chunk=chunk,
        cache_rows=int(cache.shape[-2]),
        width=int(cache.shape[-1]),
        read_rows=chunk // (sp * tp),
    )
    assert context.cache_rows % 96 != 0, "the non-dividing chunk case needs a cache whose rows 96 does not divide"
    valid = dict(
        cache=cache,
        slot_idx=_scalar(mesh_device, 0),
        kv_actual_global=_scalar(mesh_device, 0),
        chunk_size_global=chunk,
    )
    ttnn.deallocate(_read(**valid))
    submeshes = []

    def other_mesh():
        # A chip's command queue serves one mesh at a time: the test mesh hands it over idle, and takes it back the
        # same way. One 1x1 submesh serves every case of the module and closes with the mesh: after a test closed its
        # submesh, the parent's next quiesce still reached it and failed ("SubDeviceManagerTracker is not
        # initialized").
        mesh_device.quiesce_devices()
        submeshes.append(
            next(iter(mesh_device.get_submeshes()), None) or mesh_device.create_submesh(ttnn.MeshShape(1, 1))
        )
        return submeshes[-1]

    context.other_mesh = other_mesh
    call = mutate(valid, context)
    try:
        with expect_error(RuntimeError, message):
            _read(**call)
    finally:
        del call, valid
        # The expected error's traceback holds this frame, and with it the call's tensors, in a reference cycle. Free
        # them now, so the shared mesh gets its memory back when the test ends.
        gc.collect()
        for submesh in submeshes:
            submesh.quiesce_devices()
