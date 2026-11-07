# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""update_padded_kv_cache(direct_offset=True) on the Galaxy: ROW_MAJOR cache rows written at a position each chip
reads from its own copy of a mesh-sharded tensor (data-parallel users at different positions), 0xFFFFFFFF skipping
the chip. The Flash-Next caches use it for decode rows and for prefill chunks that only some users take part in.

The scalar form's position is checked on the host; the tensor form's is not (it lives on the device and may change
between trace replays), so the writer drops the rows past the cache end instead. The tests check both forms write the
same cache, that out-of-range tensor positions write only the rows that exist and leave the op usable, and, in a
captured trace replayed with new positions (as the traced decode does), that rows past the end of one cache region
reach neither the next region of the same buffer nor another chip's cache."""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, per_device

SKIP = 0xFFFFFFFF
WIDTH = 512  # a sparse KV cache row: [V | K], head_dim 256
ROWS = 2048  # cache positions per chip (a 1024-row chunk spreads several pages per core)


def _per_chip(mesh, values, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
    """values [rows, cols, *shape] -> chip (r, c) holds values[r, c] as [1, 1, *shape]."""
    rows, cols = mesh.shape
    return ttnn.from_torch(
        values,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=(0, 1)),
    )


def _positions(mesh, positions):
    """int [rows, cols] (SKIP allowed) -> uint32 [1, 1, 1, 1] per chip."""
    return _per_chip(mesh, torch.as_tensor(positions).to(torch.int64).to(torch.int32)[..., None, None], ttnn.uint32)


def _cache(mesh, initial, fp8, layout=ttnn.ROW_MAJOR_LAYOUT):
    cache = _per_chip(mesh, initial, ttnn.bfloat16, layout=layout)
    return ttnn.typecast(cache, ttnn.fp8_e4m3) if fp8 else cache


def _read(mesh, cache):
    if cache.dtype != ttnn.bfloat16:
        cache = ttnn.typecast(cache, ttnn.bfloat16)
    return per_device(mesh, cache)  # [rows, cols, ROWS, WIDTH]


def _expected(initial, rows_in, positions):
    out = initial.clone()
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            p = int(positions[r][c])
            if p != SKIP:
                kept = max(0, min(rows_in.shape[-2], out.shape[2] - p))  # the rows past the cache end are dropped
                out[r, c, p : p + kept] = rows_in[r, c, :kept]
    return out


def _assert_cache(actual, expected, what):
    """Exact: the expected values are the device's own (fp8: as the device quantized them)."""
    assert torch.equal(actual, expected.float()), f"{what}: {(actual != expected.float()).sum()} values differ"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize("n_rows", [1, 40, 1024], ids=["decode-row", "chunk-40", "chunk-1024"])
def test_direct_offset_writes_at_each_chips_position(mesh_device, fp8, n_rows):
    """Every chip writes n_rows rows at its own position (one chip per mesh row skips); a second call with new
    positions reuses the cached program."""
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(n_rows)
    initial = torch.randn(rows, cols, ROWS, WIDTH, generator=g).to(torch.bfloat16)
    cache = _cache(mesh_device, initial, fp8)
    slot = _per_chip(mesh_device, torch.zeros(rows, cols, 1, 1, dtype=torch.int32), ttnn.uint32)
    expected = _read(mesh_device, cache)  # fp8: the values as the device quantized them
    for call in range(2):
        positions = torch.randint(0, ROWS - n_rows + 1, (rows, cols), generator=g).tolist()
        for r in range(rows):
            positions[r][(r + call) % cols] = SKIP
        rows_in = torch.randn(rows, cols, n_rows, WIDTH, generator=g).to(torch.bfloat16)
        x = _per_chip(mesh_device, rows_in, ttnn.bfloat16)
        if fp8:
            x = ttnn.typecast(x, ttnn.fp8_e4m3)
            rows_in = _read(mesh_device, x)  # the rows as the device quantized them
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache, x, slot, _positions(mesh_device, positions), 0, 1, 0, direct_offset=True
        )
        expected = _expected(expected, rows_in, positions)
        _assert_cache(_read(mesh_device, cache), expected, f"call {call}")


@torch.no_grad()
@parametrize_galaxy()
def test_direct_offset_scalar_form_writes_every_chip_at_one_position(mesh_device):
    """Host position (scalar form): all chips at the same, not tile-aligned, row."""
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(7)
    initial = torch.randn(rows, cols, ROWS, WIDTH, generator=g).to(torch.bfloat16)
    cache = _cache(mesh_device, initial, fp8=False)
    rows_in = torch.randn(rows, cols, 33, WIDTH, generator=g).to(torch.bfloat16)
    x = _per_chip(mesh_device, rows_in, ttnn.bfloat16)
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(cache, x, 0, 0, 1, 5, 0, direct_offset=True)
    _assert_cache(_read(mesh_device, cache), _expected(initial, rows_in, [[5] * cols] * rows), "scalar form")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    ("layout", "position", "n_rows"),
    [(ttnn.ROW_MAJOR_LAYOUT, 5, 33), (ttnn.TILE_LAYOUT, 64, 64)],
    ids=["row-major", "tile"],
)
def test_direct_offset_scalar_and_tensor_forms_agree(mesh_device, layout, position, n_rows):
    """The same rows at the same position, once from a host scalar and once from a device tensor, give the same
    cache (a TILE cache takes tile-aligned positions in both forms)."""
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(11)
    initial = torch.randn(rows, cols, ROWS, WIDTH, generator=g).to(torch.bfloat16)
    rows_in = torch.randn(rows, cols, n_rows, WIDTH, generator=g).to(torch.bfloat16)
    slot = _per_chip(mesh_device, torch.zeros(rows, cols, 1, 1, dtype=torch.int32), ttnn.uint32)
    scalar = _cache(mesh_device, initial, fp8=False, layout=layout)
    tensor = _cache(mesh_device, initial, fp8=False, layout=layout)
    x = _per_chip(mesh_device, rows_in, ttnn.bfloat16, layout=layout)
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(scalar, x, 0, 0, 1, position, 0, direct_offset=True)
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        tensor, x, slot, _positions(mesh_device, [[position] * cols] * rows), 0, 1, 0, direct_offset=True
    )
    expected = _expected(initial, rows_in, [[position] * cols] * rows)
    _assert_cache(_read(mesh_device, scalar), expected, "scalar form")
    _assert_cache(_read(mesh_device, tensor), expected, "tensor form")


@torch.no_grad()
@parametrize_galaxy()
def test_direct_offset_tensor_positions_past_the_cache_end(mesh_device):
    """Tensor positions the host never checked: rows past the cache end are dropped (a chip whose rows start past
    the end writes nothing), the rows inside are written, and the next call with valid positions works."""
    rows, cols = mesh_device.shape
    n_rows = 40
    g = torch.Generator().manual_seed(13)
    initial = torch.randn(rows, cols, ROWS, WIDTH, generator=g).to(torch.bfloat16)
    cache = _cache(mesh_device, initial, fp8=False)
    slot = _per_chip(mesh_device, torch.zeros(rows, cols, 1, 1, dtype=torch.int32), ttnn.uint32)
    # Per column: rows partly past the end, starting exactly at the end, far past it, and fully inside; one chip per
    # mesh row skips instead.
    per_col = [ROWS - 10, ROWS, ROWS + 1000, 100]
    positions = [[SKIP if c == r % cols else per_col[c % len(per_col)] for c in range(cols)] for r in range(rows)]
    rows_in = torch.randn(rows, cols, n_rows, WIDTH, generator=g).to(torch.bfloat16)
    x = _per_chip(mesh_device, rows_in, ttnn.bfloat16)
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        cache, x, slot, _positions(mesh_device, positions), 0, 1, 0, direct_offset=True
    )
    expected = _expected(initial, rows_in, positions)  # the slice drops the rows past the end
    _assert_cache(_read(mesh_device, cache), expected, "positions past the end")

    valid = [[7 * (r * cols + c) for c in range(cols)] for r in range(rows)]
    rows_in = torch.randn(rows, cols, n_rows, WIDTH, generator=g).to(torch.bfloat16)
    x = _per_chip(mesh_device, rows_in, ttnn.bfloat16)
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        cache, x, slot, _positions(mesh_device, valid), 0, 1, 0, direct_offset=True
    )
    _assert_cache(_read(mesh_device, cache), _expected(expected, rows_in, valid), "next call")


def _regions(mesh, values):
    """values [rows, cols, layers, ROWS, WIDTH] -> chip (r, c) holds values[r, c] as [layers, 1, ROWS, WIDTH]."""
    rows, cols, layers = values.shape[:3]
    stacked = values.permute(0, 2, 1, 3, 4).reshape(rows * layers, cols, ROWS, WIDTH)
    return ttnn.from_torch(
        stacked,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1)),
    )


def _read_regions(mesh, cache, layers):
    rows, cols = mesh.shape
    out = ttnn.to_torch(cache, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(rows, cols), dims=(0, 1)))
    return out.reshape(rows, layers, cols, ROWS, WIDTH).permute(0, 2, 1, 3, 4).float()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=20_000_000)
def test_direct_offset_traced_positions_stay_in_their_region(mesh_device):
    """The write captured once in a trace and replayed with new device positions, as in the traced decode. The cache
    holds two regions (layers) back to back: layer 0 is written, layer 1 must never change. Rounds: positions inside,
    then partly past the end of layer 0, exactly at its end, far past it and the skip sentinel, then inside again."""
    rows, cols = mesh_device.shape
    n_rows, layers = 40, 2
    g = torch.Generator().manual_seed(17)
    initial = torch.randn(rows, cols, layers, ROWS, WIDTH, generator=g).to(torch.bfloat16)
    cache = _regions(mesh_device, initial)
    slot = _per_chip(mesh_device, torch.zeros(rows, cols, 1, 1, dtype=torch.int32), ttnn.uint32)
    positions = _positions(mesh_device, [[0] * cols] * rows)
    x = _per_chip(mesh_device, torch.zeros(rows, cols, n_rows, WIDTH, dtype=torch.bfloat16), ttnn.bfloat16)

    def write():
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache, x, slot, positions, 0, layers, 0, direct_offset=True
        )

    def set_inputs(new_positions, new_rows):
        # In place: the trace reads these addresses. The copies run before the capture once, so no program is
        # compiled while the trace exists.
        for src, dst in (
            (_positions(mesh_device, new_positions), positions),
            (_per_chip(mesh_device, new_rows, ttnn.bfloat16), x),
        ):
            ttnn.copy(src, dst)
            ttnn.deallocate(src)

    expected = initial.clone()
    zeros = torch.zeros(rows, cols, n_rows, WIDTH, dtype=torch.bfloat16)
    set_inputs([[SKIP] * cols] * rows, zeros)  # compiles the copies; a skipped write leaves the cache as it is
    write()  # compiles the write
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    write()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        per_col = [ROWS - 10, ROWS, ROWS + 1000, SKIP]
        rounds = {
            "inside": [[(97 * (r * cols + c)) % (ROWS - n_rows) for c in range(cols)] for r in range(rows)],
            "past the end": [[per_col[(c + r) % cols] for c in range(cols)] for r in range(rows)],
            "inside again": [[ROWS - n_rows - 3 * (r * cols + c) for c in range(cols)] for r in range(rows)],
        }
        for what, new_positions in rounds.items():
            new_rows = torch.randn(rows, cols, n_rows, WIDTH, generator=g).to(torch.bfloat16)
            set_inputs(new_positions, new_rows)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            expected[:, :, 0] = _expected(expected[:, :, 0], new_rows, new_positions)
            actual = _read_regions(mesh_device, cache, layers)
            _assert_cache(actual[:, :, 1], initial[:, :, 1], f"{what}: layer 1 (the next region)")
            _assert_cache(actual[:, :, 0], expected[:, :, 0], f"{what}: layer 0")
    finally:
        ttnn.release_trace(mesh_device, trace_id)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=20_000_000)
def test_traced_2048_chunk_runtime_offsets(mesh_device):
    """: one captured 2048-row write, replayed at changing positions.

    Checks all 32 devices, preserved earlier chunks, and persistent
    position/input tensors.
    """
    rows, cols = mesh_device.shape
    chunk = 2048
    cache_rows = 3 * chunk
    width = WIDTH

    # Keep this test independent of the module-level ROWS=2048.
    g = torch.Generator().manual_seed(64)
    initial = torch.zeros(rows, cols, cache_rows, width, dtype=torch.bfloat16)

    cache = _per_chip(mesh_device, initial, ttnn.bfloat16)
    slot = _per_chip(
        mesh_device,
        torch.zeros(rows, cols, 1, 1, dtype=torch.int32),
        ttnn.uint32,
    )
    positions = _positions(mesh_device, [[0] * cols for _ in range(rows)])
    x = _per_chip(
        mesh_device,
        torch.zeros(rows, cols, chunk, width, dtype=torch.bfloat16),
        ttnn.bfloat16,
    )

    def write():
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache, x, slot, positions, 0, 1, 0, direct_offset=True
        )

    def set_inputs(start, data):
        pos_host = [[start] * cols for _ in range(rows)]
        new_pos = _positions(mesh_device, pos_host)
        new_x = _per_chip(mesh_device, data, ttnn.bfloat16)
        try:
            ttnn.copy(new_pos, positions)
            ttnn.copy(new_x, x)
        finally:
            ttnn.deallocate(new_pos)
            ttnn.deallocate(new_x)

    # Compile copy and write programs before capture.
    set_inputs(0, torch.zeros_like(initial[:, :, :chunk]))
    write()

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        write()
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    except BaseException:
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.release_trace(mesh_device, trace_id)
        raise

    expected = initial.clone()

    try:
        for start in (0, chunk, 2 * chunk):
            data = torch.randn(rows, cols, chunk, width, generator=g).to(torch.bfloat16)

            set_inputs(start, data)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)

            expected[:, :, start : start + chunk] = data

            actual = per_device(mesh_device, cache)
            _assert_cache(
                actual,
                expected,
                f"traced 2048-row write at {start}",
            )
    finally:
        ttnn.release_trace(mesh_device, trace_id)
