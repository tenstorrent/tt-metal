# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""topk_large_indices two-level selection (block_max_tensor).

A two-level program picks the top 2048 of the caller's 32-key block maxima, then the exact top 2048 among those blocks'
keys, and decides at run time from the search length whether to run that way or single-level. Results are checked with the
value oracle of topk_two_level_reference: the value multiset must equal the exact top-k; which of several tied keys
comes back may differ from single-level selection.
"""

import pytest
import torch
import ttnn

from tests.ttnn.nightly.unit_tests.operations.experimental.topk_two_level_reference import (
    BLOCK,
    GENERATORS,
    K,
    assert_topk_exact,
    block_maxima,
    generate,
)

pytestmark = [
    pytest.mark.use_module_device,
    pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="topk_large_indices is Blackhole-only"),
]

FORCE_TWO_LEVEL = 0
FORCE_SINGLE_LEVEL = 0xFFFFFFFF


def _dev(tensor: torch.Tensor, device, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    return ttnn.from_torch(
        tensor, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _scalar_host(value: int) -> torch.Tensor:
    return torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1)


def _scalar(device, value: int) -> ttnn.Tensor:
    return _dev(_scalar_host(value), device, ttnn.uint32)


def _write_scalar(tensor: ttnn.Tensor, value: int) -> None:
    """Overwrite a device scalar in place, keeping its buffer (for trace replays)."""
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(_scalar_host(value), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), tensor
    )


def _indices(tt_out: ttnn.Tensor, rows: int, k: int = K) -> torch.Tensor:
    return ttnn.to_torch(tt_out, dtype=torch.uint32).reshape(rows, k).to(torch.int64)


def _maxima(device, torch_input: torch.Tensor) -> ttnn.Tensor:
    """The block maxima of every row's whole width, as the caller supplies them."""
    rows, width = torch_input.shape
    return _dev(block_maxima(torch_input, width).to(torch.bfloat16).reshape(1, 1, rows, -1), device)


def _topk(device, torch_input: torch.Tensor, k: int = K, **kwargs) -> ttnn.Tensor:
    """Two-level top-k of host rows, with their block maxima."""
    rows, width = torch_input.shape
    return ttnn.experimental.topk_large_indices(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=k,
        block_max_tensor=_maxima(device, torch_input),
        **kwargs,
    )


GRID_ROWS = 9  # worker rows 1-9: the top-k grids


def _grid(device, columns: int | None, rows: int = GRID_ROWS):
    """`columns` x `rows` cores from worker row 1, or None for the default grid."""
    if columns is None:
        return None
    grid = device.compute_with_storage_grid_size()
    if grid.x < columns or grid.y < rows + 1:
        pytest.skip(f"needs a {columns}x{rows + 1} worker grid, got {grid}")
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(columns - 1, rows))])


def _edge_rows(rows: int, columns: int | None, grid_rows: int = GRID_ROWS):
    """Rows to check: the first and last two, and on a `columns` x `grid_rows` grid the rows at its last core and the
    first row past it."""
    edges = {0, 1, rows - 2, rows - 1}
    cores = columns * grid_rows if columns is not None else rows
    if cores < rows:
        edges |= {cores - 1, cores}
    return sorted(r for r in edges if 0 <= r < rows)


def _check_rows(torch_input: torch.Tensor, indices: torch.Tensor, n: int, rows, k: int = K) -> None:
    for row in rows:
        assert_topk_exact(torch_input[row], indices[row], n, k)


# (valid length, physical width, rows, core-grid columns): lengths across both sides of the block and chunk
# boundaries (65,536 = 2048 blocks), the narrowest two-level width (2049 blocks), the 1M capacity, and row counts with
# and without split rows. The production rows are in test_two_level_long_rows.
SHAPES = [
    (1, 65_568, 2, None),
    (K - 1, 65_568, 2, None),
    (5_000, 65_568, 3, None),
    (65_535, 65_568, 2, None),
    (65_536, 131_072, 2, None),
    (65_537, 131_072, 2, None),
    (70_000, 70_016, 2, None),
    (131_072, 131_072, 161, 12),
    (1_048_575, 1_049_600, 2, None),
]


@pytest.mark.parametrize("n,width,rows,columns", SHAPES)
def test_two_level_matches_oracle(device, n, width, rows, columns):
    torch_input = generate("iid", rows, width, 11, n=n)
    out = _topk(device, torch_input, valid_length=n, sub_core_grids=_grid(device, columns))
    check = range(rows) if rows <= 4 else _edge_rows(rows, columns)
    _check_rows(torch_input, _indices(out, rows), n, check)


@pytest.mark.parametrize("kind", GENERATORS)
def test_two_level_generators(device, kind):
    rows, width, n = 8, 131_104, 131_090
    torch_input = generate(kind, rows, width, 5, n=n)
    out = _topk(device, torch_input, valid_length=n)
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


# Stage 3 stages the selected blocks that share an aligned span (2 KB for rows of at most 8 x 2048 blocks, 1 KB for
# longer ones) and copies them to their slots. These inputs pin the 2048 winning blocks so every chunk is staged:
# - n = 524,272 (16 past a block boundary, 16,384 blocks, 2 KB spans): blocks 0, 10-13, 20, 21 and 31 of the last 256
#   spans, so each staged range is a whole span holding runs of 4 and 2 consecutive members (one local copy each);
#   the partial last block is a member of a staged group, and the keys past n in it are larger than every valid key;
# - n = 1,048,576 (32,768 blocks, 1 KB spans): blocks 0 and 15 of the first 1024 spans, 32 staged pairs per chunk.
# In both the last valid key is the row's maximum, next to stale keys larger still.
@pytest.mark.parametrize(
    "n,members,first_span", [(524_272, (0, 10, 11, 12, 13, 20, 21, 31), 256), (1_048_576, (0, 15), 0)]
)
def test_two_level_staged_gather_patterns(device, n, members, first_span):
    rows, width = 2, (n + BLOCK - 1) // BLOCK * BLOCK + BLOCK
    span_blocks = 32 if n <= 8 * 2048 * BLOCK else 16
    g = torch.Generator().manual_seed(21)
    x = torch.randn(rows, width, generator=g) * 0.1 - 5.0
    spans = range(first_span, first_span + 2048 // len(members))
    blocks = torch.tensor([s * span_blocks + m for s in spans for m in members])
    assert int(blocks.max()) < (n + BLOCK - 1) // BLOCK
    hot = 1.0 + torch.rand(rows, blocks.numel(), generator=g)
    for row in range(rows):
        # Each winning block's maximum sits at its own lane (below 16, inside the last block's valid prefix), so a
        # block copied to the wrong slot, or a slot left with an earlier chunk's data, maps to a background key.
        x[row, blocks * BLOCK + (blocks * 7) % 16] = hot[row]
    x[:, n:] = 100.0
    x[:, n - 1] = 50.0
    torch_input = x.to(torch.bfloat16)
    out = _topk(device, torch_input, valid_length=n)
    indices = _indices(out, rows)
    _check_rows(torch_input, indices, n, range(rows))
    assert (indices[:, 0] == n - 1).all()


@pytest.mark.parametrize("pattern", ["ties8", "exact_ties", "half_boundary"])
def test_two_level_split_row_ties_order_as_a_whole_row(device, pattern):
    """A row halved across a core pair returns the same ordered indices, ties included, as on one core. In
    exact_ties, exactly 2048 keys, one per block, tie for the top, so each candidate half holds 1024 of the winners
    and a join that kept one half would miss the other's. In half_boundary the row has 1025 live blocks: the partner's
    first table page holds one block, then sentinels."""
    width, n = 262_144, 262_144
    if pattern == "half_boundary":
        n = 1025 * BLOCK
        row = generate("iid", 1, width, 23, n=n)
        # The partner's only live block holds the row's maximum.
        top = 1024 * BLOCK + 5
        row[0, top] = 100.0
    elif pattern == "ties8":
        row = generate("ties8", 1, width, 22, n=n)
    else:
        g = torch.Generator().manual_seed(22)
        x = torch.rand(1, width, generator=g) - 2.0
        blocks = torch.randperm(n // BLOCK, generator=g)[:K]
        x[0, blocks * BLOCK + torch.randint(0, BLOCK, (K,), generator=g)] = 2.0
        row = x.to(torch.bfloat16)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(1, 1))])
    results = []
    for rows in (1, 2):  # one row on two cores is a split row; two rows on two cores are whole rows
        out = _topk(device, row.repeat(rows, 1), valid_length=n, sub_core_grids=grid)
        results.append(_indices(out, rows)[0])
    _check_rows(row, results[0].reshape(1, -1), n, range(1))
    assert torch.equal(results[0], results[1])
    if pattern == "half_boundary":
        assert int(results[0][0]) == top


@pytest.mark.parametrize("n", [150_016, 300_000], ids=["3-maxima-chunks", "5-maxima-chunks"])
def test_two_level_split_row_maxima_halves(device, n):
    """A split pair sorts half the row's maxima chunks each: 3 chunks are padded to 4 (two per core), 5 split 2 and 3.
    The split row returns the same ordered indices as on one core."""
    row = generate("iid", 1, n, 24, n=n)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(1, 1))])
    results = []
    for rows in (1, 2):  # one row on two cores is a split row; two rows on two cores are whole rows
        out = _topk(device, row.repeat(rows, 1), valid_length=n, sub_core_grids=grid)
        results.append(_indices(out, rows)[0])
    _check_rows(row, results[0].reshape(1, -1), n, range(1))
    assert torch.equal(results[0], results[1])


@pytest.mark.parametrize("cutover", [FORCE_TWO_LEVEL, FORCE_SINGLE_LEVEL], ids=["two_level", "single_level"])
def test_two_level_many_rows_per_core_and_new_buffers(device, cutover):
    """33 rows on one core, run in either mode. Entries past the valid blocks are larger than every real maximum, so
    reading past the bound picks wrong blocks. The second call hits the cache with new input and maxima tensors, which
    the program must take up."""
    rows, width, n = 33, 70_016, 69_000
    blocks = width // BLOCK
    kept = []
    entries = []
    for seed, kind in ((9, "sinks"), (19, "iid")):
        torch_input = generate(kind, rows, width, seed, n=n)
        maxima = torch.full((rows, blocks), 1e30)
        maxima[:, : (n + BLOCK - 1) // BLOCK] = block_maxima(torch_input, n)
        # Both calls' tensors stay allocated, so the second call's addresses differ from the first's.
        tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
        tt_maxima = _dev(maxima.to(torch.bfloat16).reshape(1, 1, rows, blocks), device)
        kept += [tt_input, tt_maxima]
        out = ttnn.experimental.topk_large_indices(
            tt_input,
            k=K,
            valid_length=n,
            block_max_tensor=tt_maxima,
            two_level_cutover=cutover,
            sub_core_grids=_grid(device, 1, rows=1),
        )
        entries.append(device.num_program_cache_entries())
        _check_rows(torch_input, _indices(out, rows), n, range(rows))
    assert entries[1] == entries[0], "the second call must reuse the cached program"


def test_two_level_supplied_maxima_partial_last_block(device):
    """The caller's maxima are of whole blocks. With 65,537 valid keys the last block holds one, below the 2048 winners
    (one per block), and a stale key above them: its supplied maximum must not select it over a winner's block."""
    rows, width, n = 2, 65_568, 65_537
    torch_input = torch.full((rows, width), -1.0, dtype=torch.bfloat16)
    torch_input[:, 3 : 2048 * BLOCK : BLOCK] = 2.0
    torch_input[:, n] = 5.0
    out = _topk(device, torch_input, valid_length=n)
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


@pytest.mark.parametrize("columns", [2, 4])
def test_two_level_empty_row_is_sentinels(device, columns):
    """A real-token end of 0 searches nothing, and runs two-level whatever the cutover: every index is the sentinel.
    Two rows on two cores are whole rows, on four split rows."""
    rows, width = 2, 65_568
    torch_input = generate("iid", rows, width, 1)
    out = _topk(
        device,
        torch_input,
        valid_length_tensor=_scalar(device, 1000),
        valid_end_tensor=_scalar(device, 0),
        two_level_cutover=FORCE_SINGLE_LEVEL,
        sub_core_grids=_grid(device, columns, rows=1),
    )
    assert (_indices(out, rows) == 0xFFFFFFFF).all()


def test_two_level_trace_crosses_cutover(device):
    """One captured program serves lengths on both sides of the cutover, in both directions, with both metadata
    words changing between replays. One row on two cores: a split row."""
    rows, width, cutover = 1, 70_016, 67_000
    torch_input = generate("iid", rows, width, 6)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    maxima = _maxima(device, torch_input)
    length = _scalar(device, 5_000)
    valid_end = _scalar(device, 5_000)

    def run():
        return ttnn.experimental.topk_large_indices(
            tt_input,
            k=K,
            valid_length_tensor=length,
            valid_end_tensor=valid_end,
            block_max_tensor=maxima,
            two_level_cutover=cutover,
            sub_core_grids=_grid(device, 2, rows=1),
        )

    run()
    ttnn.synchronize_device(device)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    output = run()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        for n, end in (
            (5_000, 5_000),
            (70_016, 70_016),
            (69_000, 66_000),
            (66_999, 66_999),
            (69_000, 68_000),
            (5_000, 5_000),
        ):
            _write_scalar(length, n)
            _write_scalar(valid_end, end)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            bound = min(n, (end + 31) // 32 * 32)
            _check_rows(torch_input, _indices(output, rows), bound, range(rows))
    finally:
        ttnn.release_trace(device, trace_id)


def test_two_level_and_single_level_programs_are_cached_apart(device):
    device.clear_program_cache()
    rows, width = 4, 131_072
    torch_input = generate("iid", rows, width, 2)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    maxima = _maxima(device, torch_input)
    ttnn.experimental.topk_large_indices(tt_input, k=K)
    single = device.num_program_cache_entries()
    for cutover in (FORCE_TWO_LEVEL, FORCE_SINGLE_LEVEL, 100_000, FORCE_TWO_LEVEL):
        out = ttnn.experimental.topk_large_indices(tt_input, k=K, block_max_tensor=maxima, two_level_cutover=cutover)
        _check_rows(torch_input, _indices(out, rows), width, range(rows))
    assert device.num_program_cache_entries() == single + 1, "the cutover is a runtime argument"


def _zeros(device, rows: int, width: int) -> ttnn.Tensor:
    return _dev(torch.zeros(1, 1, rows, width, dtype=torch.bfloat16), device)


def _with_maxima(device, rows: int, width: int, k: int = K, maxima_width: int | None = None):
    blocks = (width + BLOCK - 1) // BLOCK if maxima_width is None else maxima_width
    return ttnn.experimental.topk_large_indices(
        _zeros(device, rows, width), k=k, block_max_tensor=_zeros(device, rows, blocks)
    )


# id: (message, call)
REJECTED = {
    "cutover_without_maxima": (
        "two_level_cutover needs block_max_tensor",
        lambda d: ttnn.experimental.topk_large_indices(_zeros(d, 2, 131_072), k=K, two_level_cutover=100_000),
    ),
    "block_max_tensor_shape": ("block_max_tensor has shape", lambda d: _with_maxima(d, 2, 131_072, maxima_width=4064)),
    "k_1024": ("needs k in", lambda d: _with_maxima(d, 2, 131_072, k=1024)),
    "width_not_block_multiple": ("needs k in", lambda d: _with_maxima(d, 2, 131_088)),
    "width_of_2048_blocks": ("needs k in", lambda d: _with_maxima(d, 2, 65_536)),
    "width_past_largest": ("needs k in", lambda d: _with_maxima(d, 2, 2_097_184)),
}


@pytest.mark.parametrize("case", REJECTED)
def test_two_level_rejects(device, expect_error, case):
    message, call = REJECTED[case]
    with expect_error(RuntimeError, message):
        call(device)


def test_two_level_k_below_2048(device):
    """k in (1024, 2048) runs the two-level program, which keeps 2048 blocks and returns the first k ranks."""
    rows, width, n, k = 2, 131_072, 100_000, 1536
    torch_input = generate("iid", rows, width, 8, n=n)
    out = _topk(device, torch_input, k=k, valid_length=n)
    _check_rows(torch_input, _indices(out, rows, k), n, range(rows), k)


@pytest.mark.parametrize("rows", [100, 90])
def test_two_level_cores_with_several_rows(device, rows):
    """Several rows per core on 27 cores. 100 rows: 19 left over after three rounds, too many to pair, so four whole
    rows on some cores. 90 rows: 9 split rows on 9 pairs before three whole rows each; the first core of a pair joins
    its split row between its first whole row's stages."""
    width, n = 131_072, 120_000
    torch_input = generate("iid", rows, width, 17, n=n)
    out = _topk(device, torch_input, valid_length=n, sub_core_grids=_grid(device, 3))
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


def test_two_level_program_cache_keys_and_rebinding(device):
    """Widths sharing everything else get their own programs (the block flags and the maxima pitch follow the width);
    row counts of the same class share one. On a hit the program takes up the new input, output and maxima buffers:
    every call's tensors stay allocated, so a hit's addresses differ from those of the call that created its
    program."""
    device.clear_program_cache()
    kept = []
    for rows, width, n in (
        (2, 70_016, 70_000),
        (2, 131_072, 131_072),
        (2, 70_016, 65_000),
        (2, 131_072, 100_000),
        (3, 70_016, 70_000),
    ):
        torch_input = generate("iid", rows, width, n % 997, n=n)
        tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
        maxima = _maxima(device, torch_input)
        out = ttnn.experimental.topk_large_indices(
            tt_input, k=K, valid_length=n, block_max_tensor=maxima, sub_core_grids=_grid(device, 6, rows=1)
        )
        kept.append((tt_input, maxima, out))
        _check_rows(torch_input, _indices(out, rows), n, range(rows))
    assert device.num_program_cache_entries() == 2
    for created, hit in ((kept[0], kept[2]), (kept[1], kept[3]), (kept[0], kept[4])):
        for a, b in zip(created, hit):
            assert a.buffer_address() != b.buffer_address()


def test_two_level_largest_width(device):
    """The largest width, 2,097,152, searched whole: 32 maxima chunks, the largest block flags, and a winner in the
    last key."""
    rows, width = 2, 2_097_152
    n = width
    torch_input = generate("iid", rows, width, 12, n=n)
    torch_input[:, width - 1] = 100.0
    out = _topk(device, torch_input, valid_length=n)
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


@pytest.mark.parametrize("winning_blocks", [2047, 2049, 8192])
def test_two_level_winning_block_count_at_the_limit(device, winning_blocks):
    """The top value sits in exactly `winning_blocks` blocks: one fewer and one more than the 2048 blocks selected,
    and every block of the row."""
    rows, width = 2, 262_144
    torch_input = torch.full((rows, width), -2.0, dtype=torch.bfloat16)
    blocks = torch.randperm(width // BLOCK, generator=torch.Generator().manual_seed(winning_blocks))[:winning_blocks]
    torch_input[:, blocks * BLOCK + 7] = 3.0
    torch_input[:, 1::64] = torch.maximum(torch_input[:, 1::64], torch.tensor(1.0, dtype=torch.bfloat16))
    out = _topk(device, torch_input, valid_length=width)
    _check_rows(torch_input, _indices(out, rows), width, range(rows))


@pytest.mark.parametrize("offset", [-1, 0])
def test_two_level_cutover_scalar_and_metadata_bounds(device, offset):
    """Lengths either side of a cutover: a scalar bound and a metadata bound (an offset length capped by a valid end)
    return the same ordered indices, run after run."""
    rows, width, meta_offset, columns, cutover = 160, 262_144, 160, 12, 98_304
    n = cutover + offset
    torch_input = generate("ties64", rows, width, 14, n=n)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    maxima = _maxima(device, torch_input)
    results = []
    for bound in (
        {"valid_length": n},
        {
            "valid_length_tensor": _scalar(device, n - meta_offset),
            "valid_length_offset": meta_offset,
            "valid_end_tensor": _scalar(device, n),
        },
        {"valid_length": n},
    ):
        out = ttnn.experimental.topk_large_indices(
            tt_input,
            k=K,
            **bound,
            block_max_tensor=maxima,
            two_level_cutover=cutover,
            sub_core_grids=_grid(device, columns),
        )
        results.append(_indices(out, rows))
    assert torch.equal(results[0], results[1]), "scalar and metadata bounds returned different ordered indices"
    assert torch.equal(results[0], results[2]), "a repeated call returned different ordered indices"
    _check_rows(torch_input, results[0], n, _edge_rows(rows, columns))


@pytest.mark.parametrize(
    "n,columns,noc",
    [(1_048_576, 12, ttnn.NOC.NOC_0), (524_304, 11, ttnn.NOC.NOC_1)],
    ids=["1M-108", "524304-99-noc1"],
)
def test_two_level_long_rows(device, n, columns, noc):
    """The production long rows on the 108- and 99-core top-k grids, one a length 16 past a block boundary read over
    NoC 1."""
    rows, width = 160, 1_049_600
    torch_input = generate("iid", rows, width, 16, n=n)
    out = _topk(
        device,
        torch_input,
        valid_length_tensor=_scalar(device, n),
        sub_core_grids=_grid(device, columns),
        dram_read_noc=noc,
    )
    # On the 108-core grid the edge rows include the first and last split rows, 108 and 159.
    _check_rows(torch_input, _indices(out, rows), n, _edge_rows(rows, columns))


@pytest.mark.parametrize("n", [1_500, 3_000])
def test_two_level_program_short_single_level_rows(device, n):
    """A two-level program running single-level on rows of one or two chunks, with split pairs, in scalar mode."""
    rows, width = 3, 131_072
    torch_input = generate("iid", rows, width, 15, n=n)
    out = _topk(device, torch_input, valid_length=n, two_level_cutover=FORCE_SINGLE_LEVEL)
    _check_rows(torch_input, _indices(out, rows), n, range(rows))
