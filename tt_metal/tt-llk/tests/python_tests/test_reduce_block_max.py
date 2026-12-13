# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Standalone block-based MAX-pool-along-ROW LLK test (experimental).

Exercises the experimental ``reduce_block_max_row`` LLKs
(``experimental/llk_{math,unpack_AB}_reduce_custom{,_runtime}.h``), which today
are covered only inside the fuser and the ``sdpa_reinits`` chain. Semantics:

    out[row] = max over the full block width (``block_ct_dim`` tiles, 32 cols
               each) of operand A.

The row-max lands in **column [0]** of the output tile; per the op's contract
the packer's REDUCE_ROW mask leaves the other columns unspecified, so the test
validates column [0] alone (mirroring ``ReduceBlockMaxRowGolden``).

The scaler B is a single face of 1.0 in F0 (the op's contract), so the pool is a
pure MAX and the scaler is a no-op multiplier.

Coverage (Blackhole + Wormhole B0):
  * compile-time path, ``block_ct_dim`` sweep up to 64, bf16 and fp32-dest, 32x32 tiles.
    16x32 (bf16 only) is Blackhole-only: Wormhole unpack still hardcodes ``y_dim = 4``;
  * runtime path (dynamic ``block_ct_dim``, up to 32), including the Blackhole 16x32 sweep;
  * reinit_short / reinit_minimal / reinit (addrmod-only) re-arm after a clobbering op,
    guarding the reconfig-escape path. 32x32 only. Compile-time reinit_short/minimal are
    Blackhole-only lib fns; runtime reinit_short and runtime reinit run on both arches,
    runtime reinit_minimal is Blackhole-only.
  * trigger handshake (respect_trigger, + overlap_first_half on the runtime family):
    the unpack splits the block reduce into two half-width MOP runs gated by HW
    semaphores; the PACK thread plays the producer. 32x32 only, both arches. Validates
    split-MOP correctness + semaphore balance (not the SDPA live-data overlap; see the
    C++ note).
  * rows_per_dest: back-to-back block reduces into consecutive DEST tiles inside one
    dest section (block_ct_dim 4 and 16, up to the dest capacity), as SDPA and
    indexer_score do; the runtime family also sweeps dest_sync Half and Full.

``perf_reduce_block_max.py`` reuses ``_run_reduce_block_max`` with ``is_perf=True``.
"""

import pytest
import torch
from conftest import blackhole_only
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.data_format_inference import dest_acc_for
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import ReduceBlockMaxRowGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, DestSync, PerfRunType
from helpers.param_config import max_dest_tiles, parametrize
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CLOBBER_OP,
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    OVERLAP_FIRST_HALF,
    REDUCE_BLOCK_CT_DIM,
    REDUCE_ROWS_PER_DEST,
    REINIT_MODE,
    RESPECT_TRIGGER,
    TILE_COUNT,
    USE_RUNTIME,
)
from helpers.tile_constants import MAX_FACE_R_DIM, MAX_NUM_FACES_C_DIM, get_tile_params
from helpers.tilize_untilize import tilize_block, untilize_block

# Tiles are 32 columns wide: 32x32 (4 faces) or a 16x32 tiny tile (2 faces, one face-row).
TILE_DIM = 32

# Inputs are always bf16 (the op's contract); only the DEST/output precision varies.
FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
]

# REINIT_MODE C++ selector: 0 = plain init, 1 = reinit_short, 2 = reinit_minimal,
# 3 = reinit (addrmod-only, all four; runtime only).
_REINIT_DEFINE = {"none": 0, "short": 1, "minimal": 2, "full": 3}

# CLOBBER_OP C++ selector: op run between init and reinit to overwrite the reduce config,
# so the reinit path must actually restore it (reconfig-escape guard).
#   0 = none.
#   1 = eltwise binary (ELWADD) init — clobbers ALL addrmods (incl. ADDR_MOD_3) + the MOP;
#       paired with reinit_short (which reprograms the MOP and all addrmods).
#   2 = scramble ADDR_MOD_1/2/6 only, preserving ADDR_MOD_3 + MOP; paired with reinit_minimal
#       (which restores only 1/2/6 and relies on 3/MOP being intact, as matmul/sub_exp do).
#   3 = scramble ADDR_MOD_1/2/3/6 (every addrmod the reduce consumes), preserving the MOP +
#       replay buffer; paired with the addrmod-only reinit ("full"), which reprograms exactly
#       those four and nothing else.
_CLOBBER_DEFINE = {"none": 0, "eltwise": 1, "minimal_safe": 2, "addrmod_all": 3}

# The clobber must match the reinit's restore contract, or the reduce hangs.
_CLOBBER_FOR_REINIT = {
    "short": "eltwise",
    "minimal": "minimal_safe",
    "full": "addrmod_all",
}

# Shared with perf_reduce_block_max.py. Production SDPA reduces blocks of 16-64 tiles
# (the MOP outer loop); the runtime family stops at 32. 3 is the odd width.
BLOCK_CT_DIMS = [1, 2, 3, 4, 8, 16, 32, 64]
BLOCK_CT_DIMS_RUNTIME = [1, 2, 3, 4, 8, 16, 32]

# Block reduces per dest section. indexer_score folds up to 8 blocks of 4 tiles into
# DEST[0..7] per acquire; SDPA reduces each Sq row of a chunk into its own DEST tile.
ROWS_PER_DEST = [1, 2, 4, 8]
# Block widths that also sweep rows_per_dest > 1: indexer_score's block_tiles and an SDPA
# chunk width. The other widths stay at one reduce per section.
ROWS_PER_DEST_CT_DIMS = (4, 16)
DEST_SYNCS = [DestSync.Half, DestSync.Full]


def rows_per_dest_for(formats, block_ct_dim, dest_sync):
    """rows_per_dest values for one block width, capped at the tiles one dest section holds."""
    if block_ct_dim not in ROWS_PER_DEST_CT_DIMS:
        return [1]
    capacity = max_dest_tiles(dest_acc_for(formats.output_format), dest_sync)
    return [rows for rows in ROWS_PER_DEST if rows <= capacity]


def rows_per_dest_half_sync(formats, block_ct_dim):
    """rows_per_dest for the compile-time family, which runs at DestSync.Half."""
    return rows_per_dest_for(formats, block_ct_dim, DestSync.Half)


# Largest bf16 below 1.0 (0x3F7F, 0.99609375): the top of the distinct-value stimulus.
# Every A value stays below scaler B (1.0), so a read of B raises the row max and fails.
_BF16_BELOW_ONE_BITS = 0x3F7F
# 64 tiles of 32 columns. The patterns then end at 0x3780 (about 1.5e-5), still normal.
_MAX_DISTINCT_BF16 = 2048


def _distinct_bf16_values(count):
    """``count`` distinct, ascending bf16 values, the consecutive bit patterns that end
    just below 1.0.

    bf16 holds integers exactly only through 256, so an integer ramp would repeat
    values past 8 tiles. Consecutive bit patterns are exact in bf16 and fp32.
    """
    assert 0 < count <= _MAX_DISTINCT_BF16, f"{count} columns, max {_MAX_DISTINCT_BF16}"
    bits = torch.arange(
        _BF16_BELOW_ONE_BITS - count + 1, _BF16_BELOW_ONE_BITS + 1, dtype=torch.int32
    )
    return bits.to(torch.int16).view(torch.bfloat16)


def _max_tile_for_row(row, tile_rows, block_ct_dim):
    """Tile that holds row ``row``'s max.

    Only column [0] (the row max) is checked, so a tile that holds no row max can be
    dropped without failing. When the block has at most ``tile_rows`` tiles, every tile
    holds at least one row max. Wider blocks spread the row maxes evenly from the first
    to the last tile, so a dropped first or last tile still fails.
    """
    if block_ct_dim <= tile_rows:
        return row % block_ct_dim
    return row * (block_ct_dim - 1) // (tile_rows - 1)


def block_max_tile_dimensions(formats):
    """Tile shapes for one block-max format.

    A 32-bit Dest does not support the 16x32 tiny tile, so fp32-dest stays at 32x32.
    16x32 (two faces) is Blackhole-only: Wormhole unpack still hardcodes ``y_dim = 4``
    and strides a full 32x32 tile between block tiles.
    """
    if dest_acc_for(formats.output_format) == DestAccumulation.Yes:
        return [[32, 32]]
    if get_chip_architecture() != ChipArchitecture.BLACKHOLE:
        return [[32, 32]]
    return [[32, 32], [16, 32]]


def _run_reduce_block_max(
    formats,
    block_ct_dim,
    use_runtime=False,
    reinit="none",
    clobber="none",
    respect_trigger=False,
    overlap_first_half=False,
    expect_mismatch=False,
    expected_nondeterministic=False,
    tile_dimensions=None,
    rows_per_dest=1,
    dest_sync=DestSync.Half,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    """Run one reduce_block_max_row variant.

    Functional runs validate column [0] against golden with an exact compare.
    ``is_perf=True`` returns after ``configuration.run(perf_report)`` and does not
    check golden. ``respect_trigger`` and ``overlap_first_half`` must stay false on
    that path: the pack thread posts those semaphores once, before the loop, so
    repeating the unpack/math body ``loop_factor`` times with either flag set
    deadlocks or skews the measurement.

    ``tile_dimensions`` is [32, 32] (four faces, the default) or [16, 32] (two faces, Blackhole
    bf16 only); ``num_faces`` follows from it. ``loop_factor``
    repeats the TILE_LOOP body (1 for functional, 32 for perf). ``run_types`` selects
    the perf pipeline modes; functional runs use ``L1_TO_L1``.

    ``rows_per_dest`` reduces that many independent blocks into DEST[0..rows_per_dest)
    in one dest section and packs one result tile per block. ``dest_sync`` selects the
    math/pack handshake.

    ``expect_mismatch`` inverts the verdict: the run must diverge from golden. Used by
    the negative controls, which pin that a clobber left un-repaired really does corrupt
    the reduce (so the reinit cases are not passing for free).

    ``expected_nondeterministic`` exempts the variant from the --bit-exact-runs
    determinism check: a run with a deliberately corrupt HW config leaves DEST
    addressing undefined, so its output is not bit-reproducible by contract (and is
    arch-dependent: stable on Wormhole, a coin-flip on Blackhole). The single-run
    functional check above still applies.
    """
    if rows_per_dest > 1 and respect_trigger:
        raise AssertionError(
            "respect_trigger covers one reduce per section; the pack thread posts its "
            "tokens once"
        )
    if is_perf and (respect_trigger or overlap_first_half):
        raise AssertionError(
            "perf only covers respect_trigger=False and overlap_first_half=False; "
            "the pack thread posts those semaphores once"
        )

    dest_acc = dest_acc_for(formats.output_format)
    tile_dimensions = list(tile_dimensions or [2 * MAX_FACE_R_DIM, TILE_DIM])
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dimensions)
    assert face_r_dim == MAX_FACE_R_DIM and num_faces_c_dim == MAX_NUM_FACES_C_DIM
    num_faces = num_faces_r_dim * num_faces_c_dim
    tile_rows = tile_dimensions[0]
    elements_per_tile = tile_rows * TILE_DIM

    # One permutation of `width` distinct bf16 values per row, all below 1.0. Row r's
    # max sits in a random column of tile _max_tile_for_row(r), so a dropped tile or a
    # read of scaler B (1.0, above every A value) changes column [0]. Block b (one tile
    # row of operand A) leaves out the b largest values, so every block has its own max
    # and a reduce that reads the wrong block fails.
    width = block_ct_dim * TILE_DIM
    dimensions = [tile_rows * rows_per_dest, width]
    all_values = _distinct_bf16_values(width + rows_per_dest - 1)
    rows = []
    for block in range(rows_per_dest):
        first = rows_per_dest - 1 - block
        values = all_values[first : first + width]
        for row in range(tile_rows):
            perm = torch.randperm(width)
            max_col = _max_tile_for_row(row, tile_rows, block_ct_dim) * TILE_DIM
            max_col += int(torch.randint(TILE_DIM, ()))
            # Swap the max (index width - 1) into max_col.
            at_max = int((perm == width - 1).nonzero())
            perm[at_max], perm[max_col] = perm[max_col].clone(), perm[at_max].clone()
            rows.append(values[perm])
    src_A_rowmajor = torch.stack(rows).reshape(-1)

    # Canonical golden: the established fuser oracle for this op. Returns a row-major
    # tensor with the per-row max in column [0], every other column 0.
    generate_golden = get_golden_generator(ReduceBlockMaxRowGolden)
    golden_flat = generate_golden(
        src_A_rowmajor.clone(), block_ct_dim, formats.output_format, dimensions
    )

    # Device operand is tilized per tile (the layout the C++ reads from L1).
    src_A = tilize_block(
        src_A_rowmajor,
        dimensions,
        formats.input_format,
        num_faces=num_faces,
        tile_dimensions=tile_dimensions,
    ).flatten()
    # Scaler B: a single tile of 1.0 (F0 holds the scaler; the op multiplies by it).
    src_B = torch.ones(elements_per_tile, dtype=torch.bfloat16)

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    templates = [
        REDUCE_BLOCK_CT_DIM(block_ct_dim),
        USE_RUNTIME(use_runtime),
        REINIT_MODE(_REINIT_DEFINE[reinit]),
        CLOBBER_OP(_CLOBBER_DEFINE[clobber]),
        RESPECT_TRIGGER(respect_trigger),
        OVERLAP_FIRST_HALF(overlap_first_half),
        REDUCE_ROWS_PER_DEST(rows_per_dest),
        DEST_SYNC(dest_sync),
    ]
    runtimes = [
        TILE_COUNT(block_ct_dim * rows_per_dest),
        NUM_FACES_R_DIM(num_faces_r_dim, num_faces_r_dim),
        NUM_FACES_C_DIM(MAX_NUM_FACES_C_DIM),
        LOOP_FACTOR(loop_factor),
    ]
    config_kwargs = (
        {} if is_perf else {"expected_nondeterministic": expected_nondeterministic}
    )
    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types or [PerfRunType.L1_TO_L1],
        test_config_kwargs=dict(
            test_name="sources/reduce_block_max_test.cpp",
            formats=formats,
            templates=templates,
            runtimes=runtimes,
            variant_stimuli=StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=block_ct_dim * rows_per_dest,
                tile_count_B=1,
                tile_count_res=rows_per_dest,
                num_faces=num_faces,
                tile_dimensions=tile_dimensions,
                use_dense_tile_dimensions=True,
                sfpu=False,
            ),
            dest_acc=dest_acc,
            **config_kwargs,
        ),
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    assert len(res_from_L1) == rows_per_dest * elements_per_tile, (
        f"Expected {rows_per_dest} {elements_per_tile}-element output tile(s), "
        f"got {len(res_from_L1)} elements"
    )

    golden_rowmajor = golden_flat.reshape(dimensions)
    res_tiles = torch.tensor(res_from_L1, dtype=torch.float32).reshape(
        rows_per_dest, elements_per_tile
    )

    # Untilize each device output tile (one per block) to row-major so both sides
    # share layout.
    res = torch.cat(
        [
            untilize_block(
                tile,
                formats.output_format,
                dimensions=tile_dimensions,
                tile_dimensions=tile_dimensions,
                num_faces=num_faces,
            )
            for tile in res_tiles
        ]
    )

    # Only column [0] of each physical row is defined (the row-max); the packer's
    # REDUCE_ROW mask leaves every other lane unspecified. The stimulus is a permutation
    # of distinct bf16 values, each exact in the output format, so column [0] must match
    # exactly; a tolerance would hide a bad stride.
    mismatches = [
        (pr, float(res[pr, 0]), float(golden_rowmajor[pr, 0]))
        for pr in range(dimensions[0])
        if float(res[pr, 0]) != float(golden_rowmajor[pr, 0])
    ]

    if expect_mismatch:
        assert mismatches, (
            "expected the un-repaired clobber to corrupt the reduce, but every row "
            f"matched golden (block_ct_dim={block_ct_dim}, reinit={reinit}, "
            f"clobber={clobber}); this negative test is no longer meaningful"
        )
        return

    if mismatches:
        pr, d, g = mismatches[0]
        raise AssertionError(
            f"reduce_block_max_row mismatch at row {pr}: device={d} golden={g} "
            f"(block_ct_dim={block_ct_dim}, rows_per_dest={rows_per_dest}, "
            f"dest_sync={dest_sync.name}, {len(mismatches)} row(s) off)"
        )


# Math fidelity is intentionally not swept: reduce_block_max_row is a pure MAX pool
# (scaler fixed at 1.0) and the reduce LLKs take no fidelity template, so HiFi2/HiFi4
# would produce identical kernels.


@parametrize(
    formats=FORMATS,
    block_ct_dim=BLOCK_CT_DIMS,
    tile_dimensions=block_max_tile_dimensions,
    rows_per_dest=rows_per_dest_half_sync,
)
def test_reduce_block_max(formats, block_ct_dim, tile_dimensions, rows_per_dest):
    """Compile-time block_ct_dim sweep, bf16 and fp32-dest, at DestSync.Half.

    32x32 on both arches. 16x32 bf16 is Blackhole-only.
    """
    _run_reduce_block_max(
        formats,
        block_ct_dim,
        tile_dimensions=tile_dimensions,
        rows_per_dest=rows_per_dest,
    )


@parametrize(
    formats=FORMATS,
    block_ct_dim=BLOCK_CT_DIMS_RUNTIME,
    tile_dimensions=block_max_tile_dimensions,
    dest_sync=DEST_SYNCS,
    rows_per_dest=rows_per_dest_for,
)
def test_reduce_block_max_runtime(
    formats, block_ct_dim, tile_dimensions, dest_sync, rows_per_dest
):
    """Runtime (dynamic block_ct_dim) path, including the Blackhole 16x32 sweep."""
    _run_reduce_block_max(
        formats,
        block_ct_dim,
        use_runtime=True,
        tile_dimensions=tile_dimensions,
        rows_per_dest=rows_per_dest,
        dest_sync=dest_sync,
    )


# compile-time reduce_block_max_row reinit is a Blackhole-only lib path
@blackhole_only
@parametrize(
    formats=FORMATS,
    block_ct_dim=[2, 4],
    reinit=["short", "minimal"],
)
def test_reduce_block_max_reinit(formats, block_ct_dim, reinit):
    """Reinit / reprogram after a clobbering op (reconfig-escape guard).

    A clobber runs between init and reinit to overwrite the reduce config, then the
    reinit must restore it for the reduce to match golden. The clobber matches each
    reinit's restore contract (``_CLOBBER_FOR_REINIT``):
      * reinit_short pairs with an eltwise binary op (reprograms all addrmods + MOP,
        as matmul / sub_exp do in the SDPA inner loop);
      * reinit_minimal pairs with ``minimal_safe`` (an ADDR_MOD_1/2/6-only scramble
        leaving ADDR_MOD_3 + MOP intact — the narrow escape it expects).

    Compile-time short/minimal reinit lib fns are Blackhole-only; skip on WH.
    """
    _run_reduce_block_max(
        formats, block_ct_dim, reinit=reinit, clobber=_CLOBBER_FOR_REINIT[reinit]
    )


@parametrize(
    formats=FORMATS,
    block_ct_dim=[2, 4],
    reinit=["short", "minimal", "full"],
)
def test_reduce_block_max_reinit_runtime(formats, block_ct_dim, reinit):
    """Runtime reinit paths: reinit_short_runtime and reinit_runtime on both arches;
    reinit_minimal_runtime is a Blackhole-only lib fn.

    full is _llk_math_reduce_block_max_row_reinit_runtime_, the addrmod-only
    re-arm that reprograms all four addrmods the reduce consumes (ADDR_MOD_1/2/3/6) and
    nothing else. Its clobber (addrmod_all) scrambles exactly those four and leaves
    the MOP intact, so dropping any one of them from the lib fn breaks this test.
    """
    if reinit == "minimal" and get_chip_architecture() != ChipArchitecture.BLACKHOLE:
        pytest.skip(
            "runtime reduce_block_max_row reinit_minimal is a Blackhole-only lib path"
        )
    _run_reduce_block_max(
        formats,
        block_ct_dim,
        use_runtime=True,
        reinit=reinit,
        clobber=_CLOBBER_FOR_REINIT[reinit],
    )


@parametrize(
    block_ct_dim=[2, 4],
    reinit=["none", "minimal"],
)
def test_reduce_block_max_reinit_negative_control(block_ct_dim, reinit):
    """Negative control for the `addrmod_all` clobber, so the reinit cases above
    cannot silently go vacuous.

    The clobber zeroes ADDR_MOD_1/2/3/6, which only reinit_runtime ("full")
    reprograms in full. This test pins that the escape is real:
      * `none`: clobber with no re-arm at all must diverge from golden;
      * `minimal`: reinit_minimal_runtime restores 1/2/6 but deliberately not
        ADDR_MOD_3, so it must also diverge. If it ever passed, the "full" case would
        no longer prove that reinit_runtime restores ADDR_MOD_3.

    bf16 only: the escape is a DEST addressing failure, independent of DEST precision.
    """
    if reinit == "minimal" and get_chip_architecture() != ChipArchitecture.BLACKHOLE:
        pytest.skip(
            "runtime reduce_block_max_row reinit_minimal is a Blackhole-only lib path"
        )
    _run_reduce_block_max(
        FORMATS[0],
        block_ct_dim,
        use_runtime=True,
        reinit=reinit,
        clobber="addrmod_all",
        expect_mismatch=True,
        expected_nondeterministic=True,
    )


# block_ct_dim must be even: respect_trigger splits the unpack MOP into two half-block
# runs (outerloop = block_ct_dim / 2), so an odd width would drop a tile.
@parametrize(
    formats=FORMATS,
    block_ct_dim=[2, 4, 8],
)
def test_reduce_block_max_trigger(formats, block_ct_dim):
    """Compile-time trigger handshake: the unpack splits the block reduce into two
    half-width MOP runs separated by a HW semaphore wait on FPU_SFPU, with the PACK
    thread posting the data-ready token. Validates split-MOP Z-counter continuity and
    semaphore post/wait/get balance; the reduce must still match golden. Both arches."""
    _run_reduce_block_max(formats, block_ct_dim, respect_trigger=True)


@parametrize(
    formats=FORMATS,
    block_ct_dim=[2, 4, 8],
    overlap_first_half=[False, True],
)
def test_reduce_block_max_trigger_runtime(formats, block_ct_dim, overlap_first_half):
    """Runtime trigger handshake. overlap_first_half switches run()#1's gate from
    FPU_SFPU to the early UNPACK_MATH_DONE token (so the first-half reduce overlaps
    the second-half pack); the PACK thread posts both tokens. Both arches."""
    _run_reduce_block_max(
        formats,
        block_ct_dim,
        use_runtime=True,
        respect_trigger=True,
        overlap_first_half=overlap_first_half,
    )
