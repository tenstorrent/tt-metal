# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Reduce perf sweep shared by WH/BH (perf_reduce.py) and Quasar (perf_reduce_quasar.py).

Both sweeps take their formats, reduce dims, pool types and fidelities from here, so
compare_test_and_perf.py --cross-arch lines the reports up axis by axis. Rows pair
where both architectures accept the config; the rest stay one-sided:

- Blackhole only: the Bfp8_b formats.
- Quasar only: MxFp4.
"""

from .format_config import DataFormat, InputOutputFormat
from .llk_params import DestAccumulation, MathFidelity, ReduceDimension, ReducePool

PERF_TILE_COUNT = 16
# One loop_factor on every architecture, so per-tile TILE_LOOP numbers amortize the
# loop's fixed cost alike and the WH/BH and Quasar rows compare directly.
PERF_LOOP_FACTOR = 32

CORE_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
]
CORE_REDUCE_DIMS = [ReduceDimension.Row, ReduceDimension.Column]
CORE_POOL_TYPES = [ReducePool.Max, ReducePool.Sum]
CORE_TILE_DIMENSIONS = [(32, 32)]

# Formats both architectures add on top of the core.
SHARED_EXTENSION_FORMATS = [
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
]
# Block-float is WH/BH only; Quasar has no Bfp8_b.
WHBH_EXTENSION_FORMATS = SHARED_EXTENSION_FORMATS + [
    InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Bfp8_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
]
# The WH/BH functional test already runs these tiles, and Quasar sweeps them too, so
# the perf rows pair.
WHBH_EXTENSION_TILE_DIMENSIONS = [(32, 16), (16, 16), (1, 32)]
EXTENSION_POOL_TYPES = [ReducePool.Average]

PERF_POOL_TYPES = CORE_POOL_TYPES + EXTENSION_POOL_TYPES
# Models run reduce SUM/AVG at HiFi2 and HiFi3 as well as LoFi and HiFi4, so every
# fidelity phase count is measured.
PERF_MATH_FIDELITIES = [
    MathFidelity.LoFi,
    MathFidelity.HiFi2,
    MathFidelity.HiFi3,
    MathFidelity.HiFi4,
]

# Scalar reduce runs the column and row passes back to back, so one format and tile
# shape is enough to track it; it is a separate test so it is not crossed with the
# matrix. Every pool runs: Max takes the GMPOOL path, Sum and Average GAPOOL. Sum and
# Average run every fidelity on every arch so the scalar rows pair. On Quasar, HiFi2-4
# go past the functional Float16_b LoFi cap on purpose: init drops the phases Float16_b
# cannot use, so the pair shows what HiFi4 costs on WH/BH and not on Quasar.
# Production REDUCE_SCALAR folds every tile into one DEST tile, so reduce-to-one runs
# beside the per-tile pack.
SCALAR_REPRESENTATIVE = dict(
    formats=[InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)],
    dest_acc=[DestAccumulation.No],
    reduce_dim=[ReduceDimension.Scalar],
    pool_type=[ReducePool.Sum, ReducePool.Max, ReducePool.Average],
    math_fidelity=lambda pool_type: perf_math_fidelities(pool_type),
    is_reduce_to_one=[False, True],
)


# The core matrix already measures PERF_TILE_COUNT tiles; this sweep adds the other
# block lengths on one representative config.
BLOCK_LENGTH_TILE_COUNTS = [1, 8, 32]
BLOCK_LENGTH_REPRESENTATIVE = dict(
    formats=[InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)],
    dest_acc=[DestAccumulation.No],
    reduce_dim=[ReduceDimension.Row],
    pool_type=[ReducePool.Sum],
)


def reduce_to_one_modes(reduce_dim, pool_type):
    """Production REDUCE_ROW and REDUCE_COL Max/Sum fold a run of tiles into one DEST tile."""
    if reduce_dim in (ReduceDimension.Row, ReduceDimension.Column) and pool_type in (
        ReducePool.Max,
        ReducePool.Sum,
    ):
        return [False, True]
    return [False]


def perf_math_fidelities(pool_type, valid_fidelities=None):
    """GMPOOL (Max) ignores fidelity; SUM/AVG run every fidelity phase count.

    ``valid_fidelities`` caps the result to what the format supports (Quasar passes
    ``get_valid_math_fidelities(formats)``). Wrap calls in a lambda inside ``parametrize``:
    it treats every parameter name, defaulted or not, as a dependency.
    """
    if pool_type == ReducePool.Max:
        return [MathFidelity.LoFi]
    return [
        fidelity
        for fidelity in PERF_MATH_FIDELITIES
        if valid_fidelities is None or fidelity in valid_fidelities
    ]


def perf_input_dimensions(tile_dimensions, tile_cnt=PERF_TILE_COUNT):
    """Stack ``tile_cnt`` tiles vertically so every tile shape runs the same tile count."""
    return [tile_dimensions[0] * tile_cnt, tile_dimensions[1]]
