# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, DestSync
from helpers.param_config import input_output_formats

FAST_UNTILIZE_NUM_FACES = 4
FAST_UNTILIZE_FACE_R = 16
FAST_UNTILIZE_FACE_C = 16
FAST_UNTILIZE_TILE_R = 32
FAST_UNTILIZE_TILE_C = 32
FAST_UNTILIZE_TILE_FACE_ROWS = FAST_UNTILIZE_NUM_FACES * FAST_UNTILIZE_FACE_R
FAST_UNTILIZE_RT_DIMS = [1, 2, 4]
FAST_UNTILIZE_BASE_CT_DIMS = [2, 3, 4, 5, 6, 7, 8]
FAST_UNTILIZE_EXTENDED_CT_DIMS = [9, 12, 16]
FAST_UNTILIZE_CT_DIMS = FAST_UNTILIZE_BASE_CT_DIMS + FAST_UNTILIZE_EXTENDED_CT_DIMS
FAST_UNTILIZE_DIMS = [
    (rt_dim, ct_dim)
    for rt_dim in FAST_UNTILIZE_RT_DIMS
    for ct_dim in FAST_UNTILIZE_CT_DIMS
]
FAST_UNTILIZE_DEST_SYNC_MODES = [DestSync.Half, DestSync.Full]
# The kernel runs its private fast region in half-sync mode whatever the ambient
# dest_sync is (FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE), so Half and Full build the
# same kernel. Only the original functional sweeps keep both; the wide and
# skip-remap sweeps and every perf test use Half only.
FAST_UNTILIZE_HALF_DEST_SYNC = [DestSync.Half]

# Production full-row widths at rt=1 (ttnn untilize: the block is the whole row).
# Each row is many 4-tile units. With Float16_b output, pack carries the output
# Y offset across the whole 32-row chunk up to ct=132; from ct=133 it rebases the
# L1 address once per 16-row phase (llk_pack_fast_untilize.h, carry_full_chunk).
FAST_UNTILIZE_WIDE_CT_DIMS = [32, 64, 132, 133, 192]

# Production skip-remap callers (conv3d) init fast untilize after an earlier op
# configured the Dest remap. Only INIT differs, so a reduced slice is enough.
FAST_UNTILIZE_SKIP_REMAP_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float16_b),
]
FAST_UNTILIZE_SKIP_REMAP_CT_DIMS = [2, 4, 8]


def fast_untilize_formats():
    return [
        *input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
        InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float32),
        InputOutputFormat(DataFormat.Bfp4_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Bfp4_b, DataFormat.Float32),
    ]


def fast_untilize_wide_formats():
    # Production wide untilize writes Float16_b. Float32 output is left out: no
    # production caller selects it, and its doubled row stride splits phases
    # into sub-runs, which the functional fp32 regression tests cover.
    return [
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Bfp4_b, DataFormat.Float16_b),
    ]


def fast_untilize_dest_acc_modes(formats):
    if formats.output_format == DataFormat.Float32:
        return [DestAccumulation.Yes]
    return [DestAccumulation.No, DestAccumulation.Yes]
