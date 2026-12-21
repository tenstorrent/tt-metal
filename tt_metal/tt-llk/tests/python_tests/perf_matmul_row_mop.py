# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import skip_for_wormhole
from helpers.format_config import DataFormat, is_dest_acc_needed
from helpers.llk_params import DestAccumulation, MathFidelity, Transpose
from helpers.matmul_sweep import (
    generate_tile_dims,
    matmul_fits_l1,
)
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES, PerfConfig
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_FORM_KEYS,
    MATMUL_ROW_MOP,
    MATMUL_STREAM_NARROW,
    NUM_FACES,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
)
from perf_matmul import matmul_block_combos

pytestmark = pytest.mark.llk_sweep
LLK_SWEEP_KEEP = frozenset(  # ids kept besides the thin subset: one per value of each swept dimension the subset misses
    [
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 512]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 512]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp8_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 512]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float16_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 512]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 512]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 512]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float16_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 512]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 512]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Bfp8_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 512]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 512]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float16_b], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([128, 128], [128, 64]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 1024], [1024, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([32, 128], [128, 256]))-math_fidelity:LoFi]",
        "test_perf_matmul_row_mop[combos:(InputOutputFormat[A:Float32,B:Float32,out:Float32], <DestAccumulation.Yes: True>, <DestSync.Full: 'SyncFull'>, ([64, 128], [128, 128]))-math_fidelity:LoFi]",
    ]
)


# Blocks every caller of the row MOP takes.
ROW_MOP_MIN_TILES = 8


def _row_mop_combos():
    combos = matmul_block_combos(
        formats=input_output_formats(
            [DataFormat.Float16_b, DataFormat.Float32, DataFormat.Bfp8_b]
        ),
        dest_acc=lambda formats: (
            [DestAccumulation.Yes]
            if is_dest_acc_needed(formats)
            else [DestAccumulation.No, DestAccumulation.Yes]
        ),
    )
    out = []
    for combo in combos:
        formats, dest_acc, dims = combo[0], combo[1], generate_tile_dims(combo[3])
        float32_from_16bit_dest = (
            formats.output_format == DataFormat.Float32
            and dest_acc == DestAccumulation.No
        )
        if (
            dims.rt_dim * dims.ct_dim >= ROW_MOP_MIN_TILES
            and dims.kt_dim > 1
            and not float32_from_16bit_dest
        ):
            out.append(combo)
    return out


@pytest.mark.perf
@skip_for_wormhole
@parametrize(
    combos=_row_mop_combos(),
    math_fidelity=[
        MathFidelity.LoFi,
        MathFidelity.HiFi2,
        MathFidelity.HiFi3,
        MathFidelity.HiFi4,
    ],
)
def test_perf_matmul_row_mop(perf_report, combos, math_fidelity):

    formats, dest_acc, dest_sync, (matrix_a, matrix_b) = combos

    dims = generate_tile_dims((matrix_a, matrix_b))
    if not matmul_fits_l1(formats, dims.rt_dim, dims.ct_dim, dims.kt_dim):
        pytest.skip(
            f"matmul {dims.rt_dim}x{dims.ct_dim}x{dims.kt_dim} does not fit in L1"
        )
    variant_tile_count = dims.rt_dim * dims.ct_dim * dims.kt_dim

    configuration = PerfConfig(
        "sources/matmul_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(dest_sync),
            THROTTLE_LEVEL(),
            MATMUL_ROW_MOP(),
            *MATMUL_STREAM_NARROW.for_block(
                formats,
                dest_acc,
                dest_sync,
                dims.ct_dim,
                dims.rt_dim,
                math_fidelity=math_fidelity,
            ),
            *MATMUL_FORM_KEYS.for_block(formats, dims.kt_dim, dims.ct_dim, dims.rt_dim),
            LOOP_FACTOR(64),
        ],
        runtimes=[
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            TILE_COUNT(variant_tile_count),
            CRK_TILE_DIMM(dims.ct_dim, dims.rt_dim, dims.kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            None,
            formats.input_format,
            None,
            formats.input_format,
            formats.output_format,
            tile_count_A=dims.tile_cnt_in0,
            tile_count_B=dims.tile_cnt_in1,
            tile_count_res=dims.output_tile_cnt,
        ),
        dest_acc=dest_acc,
    )

    configuration.run(perf_report)
