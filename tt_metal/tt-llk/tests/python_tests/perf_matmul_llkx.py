# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Matmul LLK space beyond ttnn (ops/blackhole/matmul/llk_space_1029.md): what the LLK API takes on Blackhole and no ttnn matmul reaches, over the matmul format and mode cells.
New formats: Float16 and Bfp8 (5 bit exponent family), Bfp2_b, and Int8 / UInt8 with a 32 bit integer DEST, crossed over sync, dest accumulate and fidelity at the grid's k classes 1, 3 and 8 and four shapes per cell.
New modes over the grid's 1024 format cells: static throttle 2 and 3 and in1 transpose, on the matmul test body (32x32 tiles, packer L1 accumulate off). Rows whose key the 34053-row sweep already runs are left out (llkx_in_sweep.json).
Staged, not enabled (_FAMS1 leaves them out): the FPU / packer / both stochastic rounding rows (family S). Not present: the math matmul test body (DEST base offsets, tile shapes).
SrcA is input_format (unpacker 0, matmul in1), SrcB is input_format_B (unpacker 1, matmul in0). Shapes and representatives are drawn by a fixed hash of the cell name so the ids stay stable.
"""

from typing import Callable, List, Union

import pytest
from helpers.format_config import DataFormat, FormatConfig, is_dest_acc_needed
from helpers.golden_generators import TILE_DIM
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    Transpose,
)
from helpers.matmul_sweep import (
    DEST_RT_CT_BLOCKS,
    generate_tile_dims,
    matmul_fits_l1,
    matmul_pack_form,
    mid_fill_rt_ct_pairs,
    unpack_matmul_fits_perf_ring,
)
from helpers.param_config import (
    DEST_SYNC_TILE_LIMITS,
    parametrize,
)
from helpers.perf.core import ALL_PERF_RUN_TYPES, PerfConfig
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_FORM_KEYS,
    MATMUL_K_LOOP,
    MATMUL_PACK_BLOCK,
    MATMUL_PHASE_ELIDE,
    MATMUL_REUSE_DIR,
    MATMUL_ROW_END_FOLD,
    MATMUL_ROW_MOP,
    MATMUL_STREAM_NARROW,
    MATMUL_STREAM_Z,
    MATMUL_UNPACK_TTSYNC,
    NUM_FACES,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
)

pytestmark = pytest.mark.llk_sweep
LLK_SWEEP_KEEP = frozenset(  # ids kept besides the thin subset: one per value of each swept dimension the subset misses
    [
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Bfp2_b,out:Float16], <DestAccumulation.Yes: True>, <DestSync.Half: 'SyncHalf'>, ([32, 32], [32, 32]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Bfp2_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 32], [32, 448]), <MathFidelity.HiFi2: 2>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Bfp4_b,out:Float32], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 96], [96, 256]), <MathFidelity.HiFi2: 2>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Bfp8_b,out:Bfp4_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([224, 32], [32, 64]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Bfp8_b,out:Float32], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 256], [256, 160]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Float16_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([480, 32], [32, 32]), <MathFidelity.HiFi3: 3>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Float16_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 32], [32, 288]), <MathFidelity.HiFi3: 3>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Float16_b,out:Float32], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([448, 32], [32, 32]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Float32,out:Bfp4_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([160, 96], [96, 96]), <MathFidelity.HiFi2: 2>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Float32,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 32], [32, 192]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp2_b,B:Float32,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 32], [32, 352]), <MathFidelity.HiFi2: 2>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp4_b,B:Bfp2_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 32], [32, 128]), <MathFidelity.HiFi3: 3>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp4_b,B:Bfp4_b,out:Float32], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 256], [256, 224]), <MathFidelity.LoFi: 0>, 2, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp4_b,B:Float16_b,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([128, 32], [32, 64]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp4_b,B:Float32,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 32], [32, 320]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8,B:Bfp8,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([96, 32], [32, 160]), <MathFidelity.HiFi2: 2>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8,B:Bfp8,out:Float32], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 32], [32, 480]), <MathFidelity.HiFi2: 2>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8,B:Float16,out:Bfp8], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 96], [96, 352]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8,B:Float16,out:Float16], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 96], [96, 288]), <MathFidelity.HiFi2: 2>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8_b,B:Bfp2_b,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 96], [96, 320]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8_b,B:Bfp2_b,out:Bfp4_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([96, 32], [32, 128]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8_b,B:Bfp2_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 96], [96, 480]), <MathFidelity.HiFi3: 3>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8_b,B:Bfp2_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([128, 96], [96, 64]), <MathFidelity.HiFi4: 4>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 32], [32, 192]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8_b,B:Bfp8_b,out:Float32], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([320, 32], [32, 32]), <MathFidelity.LoFi: 0>, 0, <Transpose.Yes: True>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Bfp8_b,B:Float32,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([128, 32], [32, 64]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16,B:Bfp8,out:Bfp8], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([160, 32], [32, 64]), <MathFidelity.HiFi4: 4>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16,B:Bfp8,out:Float16], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([160, 96], [96, 64]), <MathFidelity.HiFi4: 4>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16,B:Bfp8,out:Float16], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 32], [32, 160]), <MathFidelity.HiFi2: 2>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16,B:Bfp8,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([32, 256], [256, 288]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16,B:Float16,out:Bfp8], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 32], [32, 224]), <MathFidelity.HiFi4: 4>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16,B:Float16,out:Bfp8], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([96, 96], [96, 96]), <MathFidelity.HiFi2: 2>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16,B:Float16,out:Float16], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([96, 32], [32, 96]), <MathFidelity.HiFi3: 3>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16,B:Float16,out:Float32], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([192, 32], [32, 64]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16_b,B:Bfp2_b,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([64, 96], [96, 64]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16_b,B:Bfp2_b,out:Bfp4_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 32], [32, 256]), <MathFidelity.HiFi2: 2>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16_b,B:Bfp2_b,out:Bfp8_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([32, 32], [32, 64]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16_b,B:Bfp2_b,out:Float16_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([64, 32], [32, 128]), <MathFidelity.HiFi4: 4>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16_b,B:Bfp4_b,out:Bfp4_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([128, 32], [32, 96]), <MathFidelity.LoFi: 0>, 0, <Transpose.Yes: True>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float16_b,B:Float16_b,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 256], [256, 256]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float32,B:Bfp2_b,out:Float32], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 32], [32, 192]), <MathFidelity.HiFi3: 3>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float32,B:Bfp4_b,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([256, 32], [32, 32]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float32,B:Bfp8_b,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([256, 32], [32, 64]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float32,B:Float16_b,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Full: 'SyncFull'>, ([64, 96], [96, 224]), <MathFidelity.HiFi3: 3>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Float32,B:Float32,out:Bfp2_b], <DestAccumulation.No: False>, <DestSync.Half: 'SyncHalf'>, ([224, 32], [32, 32]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
        "test_perf_matmul_llkx[case:(InputOutputFormat[A:Int8,B:Int8,out:Int32], <DestAccumulation.Yes: True>, <DestSync.Half: 'SyncHalf'>, ([32, 32], [32, 32]), <MathFidelity.LoFi: 0>, 0, <Transpose.No: False>, None)]",
    ]
)

# Cold start, functional-max inner dim, and reuse/bandwidth.
KT_DIMS = [1, 4, 32]
DEST_SYNC_MODES = [DestSync.Half, DestSync.Full]


def dest_corner_mn(max_tiles: int) -> List[tuple]:
    """1×1, dest-fill vectors/square, dest occupancy blocks, and half-dest mid-fill when they fit."""
    square = int(max_tiles**0.5)
    corners = [(1, 1), (1, max_tiles), (max_tiles, 1), (square, square)]
    corners.extend((rt, ct) for rt, ct in DEST_RT_CT_BLOCKS if rt * ct <= max_tiles)
    corners.extend(mid_fill_rt_ct_pairs(max_tiles))
    return list(dict.fromkeys(corners))


def generate_dest_corner_combinations(max_tiles: int, kt_dims=KT_DIMS) -> List[tuple]:
    return [
        (
            [mt_dim * TILE_DIM, kt_dim * TILE_DIM],
            [kt_dim * TILE_DIM, nt_dim * TILE_DIM],
        )
        for mt_dim, nt_dim in dest_corner_mn(max_tiles)
        for kt_dim in kt_dims
        if unpack_matmul_fits_perf_ring(mt_dim, nt_dim, kt_dim)
    ]


def matmul_combos(
    formats: List[FormatConfig],
    dest_acc: Union[
        List[DestAccumulation], Callable[[FormatConfig], List[DestAccumulation]]
    ],
):
    def _acc_modes(fmt: FormatConfig) -> List[DestAccumulation]:
        return dest_acc(fmt) if callable(dest_acc) else dest_acc

    def _dest_bank_max_tiles(
        format: FormatConfig, dest_acc: DestAccumulation, dest_sync: DestSync
    ):
        capacity_divisor = (
            2 if is_dest_acc_needed(format) or dest_acc == DestAccumulation.Yes else 1
        )
        return DEST_SYNC_TILE_LIMITS[dest_sync] // capacity_divisor

    unique_max_tiles = set(
        _dest_bank_max_tiles(fmt, acc, sync)
        for fmt in formats
        for acc in _acc_modes(fmt)
        for sync in DEST_SYNC_MODES
    )
    dimensions = {
        max_tiles: generate_dest_corner_combinations(max_tiles, kt_dims=KT_DIMS)
        for max_tiles in unique_max_tiles
    }

    return [
        (format, accumulation, dest_sync, dims)
        for format in formats
        for accumulation in _acc_modes(format)
        for dest_sync in DEST_SYNC_MODES
        for dims in dimensions[_dest_bank_max_tiles(format, accumulation, dest_sync)]
    ]


import json
import os

import pytest
from conftest import skip_for_wormhole
from helpers.format_config import DataFormat, InputOutputFormat, is_dest_acc_needed
from helpers.golden_generators import TILE_DIM
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    StochasticRounding,
)
from helpers.matmul_sweep import (
    DEST_RT_CT_BLOCKS,
    generate_tile_dims,
    matmul_pack_form,
    mid_fill_rt_ct_pairs,
)
from helpers.param_config import DEST_SYNC_TILE_LIMITS
from helpers.perf.core import PerfConfig
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_FORM_KEYS,
    MATMUL_K_LOOP,
    MATMUL_PACK_BLOCK,
    MATMUL_PHASE_ELIDE,
    MATMUL_REUSE_DIR,
    MATMUL_ROW_END_FOLD,
    MATMUL_ROW_MOP,
    MATMUL_STOCH_RND,
    MATMUL_STREAM_NARROW,
    MATMUL_STREAM_Z,
    NUM_FACES,
    PACK_SRC_FROM_OUTPUT,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
)

_F = {
    "F16b": DataFormat.Float16_b,
    "B8": DataFormat.Bfp8_b,
    "B4": DataFormat.Bfp4_b,
    "F32": DataFormat.Float32,
    "F16a": DataFormat.Float16,
    "B8a": DataFormat.Bfp8,
    "B2": DataFormat.Bfp2_b,
    "I8": DataFormat.Int8,
    "U8": DataFormat.UInt8,
    "I32": DataFormat.Int32,
}
_OLD = ("F16b", "B8", "B4", "F32")
_B_FAM = ("F16b", "B8", "B4", "B2", "F32")
_A_FAM = ("F16a", "B8a")
_FIDS = ("LoFi", "HiFi2", "HiFi3", "HiFi4")
_CAP = {("H", "N"): 8, ("H", "Y"): 4, ("F", "N"): 16, ("F", "Y"): 8}
_KT = (1, 3, 8)
_SR = ("Fpu", "Pack", "All")
_SRCODE = {
    StochasticRounding.Fpu: 1,
    StochasticRounding.Pack: 2,
    StochasticRounding.All: 3,
}  # loop_factor 65, 66, 67 tells the rows apart in the csv (no column carries the mode)
_SRV = {
    "Fpu": StochasticRounding.Fpu,
    "Pack": StochasticRounding.Pack,
    "All": StochasticRounding.All,
}
_FAMS1 = "NTR"
# The golden modules import this module for its tables and formats, so a missing list does not skip the module: it reads every row and the perf test skips
_SWEEP_LIST = os.path.join(os.path.dirname(__file__), "llkx_in_sweep.json")
_NO_SWEEP_LIST = not os.path.exists(_SWEEP_LIST)
_EXCL = set() if _NO_SWEEP_LIST else set(json.load(open(_SWEEP_LIST)))


def _hash(tag):
    return sum((i + 1) * ord(c) for i, c in enumerate(tag))


def _shapes(cap, kt):
    """(rt, ct) with rt*ct within cap and the last in0 tile ((rt-1)*kt) and last in1 tile (ct-1) inside the 16 tile perf ring."""
    return [
        (h, w)
        for h in range(1, cap + 1)
        for w in range(1, cap + 1)
        if h * w <= cap and (h - 1) * kt < 16 and w - 1 < 16
    ]


def _four(cap, kt, tag):
    """four representatives of the shapes at k tile count kt: 1x1, the widest row, the tallest column, one hashed."""
    sh = _shapes(cap, kt)
    out = [
        (1, 1),
        (1, cap),
        max(sh, key=lambda s: (s[0], -s[1])),
        sh[_hash(tag + "s%d" % kt) % len(sh)],
    ]
    return list(dict.fromkeys(out))


def _one(cap, kt, tag):
    sh = _shapes(cap, kt)
    return sh[_hash(tag + "o%d" % kt) % len(sh)]


def _new_cells():
    """(a, b, o, acc) of the new formats: A family operands, Bfp2_b operands and outputs, integer operands (32 bit DEST only), 16 bit outputs of block float and 32 bit operands."""
    cells = []
    for a in _A_FAM:
        for b in _A_FAM:
            for o in ("F16a", "B8a", "F32", "F16b"):
                cells += [(a, b, o, "N"), (a, b, o, "Y")]
    for a in _B_FAM:
        for b in _B_FAM:
            if "B2" not in (a, b):
                continue
            for o in _B_FAM:
                cells += [(a, b, o, "N"), (a, b, o, "Y")]
    for a in _OLD:
        for b in _OLD:
            cells += [(a, b, "B2", "N"), (a, b, "B2", "Y")]
    for x in _B_FAM:
        cells.append((x, x, "F16a", "Y"))
    for x in ("I8", "U8"):
        cells.append((x, x, "I32", "Y"))
    return cells


def _is_new(c):
    return (
        c[0] in ("F16a", "B8a", "B2", "I8", "U8")
        or c[1] in ("F16a", "B8a", "B2", "I8", "U8")
        or c[2] in ("F16a", "B8a", "B2", "I32")
    )


def _fn1_rows():
    """Rows (fam, a, b, o, acc, sy, fi, rt, ct, kt, thr, tr, sr) of the matmul test body."""
    rows = []
    for a, b, o, acc in _new_cells():
        for sy in "HF":
            for fi in _FIDS:
                cell = (a, b, o, acc, sy, fi)
                tag = "".join(cell)
                cap = _CAP[(sy, acc)]
                for kt in _KT:
                    sh = (
                        [_one(cap, kt, tag)]
                        if "B2" in (a, b, o)
                        and not (a in _A_FAM or o in ("F16a", "B8a"))
                        else _four(cap, kt, tag)
                    )
                    rows += [("N", *cell, h, w, kt, 0, 0, "") for h, w in sh]
    for a in _OLD:
        for b in _OLD:
            for o in _OLD:
                for acc in "NY":
                    for sy in "HF":
                        for fi in _FIDS:
                            cell = (a, b, o, acc, sy, fi)
                            tag = "".join(cell)
                            cap = _CAP[(sy, acc)]
                            for thr in (2, 3):
                                kt = _KT[_hash(tag + "K%d" % thr) % 3]
                                rows.append(
                                    (
                                        "T",
                                        *cell,
                                        *_one(cap, kt, tag + "T%d" % thr),
                                        kt,
                                        thr,
                                        0,
                                        "",
                                    )
                                )
                            for kt in _KT:
                                rows.append(
                                    (
                                        "R",
                                        *cell,
                                        *_one(cap, kt, tag + "R"),
                                        kt,
                                        0,
                                        1,
                                        "",
                                    )
                                )
                            for sr in _SR:
                                kt = _KT[_hash(tag + "S" + sr) % 3]
                                rows.append(
                                    (
                                        "S",
                                        *cell,
                                        *_one(cap, kt, tag + "S" + sr),
                                        kt,
                                        0,
                                        0,
                                        sr,
                                    )
                                )
    rows = [
        r for r in rows if r[0] in _FAMS1 and ",".join(map(str, r[1:])) not in _EXCL
    ]
    return list(dict.fromkeys(rows))


def _fmt(a, b, o):
    return (
        InputOutputFormat(_F[a], _F[o], input_format_B=_F[b])
        if a != b
        else InputOutputFormat(_F[a], _F[o], input_format_B=_F[a])
    )


def _cases():
    out = []
    for fam, a, b, o, acc, sy, fi, rt, ct, kt, thr, tr, sr in _fn1_rows():
        out.append(
            (
                _fmt(a, b, o),
                DestAccumulation.No if acc == "N" else DestAccumulation.Yes,
                DestSync.Half if sy == "H" else DestSync.Full,
                ([rt * TILE_DIM, kt * TILE_DIM], [kt * TILE_DIM, ct * TILE_DIM]),
                getattr(MathFidelity, fi),
                thr,
                Transpose.Yes if tr else Transpose.No,
                _SRV.get(sr),
            )
        )
    return out


@pytest.mark.perf
@pytest.mark.skipif(_NO_SWEEP_LIST, reason="sweep list not present")
@skip_for_wormhole
@parametrize(case=_cases())
def test_perf_matmul_llkx(
    perf_report,
    case,
):

    case = case[0] if len(case) == 1 else case
    (
        formats,
        dest_acc,
        dest_sync,
        (matrix_a, matrix_b),
        math_fidelity,
        throttle,
        transpose,
        stoch,
    ) = case

    # Calculate all matmul dimensions using helper function
    dims = generate_tile_dims((matrix_a, matrix_b))
    if not matmul_fits_l1(formats, dims.rt_dim, dims.ct_dim, dims.kt_dim):
        pytest.skip(
            f"matmul {dims.rt_dim}x{dims.ct_dim}x{dims.kt_dim} does not fit in L1"
        )

    variant_tile_count = dims.rt_dim * dims.ct_dim * dims.kt_dim

    # cells where the keyed forms read slower than main's keep main's form (llk_matmul_forms.h matmul_grid_main_cells), as in the grid modules
    from helpers.matmul_prod_keys import grid_main_cell

    main_form = grid_main_cell(
        math_fidelity,
        dest_sync == DestSync.Half,
        dest_acc == DestAccumulation.Yes,
        formats.input_format,
        formats.input_format_B,
        formats.output_format,
        dims.rt_dim,
        dims.ct_dim,
        dims.kt_dim,
        throttle,
        False,
        1,
    )
    form_keys = [
        k.with_block(dims.ct_dim, dims.rt_dim, dims.kt_dim, dest_acc, throttle, False)
        for k in MATMUL_FORM_KEYS.for_block(
            formats,
            dims.kt_dim,
            dims.ct_dim,
            dims.rt_dim,
            math_fidelity=math_fidelity,
            dest_sync=dest_sync,
            dest_acc=dest_acc,
            unfuse_one_tile=True,
            throttle=throttle,
        )
    ]
    if main_form:
        for k in form_keys:
            k.keep_flip = False
            k.unfused_post = False
            k.force_form = ""
    pack_block = MATMUL_PACK_BLOCK(
        matmul_pack_form(
            formats,
            dest_sync,
            math_fidelity,
            dims.rt_dim,
            dims.ct_dim,
            dims.kt_dim,
            throttle=throttle,
        )
    )
    main_templates = [
        PACK_SRC_FROM_OUTPUT(),
        *form_keys,
        pack_block,
        *([MATMUL_STOCH_RND(stoch)] if stoch is not None else []),
    ]

    keyed_templates = [
        PACK_SRC_FROM_OUTPUT(),
        *MATMUL_PHASE_ELIDE.for_block(formats, math_fidelity, dest_acc, throttle),
        *MATMUL_STREAM_NARROW.for_block(
            formats,
            dest_acc,
            dest_sync,
            dims.ct_dim,
            dims.rt_dim,
            math_fidelity=math_fidelity,
        ),
        *MATMUL_REUSE_DIR.for_block(
            formats,
            math_fidelity,
            dims.ct_dim,
            dims.rt_dim,
            dest_sync,
            throttle=throttle,
        ),
        *MATMUL_STREAM_Z.for_block(
            formats,
            dest_acc,
            dest_sync,
            dims.ct_dim,
            dims.rt_dim,
            math_fidelity=math_fidelity,
            kt_dim=dims.kt_dim,
            throttle=throttle,
        ),
        *MATMUL_UNPACK_TTSYNC.for_block(
            formats,
            dest_acc,
            math_fidelity,
            dims.ct_dim,
            dims.rt_dim,
            dims.kt_dim,
            dest_sync,
            throttle=throttle,
        ),
        *MATMUL_K_LOOP.for_block(
            formats,
            dest_acc,
            math_fidelity,
            dims.ct_dim,
            dims.rt_dim,
            dims.kt_dim,
            throttle=throttle,
        ),
        *MATMUL_ROW_END_FOLD.for_block(dims.ct_dim, dims.rt_dim),
        *MATMUL_ROW_MOP.for_block(
            formats,
            dest_acc,
            math_fidelity,
            dest_sync,
            dims.ct_dim,
            dims.rt_dim,
            dims.kt_dim,
            throttle=throttle,
        ),
        *form_keys,
        MATMUL_PACK_BLOCK(
            matmul_pack_form(
                formats,
                dest_sync,
                math_fidelity,
                dims.rt_dim,
                dims.ct_dim,
                dims.kt_dim,
                throttle=throttle,
            )
        ),
        *([MATMUL_STOCH_RND(stoch)] if stoch is not None else []),
    ]

    configuration = PerfConfig(
        "sources/matmul_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(dest_sync),
            THROTTLE_LEVEL(throttle),
            *(main_templates if main_form else keyed_templates),
            LOOP_FACTOR(64 + _SRCODE.get(stoch, 0)),
        ],
        runtimes=[
            UNPACK_TRANS_FACES(transpose),
            NUM_FACES(),
            TILE_COUNT(variant_tile_count),
            CRK_TILE_DIMM(dims.ct_dim, dims.rt_dim, dims.kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            None,
            formats.input_format,
            None,
            formats.input_format_B,
            formats.output_format,
            tile_count_A=dims.tile_cnt_in0,
            tile_count_B=dims.tile_cnt_in1,
            tile_count_res=dims.output_tile_cnt,
        ),
        dest_acc=dest_acc,
    )

    configuration.run(perf_report)
