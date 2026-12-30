# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The parked-scalar SFPU broadcast: sfpu_bcast_scalar_load + sfpu_mul_bcast_scalar. The column-broadcast
forms and the normalisations are covered by test_sfpu_binary_bcast_quasar.py."""

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    SfpuModel,
    SfpuMulBcastScalar,
    SfpuSpec,
    get_golden,
)
from helpers.llk_params import (
    DestAccumulation,
    PerfRunType,
    UnpackerEngine,
    VectorMode,
)
from helpers.param_config import InputOutputFormat, parametrize
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import skip_if_direct_golden_unsupported
from helpers.test_variant_parameters import (
    DEST_SYNC,
    NUM_FACES,
    SFPU_BCAST_SCALAR,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
)
from helpers.tile_constants import MAX_NUM_FACES, MAX_TILE_ELEMENTS
from helpers.utils import passed_test

# fp32 only (the Compute API contract of the scalar broadcast), staged with unpack_to_dest into Dest tiles 0..3.
_FORMS_CPP_SOURCE = "sources/quasar/sfpu_binary_bcast_forms_quasar_test.cpp"
_FORMS_TILE_CNT = 4
# Dest tiles of the operand roles T0..T2 and the filler tile (see the C++ header): identity, and a permutation that
# puts a data tile above the scalar tile.
_FORMS_TILE_LAYOUTS = [(0, 1, 2, 3), (2, 0, 3, 1)]
_FORMS_SPECIALS = (float("inf"), float("-inf"), float("nan"))


def _face_order_to_rows(flat):
    """One 32x32 tile in L1 face order (face-major, 16x16 faces) -> [32, 32] rows."""
    return flat.reshape(2, 2, 16, 16).permute(0, 2, 1, 3).reshape(32, 32)


def _rows_to_face_order(rows):
    """Inverse of :func:`_face_order_to_rows`."""
    return rows.reshape(2, 16, 2, 16).permute(0, 2, 1, 3).reshape(-1)


def _forms_uniform(gen, low, high):
    return torch.rand(32, 32, generator=gen, dtype=torch.float32) * (high - low) + low


def _forms_poison(rows, keep):
    """Inf / -Inf / NaN everywhere ``keep`` is False: the lanes the load must never read."""
    r = torch.arange(32).reshape(32, 1)
    c = torch.arange(32).reshape(1, 32)
    poison = torch.tensor(_FORMS_SPECIALS)[(r + c) % len(_FORMS_SPECIALS)]
    return torch.where(keep, rows, poison)


def _forms_scalar_mask():
    mask = torch.zeros(32, 32, dtype=torch.bool)
    mask[0, 0] = True
    return mask


def _forms_bits(t):
    return t.contiguous().view(torch.int32)


def _mul_bcast_scalar_golden(src_A, tile_layout, scalar_iterations, vector_mode):
    """The two data tiles after the kernel, as [row, column], as the heavyweight golden models
    them. The Simplified model agrees with Granular bit for bit and is several times faster.
    """
    data_tiles = (tile_layout[0], tile_layout[2])
    op = SfpuMulBcastScalar(
        scalar_tile=tile_layout[1],
        data_tiles=data_tiles,
        iterations=scalar_iterations,
        vector_mode=vector_mode,
    )
    packed = get_golden(SfpuSpec(op, unpack_to_dest=True), QUASAR).run(
        src_A,
        DataFormat.Float32,
        DataFormat.Float32,
        dest_acc=True,
        dest_format=DataFormat.Float32,
        sfpu_model=SfpuModel.Simplified,
    )
    tiles = packed.reshape(_FORMS_TILE_CNT, MAX_TILE_ELEMENTS)
    return [_face_order_to_rows(tiles[k]) for k in data_tiles]


def _run_sfpu_mul_bcast_scalar(
    role_rows,
    touched,
    *,
    tile_layout,
    scalar_iterations=8,
    vector_mode=VectorMode.RC,
    max_ulp=1,
    bit_exact=False,
):
    """Stage the four role tiles at ``tile_layout``, run the scalar broadcast and check both output tiles
    against the heavyweight golden.

    ``touched`` holds the lane masks the multiply should write: touched lanes are held to ``max_ulp``
    steps (to the golden's bits when ``bit_exact``, where a NaN golden lane only needs a NaN), every
    other lane must keep the data tile's bits.
    """
    skip_if_direct_golden_unsupported("the heavyweight SFPU golden")
    formats = InputOutputFormat(
        input_format=DataFormat.Float32, output_format=DataFormat.Float32
    )
    tiles = [None] * _FORMS_TILE_CNT
    for role, dest_tile in enumerate(tile_layout):
        tiles[dest_tile] = _rows_to_face_order(role_rows[role])
    src_A = torch.cat(tiles)
    out_tiles = len(touched)

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs={
            "test_name": _FORMS_CPP_SOURCE,
            "formats": formats,
            "templates": [
                UNPACKER_ENGINE_SEL(UnpackerEngine.UnpDest),
                DEST_SYNC(),
                SFPU_BCAST_SCALAR(
                    sfpu_bcast_tiles=tuple(tile_layout),
                    sfpu_bcast_scalar_iterations=scalar_iterations,
                    sfpu_bcast_vector_mode=vector_mode,
                ),
            ],
            "runtimes": [
                TILE_COUNT(_FORMS_TILE_CNT),
                NUM_FACES(MAX_NUM_FACES),
                TEST_FACE_DIMS(),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                torch.zeros_like(src_A),
                formats.input_format,
                formats.output_format,
                tile_count_A=_FORMS_TILE_CNT,
                tile_count_B=_FORMS_TILE_CNT,
                tile_count_res=out_tiles,
                num_faces=MAX_NUM_FACES,
            ),
            "unpack_to_dest": True,
            "dest_acc": DestAccumulation.Yes,
        },
    )
    res = torch.tensor(configuration.run().result, dtype=torch.float32)
    golden_rows = _mul_bcast_scalar_golden(
        src_A, tile_layout, scalar_iterations, vector_mode
    )
    assert len(res) == out_tiles * MAX_TILE_ELEMENTS
    for i, (golden, mask) in enumerate(zip(golden_rows, touched)):
        got = _face_order_to_rows(
            res[i * MAX_TILE_ELEMENTS : (i + 1) * MAX_TILE_ELEMENTS]
        )
        if bit_exact:
            want, have = golden[mask], got[mask]
            nan = torch.isnan(want)
            assert torch.equal(
                nan, torch.isnan(have)
            ), f"output tile {i} NaN lanes differ"
            assert torch.equal(
                _forms_bits(want[~nan]), _forms_bits(have[~nan])
            ), f"output tile {i} differs bitwise on the lanes it computes"
        else:
            assert passed_test(
                golden[mask], got[mask], DataFormat.Float32, max_ulp=max_ulp
            ), f"output tile {i} differs on the lanes it computes"
        assert torch.equal(
            _forms_bits(got[~mask]), _forms_bits(golden[~mask])
        ), f"output tile {i} changed lanes outside the multiply"


def _mul_bcast_scalar_touched(iterations, vector_mode):
    """Iteration k of a face is face rows 4*(k//2)..+3 of one column parity (even k: even columns)."""
    face = torch.zeros(16, 16, dtype=torch.bool)
    for k in range(iterations):
        face[4 * (k // 2) : 4 * (k // 2) + 4, (k % 2) :: 2] = True
    faces = {
        VectorMode.RC: (0, 1, 2, 3),
        VectorMode.R: (0, 1),
        VectorMode.C: (0, 2),
    }[vector_mode]
    touched = torch.zeros(32, 32, dtype=torch.bool)
    for f in faces:
        touched[
            16 * (f // 2) : 16 * (f // 2) + 16, 16 * (f % 2) : 16 * (f % 2) + 16
        ] = face
    return touched


@pytest.mark.quasar
@parametrize(
    iterations=[2, 8],
    vector_mode=[VectorMode.RC, VectorMode.R, VectorMode.C],
    tile_layout=_FORMS_TILE_LAYOUTS,
)
def test_sfpu_mul_bcast_scalar_quasar(iterations, vector_mode, tile_layout):
    """One sfpu_bcast_scalar_load, then sfpu_mul_bcast_scalar<ITERATIONS>(tile, vector_mode) on two tiles."""
    _mul_bcast_scalar_case(iterations, vector_mode, tile_layout)


@pytest.mark.quasar
@parametrize(
    iterations=[3, 7],
    tile_layout=_FORMS_TILE_LAYOUTS,
)
def test_sfpu_mul_bcast_scalar_partial_group_quasar(iterations, tile_layout):
    """ITERATIONS 3 (one group padded with NOPs) and 7 (a full group plus a group of three)."""
    _mul_bcast_scalar_case(iterations, VectorMode.RC, tile_layout)


def _mul_bcast_scalar_case(iterations, vector_mode, tile_layout):
    gen = torch.Generator().manual_seed(1202)
    data0 = _forms_uniform(gen, -4.0, 4.0)
    data1 = _forms_uniform(gen, -4.0, 4.0)
    scalar = _forms_poison(_forms_uniform(gen, -3.0, 3.0), _forms_scalar_mask())
    touched = _mul_bcast_scalar_touched(iterations, vector_mode)
    _run_sfpu_mul_bcast_scalar(
        [data0, scalar, data1, _forms_uniform(gen, -1.0, 1.0)],
        [touched, touched],
        tile_layout=tile_layout,
        scalar_iterations=iterations,
        vector_mode=vector_mode,
    )


@pytest.mark.quasar
@parametrize(
    special=["inf", "-inf", "nan", "-0.0"],
    tile_layout=_FORMS_TILE_LAYOUTS,
)
def test_sfpu_mul_bcast_scalar_special_quasar(special, tile_layout):
    """The parked scalar is bit-transparent: an inf, NaN or -0.0 [0][0] reaches SFPMUL unchanged.

    Checked bitwise, since a ULP compare cannot tell -0.0 from +0.0. SFPMUL returns +0.0 for every zero
    product (see ckernel_sfpu_tiled_prod.h), so a -0.0 scalar gives +0.0 lanes whatever its parked sign.
    """
    gen = torch.Generator().manual_seed(1204)
    data0 = _forms_uniform(gen, -4.0, 4.0)
    data1 = _forms_uniform(gen, -4.0, 4.0)
    scalar = _forms_poison(_forms_uniform(gen, -3.0, 3.0), _forms_scalar_mask())
    scalar[0, 0] = float(special)
    touched = _mul_bcast_scalar_touched(8, VectorMode.RC)
    _run_sfpu_mul_bcast_scalar(
        [data0, scalar, data1, _forms_uniform(gen, -1.0, 1.0)],
        [touched, touched],
        tile_layout=tile_layout,
        bit_exact=True,
    )
