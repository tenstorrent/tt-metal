# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    EltwiseBinarySpec,
    MathFunction,
    UnaryFunction,
    get_golden,
)
from helpers.llk_params import (
    ApproximationMode,
    BroadcastType,
    DestAccumulation,
    DestSync,
    MathFidelity,
    MathOperation,
)
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig, skip_if_direct_golden_unsupported
from helpers.test_variant_parameters import (
    APPROX_MODE,
    BROADCAST_TYPE,
    DEST_SYNC,
    MATH_FIDELITY,
    MATH_OP,
    NUM_FACES,
    TEST_FACE_DIMS,
    TILE_COUNT,
)
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor
from quasar.test_sfpu_mac_after_hifi_init_quasar import _tensix_instructions

# Two tiles, so the second multiply is issued after the first tile's tanh has recorded its body.
INPUT_DIMENSIONS = [64, 32]
TILE_DIMENSIONS = [32, 32]
FORMATS = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
# Same tolerance as the fused cases of the same flow (hifi3_elwmul_*_bcast_tanh_per_tile.yaml).
ATOL = 0.02
RTOL = 0.02

# Quasar opcodes (top byte of the instruction word, ckernel_ops.h) of the tanh recording.
_TTREPLAY = 0x04
_SFPLOAD = 0x70
_SFPSTORE = 0x72
_SFPNONLINEAR = 0x99
# TANH_REPLAY_START and TANH_REPLAY_LEN of ckernel_sfpu_tanh.h.
_TANH_REPLAY_START = 0
_TANH_REPLAY_LEN = 3


def _tanh_recordings(math_elf) -> list:
    """Bodies of the load-mode replays at slot 0 that are three instructions long and hold one SFPLOAD, one SFPSTORE and
    one SFPNONLINEAR (the pipelined load, store and tanh of the next pass): the recording calculate_tanh makes on every call.
    """
    tensix = _tensix_instructions(math_elf)
    bodies = []
    for index, word in enumerate(tensix):
        if word >> 24 != _TTREPLAY:
            continue
        # TTREPLAY: load_mode is bit 0, execute_while_loading bit 1, the length bits 4..13 and the start slot bits 14..23.
        load_mode, execute_while_loading = word & 0x1, (word >> 1) & 0x1
        start, length = (word >> 14) & 0x3FF, (word >> 4) & 0x3FF
        if (
            not load_mode
            or execute_while_loading
            or start != _TANH_REPLAY_START
            or length != _TANH_REPLAY_LEN
        ):
            continue
        body = tensix[index + 1 : index + 1 + length]
        if sorted(word >> 24 for word in body) == sorted(
            [_SFPLOAD, _SFPSTORE, _SFPNONLINEAR]
        ):
            bodies.append(body)
    return bodies


@pytest.mark.quasar
@parametrize(
    broadcast_type=[BroadcastType.Row, BroadcastType.Column, BroadcastType.Scalar],
    approx_mode=[ApproximationMode.No, ApproximationMode.Yes],
)
def test_eltwise_binary_broadcast_sfpu_tanh_quasar(broadcast_type, approx_mode):
    """A HiFi3 Float32 Elwmul broadcast (row, column or scalar), then for each of two tiles the multiply followed by tanh, both on the math thread.

    tanh records its body into bank-0 replay slots 0 to 2 on every call. The broadcast multiply replays its non-accumulating
    first phase from replay slots of its own, so the second tile is computed correctly only if the schedule does not sit on the
    slots tanh records into. The math ELF must hold tanh's recording at slot 0, so the case runs where the overlap can happen
    (the fuser's SFPU stages run on the SFPU thread and do not).
    """
    formats = FORMATS
    dest_acc = DestAccumulation.Yes
    dest_sync = DestSync.Half
    math_fidelity = MathFidelity.HiFi3
    tile_shape = construct_tile_shape(TILE_DIMENSIONS)
    num_faces = tile_shape.total_num_faces()

    # Products spread over [0.06, 4], so tanh is neither linear nor saturated across the tile.
    spec = StimuliSpec.uniform(low=0.25, high=2.0)
    src_A, tile_cnt, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=INPUT_DIMENSIONS,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=INPUT_DIMENSIONS,
        spec_A=spec,
        spec_B=spec,
        output_format=formats.output_format,
        tile_dimensions=TILE_DIMENSIONS,
    )

    skip_if_direct_golden_unsupported("the heavyweight eltwise golden")
    # tanh's SFPNONLINEAR is not modelled, so the golden is tanh of the product rounded once to fp32.
    golden = get_golden(
        EltwiseBinarySpec(
            MathOperation.Elwmul,
            math_fidelity,
            broadcast=broadcast_type,
            sfpu=MathFunction(UnaryFunction.TANH),
        ),
        QUASAR,
    )
    stimuli_A, stimuli_B = golden.pack_stimuli(
        [src_A, src_B],
        formats.input_format,
        num_faces=num_faces,
        face_r_dim=tile_shape.face_r_dim,
    )

    configuration = TestConfig(
        "sources/quasar/eltwise_binary_broadcast_sfpu_tanh_quasar_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            MATH_OP(mathop=MathOperation.Elwmul),
            BROADCAST_TYPE(broadcast_type),
            APPROX_MODE(approx_mode),
            DEST_SYNC(dest_sync),
        ],
        runtimes=[
            TILE_COUNT(tile_cnt),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(tile_shape.face_r_dim),
        ],
        variant_stimuli=StimuliConfig(
            stimuli_A,
            formats.input_format,
            stimuli_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=tile_cnt,
            tile_count_res=tile_cnt,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=TILE_DIMENSIONS,
            use_dense_tile_dimensions=True,
        ),
        unpack_to_dest=False,
        dest_acc=dest_acc,
    )

    res_from_L1 = configuration.run().result
    golden_tensor = golden.run(
        [stimuli_A, stimuli_B],
        formats.input_format,
        formats.output_format,
        dest_acc=(dest_acc == DestAccumulation.Yes),
        num_faces=num_faces,
        face_r_dim=tile_shape.face_r_dim,
        num_faces_r_dim=tile_shape.num_faces_r_dim,
    )
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    math_elf = (
        TestConfig.ARTEFACTS_DIR
        / configuration.test_name
        / configuration.variant_id
        / "elf"
        / "math.elf"
    )
    assert _tanh_recordings(
        math_elf
    ), f"no tanh recording at replay slot {_TANH_REPLAY_START} in {math_elf}"

    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        custom_atol=ATOL,
        custom_rtol=RTOL,
    ), "Assert against golden failed"
