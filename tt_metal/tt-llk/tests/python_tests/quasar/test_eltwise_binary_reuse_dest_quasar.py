# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# Test for eltwise binary operations with reuse_dest on Quasar.
import copy

import pytest
import torch
from helpers.constraints import (
    REUSE_DEST_MATH_OPS,
    get_valid_math_fidelities,
)
from helpers.data_format_inference import infer_unpack_out
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_cache import through_cache
from helpers.golden_generator.heavyweight.mismatch import describe_mismatch
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    Dest,
    EltwiseBinaryReuseDestSpec,
    Reg,
    ReuseDestLayout,
    Step,
    get_golden,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
    PerfRunType,
)
from helpers.param_config import (
    BlocksCalculationAlgorithm,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    max_dest_tiles,
    parametrize,
    quasar_dest_sync_modes,
    quasar_mx_smoke,
    runtime,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import DistributionKind, StimuliSpec, generate_stimuli
from helpers.test_config import (
    BootMode,
    should_compute_direct_golden,
)
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATH_OP,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    OUTPUT_TILE_CNT,
    REUSE_DEST_TYPE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    generate_input_dim,
)
from helpers.tile_constants import FACE_C_DIM, get_tile_params
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test, result_tensor

REUSE_DEST_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float16,
    ],
) + quasar_mx_smoke(DataFormat.MxFp4, DataFormat.Float16_b)

#: Input formats whose one-step LoFi gate has a measurement behind it, taken on
#: the emulator rather than a card and never re-taken by CI. Treat a failure
#: here as a question for silicon, and widen the set only after a hardware run.
ULP_GATED_INPUT_FORMATS = frozenset({DataFormat.Float16, DataFormat.Float16_b})

#: The (op, reuse type) pairs whose one-step LoFi gate was also measured on a 32-bit
#: Dest, by test_eltwise_binary_reuse_dest_wide_dest_add_sub_quasar. Any other pair
#: on a 32-bit Dest keeps the tolerance until a hardware run measures it.
ULP_GATED_32BIT_DEST_OPS = frozenset(
    {
        (MathOperation.Elwadd, EltwiseBinaryReuseDestType.DEST_TO_SRCA),
        (MathOperation.Elwsub, EltwiseBinaryReuseDestType.DEST_TO_SRCA),
    }
)

# 32x32 is the pre-existing shape and the no-regression guard.
BASELINE_TILE_DIMENSIONS = (32, 32)
TILE_DIMENSIONS = [
    BASELINE_TILE_DIMENSIONS,
    (16, 32),
    (32, 16),
    (16, 16),
    (8, 32),
    (4, 32),
    (2, 32),
    (1, 32),
]
HIFI_TILE_DIMENSIONS = [(32, 16), (4, 32)]

INPUT_TILE_COUNT = 16
OUTPUT_TILE_COUNT = 4
assert (
    INPUT_TILE_COUNT % OUTPUT_TILE_COUNT == 0
    and INPUT_TILE_COUNT // OUTPUT_TILE_COUNT > 1
), "reuse_dest needs each output tile to accumulate more than one input tile"


def reuse_dest_tile_dimensions(formats, math_fidelity, dest_sync):
    if formats.input_format != formats.output_format or dest_sync != DestSync.Half:
        return [BASELINE_TILE_DIMENSIONS]
    if math_fidelity == MathFidelity.LoFi:
        return TILE_DIMENSIONS
    if math_fidelity == MathFidelity.HiFi4:
        return [BASELINE_TILE_DIMENSIONS, *HIFI_TILE_DIMENSIONS]
    return [BASELINE_TILE_DIMENSIONS]


def reuse_dest_input_dimensions(tile_dimensions) -> list:
    tile_rows, tile_cols = tile_dimensions
    return [[INPUT_TILE_COUNT * tile_rows, tile_cols]]


def output_dimensions_for(
    formats, dest_sync, tile_dimensions, dest_acc, output_tile_count=OUTPUT_TILE_COUNT
) -> list:
    # Multi-block output accumulates wrongly: the kernel uses block-relative indexing.
    tile_rows, tile_cols = tile_dimensions
    out_dims = [output_tile_count * tile_rows, tile_cols]
    try:
        num_blocks, _ = get_num_blocks_and_num_tiles_in_block(
            dest_sync,
            dest_acc,
            formats,
            out_dims,
            (tile_rows, tile_cols),
            BlocksCalculationAlgorithm.Standard,
        )
    except ValueError:
        return []  # tiles don't divide evenly into blocks for this combination
    if num_blocks > 1:
        return []
    return [out_dims]


# The kernel datacopies every input tile into Dest before the first multiply, so the input tiles of a
# block must fit in the whole Dest (the sync mode only splits it for the pack handshake). A 32-bit Dest
# holds half as many tiles as a 16-bit one, so the wide-Dest cases take half the tiles and keep the same
# accumulation depth (four input tiles per output tile). With 16 input tiles a 32-bit Dest wraps the
# datacopy onto its first tiles and the multiply reads the wrong tiles.
WIDE_DEST_INPUT_TILE_COUNT = INPUT_TILE_COUNT // 2
WIDE_DEST_OUTPUT_TILE_COUNT = OUTPUT_TILE_COUNT // 2


def wide_dest_input_dimensions(tile_dimensions) -> list:
    tile_rows, tile_cols = tile_dimensions
    return [[WIDE_DEST_INPUT_TILE_COUNT * tile_rows, tile_cols]]


def wide_dest_output_dimensions(formats, dest_sync, tile_dimensions, dest_acc) -> list:
    return output_dimensions_for(
        formats, dest_sync, tile_dimensions, dest_acc, WIDE_DEST_OUTPUT_TILE_COUNT
    )


def valid_output_dimensions(formats, dest_sync, tile_dimensions) -> list:
    return output_dimensions_for(
        formats, dest_sync, tile_dimensions, DestAccumulation.No
    )


def _dest_to_srca_unnarrowed(cfg, source=Dest(), into=Reg.SRC_A, src_format=None):
    """A golden Dest-to-SrcA step that keeps every Dest bit, where the move keeps what a source register holds."""

    def run(regs):
        regs[into] = regs[source]

    return Step("dest_to_srcA(unnarrowed)", run, reads=(source,), writes=(into,))


# Fraction of datums that must sit more than 8 Float32 steps (2^-20 relative) from the unnarrowed chain for a result to count as narrowed.
NARROWING_MIN_FRACTION = 0.5
NARROWING_REL_GAP = 2.0**-20


@pytest.mark.quasar
@parametrize(
    formats=REUSE_DEST_FORMATS,
    mathop=REUSE_DEST_MATH_OPS,
    math_fidelity=lambda formats, mathop: get_valid_math_fidelities(formats, mathop),
    reuse_dest_type=[
        EltwiseBinaryReuseDestType.DEST_TO_SRCA,
        EltwiseBinaryReuseDestType.DEST_TO_SRCB,
    ],
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    tile_dimensions=runtime(reuse_dest_tile_dimensions),
    input_dimensions=runtime(reuse_dest_input_dimensions),
    output_dimensions=runtime(valid_output_dimensions),
    run_types=[[PerfRunType.L1_TO_L1]],
    # Two passes run both SyncHalf sections; one pass is kept.
    loop_factor=[1, 2],
)
def test_eltwise_binary_reuse_dest_quasar(
    formats,
    mathop,
    reuse_dest_type,
    math_fidelity,
    dest_sync,
    tile_dimensions,
    input_dimensions,
    output_dimensions,
    run_types,
    loop_factor,
    boot_mode=BootMode.DEFAULT,
    *,
    is_perf=False,
    perf_report=None,
    dest_acc=DestAccumulation.No,
    spec_A=None,
    spec_B=None,
    require_narrowing=False,
):

    tile_rows, tile_cols = tile_dimensions
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(
        [tile_rows, tile_cols]
    )
    num_faces = num_faces_r_dim * num_faces_c_dim

    tile_cnt_input = (input_dimensions[0] // tile_rows) * (
        input_dimensions[1] // tile_cols
    )
    tile_cnt_output = (output_dimensions[0] // tile_rows) * (
        output_dimensions[1] // tile_cols
    )

    inner_dim = tile_cnt_input // tile_cnt_output

    # The kernel datacopies all input tiles into Dest first; more than the whole Dest holds would wrap.
    dest_tile_capacity = max_dest_tiles(dest_acc, DestSync.Full)
    assert tile_cnt_input <= dest_tile_capacity, (
        f"{tile_cnt_input} input tiles do not fit in a Dest that holds {dest_tile_capacity} tiles "
        f"(dest_acc {dest_acc.name})"
    )

    tile_dimensions_tuple = (tile_rows, tile_cols)
    output_num_blocks, output_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        output_dimensions,
        tile_dimensions_tuple,
        BlocksCalculationAlgorithm.Standard,
    )
    input_tiles_in_block = inner_dim * output_tiles_in_block
    input_num_blocks = output_num_blocks

    src_A, _, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec_A,
        spec_B=spec_B,
        tile_dimensions=[tile_rows, tile_cols],
    )
    src_A_tilized = tilize_block(
        src_A,
        dimensions=input_dimensions,
        stimuli_format=formats.input_format,
        num_faces=num_faces,
        tile_dimensions=[tile_rows, tile_cols],
        face_r_dim=face_r_dim,
    )
    src_B_tilized = tilize_block(
        src_B,
        dimensions=input_dimensions,
        stimuli_format=formats.input_format,
        num_faces=num_faces,
        tile_dimensions=[tile_rows, tile_cols],
        face_r_dim=face_r_dim,
    )
    src_A_t = src_A_tilized.flatten()
    src_B_t = src_B_tilized.flatten()

    # Left unquantized, since the golden packs these below and the StimuliConfig
    # writes those exact bytes back. Only a run with no golden keeps the tensors.
    stimuli_A, stimuli_B = src_A_t, src_B_t

    golden_dest = []
    # Bound either way, so a run mode that reaches the comparison without a
    # golden fails on the assert instead of a NameError.
    golden_tensor = None
    unnarrowed_tensor = None
    if not is_perf and should_compute_direct_golden():
        generate_golden = get_golden(
            EltwiseBinaryReuseDestSpec(mathop, math_fidelity, reuse_dest_type), QUASAR
        )
        # Packed once and shared, as the eltwise and matmul tests do. The
        # golden reads these images and the StimuliConfig writes the same bytes
        # verbatim, so the two sides cannot disagree about the lattice.
        stimuli_A, stimuli_B = generate_golden.pack_stimuli(
            [src_A_t, src_B_t],
            formats.input_format,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
        )
        golden_kwargs = dict(
            # A Float32 input does not name its own register family and the
            # golden refuses to guess. Read it off the same rule the kernel was
            # configured from rather than restating the answer here.
            # Dest is 32-bit exactly when accumulation is on, and the golden then derives
            # Float32 itself; a 16-bit register format would contradict dest_acc.
            dest_format=(
                None
                if dest_acc == DestAccumulation.Yes
                else infer_unpack_out(
                    formats.input_format, formats.output_format, dest_acc
                )
            ),
            dest_acc=dest_acc,
            layout=ReuseDestLayout(
                inner_dim=inner_dim, output_tiles_in_block=output_tiles_in_block
            ),
            num_faces=num_faces,
            face_r_dim=face_r_dim,
        )

        def run_golden(images):
            return generate_golden.run(
                images,
                formats.input_format,
                formats.output_format,
                # Keep the golden's Dest as it stood before the pack, to show the
                # expected intermediate value beside a packed-output mismatch.
                dest_out=golden_dest,
                **golden_kwargs,
            )

        golden_tensor = through_cache(lambda: run_golden([stimuli_A, stimuli_B]))
        if require_narrowing:
            # The same chain with the Dest-to-SrcA step passing Dest through unrounded: what a Dest operand that skipped the move's narrowing would give.
            unnarrowed_golden = copy.copy(generate_golden)
            unnarrowed_golden.dest_to_srcA = _dest_to_srca_unnarrowed
            unnarrowed_tensor = unnarrowed_golden.run(
                [stimuli_A, stimuli_B],
                formats.input_format,
                formats.output_format,
                **golden_kwargs,
            )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/eltwise_binary_reuse_dest_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_FIDELITY(math_fidelity),
            MATH_OP(mathop=mathop),
            REUSE_DEST_TYPE(reuse_dest_type),
            DEST_SYNC(dest_sync),
        ],
        "runtimes": [
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                tile_dimensions=tile_dimensions_tuple,
            ),
            TILE_COUNT(tile_cnt_input),
            OUTPUT_TILE_CNT(tile_cnt_output),
            NUM_TILES_IN_BLOCK(
                output_tiles_in_block,
                input_num_tiles_in_block=input_tiles_in_block,
                output_num_tiles_in_block=output_tiles_in_block,
            ),
            NUM_BLOCKS(
                output_num_blocks,
                input_num_blocks=input_num_blocks,
                output_num_blocks=output_num_blocks,
            ),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(face_r_dim=face_r_dim, face_c_dim=FACE_C_DIM),
        ],
        "variant_stimuli": StimuliConfig(
            stimuli_A,
            formats.input_format,
            stimuli_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_input,
            tile_count_B=tile_cnt_input,
            tile_count_res=tile_cnt_output,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            tile_dimensions=[tile_rows, tile_cols],
            use_dense_tile_dimensions=True,
        ),
        "unpack_to_dest": False,
        "dest_acc": dest_acc,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
        boot_mode=boot_mode,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    # Verify results match golden
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    # LoFi runs bit exact here, and the 5% tolerance it replaces would pass a
    # device that zeroed every datum below 0.05. HiFi keeps the tolerance,
    # since its fidelity phases drift tens of steps. A 32-bit Dest feeds the
    # reused operand back as Tf32, so there the gate covers only the pairs
    # measured that way (see ULP_GATED_32BIT_DEST_OPS).
    max_ulp = (
        1
        if math_fidelity == MathFidelity.LoFi
        and formats.input_format in ULP_GATED_INPUT_FORMATS
        and (
            dest_acc == DestAccumulation.No
            or (mathop, reuse_dest_type) in ULP_GATED_32BIT_DEST_OPS
        )
        else None
    )
    if unnarrowed_tensor is not None:
        # The golden agrees with the device to a few source register steps, not to a Float32 step, so the narrowing is shown from the other side: the device
        # must sit away from the chain that never narrows Dest. A Dest operand that skipped the narrowing reproduces that chain datum for datum.
        reference = unnarrowed_tensor.to(torch.float32)
        gap = (res_tensor.to(torch.float32) - reference).abs() > (
            reference.abs() * NARROWING_REL_GAP
        )
        assert gap.float().mean().item() >= NARROWING_MIN_FRACTION, (
            f"only {gap.float().mean().item():.3f} of the datums differ from the chain that keeps Dest unrounded, so the Dest-to-SrcA narrowing did not "
            f"happen (need {NARROWING_MIN_FRACTION})"
        )
    passed = passed_test(
        golden_tensor, res_tensor, formats.output_format, max_ulp=max_ulp
    )
    if not passed and not golden_dest:
        # A golden loaded by --use-stimuli comes without its Dest and chain.
        # Rerun it on the cached images the device ran, for the report only.
        stimuli = test_config_kwargs["variant_stimuli"]
        run_golden([stimuli.buffer_A, stimuli.buffer_B])
    assert passed, describe_mismatch(
        golden_tensor,
        res_tensor,
        context=(
            f"{formats.input_format}->{formats.output_format} "
            f"{mathop.name} {math_fidelity.name} {reuse_dest_type.name} "
            f"{dest_sync.name} in={input_dimensions} "
            f"out={output_dimensions} inner_dim={inner_dim} "
            f"tiles_in_block={output_tiles_in_block}"
        ),
        datums_per_tile=num_faces * face_r_dim * FACE_C_DIM,
        # No lattice model for this sweep's outputs, but passed for MX variants.
        output_format=formats.output_format,
        chain=generate_golden.last_chain,
        dest=torch.cat(golden_dest) if golden_dest else None,
        dest_format=generate_golden.last_dest_format,
        # The same budget the assert above gates on, so the report explains the
        # comparison that ran instead of the tolerance it replaced.
        max_ulp=max_ulp,
    )


# Float32 L1 input on this kernel's 16-bit Dest unpacks to Float16_b. Float32 -> Float32 needs a
# 32-bit Dest, which the reuse_dest block sizing here does not run (dest_acc is fixed to No).
REUSE_DEST_FLOAT32_FORMATS = [
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
]


@pytest.mark.quasar
@parametrize(
    formats=REUSE_DEST_FLOAT32_FORMATS,
    mathop=REUSE_DEST_MATH_OPS,
    math_fidelity=lambda formats, mathop: [
        fidelity
        for fidelity in get_valid_math_fidelities(formats, mathop)
        if fidelity in (MathFidelity.LoFi, MathFidelity.HiFi4)
    ],
    reuse_dest_type=[
        EltwiseBinaryReuseDestType.DEST_TO_SRCA,
        EltwiseBinaryReuseDestType.DEST_TO_SRCB,
    ],
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    tile_dimensions=runtime(lambda: [BASELINE_TILE_DIMENSIONS]),
    input_dimensions=runtime(reuse_dest_input_dimensions),
    output_dimensions=runtime(valid_output_dimensions),
)
def test_eltwise_binary_reuse_dest_float32_quasar(
    formats,
    mathop,
    reuse_dest_type,
    math_fidelity,
    dest_sync,
    tile_dimensions,
    input_dimensions,
    output_dimensions,
):
    # The ids carry no loop_factor, so one id runs the one-pass form and the two-pass form that
    # runs both SyncHalf sections.
    for loop_factor in (1, 2):
        test_eltwise_binary_reuse_dest_quasar(
            formats,
            mathop,
            reuse_dest_type,
            math_fidelity,
            dest_sync,
            tile_dimensions,
            input_dimensions,
            output_dimensions,
            [PerfRunType.L1_TO_L1],
            loop_factor,
        )


# 32-bit Dest. A Float16_b Dest operand then reaches its source register as Tf32 while the L1 operand stays
# Float16_b, so DEST_TO_SRCB gives a narrow SrcA with a wide SrcB (2 phases at HiFi3 and HiFi4, fidelity
# step 2) and DEST_TO_SRCA gives two phases at step 1. Float16 and Float32 take the schedule of their own
# width. The 16-bit sweeps above reach a HiFi schedule only with Float16 on both operands, so none of
# these combinations ran the phase-major path with a step other than 1 or with a 32-bit Dest.
REUSE_DEST_WIDE_DEST_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16, DataFormat.Float16),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
]

#: Elwmul at the fidelities whose phase schedule the 32-bit Dest changes. Add and sub run no
#: fidelity phases, so they take LoFi; they cover the plain 32-bit Dest add/sub, which the
#: 16-bit sweeps above cannot reach for Float32 -> Float32.
REUSE_DEST_WIDE_DEST_MUL_FIDELITIES = [
    MathFidelity.HiFi2,
    MathFidelity.HiFi3,
    MathFidelity.HiFi4,
]


def wide_dest_math_fidelities(formats, mathop) -> list:
    if mathop == MathOperation.Elwmul:
        return REUSE_DEST_WIDE_DEST_MUL_FIDELITIES
    return get_valid_math_fidelities(formats, mathop)


@pytest.mark.quasar
@parametrize(
    formats=REUSE_DEST_WIDE_DEST_FORMATS,
    mathop=REUSE_DEST_MATH_OPS,
    math_fidelity=wide_dest_math_fidelities,
    reuse_dest_type=[
        EltwiseBinaryReuseDestType.DEST_TO_SRCA,
        EltwiseBinaryReuseDestType.DEST_TO_SRCB,
    ],
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    dest_acc=[DestAccumulation.Yes],
    tile_dimensions=runtime(lambda: [BASELINE_TILE_DIMENSIONS]),
    input_dimensions=runtime(wide_dest_input_dimensions),
    output_dimensions=runtime(wide_dest_output_dimensions),
)
def test_eltwise_binary_reuse_dest_wide_dest_quasar(
    formats,
    mathop,
    reuse_dest_type,
    math_fidelity,
    dest_sync,
    dest_acc,
    tile_dimensions,
    input_dimensions,
    output_dimensions,
):
    test_eltwise_binary_reuse_dest_quasar(
        formats,
        mathop,
        reuse_dest_type,
        math_fidelity,
        dest_sync,
        tile_dimensions,
        input_dimensions,
        output_dimensions,
        [PerfRunType.L1_TO_L1],
        1,
        dest_acc=dest_acc,
    )


# Operands for the Float32 add and subtract below. Seed A is 128..1024 and the operand B of every reuse step is 1..8, so each step adds a value about seven
# binades under the running Dest: the sum carries mantissa bits far below the 10 bits a source register keeps, and the Dest-to-SrcA move narrows them away.
# A Dest operand that skipped the narrowing would differ by up to 2^-10 of its magnitude per step. The tolerance (0.05 absolute and relative) does not see
# that, and the golden does not match the device to a Float32 step either, so these ids also require the device to sit away from the chain that never narrows.
WIDE_DEST_ADD_SUB_SPEC_A = StimuliSpec(
    distribution=DistributionKind.UNIFORM, low=128.0, high=1024.0
)
WIDE_DEST_ADD_SUB_SPEC_B = StimuliSpec(
    distribution=DistributionKind.UNIFORM, low=1.0, high=8.0
)


# Add and subtract into a 32-bit Dest. With DEST_TO_SRCA they keep the Dest-to-SrcA move (the move-free path is for a 16-bit Dest only): the move narrows the
# Dest operand to the source register format, which the golden models, and a move-free add would not.
@pytest.mark.quasar
@parametrize(
    formats=REUSE_DEST_WIDE_DEST_FORMATS,
    mathop=[MathOperation.Elwadd, MathOperation.Elwsub],
    math_fidelity=[MathFidelity.LoFi],
    reuse_dest_type=[EltwiseBinaryReuseDestType.DEST_TO_SRCA],
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    dest_acc=[DestAccumulation.Yes],
    tile_dimensions=runtime(lambda: [BASELINE_TILE_DIMENSIONS]),
    input_dimensions=runtime(wide_dest_input_dimensions),
    output_dimensions=runtime(wide_dest_output_dimensions),
)
def test_eltwise_binary_reuse_dest_wide_dest_add_sub_quasar(
    formats,
    mathop,
    reuse_dest_type,
    math_fidelity,
    dest_sync,
    dest_acc,
    tile_dimensions,
    input_dimensions,
    output_dimensions,
):
    narrowing_sensitive = formats.input_format == DataFormat.Float32
    test_eltwise_binary_reuse_dest_quasar(
        formats,
        mathop,
        reuse_dest_type,
        math_fidelity,
        dest_sync,
        tile_dimensions,
        input_dimensions,
        output_dimensions,
        [PerfRunType.L1_TO_L1],
        1,
        dest_acc=dest_acc,
        spec_A=WIDE_DEST_ADD_SUB_SPEC_A if narrowing_sensitive else None,
        spec_B=WIDE_DEST_ADD_SUB_SPEC_B if narrowing_sensitive else None,
        require_narrowing=narrowing_sensitive,
    )


# The kernel runs datacopy, binary init and the multiplies once per loop, so with loop_factor 2 the second pass starts from the
# Dest the first pass left, with init format equal to the data format.
@pytest.mark.quasar
@parametrize(
    formats=REUSE_DEST_WIDE_DEST_FORMATS,
    mathop=[MathOperation.Elwmul],
    math_fidelity=[MathFidelity.HiFi2, MathFidelity.HiFi3, MathFidelity.HiFi4],
    reuse_dest_type=[
        EltwiseBinaryReuseDestType.DEST_TO_SRCA,
        EltwiseBinaryReuseDestType.DEST_TO_SRCB,
    ],
    dest_sync=[DestSync.Half],
    dest_acc=[DestAccumulation.Yes],
    tile_dimensions=runtime(lambda: [BASELINE_TILE_DIMENSIONS]),
    input_dimensions=runtime(wide_dest_input_dimensions),
    output_dimensions=runtime(wide_dest_output_dimensions),
)
def test_eltwise_binary_reuse_dest_run_twice_quasar(
    formats,
    mathop,
    reuse_dest_type,
    math_fidelity,
    dest_sync,
    dest_acc,
    tile_dimensions,
    input_dimensions,
    output_dimensions,
):
    test_eltwise_binary_reuse_dest_quasar(
        formats,
        mathop,
        reuse_dest_type,
        math_fidelity,
        dest_sync,
        tile_dimensions,
        input_dimensions,
        output_dimensions,
        [PerfRunType.L1_TO_L1],
        2,
        dest_acc=dest_acc,
    )
