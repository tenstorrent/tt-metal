# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    SfpuSpec,
    Where,
    get_golden,
)
from helpers.llk_params import (
    ApproximationMode,
    DataCopyType,
    DestAccumulation,
    MathOperation,
    PerfRunType,
    UnpackerEngine,
    VectorMode,
    format_dict,
)
from helpers.param_config import (
    QuasarSfpuVariant,
    _resolve_quasar_fpu_sfpu_variant,
    generate_quasar_sfpu_format_variants,
    input_output_formats,
    parametrize,
    runtime,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import (
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    APPROX_MODE,
    DATA_COPY_TYPE,
    DEST_INDEX,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_OP,
    NUM_FACES,
    SFPU_TERNARY_SCALAR,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
    VECTOR_MODE,
    TemplateParameter,
)
from helpers.tile_constants import MAX_TILE_ELEMENTS
from helpers.utils import passed_test

FACE_SIZE = 16 * 16
# Each result tile stages three operand tiles (condition, true_val, false_val) into one Dest section.
OPERAND_TILES_PER_RESULT = 3

# Map each VectorMode to the set of face indices the LLK dispatch processes.
# Faces outside the set keep what Dest held before SFPU ran: the cond tile when
# SFPU_WHERE_OUT_TILE == 0 (not asserted), else cleared Dest (asserted to be 0).
_PROCESSED_FACES = {
    VectorMode.None_: (0,),
    VectorMode.R: (0, 1),
    VectorMode.C: (0, 2),
    VectorMode.RC: (0, 1, 2, 3),
}


def _processed_face_mask(vector_mode: VectorMode, num_faces: int) -> torch.Tensor:
    """1-D bool mask selecting the elements of a flat tile that ``vector_mode`` writes."""
    mask = torch.zeros(num_faces * FACE_SIZE, dtype=torch.bool)
    for face in _PROCESSED_FACES[vector_mode]:
        mask[face * FACE_SIZE : (face + 1) * FACE_SIZE] = True
    return mask


def _assert_unprocessed_faces_cleared(
    res_tensor: torch.Tensor, mask: torch.Tensor, out_tile: int
) -> None:
    """With a separate out tile, faces ``vector_mode`` skips must still read 0."""
    if out_tile != 0:
        assert torch.all(
            res_tensor[~mask] == 0
        ), "Faces outside vector_mode are not cleared"


def _with_fpu_routes_for_16bit_input(variants):
    """Add the FPU A2D datacopy routes beside each 16-bit Unpack-to-Dest variant.

    The shared resolver prefers direct Unpack-to-Dest and keeps one route per SFPU state,
    so a 16-bit input never stages through SrcA. Production `where` on a bf16 operand
    (copy_tile) takes the FPU route, as the Wormhole/Blackhole test does:
    * 16-bit Dest: SrcA -> MOVA2D.
    * 32-bit Dest (fp32 dest acc): SrcA -> ELWADD, which needs the binary unpack configure
      and the dummy SrcB dvalid.
    Float32 inputs keep only Unpack-to-Dest, the route production uses for them.
    """
    swept = []
    for variant in variants:
        swept.append(variant)
        if variant.unpack_to_dest and not variant.unpack_dst.is_32_bit():
            for dest_acc, dest_format in [
                (variant.dest_acc, variant.unpack_dst),
                (DestAccumulation.Yes, DataFormat.Float32),
            ]:
                fpu_variant = _resolve_quasar_fpu_sfpu_variant(
                    variant.formats, dest_acc, dest_format
                )
                if fpu_variant is not None and fpu_variant not in swept:
                    swept.append(fpu_variant)
    return swept


def get_valid_formats_dest_acc():
    """Float16_b/Float32 `where` variants, with the FPU routes for the Float16_b input."""
    formats = input_output_formats(
        [
            DataFormat.Float16_b,
            DataFormat.Float32,
        ]
    )
    return _with_fpu_routes_for_16bit_input(
        generate_quasar_sfpu_format_variants(MathOperation.SfpuWhere, formats)
    )


# Perf keeps VectorMode.RC (full-tile throughput) and None_ (1-face SFPU path).
# Condition regimes are data patterns, not distinct MOPs; pin mixed.
# Lists (not tuples): helpers.param_config.parametrize treats a tuple as one value.
PERF_SFPU_WHERE_VECTOR_MODES = [VectorMode.RC, VectorMode.None_]
PERF_SFPU_WHERE_TEST_CASES = ["mixed"]
# Shared by the functional and perf sweeps; the Wormhole/Blackhole perf shapes. 4 and 8
# result tiles, one Dest section each, so both walk the Dest banks.
SFPU_WHERE_INPUT_DIMENSIONS = [[64, 64], [128, 64]]

# Dest tile (relative to DST_INDEX) that where writes and PACK reads when it is not in0.
SFPU_WHERE_SEPARATE_OUT_TILE = 3
# where ignores the addcmul/addcdiv scalar. It is the float ternary rows' 2.0f (fp32 bits), so the
# where and float ternary perf rows of perf_sfpu_ternary_quasar.py share one CSV schema.
_SFPU_TERNARY_SCALAR_BITS = 0x40000000


@dataclass
class SFPU_WHERE_OUT_TILE(TemplateParameter):
    """Compile-time output tile relative to `DST_INDEX`; 0 writes the result over the condition tile."""

    out_tile: int = 0

    def convert_to_cpp(self) -> str:
        return f"#define SFPU_WHERE_OUT_TILE {self.out_tile}u"


# Sentinel byte of the canary result tile; clear_result_buffer's default, which the --bit-exact-runs re-runs also use.
_RESULT_CANARY_BYTE = 0xA5


class _ResultCanaryStimuli(StimuliConfig):
    """StimuliConfig whose result region ends in one canary tile past the result tiles.

    The whole result region is filled with a sentinel after the inputs are written, so the
    canary still holds it after the run unless the kernel packs more tiles than the test
    allocated.
    """

    def write(self, location: str = "0,0"):
        super().write(location)
        self.clear_result_buffer(location, fill_byte=_RESULT_CANARY_BYTE)
        self.location = location

    def canary_untouched(self) -> bool:
        raw = self.collect_raw_result_bytes(self.location)
        canary = raw[len(raw) - len(raw) // self.tile_count_res :]
        return set(canary) == {_RESULT_CANARY_BYTE}


def _build_condition_for_test_case(
    base: torch.Tensor, input_format: DataFormat, test_case: str
) -> torch.Tensor:
    """Apply the condition regime (mixed / all_ones / all_zeros) for a variant."""
    torch_format = format_dict[input_format]
    if test_case == "all_ones":
        return torch.ones_like(base, dtype=torch_format)
    if test_case == "all_zeros":
        return torch.zeros_like(base, dtype=torch_format)
    # "mixed" — raw stimuli as condition (mostly non-zero, exercises true branch).
    return base.to(torch_format)


def _golden(
    format_variant: QuasarSfpuVariant,
    vector_mode: VectorMode,
    out_tile: int,
    operands,
    twos_complement: bool,
) -> torch.Tensor:
    """Where on each result tile in the Dest format the SFPU loads."""
    dest_format = format_variant.sfpu_src
    return get_golden(
        SfpuSpec(
            Where(vector_mode, out_tile),
            unpack_to_dest=format_variant.unpack_to_dest,
        ),
        QUASAR,
    ).run(
        list(operands),
        format_variant.formats.input_format,
        format_variant.formats.output_format,
        dest_acc=dest_format.is_32_bit(),
        dest_format=dest_format,
        twos_complement=twos_complement,
    )


def _run_where_quasar(
    format_variant,
    vector_mode,
    condition,
    true_val,
    false_val,
    *,
    twos_complement=False,
    bit_exact=False,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
    out_tile=0,
):
    """
    Shared body of the Quasar ternary `where` tests: for each 32x32 result tile, stage its three operand tiles
    (condition, true_val, false_val; same torch dtype as the variant's input format) back to back in `buffer_A`,
    run the SFPU `where` kernel over the faces selected by `vector_mode` (result written to Dest tile `out_tile` of
    its section, 0 = in place over the condition tile), and compare the processed faces of every result tile with
    the heavyweight SFPU golden. With a separate out tile the unprocessed faces of every result tile must read 0.

    `twos_complement` stages Int32 words as raw two's complement (what Dest holds in production) instead of the
    default sign-magnitude. `bit_exact` compares with `torch.equal` instead of the format tolerance check.
    """
    formats = format_variant.formats
    dest_acc = format_variant.dest_acc

    tile_cnt_res = condition.numel() // MAX_TILE_ELEMENTS
    src_A = torch.cat(
        [
            operand[tile * MAX_TILE_ELEMENTS : (tile + 1) * MAX_TILE_ELEMENTS]
            for tile in range(tile_cnt_res)
            for operand in (condition, true_val, false_val)
        ]
    )
    tile_cnt_A = tile_cnt_res * OPERAND_TILES_PER_RESULT
    num_faces = 4

    torch_format_out = format_dict[formats.output_format]
    if not is_perf:
        skip_if_direct_golden_unsupported("the heavyweight SFPU golden")
    golden_tensor = None
    if not is_perf and should_compute_direct_golden():
        golden_tensor = _golden(
            format_variant,
            vector_mode,
            out_tile,
            (condition, true_val, false_val),
            twos_complement,
        )

    unpack_to_dest = format_variant.unpack_to_dest
    src_B_dummy = torch.zeros_like(condition)

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/sfpu_where_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_OP(mathop=MathOperation.SfpuWhere),
            APPROX_MODE(ApproximationMode.No),
            DATA_COPY_TYPE(DataCopyType.A2D),
            UNPACKER_ENGINE_SEL(
                UnpackerEngine.UnpDest if unpack_to_dest else UnpackerEngine.UnpA
            ),
            DEST_SYNC(),
            VECTOR_MODE(vector_mode),
            SFPU_WHERE_OUT_TILE(out_tile),
            SFPU_TERNARY_SCALAR(_SFPU_TERNARY_SCALAR_BITS),
        ],
        "runtimes": [
            # Result tiles: perf normalizes per result tile, as on Wormhole/Blackhole.
            TILE_COUNT(tile_cnt_res),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(),
            DEST_INDEX(0),
        ],
        # Functional runs allocate one canary tile past the result tiles; perf keeps the plain layout.
        "variant_stimuli": (StimuliConfig if is_perf else _ResultCanaryStimuli)(
            src_A,
            formats.input_format,
            src_B_dummy,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_res,
            tile_count_res=tile_cnt_res if is_perf else tile_cnt_res + 1,
            num_faces=num_faces,
            twos_complement=twos_complement,
        ),
        "unpack_to_dest": unpack_to_dest,
        "dest_acc": dest_acc,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    format_variant.apply_formats(configuration.formats_config)

    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result
    assert (
        configuration.variant_stimuli.canary_untouched()
    ), f"Kernel packed past the {tile_cnt_res} result tile(s)"
    res_from_L1 = res_from_L1[: len(res_from_L1) * tile_cnt_res // (tile_cnt_res + 1)]

    if bit_exact:
        # A bit-exact compare needs a golden already in the output dtype.
        assert (
            golden_tensor.dtype == torch_format_out
        ), f"Golden dtype {golden_tensor.dtype} is not {torch_format_out}"

    assert len(res_from_L1) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format_out)
    mask = _processed_face_mask(vector_mode, num_faces).repeat(tile_cnt_res)
    if bit_exact:
        assert torch.equal(
            golden_tensor[mask], res_tensor[mask]
        ), "Result differs from the golden"
    else:
        assert passed_test(
            golden_tensor[mask], res_tensor[mask], formats.output_format
        ), "Assert against golden failed"
    _assert_unprocessed_faces_cleared(res_tensor, mask, out_tile)


@pytest.mark.quasar
@parametrize(
    format_variant=get_valid_formats_dest_acc(),
    test_case=runtime(["mixed", "all_ones", "all_zeros"]),
    vector_mode=[VectorMode.None_, VectorMode.R, VectorMode.C, VectorMode.RC],
    input_dimensions=runtime(SFPU_WHERE_INPUT_DIMENSIONS),
)
def test_sfpu_ternary_quasar(
    format_variant,
    test_case,
    vector_mode,
    input_dimensions,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
    out_tile=0,
):
    """
    Test ternary `where(condition, true_val, false_val) -> output` on Quasar.

    For each result tile of `input_dimensions`, the C++ test source stages its
    3 operand tiles (condition, true_val, false_val) from `buffer_A` into DEST
    tiles 0, 1, 2 of one Dest section, runs the SFPU `where` kernel over the
    faces selected by `vector_mode`, writing output to DEST tile `out_tile`
    (0 = in place over the condition tile), and PACK writes that tile to
    `buffer_Res`. Each result tile takes its own section, so the sweep walks
    both Dest banks.

    Variants cover `mixed` / `all_ones` / `all_zeros` condition regimes — the
    last two pin the selector to a single branch so format issues on either
    side show up in isolation. `vector_mode` covers all four face-selection
    modes; unprocessed faces are excluded from the golden assertion since they
    keep the cond tile (`out_tile` 0) or cleared Dest (`out_tile` != 0), which
    is asserted to read 0.
    """
    assert isinstance(format_variant, QuasarSfpuVariant)
    formats = format_variant.formats
    torch_format_in = format_dict[formats.input_format]

    torch.manual_seed(42)
    src_cond_raw, _, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )
    torch.manual_seed(43)
    src_true_raw, _, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )
    torch.manual_seed(44)
    src_false_raw, _, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    condition = _build_condition_for_test_case(
        src_cond_raw, formats.input_format, test_case
    )
    true_val = src_true_raw.to(torch_format_in)
    false_val = src_false_raw.to(torch_format_in)

    _run_where_quasar(
        format_variant,
        vector_mode,
        condition,
        true_val,
        false_val,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        out_tile=out_tile,
    )


@pytest.mark.quasar
@parametrize(
    format_variant=get_valid_formats_dest_acc(),
    test_case=runtime(["mixed", "all_ones", "all_zeros"]),
    vector_mode=[VectorMode.None_, VectorMode.R, VectorMode.C, VectorMode.RC],
    input_dimensions=runtime(SFPU_WHERE_INPUT_DIMENSIONS),
)
def test_sfpu_ternary_out_tile_quasar(
    format_variant, test_case, vector_mode, input_dimensions
):
    """Same checks as `test_sfpu_ternary_quasar`, with where writing a separate Dest tile."""
    test_sfpu_ternary_quasar(
        format_variant,
        test_case,
        vector_mode,
        input_dimensions,
        out_tile=SFPU_WHERE_SEPARATE_OUT_TILE,
    )


@pytest.mark.quasar
@parametrize(
    format_variant=get_valid_formats_dest_acc(),
    vector_mode=[VectorMode.None_, VectorMode.R, VectorMode.C, VectorMode.RC],
)
def test_sfpu_where_mcw_quasar(format_variant, vector_mode, out_tile=0):
    """
    Deterministic where test — alternating 0/1 condition pattern with
    known true/false scalars (2 and 11) for easy debugging.

    One result tile, run through `_run_where_quasar` like `test_sfpu_ternary_quasar`, so the
    kernel's TILE_COUNT and the buffer tile counts come from the same operand data. The
    test uses Dest index 0 because the unary Unpack-to-Dest API always starts at Dest[0].
    """
    assert isinstance(format_variant, QuasarSfpuVariant)
    torch_format_in = format_dict[format_variant.formats.input_format]
    height, width = 32, 32

    pattern = torch.arange(height * width) % 2
    condition = pattern.to(torch_format_in)
    true_val = torch.full((height * width,), 2, dtype=torch_format_in)
    false_val = torch.full((height * width,), 11, dtype=torch_format_in)

    _run_where_quasar(
        format_variant,
        vector_mode,
        condition,
        true_val,
        false_val,
        out_tile=out_tile,
    )


@pytest.mark.quasar
@parametrize(
    format_variant=get_valid_formats_dest_acc(),
    vector_mode=[VectorMode.None_, VectorMode.R, VectorMode.C, VectorMode.RC],
)
def test_sfpu_where_mcw_out_tile_quasar(format_variant, vector_mode):
    """Same checks as `test_sfpu_where_mcw_quasar` (half the lanes take the false branch), with where writing a separate Dest tile."""
    test_sfpu_where_mcw_quasar(
        format_variant, vector_mode, out_tile=SFPU_WHERE_SEPARATE_OUT_TILE
    )


# Int32 where. The SFPU must load/store Dest as INT32; the float load/store mode would round values above
# 2^24 and mis-handle sign and small-integer bit patterns, so the data below is chosen to expose that.
_INT32_MAX = 2**31 - 1
_INT32_MIN = -(2**31)
_INT32_EDGE_VALUES = [
    0,
    1,
    -1,
    2,
    -2,
    255,
    -255,
    2**24 - 1,
    2**24,
    2**24 + 1,
    -(2**24 + 1),
    2**24 + 3,
    123456789,
    -123456789,
    2**30 + 7,
    _INT32_MAX,
    -_INT32_MAX,
    _INT32_MIN,
]


def _int32_where_operand(seed: int, num_elements: int) -> torch.Tensor:
    """Random Int32 operand over the full range (INT_MIN excluded: sign-magnitude has no encoding for it),
    with the edge values placed at the start so every face of every tile sees some of them.
    """
    generator = torch.Generator().manual_seed(seed)
    values = torch.randint(
        _INT32_MIN,
        _INT32_MAX + 1,
        (num_elements,),
        generator=generator,
        dtype=torch.int64,
    )
    edge = torch.tensor(_INT32_EDGE_VALUES, dtype=torch.int64)
    for start in range(0, num_elements, FACE_SIZE):
        # Rotate the edge values per face so each position gets different edge values across faces, and by a
        # seed-dependent amount so the three operands never carry the same edge value in the same lane.
        shift = (start // FACE_SIZE + seed) % len(edge)
        values[start : start + len(edge)] = torch.roll(edge, shift)
    return values.to(torch.int32)


def get_valid_int32_formats():
    """Int32 `where` variants (condition, true and false values all Int32)."""
    return generate_quasar_sfpu_format_variants(
        MathOperation.SfpuWhere, input_output_formats([DataFormat.Int32], same=True)
    )


@pytest.mark.quasar
@parametrize(
    format_variant=get_valid_int32_formats(),
    test_case=runtime(["mixed", "all_ones", "all_zeros", "large_cond", "int_min_cond"]),
    vector_mode=[VectorMode.None_, VectorMode.R, VectorMode.C, VectorMode.RC],
    input_dimensions=runtime(SFPU_WHERE_INPUT_DIMENSIONS),
)
def test_sfpu_ternary_int32_quasar(
    format_variant,
    test_case,
    vector_mode,
    input_dimensions,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
    out_tile=0,
):
    """
    Ternary `where(condition, true_val, false_val)` on Int32 data (condition, true and false values all Int32).

    Same C++ harness, Dest layout and `input_dimensions` as `test_sfpu_ternary_quasar`. The operands are
    full-range Int32 with negative values and values above 2^24 (not exactly representable as float32), and the
    result is compared bit-exactly, so a kernel that loads/stores Dest in the float mode is caught. Condition
    regimes: `mixed` (zeros and non-zeros, negative included), `all_ones`, `all_zeros`, and `large_cond` (non-zero
    conditions only, with the bit patterns of denormal floats and of values above 2^24).
    """
    assert isinstance(format_variant, QuasarSfpuVariant)
    num_elements = input_dimensions[0] * input_dimensions[1]

    true_val = _int32_where_operand(43, num_elements)
    false_val = _int32_where_operand(44, num_elements)
    condition = _int32_where_operand(42, num_elements)
    if test_case == "all_ones":
        condition = torch.ones(num_elements, dtype=torch.int32)
    elif test_case == "all_zeros":
        condition = torch.zeros(num_elements, dtype=torch.int32)
    elif test_case == "int_min_cond":
        # INT_MIN (0x80000000) is non-zero as two's complement but would be -0 (zero) as sign-magnitude, so
        # this is the condition word that tells the two SFPSETCC readings apart. Every other lane is zero.
        condition = torch.full((num_elements,), _INT32_MIN, dtype=torch.int32)
        condition[torch.arange(num_elements) % 3 == 0] = 0
    elif test_case == "large_cond":
        # Never zero: small bit patterns (float denormals), values above 2^24, negatives.
        condition = torch.where(condition == 0, torch.ones_like(condition), condition)
        condition[::3] = 1
        condition[1::3] = 2**24 + 1
    else:
        # "mixed": zero out about a third of the lanes.
        condition[torch.arange(num_elements) % 3 == 0] = 0

    _run_where_quasar(
        format_variant,
        vector_mode,
        condition,
        true_val,
        false_val,
        twos_complement=True,
        bit_exact=True,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        out_tile=out_tile,
    )


@pytest.mark.quasar
@parametrize(
    format_variant=get_valid_int32_formats(),
    test_case=runtime(["mixed", "all_ones", "all_zeros", "large_cond", "int_min_cond"]),
    vector_mode=[VectorMode.None_, VectorMode.R, VectorMode.C, VectorMode.RC],
    input_dimensions=runtime(SFPU_WHERE_INPUT_DIMENSIONS),
)
def test_sfpu_ternary_int32_out_tile_quasar(
    format_variant, test_case, vector_mode, input_dimensions
):
    """Same checks as `test_sfpu_ternary_int32_quasar`, with where writing a separate Dest tile."""
    test_sfpu_ternary_int32_quasar(
        format_variant,
        test_case,
        vector_mode,
        input_dimensions,
        out_tile=SFPU_WHERE_SEPARATE_OUT_TILE,
    )
