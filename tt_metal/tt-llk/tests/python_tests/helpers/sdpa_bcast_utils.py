# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Driver for the SDPA column-broadcast SrcB-reuse advance test.

Drives `sources/sdpa_bcast_col_srcb_reuse_test.cpp`, which exercises
`llk_math_sdpa_bcast_col_srcb_reuse.h` together with `llk_unpack_A_sdpa.h` -- neither primitive is
testable alone (the unpack side is init/mop-config plus a dummy-SrcB-valid helper with no execute of
its own), so one kernel and one golden cover both. `test_unpack_A_sdpa.py`, which used to share this
driver to pin the unpack side by name, is owned by #53361.

Kept as a module rather than inlined into the single test file so the measured op semantics below stay
next to the golden that encodes them. `test_sdpa_bcast_col_srca_srcb_reuse.py` deliberately does NOT
share it: that variant sources both operands from DEST rather than from SrcA, so its golden is a
different function of the inputs (see its banner).

Verified op semantics (measured on p100a, see run_sdpa_bcast_col_srcb_reuse below), for
N = num_tiles output tiles, t in [0, N):

    out[t] = A[t] * bcast_col(P1) + A[N + t] * bcast_col(P2)          (ELWMUL)
    out[t] = (A[t] op bcast_col(P1)) + (A[N + t] op bcast_col(P2))    (ELWADD / ELWSUB, op = + / -)

with everything an 8x32 tile (two 8x16 faces):
  - A[0..N) and A[N..2N)  the two operand groups streamed into SrcA, one llk_unpack_A call per
            group; the SDPA unpack MOP walks N consecutive L1 tiles per call and the math MOP
            writes them to DEST[t]
  - P1, P2  column sources seeded into DEST[0] / DEST[1]; the math preamble MOVD2Bs DEST rows 0-7
            into SrcB rows 0-7 and DEST rows 64-71 into SrcB rows 8-15
  - bcast_col(P) row r  = P[r, 0] fanned across all 32 columns (SRCB_BCAST_COL)
  - both passes accumulate into DEST for every op, so the kernel passes clear_dest=true to zero the
    column-source seeds still sitting in the output tiles (P1 in DEST[0]; P2 in DEST[1] when N == 2)
"""

import torch
from helpers.device import BootMode
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    BroadcastGolden,
    EltwiseBinaryGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    BroadcastType,
    DestAccumulation,
    MathFidelity,
    MathOperation,
    format_dict,
)
from helpers.param_config import input_output_formats
from helpers.perf.blaze import execute_llk
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    IN_FACE_DIMS,
    MATH_OP,
    NUM_FACES,
    SDPA_BCAST_DENSE,
    SDPA_BCAST_NUM_TILES,
    TILE_COUNT,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import passed_test

# LoFi-only, bf16-natural path. Keep the grid tiny for the advance test.
SDPA_BCAST_FORMATS = input_output_formats([DataFormat.Float16_b])

# The op's tile: 8 rows x 32 cols == two 8x16 faces. num_faces == 2 is the only value
# sdpa_bcast_col_srcb_reuse_configure_mop permits, and 8 rows is what the MOP actually writes
# (one eltwise op per face, 8 dest rows each).
SDPA_NUM_FACES = 2
SDPA_FACE_R_DIM = 8
SDPA_TILE_DIMS = [SDPA_FACE_R_DIM, 32]
# Two operand groups and two column-source tiles per math call.
SDPA_TILE_PAIRS = 2
# MOP outer-loop counts to cover; 2 is what reaches the MOP's last_inner_loop slot, 4 and 8 are the
# DeepSeek-V3 B1 SDPA tail block sizes.
SDPA_BCAST_TILE_COUNTS = [1, 2, 4, 8]
# Output tiles per DEST sync half: non-dense tiles are 64 rows apart, dense ones 32, and a half holds 512
# rows (256 with a 32-bit DEST).
SDPA_DEST_HALF_ROWS = 512
SDPA_TILE_DEST_ROWS = {False: 64, True: 32}


def sdpa_bcast_dense_modes(mathop, num_tiles):
    """`dense` values to cover: production runs dense only on the MUL tail with an even block size."""
    if mathop == MathOperation.Elwmul and num_tiles % 2 == 0:
        return [False, True]
    return [False]


def sdpa_bcast_cancellation_modes(mathop):
    """`cancellation` values to cover: the cancelling stimuli model the MUL tail's O1 * c1 + O2 * c2 merge."""
    return [False, True] if mathop == MathOperation.Elwmul else [False]


def _cancellation_stimuli(num_tiles, torch_format):
    """Stimuli whose two MUL terms cancel, so the result depends on how DEST rounds each term.

    Group 0 operands are a = +-8 * (1 + k / 16) and group 1 operands are -a; P1 rows are 8 + j / 8 and P2
    rows are 8. Every value is exact in bf16 and survives LoFi masking (5 SrcA and 7 SrcB significant
    bits), and each product is exact in fp32, so
        out = a * (8 + j / 8) - a * 8 = a * j / 8
    exactly with a 32-bit DEST. A 16-bit DEST rounds a * (8 + j / 8), which lies in [64, 256), to bf16
    (0.5 or 1 apart) before the second pass subtracts a * 8, an error of up to 0.5 on a result as small
    as 1. That is outside the bf16 tolerance, so each DEST mode fails against the other's golden.
    k and j are odd so that product never falls exactly halfway between two bf16 values: the FPU
    rounds such ties away from zero (measured on p100a), the golden to nearest even.
    """
    rows = SDPA_FACE_R_DIM
    columns = torch.arange(32)
    signs = torch.where(columns % 2 == 0, 1.0, -1.0)
    groups = []
    for sign in (1.0, -1.0):
        for t in range(num_tiles):
            operand = sign * signs * 8 * (1 + (2 * ((columns + t) % 8) + 1) / 16)
            groups.append(operand.expand(rows, 32))
    src_A = torch.cat(groups).flatten().to(torch_format)
    # The scale fills the whole row, so it does not matter which column SRCB_BCAST_COL reads.
    j = torch.tensor([1, 7, 13, 21, 29, 37, 45, 61], dtype=torch.float32)
    src_B = (
        torch.cat([(8 + j / 8).reshape(rows, 1), torch.full((rows, 1), 8.0)])
        .expand(SDPA_TILE_PAIRS * rows, 32)
        .flatten()
        .to(torch_format)
    )
    return src_A, src_B


def sdpa_bcast_dest_acc_modes(num_tiles, dense):
    """dest_acc values whose output tiles fit one DEST sync half."""
    rows = num_tiles * SDPA_TILE_DEST_ROWS[dense]
    return [
        dest_acc
        for dest_acc in (DestAccumulation.No, DestAccumulation.Yes)
        if rows <= SDPA_DEST_HALF_ROWS // (2 if dest_acc == DestAccumulation.Yes else 1)
    ]


def _bcast_col_untilized(tilized_tile, fmt, generator):
    """Column-broadcast one tilized 8x32 tile, returned untilized (row-major 8x32)."""
    bcast_tilized = generator(
        BroadcastType.Column,
        tilized_tile.flatten(),
        fmt,
        num_faces=SDPA_NUM_FACES,
        tile_cnt=1,
        face_r_dim=SDPA_FACE_R_DIM,
        input_format=fmt,
    )
    return untilize_block(
        bcast_tilized,
        fmt,
        SDPA_TILE_DIMS,
        num_faces=SDPA_NUM_FACES,
        tile_dimensions=SDPA_TILE_DIMS,
        face_r_dim=SDPA_FACE_R_DIM,
    ).reshape(SDPA_FACE_R_DIM, 32)


def run_sdpa_bcast_col_srcb_reuse(
    cpp_source,
    formats,
    mathop=MathOperation.Elwmul,
    num_tiles=1,
    dense=False,
    dest_acc=DestAccumulation.No,
    boot_mode=BootMode.DEFAULT,
    cancellation=False,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    """Drive `cpp_source` (an SDPA bcast-col SrcB-reuse kernel) and assert against the golden.

    `mathop` selects the FPU op (Elwmul / Elwadd / Elwsub) the kernel instantiates; it reaches the
    kernel as ELTWISE_BINARY_OP through the MATH_OP template parameter. `num_tiles` is the MOP's
    outer-loop count (SDPA_BCAST_NUM_TILES template parameter): `num_tiles` output tiles, each fed
    by one operand tile per group. `dense` packs the two-face output tiles 32 DEST rows apart instead
    of 64; `dest_acc` selects a 32-bit DEST, which keeps both MOP passes' terms and sum unrounded until
    pack. `cancellation` (Elwmul only) swaps the random stimuli for ones whose two terms cancel, see
    _cancellation_stimuli.
    """
    assert mathop in (
        MathOperation.Elwmul,
        MathOperation.Elwadd,
        MathOperation.Elwsub,
    ), f"sdpa_bcast_col_srcb_reuse supports ELWMUL/ELWADD/ELWSUB only, got {mathop}"

    torch_format = format_dict[formats.output_format]
    rows = SDPA_FACE_R_DIM
    # 8x32 tiles stacked row-wise so tilize_block emits them in L1 order: two groups of num_tiles
    # operand tiles, and two column-source tiles.
    dimensions_A = [SDPA_TILE_PAIRS * num_tiles * rows, 32]
    dimensions_B = [SDPA_TILE_PAIRS * rows, 32]

    # buffer_A = the operand tiles (SrcA), group g at tiles [g * num_tiles, (g + 1) * num_tiles).
    # buffer_B = the two column sources; only column 0 of each row matters (that is the value
    # SRCB_BCAST_COL fans across the row), but a full tile is a valid seed and keeps the stimuli
    # generator on its normal path.
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=dimensions_A,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=dimensions_B,
        tile_dimensions=SDPA_TILE_DIMS,
    )
    if cancellation:
        assert mathop == MathOperation.Elwmul, "cancellation stimuli model the MUL tail"
        src_A, src_B = _cancellation_stimuli(num_tiles, torch_format)

    tilized_A = tilize_block(
        src_A,
        dimensions_A,
        formats.input_format,
        num_faces=SDPA_NUM_FACES,
        tile_dimensions=SDPA_TILE_DIMS,
        face_r_dim=SDPA_FACE_R_DIM,
    )
    tilized_B = tilize_block(
        src_B,
        dimensions_B,
        formats.input_format,
        num_faces=SDPA_NUM_FACES,
        tile_dimensions=SDPA_TILE_DIMS,
        face_r_dim=SDPA_FACE_R_DIM,
    )

    # Golden, in untilized (row-major) space to match the readback below. The column broadcast is
    # computed in TILIZED space because that is where the per-face column-0 value lives, then
    # untilized; the two per-group terms (A[g * num_tiles + t] op bcast_col(P_g)) are then formed
    # by the eltwise golden and summed row-major (the MOP's two passes accumulate into DEST for
    # every op).
    #
    # EltwiseBinaryGolden rather than a raw torch op: for MUL the products come off the FPU at
    # LoFi, which truncates the SrcA/SrcB mantissas before multiplying, and the generator models
    # that fidelity masking (ADD/SUB are fidelity-independent). Both operands are already quantized
    # here (stimuli in input_format, the scale straight out of BroadcastGolden), so passing
    # input_format re-quantizes nothing; it pins the fidelity masking to the SrcA/SrcB format.
    per_tile = SDPA_NUM_FACES * SDPA_FACE_R_DIM * 16
    broadcast_golden = get_golden_generator(BroadcastGolden)
    eltwise_golden = get_golden_generator(EltwiseBinaryGolden)
    operands = src_A.reshape(SDPA_TILE_PAIRS * num_tiles * rows, 32).to(torch_format)

    # A 16-bit DEST rounds each pass's result to the output format; a 32-bit DEST keeps the terms and
    # their sum in fp32 until the packer rounds it. EltwiseBinaryGolden rounds a masked MUL product to
    # the bf16 operand dtype even with a Float32 result format, so under a 32-bit DEST the MUL terms are
    # formed here from the masked operands in fp32 (as the srca_srcb sibling does); a LoFi product of a
    # 5-bit and a 7-bit significand is exact in fp32. Instantiated directly because compile-producer
    # replaces registered goldens with a dummy that does not implement fidelity masking.
    fp32_mul_terms = mathop == MathOperation.Elwmul and dest_acc == DestAccumulation.Yes
    fidelity_masking = EltwiseBinaryGolden()
    acc_format = (
        DataFormat.Float32
        if dest_acc == DestAccumulation.Yes
        else formats.output_format
    )
    golden_tensor = torch.zeros(num_tiles * rows * 32, dtype=format_dict[acc_format])
    for g in range(SDPA_TILE_PAIRS):
        scale = _bcast_col_untilized(
            tilized_B.flatten()[g * per_tile : (g + 1) * per_tile],
            formats.input_format,
            broadcast_golden,
        ).to(torch_format)
        for t in range(num_tiles):
            src_tile = g * num_tiles + t
            operand = operands[src_tile * rows : (src_tile + 1) * rows, :].flatten()
            if fp32_mul_terms:
                masked_a, masked_b = fidelity_masking._apply_fidelity_masking(
                    formats.input_format, operand, scale.flatten(), 0
                )
                term = masked_a.to(torch.float32) * masked_b.to(torch.float32)
            else:
                term = eltwise_golden(
                    mathop,
                    operand,
                    scale.flatten(),
                    acc_format,
                    MathFidelity.LoFi,
                    input_format=formats.input_format,
                )
            golden_tensor[t * rows * 32 : (t + 1) * rows * 32] += term.to(
                golden_tensor.dtype
            )
    golden_tensor = golden_tensor.to(torch_format)

    outcome = execute_llk(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        boot_mode=boot_mode,
        test_config_kwargs=dict(
            test_name=cpp_source,
            formats=formats,
            templates=[
                # The math MOP's SETC16 immediate requires a compile-time face count.
                NUM_FACES(SDPA_NUM_FACES, SDPA_NUM_FACES, SDPA_NUM_FACES),
                MATH_OP(mathop=mathop),
                SDPA_BCAST_NUM_TILES(sdpa_bcast_num_tiles=num_tiles),
                SDPA_BCAST_DENSE(sdpa_bcast_dense=dense),
            ],
            runtimes=[
                TILE_COUNT(num_tiles),
                IN_FACE_DIMS(
                    in0_face_r_dim=SDPA_FACE_R_DIM,
                    in1_face_r_dim=SDPA_FACE_R_DIM,
                ),
            ],
            variant_stimuli=StimuliConfig(
                tilized_A.flatten(),
                formats.input_format,
                tilized_B.flatten(),
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_A,
                tile_count_B=tile_cnt_B,
                tile_count_res=num_tiles,
                num_faces=SDPA_NUM_FACES,
                face_r_dim=SDPA_FACE_R_DIM,
                tile_dimensions=SDPA_TILE_DIMS,
                use_dense_tile_dimensions=True,
            ),
            dest_acc=dest_acc,
        ),
    )
    if is_perf:
        return
    res_from_L1 = outcome.result

    res_from_L1 = untilize_block(
        res_from_L1,
        formats.output_format,
        [num_tiles * rows, 32],
        num_faces=SDPA_NUM_FACES,
        tile_dimensions=SDPA_TILE_DIMS,
        face_r_dim=SDPA_FACE_R_DIM,
    ).flatten()

    assert len(res_from_L1) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"
