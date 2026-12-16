# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

# ADVANCE TEST: covers experimental LLK sdpa_bcast_col_srca_srcb_reuse (tt-metal#47554 / tt-blaze#1971), promoted
# into tt_llk_blackhole/llk_lib/experimental/ on main by #53295. The compute kernel includes the canonical headers;
# the demo-fork shadow tree this test was first written against no longer exists.
#
# sdpa_bcast_col_srca_srcb_reuse documented contract (llk_math_sdpa_bcast_col_srca_srcb_reuse.h banner, plus what the
# op was measured to do on p100a):
#   - This is the DEST-to-DEST variant of the softmax scale step. It reuses DEST for BOTH operands: the MOP body is
#     [MOVD2A, MOVD2A, ELWMUL], so SrcA is refilled from DEST[dst] before every ELWMUL and every addrmod has
#     .srca.incr == 0. Nothing unpacked into SrcA survives, so there is no SrcA operand stream and no
#     Elwmul(src_A, src_B_bcast) golden -- an unpacked buffer_A tile would simply be discarded.
#   - Its ELWMUL carries CLR_NONE and ACCUMULATES into DEST, and SrcA is a copy of DEST, so the op computes
#         out = X + X * bcast_col(P)   ==   X * (1 + bcast_col(P))
#     with X the tile seeded at DEST[dst] and P the column source seeded at DEST[isrc]. This is exactly why the demo's
#     SFPU side subtracts 1 from the scale it produces ("Without -1: bcast = prev * exp + prev", sdpa.h:207-210).
#   - Both DEST indices are RAW DEST ROW offsets, not tile indices, so the kernel keeps them 64 apart (one 32x32 dest
#     tile) and passes isrc != dst -- with isrc == dst the golden degenerates to X * (1 + bcast_col(X)).
#   - The preamble waits on STALLWAIT(WAIT_SFPU | SRCA_VLD | SRCB_VLD), so the unpacker must call the SrcA+SrcB
#     dummy-valid helper _llk_unpack_A_sdpa_set_srca_srcb_dummy_valid_(), not the SrcB-only one.
#
# Geometry: the MOP covers two 8-row groups with dest.incr == 8 and srcb.incr == 0, i.e. 16 CONTIGUOUS dest rows with
# both halves reusing the same 8 per-row scales. That is the demo's tile -- an 8x32 logical tile packed into one
# 16x16 DEST face ("Each tile is 8x32, which is the same as a full 16x16 face", sdpa.h:317) with dest rows 0-7
# holding logical columns 0-15 and rows 8-15 holding columns 16-31. So the test drives one 16x16 face per logical
# tile (num_faces == 1 on the unpack/pack side for num_tiles 1, 4-face host tiles for num_tiles 4 and 8, see below)
# and builds the golden directly in that flat DEST-row order; the MATH mop still gets num_faces == 2, the only value
# its LLK_ASSERT permits, which is where the two 8-row chunks come from.
#
# This test deliberately does NOT share helpers/sdpa_bcast_utils.py with the srcb_reuse pair: same op family, but a
# different function of the inputs (DEST-to-DEST scale-by-(1+P) vs a two-operand-tile SrcA stream), so there is no
# common golden to factor out.
#
# The op template is swept: ELWSUB (the softmax max-subtract in compute_sdpa_chunk) carries acc_to_dest == 0 like the
# production call, so it OVERWRITES rather than accumulates: out[d, c] = X[d, c] - P[d % 8, 0]. ELWMUL is the output
# correction above. num_tiles is the number of MOP runs, each covering the next 16 contiguous DEST rows with the same
# 8 scales: num_tiles 1 is one 16x16 face, 4 and 8 (production chunk widths) seed X as one or two 4-face tiles so the
# 16 * num_tiles rows are contiguous. Both 16- and 32-bit DEST are covered.
#
# Blackhole-only (@blackhole_only): the primitive headers live under the Blackhole experimental/ tree.

import torch
from conftest import blackhole_only
from helpers.device import BootMode
from helpers.format_config import DataFormat
from helpers.golden_generators import EltwiseBinaryGolden
from helpers.llk_params import (
    DestAccumulation,
    MathFidelity,
    MathOperation,
    PerfRunType,
    format_dict,
)
from helpers.param_config import input_output_formats, parametrize, runtime
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATH_OP,
    NUM_FACES,
    SDPA_BCAST_NUM_TILES,
    TILE_COUNT,
)
from helpers.tile_constants import FACE_C_DIM, MAX_FACE_R_DIM
from helpers.utils import passed_test, result_tensor

# BF16 operands with the fidelity modes accepted by the SDPA correction selector.
SDPA_FORMATS = input_output_formats([DataFormat.Float16_b])

# The op's 8 logical rows; dest rows r and r + 8 share the scale from P dest row r.
LOGICAL_ROWS = 8
# MOP runs per call: 1 plus the chunk widths 4 and 8 compute_sdpa_chunk instantiates.
SDPA_TILE_COUNTS = [1, 4, 8]
# Host tile geometry per num_tiles: one 16x16 face per MOP run, packed into tiles of up to 4 faces so the seeded X
# is contiguous in DEST.
SDPA_TILE_DIMS = {1: [16, 16], 4: [32, 32], 8: [32, 32]}


def _fidelities(mathop):
    # Fidelity phases exist only for ELWMUL; ELWSUB takes the LoFi MOP.
    return list(MathFidelity) if mathop == MathOperation.Elwmul else [MathFidelity.LoFi]


def _cancellation_modes(mathop):
    # The cancellation stimuli model the O + O * (corr - 1) correction, i.e. ELWMUL only.
    return [False, True] if mathop == MathOperation.Elwmul else [False]


SDPA_BCAST_COL_SRCA_SRCB_REUSE_SWEEP = dict(
    formats=SDPA_FORMATS,
    mathop=[MathOperation.Elwsub, MathOperation.Elwmul],
    math_fidelity=_fidelities,
    num_tiles=SDPA_TILE_COUNTS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)


def _run_sdpa_bcast_col_srca_srcb_reuse(
    formats,
    mathop,
    math_fidelity,
    num_tiles,
    dest_acc,
    cancellation,
    boot_mode=BootMode.DEFAULT,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    torch_format = format_dict[formats.output_format]
    tile_dims = SDPA_TILE_DIMS[num_tiles]
    num_faces = tile_dims[0] * tile_dims[1] // (MAX_FACE_R_DIM * FACE_C_DIM)
    tile_cnt = num_tiles // num_faces
    dest_rows = num_tiles * MAX_FACE_R_DIM

    # buffer_A = X, the tiles the op updates in place. buffer_B = P, the column source; only column 0 of each of its
    # first 8 dest rows is read (that is what MOVD2B latches into SrcB and SRCB_BCAST_COL fans across the row).
    # The op is row-wise over DEST, so both buffers are handled as raw face-major data in DEST-row order: no tilize.
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=[tile_dims[0] * tile_cnt, tile_dims[1]],
        stimuli_format_B=formats.input_format,
        input_dimensions_B=tile_dims,
        tile_dimensions=tile_dims,
    )

    if cancellation:
        # SDPA corrects the previous chunk with O + O * (corr - 1). A max jump
        # makes corr small, exposing LoFi's truncated SrcA mantissa. Signed,
        # BF16-exact O values retain low mantissa bits; include corr == 0 too.
        columns = torch.arange(FACE_C_DIM)
        signs = torch.where(columns % 2 == 0, 1, -1)
        src_A = (
            ((8 + (columns + 1) / 16) * signs)
            .expand(dest_rows, FACE_C_DIM)
            .contiguous()
            .flatten()
            .to(torch_format)
        )
        correction = torch.tensor(
            [0, 1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4],
            dtype=torch_format,
        )
        src_B = torch.zeros(tile_dims[0] * tile_dims[1], dtype=torch_format).reshape(
            -1, FACE_C_DIM
        )
        src_B[:LOGICAL_ROWS, 0] = correction - 1
        src_B = src_B.flatten()

    # Golden, in the same flat DEST-row order the packer writes back. ELWSUB (acc_to_dest == 0) overwrites:
    #   out[d, c] = X[d, c] - P[d % 8, 0]
    # The op's ELWMUL carries CLR_NONE and
    # accumulates into DEST while SrcA is a copy of DEST, so what the hardware computes is
    #   out[d, c] = X[d, c] + X[d, c] * P[d % 8, 0]
    # rather than the algebraically equal X * (1 + P): only the PRODUCT goes through the FPU, so only the
    # product carries fidelity masking (LoFi uses 5 SrcA mantissa bits and 7 SrcB bits). The column repeats
    # every 8 dest rows because srcb.incr == 0 across the MOP's two 8-row chunks.
    x = src_A.reshape(dest_rows, FACE_C_DIM).to(torch_format)
    p_col0 = src_B.reshape(-1, FACE_C_DIM).to(torch_format)[:LOGICAL_ROWS, 0]
    bcast_col = (
        p_col0.repeat(dest_rows // LOGICAL_ROWS)
        .reshape(dest_rows, 1)
        .expand(dest_rows, FACE_C_DIM)
    )
    # Follow the dest-reuse golden in test_eltwise_binary: mask the original
    # operands for each fidelity phase. Accumulate into the seed before the
    # final output cast; rounding the product to BF16 first loses cancellation.
    # Instantiate directly because compile-producer replaces registered goldens
    # with a dummy that does not implement fidelity masking.
    if mathop == MathOperation.Elwsub:
        golden_tensor = x.flatten().to(torch.float32) - bcast_col.flatten().to(
            torch.float32
        )
    else:
        binary_golden = EltwiseBinaryGolden()
        golden_tensor = x.flatten().to(torch.float32)
        for phase in range(max(1, math_fidelity.value)):
            a, b = binary_golden._apply_fidelity_masking(
                formats.input_format, x.flatten(), bcast_col.flatten(), phase
            )
            golden_tensor += a.to(torch.float32) * b.to(torch.float32)
    golden_tensor = golden_tensor.to(torch_format)

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        boot_mode=boot_mode,
        test_config_kwargs={
            "test_name": "sources/sdpa_bcast_col_srca_srcb_reuse_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(loop_factor),
                MATH_FIDELITY(math_fidelity),
                MATH_OP(mathop=mathop),
                SDPA_BCAST_NUM_TILES(sdpa_bcast_num_tiles=num_tiles),
                # The addrmod SETC16 requires a compile-time face count. The MOP's
                # separate fixed inner-loop count remains in the C++ driver.
                NUM_FACES(num_faces, num_faces, num_faces),
            ],
            "runtimes": [
                TILE_COUNT(tile_cnt),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_A,
                tile_count_B=tile_cnt_B,
                tile_count_res=tile_cnt,
                num_faces=num_faces,
                face_r_dim=MAX_FACE_R_DIM,
                tile_dimensions=tile_dims,
                use_dense_tile_dimensions=True,
            ),
            "dest_acc": dest_acc,
        },
    )

    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


@blackhole_only
@parametrize(
    **SDPA_BCAST_COL_SRCA_SRCB_REUSE_SWEEP,
    cancellation=runtime(_cancellation_modes),
)
def test_sdpa_bcast_col_srca_srcb_reuse(
    formats,
    mathop,
    math_fidelity,
    num_tiles,
    dest_acc,
    cancellation,
    boot_mode=BootMode.DEFAULT,
):
    _run_sdpa_bcast_col_srca_srcb_reuse(
        formats,
        mathop,
        math_fidelity,
        num_tiles,
        dest_acc,
        cancellation,
        boot_mode,
    )
