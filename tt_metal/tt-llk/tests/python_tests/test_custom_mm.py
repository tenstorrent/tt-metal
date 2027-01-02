# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Plain (non-compressed) custom_mm matmul on the Blackhole-only experimental LLK
pipeline (llk_{unpack_AB,math}_custom_mm.h, promoted by tt-metal #52727).

``llk_math_custom_mm.h`` had no tt-llk coverage before this test. The compressed
sibling (``test_matmul_custom_compressed.py``) exercises the compressed variant; this is
the first driver of the PLAIN path, and its harness is the compressed one with the
BFP quantization / meta stripped out.

What the LLK computes
---------------------
A standard tiled matmul ``C[M,N] = A[M,K] @ B[K,N]`` with the header's tile-shape limits:

  in0 (A)  -> SrcB, tile shape ``[{1,2,4,8}, 32]``: only the top two faces, each
              ``face_r_dim = M`` rows tall. So M is restricted to {1,2,4,8}.
  in1 (B)  -> SrcA, full ``[32,32]`` tiles, or 2-face ``[32,16]`` ones for N = 16 * ct_dim
              (``tile_c = 16``), which give ``[M,16]`` output tiles holding a single face.
  rt_dim = 1, ct_dim in [1,34] (bounded by DEST capacity), kt_dim >= 1, LoFi, or HiFi2
  with [32,32] in1 and a SplitAcc layout (test_custom_mm_hifi2*).

The SplitAcc layouts accumulate the second k-face apart and finalize on the last call,
merging it back; the other layouts need no finalization. Either way DEST ends up holding the
plain product. The result is packed as ``ct_dim`` output tiles; inside each tile the two
16-col faces (M x 16, row-major), or the one face of a 16-col tile, sit contiguously, then pad
out to a full 32-row tile.

Only defined lanes are asserted
-------------------------------
The LLK writes ONLY the top ``M`` rows of each output face. The remaining ``32 - M`` rows
of every 32-row DEST tile are undefined, so the reorder below drops the per-tile padding
and compares ONLY the ``M`` defined rows of each tile against the golden ``A @ B``.

Unpack MOP slot splits
----------------------
The unpack MOP covers one k-tile per iteration and spreads its ``ct_dim - 1`` reuses over
one, two or four template slots (llk_unpack_AB_custom_mm.h, _llk_unpack_AB_custom_mm_mop_config_):
A0 alone for ct = 1, A0 + B for ct 2 and 3, A0..A3 for ct 4 to 34. Odd widths are the ones
whose slots differ in length, so the sweeps include odd ct (3, 7, 25) as well as 1, even
widths and both ends of each slot configuration.

Blackhole only: these LLKs live only in the Blackhole tree and cannot run on WH/Quasar.
This test writes a correct-by-construction golden; runtime pass/fail is a BH-card check.
"""

from dataclasses import dataclass

import pytest
import torch
from conftest import blackhole_only, skip_for_quasar, skip_for_wormhole
from helpers.custom_mm_utils import face_walk_operands
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import MatmulGolden
from helpers.llk_params import (
    CustomMmDestLayout,
    DestAccumulation,
    DestSync,
    MathFidelity,
    PerfRunType,
)
from helpers.pack import pack_bfp4_b, pack_bfp8_b, pack_bfp16, pack_fp32
from helpers.param_config import input_output_formats, max_dest_tiles, parametrize
from helpers.perf.blaze import compile_only
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    CUSTOM_MM_CALLS,
    CUSTOM_MM_CLEAR_SRC,
    CUSTOM_MM_LAYOUT,
    DEST_SYNC,
    IN_FACE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    NUM_FACES,
    TILE_COUNT,
    TemplateParameter,
)
from helpers.tile_constants import DEFAULT_TILE_C_DIM, DEFAULT_TILE_R_DIM, FACE_C_DIM
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.unpack import unpack_bfp4_b, unpack_bfp8_b
from helpers.utils import passed_test

pytestmark = [skip_for_wormhole, skip_for_quasar]

# in0 (A/SrcB) row count. The header restricts this to {1,2,4,8}; 8 is the largest and
# exercises both faces at full height, 1/2/4 cover the narrow-M cases.
SUPPORTED_M = (1, 2, 4, 8)

# Packer for the plain B/result path, keyed on format. Float16_b packs as bf16, Float32
# as raw fp32; both round-trip through torch below so the golden folds in the same
# representation the device sees.
_PACKERS = {
    DataFormat.Float16_b: pack_bfp16,
    DataFormat.Float32: pack_fp32,
    DataFormat.Bfp8_b: lambda tensor, num_faces=4: bytes(
        pack_bfp8_b(tensor, num_faces=num_faces)
    ),
    DataFormat.Bfp4_b: lambda tensor, num_faces=4: bytes(
        pack_bfp4_b(tensor, num_faces=num_faces)
    ),
}

_BFP_UNPACKERS = {
    DataFormat.Bfp8_b: unpack_bfp8_b,
    DataFormat.Bfp4_b: unpack_bfp4_b,
}


@dataclass
class CUSTOM_MM_PRESERVE_SRC_ZERO_FLAG(TemplateParameter):
    """Math sets the Src zero flag to keep before the custom_mm init, as a preceding copy_init does."""

    preserve: bool = False

    def convert_to_cpp(self) -> str:
        return f"constexpr bool CUSTOM_MM_PRESERVE_SRC_ZERO_FLAG = {str(self.preserve).lower()};"


@dataclass
class CUSTOM_MM_TRANSPOSE(TemplateParameter):
    """Each in1 tile holds B^T, and the init transposes each face back on unpack."""

    transpose: bool = False

    def convert_to_cpp(self) -> str:
        return f"constexpr bool CUSTOM_MM_TRANSPOSE = {str(self.transpose).lower()};"


@dataclass
class CUSTOM_MM_READ_TRANSPOSED(TemplateParameter):
    """in1 tiles are stored c-major / k-minor and the unpacker walks them column by column."""

    in1_read_transposed: bool = False

    def convert_to_cpp(self) -> str:
        return f"constexpr bool CUSTOM_MM_READ_TRANSPOSED = {str(self.in1_read_transposed).lower()};"


@dataclass
class CUSTOM_MM_LEAD_DST_INDEX(TemplateParameter):
    """The DEST tile index of a lead call that writes, packs and leaves the same product in DEST before the
    dst_index 0 calls run in the same DEST section and with the same init (see custom_mm_test.cpp). Functional only,
    passed only when set and compile-only, so it adds no perf-report column."""

    lead_dst_index: int

    def convert_to_cpp(self) -> str:
        return f"#define CUSTOM_MM_LEAD_DST_INDEX {self.lead_dst_index}"


@dataclass
class CUSTOM_MM_DST_INDEX(TemplateParameter):
    """The DEST tile index of the main calls (see custom_mm_test.cpp). Functional only, passed only when set and
    compile-only, so it adds no perf-report column."""

    main_dst_index: int

    def convert_to_cpp(self) -> str:
        return f"#define CUSTOM_MM_DST_INDEX {self.main_dst_index}"


@dataclass
class CUSTOM_MM_LEAD_LIVE(TemplateParameter):
    """Keep the lead tiles live: the packer packs them after the main calls instead of before them, so the main calls
    must leave them intact. Functional only, passed only when set and compile-only."""

    def convert_to_cpp(self) -> str:
        return "#define CUSTOM_MM_LEAD_LIVE"


# With a lead call the result holds the main tiles, the lead tiles and two untouched neighbour tiles.
LEAD_NEIGHBOUR_TILES = 2


def _result_tile_count(ct, lead_dst_index):
    return 2 * ct + LEAD_NEIGHBOUR_TILES if lead_dst_index else ct


class CustomMMStimuliConfig(StimuliConfig):
    """A into buffer_A (kt*2 faces of [M,16]), B tilized into buffer_B (kt*ct [32,32] or [32,16] tiles).

    Mirrors compressed_utils.CompressedStimuliConfig but has no meta / buffer_C. The
    focused odd-K cases also use a uniform BFP4_b or BFP8_b stream for B.
    """

    def __init__(
        self,
        kt,
        ct,
        in0_format,
        in1_format,
        out_format,
        packed_a,
        packed_b,
        res_tiles=None,
    ):
        super().__init__(
            buffer_A=torch.zeros(
                1, dtype=torch.float32
            ),  # placeholder; real bytes below
            stimuli_A_format=in0_format,
            tile_count_A=kt,
            buffer_B=torch.zeros(1, dtype=torch.float32),  # placeholder
            stimuli_B_format=in1_format,
            tile_count_B=kt * ct,
            stimuli_res_format=out_format,
            tile_count_res=res_tiles if res_tiles is not None else ct,
        )
        self.packed_a = packed_a
        self.packed_b = packed_b
        # in0 is packed densely; reserve only its bytes
        self.tile_count_A = max(1, -(-len(packed_a) // self.tile_size_A_bytes))
        self._calculate_tile_sizes()

    def write(self, location: str = "0,0"):
        from ttexalens.tt_exalens_lib import write_to_device

        write_to_device(location, self.buf_a_addr, self.packed_a)
        write_to_device(location, self.buf_b_addr, self.packed_b)


def _build_custom_mm(
    M,
    kt,
    ct,
    formats,
    dest_acc,
    torch_a,
    torch_b,
    calls=None,
    preserve_zero_flag=False,
    layout=CustomMmDestLayout.Dense,
    dest_sync=DestSync.Half,
    tile_c=DEFAULT_TILE_C_DIM,
    transpose=False,
    read_transposed=False,
    clear_src=True,
    *,
    is_perf=False,
    run_types=None,
    loop_factor=1,
    math_fidelity=MathFidelity.LoFi,
    lead_dst_index=0,
    lead_live=False,
    dst_index=0,
):
    """Build (but do not run) one custom_mm variant; return it with its (M, N) golden.

    ``tile_c`` is the in1 and output tile width: 32, or 16 for [32,16] in1 tiles.
    ``transpose`` stores each in1 tile as B^T: [tile_c, 32], so [32,32] or [16,32].
    ``read_transposed`` stores the in1 tiles c-major / k-minor, the order the unpacker then walks.
    """
    K = kt * DEFAULT_TILE_R_DIM
    N = ct * tile_c
    in1_num_faces = 2 * tile_c // FACE_C_DIM
    in0_format = formats.input_format
    in1_format = formats.input_format_B
    out_format = formats.output_format
    in0_packer = _PACKERS[in0_format]
    in1_packer = _PACKERS[in1_format]

    # in0 (A -> SrcB): kt*2 faces of [M, 16], column-face order along K, contiguous.
    packed_a = b""
    for i in range(kt * 2):
        packed_a += in0_packer(torch_a[:, i * FACE_C_DIM : (i + 1) * FACE_C_DIM])

    # in1 (B -> SrcA): kt*ct [32,tile_c] tiles, k-major / c-minor, or c-major / k-minor with
    # read_transposed -- the order the SrcA CFGSHIFTMASK walk reads them. With transpose
    # each tile holds B^T, [tile_c, 32]; its faces still go along K in order for a [16,32] tile.
    in1_tile_dims = (
        [tile_c, DEFAULT_TILE_R_DIM] if transpose else [DEFAULT_TILE_R_DIM, tile_c]
    )
    packed_b = b""
    golden_b = torch_b.clone()
    tile_order = (
        [(r, c) for c in range(ct) for r in range(kt)]
        if read_transposed
        else [(r, c) for r in range(kt) for c in range(ct)]
    )
    for r, c in tile_order:
        rows = slice(r * DEFAULT_TILE_R_DIM, (r + 1) * DEFAULT_TILE_R_DIM)
        cols = slice(c * tile_c, (c + 1) * tile_c)
        blk = torch_b[rows, cols]
        if transpose:
            blk = blk.T.contiguous()
        # Face-major (tilized) layout inside each in1 tile. Tilize in the input
        # format so the returned dtype matches the packer (pack_fp32 rejects a
        # bfloat16 tensor, which is tilize_block's default Float16_b dtype).
        tiled_blk = tilize_block(
            blk,
            dimensions=in1_tile_dims,
            stimuli_format=in1_format,
            tile_dimensions=in1_tile_dims,
        ).flatten()
        # BFP packers need the face count; the others pack the whole tensor.
        packed_tile = (
            in1_packer(tiled_blk, num_faces=in1_num_faces)
            if in1_format in _BFP_UNPACKERS
            else in1_packer(tiled_blk)
        )
        packed_b += packed_tile
        if in1_format in _BFP_UNPACKERS:
            stored = untilize_block(
                _BFP_UNPACKERS[in1_format](packed_tile, num_faces=in1_num_faces),
                dimensions=in1_tile_dims,
                tile_dimensions=in1_tile_dims,
            )
            golden_b[rows, cols] = stored.T if transpose else stored

    # Golden: plain A @ B at the run's fidelity (LoFi or HiFi2), row-major, NOT tilized -- the device-side layout is
    # undone in _device_rows. Instantiate MatmulGolden directly (not via
    # get_golden_generator) so the compile-producer's dummy generator does not break the
    # narrow-M reshape.
    golden = MatmulGolden()(
        torch_a,
        golden_b,
        out_format,
        math_fidelity,
        input_A_dimensions=[M, K],
        input_B_dimensions=[K, N],
        tilize=False,
        input_A_format=in0_format,
        # BFP inputs were round-tripped through the exact bytes written to L1 above.
        input_B_format=(
            DataFormat.Float16_b if in1_format in _BFP_UNPACKERS else in1_format
        ),
    ).reshape(M, N)

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types or [PerfRunType.L1_TO_L1],
        test_config_kwargs=dict(
            test_name="sources/custom_mm_test.cpp",
            formats=formats,
            templates=[
                LOOP_FACTOR(loop_factor),
                CRK_TILE_DIMM(c_dimm=ct, r_dimm=1, k_dimm=kt),
                calls if calls is not None else CUSTOM_MM_CALLS(),
                CUSTOM_MM_PRESERVE_SRC_ZERO_FLAG(preserve_zero_flag),
                CUSTOM_MM_TRANSPOSE(transpose),
                CUSTOM_MM_READ_TRANSPOSED(read_transposed),
                CUSTOM_MM_CLEAR_SRC(clear_src),
                CUSTOM_MM_LAYOUT(layout),
                DEST_SYNC(dest_sync),
                MATH_FIDELITY(math_fidelity),
            ]
            + (
                [compile_only(CUSTOM_MM_LEAD_DST_INDEX(lead_dst_index))]
                if lead_dst_index
                else []
            )
            + ([compile_only(CUSTOM_MM_LEAD_LIVE())] if lead_live else [])
            + ([compile_only(CUSTOM_MM_DST_INDEX(dst_index))] if dst_index else []),
            runtimes=[
                # in0 has 2 faces; in1/result have 4/2, or 2/1 for 16-wide tiles.
                NUM_FACES(
                    num_faces=tile_c // FACE_C_DIM,
                    num_faces_A=2,
                    num_faces_B=in1_num_faces,
                ),
                IN_FACE_DIMS(in0_face_r_dim=M),
                TILE_COUNT(ct * kt),
            ],
            variant_stimuli=CustomMMStimuliConfig(
                kt,
                ct,
                in0_format,
                in1_format,
                out_format,
                packed_a,
                packed_b,
                res_tiles=_result_tile_count(ct, lead_dst_index),
            ),
            dest_acc=dest_acc,
        ),
    )
    return configuration, golden


def _device_rows(res, M, ct, out_format, tile_c=DEFAULT_TILE_C_DIM):
    """Undo the device result layout into row-major (M, N).

    The device packs ct tiles; within a tile the tile_c // 16 faces (M x FACE_C_DIM, row-major)
    sit contiguously, padded out to a full 32-row tile. Drop the per-tile padding
    (span = len // ct) and reorder to row-major (M, N). Only the M defined rows survive.
    """
    torch_out = torch.float32 if out_format == DataFormat.Float32 else torch.bfloat16
    res_tensor = torch.as_tensor(res, dtype=torch_out)
    faces_per_tile = tile_c // FACE_C_DIM
    per_tile = res_tensor.reshape(ct, -1)[:, : M * tile_c]
    return (
        per_tile.reshape(ct, faces_per_tile, M, FACE_C_DIM)
        .permute(2, 0, 1, 3)
        .reshape(M, ct * tile_c)
    )


def _seeded_operands(M, kt, ct, tile_c=DEFAULT_TILE_C_DIM):
    torch.manual_seed(0)
    torch_a = torch.randn((M, kt * DEFAULT_TILE_R_DIM), dtype=torch.float32)
    torch_b = torch.randn((kt * DEFAULT_TILE_R_DIM, ct * tile_c), dtype=torch.float32)
    return torch_a, torch_b


def _run_custom_mm(
    M,
    kt,
    ct,
    formats,
    dest_acc,
    calls=CUSTOM_MM_CALLS(),
    preserve_zero_flag=False,
    operands=None,
    layout=CustomMmDestLayout.Dense,
    tile_c=DEFAULT_TILE_C_DIM,
    transpose=False,
    read_transposed=False,
    clear_src=True,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    math_fidelity=MathFidelity.LoFi,
    lead_dst_index=0,
    lead_live=False,
    dst_index=0,
    dest_sync=DestSync.Half,
):
    """Run custom_mm functionally, or collect performance data when ``is_perf`` is true.

    Functional runs check the golden and return the (M, N) result. Performance runs
    require ``perf_report``, use ``run_types``/``loop_factor``, skip checking, and return
    ``None``. ``operands`` optionally supplies ``(A, B)`` instead of seeded operands.
    ``lead_dst_index`` adds the lead call of custom_mm_test.cpp: its tiles must match the same golden and its two
    untouched neighbour tiles must read zero; ``lead_live`` keeps them live across the main calls. ``dst_index`` is
    the main calls' first DEST tile.
    """
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    torch_a, torch_b = (
        operands if operands is not None else _seeded_operands(M, kt, ct, tile_c)
    )
    out_format = formats.output_format
    configuration, golden = _build_custom_mm(
        M,
        kt,
        ct,
        formats,
        dest_acc,
        torch_a,
        torch_b,
        calls,
        preserve_zero_flag,
        layout,
        tile_c=tile_c,
        transpose=transpose,
        read_transposed=read_transposed,
        clear_src=clear_src,
        dest_sync=dest_sync,
        is_perf=is_perf,
        run_types=run_types,
        loop_factor=loop_factor,
        math_fidelity=math_fidelity,
        lead_dst_index=lead_dst_index,
        lead_live=lead_live,
        dst_index=dst_index,
    )
    if is_perf:
        configuration.run(perf_report)
        return None
    result = list(configuration.run().result)
    tile_len = len(result) // _result_tile_count(ct, lead_dst_index)
    res_tensor = _device_rows(result[: ct * tile_len], M, ct, out_format, tile_c)

    torch_out = torch.float32 if out_format == DataFormat.Float32 else torch.bfloat16
    golden = golden.reshape(M, ct * tile_c).to(torch_out)

    # K-aware absolute floor (Float16_b / bf16 dest only): the single LoFi MVMUL
    # accumulates the K-deep sum in a bf16 dest, so rounding noise grows ~linearly per
    # k-tile -- a floor on small outputs that Float16_b's default atol (0.05) is too tight
    # for at kt>=4. Scale it by kt * mean|nonzero golden| (never below default; rtol/PCC
    # unchanged, PCC is the real gate and stays ~0.99999). This mirrors the proven
    # compressed sibling (compressed_utils.run_compressed). Float32 dest accumulates in
    # fp32, so its noise is negligible and it keeps the default (tighter) atol.
    custom_atol = None
    if math_fidelity == MathFidelity.HiFi2:
        # The HiFi2 golden models the fidelity masks per product but not the device's accumulation order, and
        # differs from the exact product by about as much as the device does, so a k-aware floor applies at either
        # DEST width. That the second phase ran is checked apart, against the LoFi golden, below.
        active_golden = golden.abs()
        active_golden = active_golden[active_golden > 0]
        mean_active = active_golden.mean().item() if active_golden.numel() else 0.0
        custom_atol = max(0.05, 0.01 * kt * mean_active)
    elif out_format == DataFormat.Float16_b:
        FLOAT16B_DEFAULT_ATOL = 0.05
        ACC_ATOL_PER_KT = 0.005
        active_golden = golden.abs()
        active_golden = active_golden[active_golden > 0]
        mean_active = active_golden.mean().item() if active_golden.numel() else 0.0
        custom_atol = max(FLOAT16B_DEFAULT_ATOL, ACC_ATOL_PER_KT * kt * mean_active)

    assert passed_test(
        golden, res_tensor, out_format, custom_atol=custom_atol, print_pcc=True
    ), (
        f"custom_mm matmul failed for M={M} kt={kt} ct={ct} tile_c={tile_c} transpose={transpose} "
        f"read_transposed={read_transposed} formats={formats}"
    )
    if lead_dst_index:
        lead_tensor = _device_rows(
            result[ct * tile_len : 2 * ct * tile_len], M, ct, out_format, tile_c
        )
        assert passed_test(
            golden, lead_tensor, out_format, custom_atol=custom_atol, print_pcc=True
        ), f"custom_mm lead call at dst_index {lead_dst_index} failed for M={M} kt={kt} ct={ct}"
        neighbours = _device_rows(
            result[2 * ct * tile_len :], M, LEAD_NEIGHBOUR_TILES, out_format, tile_c
        )
        assert torch.count_nonzero(neighbours).item() == 0, (
            f"custom_mm DEST tiles {lead_dst_index - 1} and {lead_dst_index + ct}, which no call writes, are not "
            f"zero: {torch.count_nonzero(neighbours).item()} nonzero values"
        )
    if math_fidelity == MathFidelity.HiFi2 and operands is None:
        # The second fidelity phase must show: the result sits much closer to the HiFi2 golden than to the LoFi one
        # (on random operands the LoFi error is 3 to 7 times the HiFi2 one).
        _, lofi_golden = _build_custom_mm(
            M,
            kt,
            ct,
            formats,
            dest_acc,
            torch_a,
            torch_b,
            calls,
            preserve_zero_flag,
            layout,
            tile_c=tile_c,
            transpose=transpose,
            read_transposed=read_transposed,
            clear_src=clear_src,
        )
        lofi_golden = lofi_golden.reshape(M, ct * tile_c).to(torch_out)
        err_hifi2 = (res_tensor.float() - golden.float()).abs().mean().item()
        err_lofi = (res_tensor.float() - lofi_golden.float()).abs().mean().item()
        assert err_hifi2 * 2 < err_lofi, (
            f"custom_mm HiFi2 result is not closer to the HiFi2 golden ({err_hifi2:.4g}) than to half the "
            f"LoFi one ({err_lofi:.4g}): the second fidelity phase did not run"
        )
    return res_tensor


# LoFi unless a test says otherwise; the HiFi2 cells are test_custom_mm_hifi2*.
# kt = 2 accumulates over several unpack MOP iterations; kt = 1 is covered by the compact sweep.
KT_DIMS = [2]

# Dense layout, 32 DEST rows per output tile: 16 tiles fit a 16-bit SyncHalf DEST (512 rows), 8 a 32-bit one
# (256 rows). 1 is the one-slot unpack MOP, 2 and 3 the two-slot ones, 4 the narrowest four-slot one and 7 an uneven
# four-slot split.
CT_DIMS_16BIT = [1, 2, 3, 4, 7, 16]
CT_DIMS_32BIT = [1, 3, 4, 7]


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    M=list(SUPPORTED_M),
    kt=KT_DIMS,
    ct=CT_DIMS_16BIT,
)
def test_custom_mm(formats, M, kt, ct):
    _run_custom_mm(M, kt, ct, formats, DestAccumulation.No)


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float32], same=True),
    M=list(SUPPORTED_M),
    kt=KT_DIMS,
    ct=CT_DIMS_32BIT,
)
def test_custom_mm_fp32_dest(formats, M, kt, ct):
    _run_custom_mm(M, kt, ct, formats, DestAccumulation.Yes)


# Every other case runs the default clear_src = true; this one covers the init without the SrcB clear.
@blackhole_only
def test_custom_mm_no_clear_src():
    formats = input_output_formats([DataFormat.Float16_b], same=True)[0]
    _run_custom_mm(1, 2, 2, formats, DestAccumulation.No, clear_src=False)


# A Float16_b output from a 32-bit DEST packs from a Float16_b source. The packer counts its DEST strides in pack
# source datums, not DEST datums, so the layout strides must follow the pack source.
NARROW_PACK_SRC_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
]


@blackhole_only
@parametrize(
    formats=NARROW_PACK_SRC_FORMATS,
    M=[1, 8],
    kt=KT_DIMS,
    ct=[1, 4, 7],
)
def test_custom_mm_fp32_dest_narrow_pack_src(formats, M, kt, ct):
    _run_custom_mm(M, kt, ct, formats, DestAccumulation.Yes)


# The SplitAcc layouts accumulate the second k-face apart and finalize on the last call. kt = 1 finalizes with no
# MOP iteration before it; the widths cover the one-, two- and four-slot unpack MOPs and fit the Default layout's
# 8 tiles.
SPLIT_ACC_LAYOUTS = [
    CustomMmDestLayout.DefaultSplitAcc,
    CustomMmDestLayout.DenseSplitAcc,
]


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    layout=SPLIT_ACC_LAYOUTS,
    M=[1, 8],
    kt=[1, 2, 9],
    ct=[1, 3, 7],
)
def test_custom_mm_split_acc(formats, layout, M, kt, ct):
    _run_custom_mm(M, kt, ct, formats, DestAccumulation.No, layout=layout)


@blackhole_only
@parametrize(layout=SPLIT_ACC_LAYOUTS, ct=[1, 2])
def test_custom_mm_split_acc_multi_call(layout, ct):
    """Only the last of several calls into the same tiles finalizes."""
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    _run_custom_mm(
        8,
        8,
        ct,
        formats,
        DestAccumulation.No,
        CUSTOM_MM_CALLS(num_calls=4),
        layout=layout,
    )


# kt above CUSTOM_MM_MAX_MOP_ITERATIONS (128) splits the unpack over several TT_MOPs, with the one-slot MOP at ct = 1
# and the four-slot one at ct = 4 (Bfp8_b weights keep that B within L1).
LONG_K_CASES = [
    pytest.param(
        8,
        200,
        1,
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        id="k200-ct1",
    ),
    pytest.param(
        1,
        256,
        1,
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        id="k256-ct1",
    ),
    pytest.param(
        8,
        130,
        4,
        InputOutputFormat(
            DataFormat.Float16_b, DataFormat.Float16_b, DataFormat.Bfp8_b
        ),
        id="k130-ct4-bfp8",
    ),
]


@blackhole_only
@pytest.mark.parametrize("M,kt,ct,formats", LONG_K_CASES)
def test_custom_mm_long_k(formats, M, kt, ct):
    """kt_dim past one TT_MOP's 128 iterations, at the one- and four-slot unpack MOP widths."""
    _run_custom_mm(M, kt, ct, formats, DestAccumulation.No)


# One walk (255), two (256, 300, and 510 = 2 x 255) and three (511, 765). The transposed case carries the SrcA
# column walk across a walk boundary. Bfp8_b and Bfp4_b weights keep B within L1.
FACE_WALK_CASES = [
    pytest.param(
        M,
        kt,
        ct,
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b, in1_format),
        read_transposed,
        id=f"m{M}-k{kt}-ct{ct}-{in1_format.name}"
        + ("-read_transposed" if read_transposed else ""),
    )
    for M, kt, ct, in1_format, read_transposed in (
        (8, 255, 1, DataFormat.Float16_b, False),
        (8, 256, 1, DataFormat.Float16_b, False),
        (8, 256, 2, DataFormat.Bfp8_b, False),
        (8, 300, 4, DataFormat.Bfp4_b, False),
        (2, 300, 4, DataFormat.Bfp4_b, True),
        (4, 510, 1, DataFormat.Bfp8_b, False),
        (8, 511, 1, DataFormat.Bfp8_b, False),
        (1, 765, 1, DataFormat.Bfp8_b, False),
    )
]


@blackhole_only
@pytest.mark.parametrize("M,kt,ct,formats,read_transposed", FACE_WALK_CASES)
def test_custom_mm_face_walk_exact(formats, M, kt, ct, read_transposed):
    """kt_dim at and past one SrcB face walk, compared exactly against A @ B."""
    torch_a, torch_b = face_walk_operands(M, kt, ct)
    res = _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        operands=(torch_a, torch_b),
        read_transposed=read_transposed,
    )
    golden = (torch_a @ torch_b).to(res.dtype)
    assert torch.equal(res, golden), (
        f"custom_mm kt={kt}: {(res != golden).sum().item()} of {res.numel()} "
        "outputs differ from the exact golden"
    )


ODD_K_CASES = [
    pytest.param(
        1,
        1,
        1,
        InputOutputFormat(
            DataFormat.Float16_b, DataFormat.Float16_b, DataFormat.Bfp4_b
        ),
        id="k1-ct1-bfp4-post1",
    ),
    pytest.param(
        1,
        9,
        2,
        InputOutputFormat(
            DataFormat.Float16_b, DataFormat.Float16_b, DataFormat.Bfp4_b
        ),
        id="k9-ct2-bfp4-post1",
    ),
]


@blackhole_only
@pytest.mark.parametrize("M,kt,ct,formats", ODD_K_CASES)
def test_custom_mm_odd_k(formats, M, kt, ct):
    """The post1 unpack tuning (Bfp4_b weights) at the one- and two-slot MOP widths, on a single and an odd kt."""
    _run_custom_mm(M, kt, ct, formats, DestAccumulation.No)


# Compact layout: 16 DEST rows per output tile, so a 16-bit SyncHalf DEST (512 rows) holds 32 tiles and a
# 32-bit one (256 rows) 16. 3 is the widest two-slot unpack MOP and 4 the narrowest four-slot one; 25 is an uneven
# four-slot split and 32 the widest DEST-legal width.
COMPACT_CT_DIMS_16BIT = [1, 3, 4, 7, 25, 32]
COMPACT_CT_DIMS_32BIT = [1, 16]


def _run_compact_against_default(
    M,
    kt,
    ct,
    formats,
    dest_acc,
    dest_sync=DestSync.Half,
    tile_c=DEFAULT_TILE_C_DIM,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    """Run Compact custom_mm functionally, or collect performance data.

    Functional runs require bit identity with Default-layout runs and check the golden.
    Performance runs require ``perf_report``, use ``run_types``/``loop_factor``, run only
    Compact without comparisons, and return ``None``.

    The reference packs the same B in column slices narrow enough for the default 64-row
    layout (8 tiles in a 16-bit SyncHalf DEST, 4 in a 32-bit one); only the compact run
    takes ``dest_sync``. Both do the same MVMULs
    in the same order, so any difference is a layout or unpack-walk error. A tolerance
    against the fp32 golden cannot tell those apart from bf16 accumulation rounding at these
    widths. A PCC check against the golden still guards the case of both being wrong alike.
    """
    out_format = formats.output_format
    torch_a, torch_b = _seeded_operands(M, kt, ct, tile_c)
    max_default_ct = max_dest_tiles(dest_acc)

    compact, golden = _build_custom_mm(
        M,
        kt,
        ct,
        formats,
        dest_acc,
        torch_a,
        torch_b,
        layout=CustomMmDestLayout.Compact,
        dest_sync=dest_sync,
        tile_c=tile_c,
        is_perf=is_perf,
        run_types=run_types,
        loop_factor=loop_factor,
    )
    if is_perf:
        if perf_report is None:
            raise ValueError("perf_report must be provided when is_perf=True")
        compact.run(perf_report)
        return None
    slices = []
    for c0 in range(0, ct, max_default_ct):
        width = min(max_default_ct, ct - c0)
        cols = slice(c0 * tile_c, (c0 + width) * tile_c)
        reference, _ = _build_custom_mm(
            M,
            kt,
            width,
            formats,
            dest_acc,
            torch_a,
            torch_b[:, cols],
            layout=CustomMmDestLayout.Default,
            tile_c=tile_c,
        )
        slices.append((width, reference))

    # Build every variant first: in the compile-producer phase the first run() skips the test.
    compact.prepare()
    for _, reference in slices:
        reference.prepare()

    result = _device_rows(compact.run().result, M, ct, out_format, tile_c)
    expected = torch.cat(
        [
            _device_rows(reference.run().result, M, width, out_format, tile_c)
            for width, reference in slices
        ],
        dim=1,
    )

    bits = torch.int32 if out_format == DataFormat.Float32 else torch.int16
    mismatched = result.view(bits) != expected.view(bits)
    assert not mismatched.any(), (
        f"compact custom_mm differs from the default layout in {int(mismatched.sum())} of "
        f"{mismatched.numel()} outputs (first at {mismatched.nonzero()[0].tolist()}) for "
        f"M={M} kt={kt} ct={ct} tile_c={tile_c} formats={formats}"
    )

    pcc = torch.corrcoef(
        torch.stack([result.float().flatten(), golden.float().flatten()])
    )[0, 1]
    assert pcc > 0.999, f"compact custom_mm PCC {pcc:.6f} against the golden"


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    M=[1, 8],
    kt=[1, 3],
    ct=COMPACT_CT_DIMS_16BIT,
)
def test_custom_mm_compact(formats, M, kt, ct):
    _run_compact_against_default(M, kt, ct, formats, DestAccumulation.No)


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float32], same=True),
    M=[1, 8],
    kt=[2],
    ct=COMPACT_CT_DIMS_32BIT,
)
def test_custom_mm_compact_fp32_dest(formats, M, kt, ct):
    _run_compact_against_default(M, kt, ct, formats, DestAccumulation.Yes)


@blackhole_only
@parametrize(
    formats=NARROW_PACK_SRC_FORMATS,
    M=[1, 8],
    kt=[2],
    ct=COMPACT_CT_DIMS_32BIT,
)
def test_custom_mm_compact_fp32_dest_narrow_pack_src(formats, M, kt, ct):
    """Compact strides from a Float16_b pack source on a 32-bit DEST, half the DEST row width."""
    _run_compact_against_default(M, kt, ct, formats, DestAccumulation.Yes)


# SyncFull gives a 16-bit DEST 1024 rows, room for 34 compact tiles: the widest unpack MOP, whose four slots carry
# 8, 8, 8 and 8 reuses at ct = 33 and 8, 8, 8 and 9 at ct = 34.
COMPACT_SYNC_FULL_CT_DIMS = [33, 34]


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    M=[1, 8],
    kt=[2],
    ct=COMPACT_SYNC_FULL_CT_DIMS,
)
def test_custom_mm_compact_sync_full(formats, M, kt, ct):
    _run_compact_against_default(
        M, kt, ct, formats, DestAccumulation.No, dest_sync=DestSync.Full
    )


COMPACT_WIDE_BFP_CASES = [
    pytest.param(
        8,
        3,
        3,
        InputOutputFormat(
            DataFormat.Float16_b, DataFormat.Float16_b, DataFormat.Bfp4_b
        ),
        id="k3-ct3-bfp4-post1",
    ),
    pytest.param(
        8,
        2,
        32,
        InputOutputFormat(
            DataFormat.Float16_b, DataFormat.Float16_b, DataFormat.Bfp4_b
        ),
        id="k2-ct32-bfp4-post1",
    ),
]


@blackhole_only
@pytest.mark.parametrize("M,kt,ct,formats", COMPACT_WIDE_BFP_CASES)
def test_custom_mm_compact_wide_bfp(formats, M, kt, ct):
    """The post1 unpack tuning (Bfp4_b weights) at the widest two-slot MOP and the widest four-slot one."""
    _run_compact_against_default(M, kt, ct, formats, DestAccumulation.No)


# Multi-call: K splits over back-to-back calls that accumulate into one DEST, the way the blaze
# Matmul drives row blocks. The kernel holds math back before each call, so the unpacker enters
# the next call while math still holds SrcB; a both-bank SrcB clear issued there by an execute
# (rather than once by the init) drops the SrcA writes it overlaps.
MULTI_CALL_CASES = [
    # (id, M, kt, ct, calls, in1 format)
    ("m1-ct1", 1, 32, 1, 16, DataFormat.Float16_b),
    ("m8-ct1", 8, 32, 1, 16, DataFormat.Float16_b),
    ("m1-ct2", 1, 16, 2, 8, DataFormat.Float16_b),
    ("m1-ct1-bfp8", 1, 32, 1, 16, DataFormat.Bfp8_b),
]


@blackhole_only
@pytest.mark.parametrize(
    "M,kt,ct,num_calls,in1_format",
    [pytest.param(*case[1:], id=case[0]) for case in MULTI_CALL_CASES],
)
def test_custom_mm_multi_call(M, kt, ct, num_calls, in1_format):
    """Back-to-back calls into one DEST, checked against the full-K golden."""
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b, in1_format)
    _run_custom_mm(
        M, kt, ct, formats, DestAccumulation.No, CUSTOM_MM_CALLS(num_calls=num_calls)
    )


# Smallest positive bf16 denormal, 2^-133; bf16 denormals are its multiples 1..127 (7 mantissa bits).
BF16_DENORMAL_MIN = 2.0**-133
BF16_DENORMAL_MANTISSAS = 1 << 7
# B is scaled up so a kept denormal gives a visibly nonzero product; the normal rows of A are scaled down
# by the same amount so their products stay O(1).
OPERAND_SCALE = 2.0**100


@blackhole_only
@pytest.mark.parametrize("ct", [1, 2])
def test_custom_mm_flushes_denormal_srcb_after_keep_flag(ct):
    """The init must restore the Src zero flag a preceding datacopy left at keep.

    Rows 0-3 of A (SrcB) are bf16 denormals, which a bf16 MVMUL flushes to zero; scaled by B they give nonzero
    products if kept, so those rows must come out exactly 0. The golden cannot tell flushed rows from kept
    ones at its tolerance, so only the exact-zero check guards them. Rows 4-7 are normal and check the rest
    of the product.
    """
    M, kt = 8, 2
    K, N = kt * DEFAULT_TILE_R_DIM, ct * DEFAULT_TILE_C_DIM
    denormal_rows = 4

    torch.manual_seed(0)
    torch_a = torch.randn((M, K), dtype=torch.float32) / OPERAND_SCALE
    torch_a[:denormal_rows] = (
        BF16_DENORMAL_MIN
        * torch.randint(1, BF16_DENORMAL_MANTISSAS, (denormal_rows, K)).float()
    )
    torch_b = torch.randn((K, N), dtype=torch.float32) * OPERAND_SCALE

    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    res = _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        preserve_zero_flag=True,
        operands=(torch_a, torch_b),
    )
    kept = res[:denormal_rows].float()
    assert (
        torch.count_nonzero(kept) == 0
    ), f"denormal SrcB rows were not flushed: max |value| {kept.abs().max().item():.3e}"


# N = 16: 2-face [32,16] in1 tiles and single-face [M,16] output tiles, so two MVMULs per tile instead of four.
# The DEST layouts are unchanged; the output face 1 slot stays unused.
N16 = 16
N16_CT_DIMS_16BIT = [1, 3, 16]
# Odd and above 1, so the Compact cases accumulate over several k-tiles.
N16_COMPACT_KT = 3


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    M=list(SUPPORTED_M),
    kt=[1, 2],
    ct=N16_CT_DIMS_16BIT,
)
def test_custom_mm_n16(formats, M, kt, ct):
    _run_custom_mm(M, kt, ct, formats, DestAccumulation.No, tile_c=N16)


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float32], same=True),
    M=[1, 8],
    kt=KT_DIMS,
    ct=[1, 7],
)
def test_custom_mm_n16_fp32_dest(formats, M, kt, ct):
    _run_custom_mm(M, kt, ct, formats, DestAccumulation.Yes, tile_c=N16)


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    layout=[CustomMmDestLayout.Default] + SPLIT_ACC_LAYOUTS,
    M=[1, 8],
    kt=[1, 9],
    ct=[1, 7],
)
def test_custom_mm_n16_layouts(formats, layout, M, kt, ct):
    _run_custom_mm(M, kt, ct, formats, DestAccumulation.No, layout=layout, tile_c=N16)


@blackhole_only
@parametrize(layout=SPLIT_ACC_LAYOUTS, ct=[1, 2])
def test_custom_mm_n16_split_acc_multi_call(layout, ct):
    """Only the last of several calls into the same 16-wide tiles finalizes."""
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    _run_custom_mm(
        8,
        8,
        ct,
        formats,
        DestAccumulation.No,
        CUSTOM_MM_CALLS(num_calls=4),
        layout=layout,
        tile_c=N16,
    )


@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    M=[1, 8],
    ct=[1, 25, 32],
)
def test_custom_mm_n16_compact(formats, M, ct):
    _run_compact_against_default(
        M, N16_COMPACT_KT, ct, formats, DestAccumulation.No, tile_c=N16
    )


# Long K and the BFP weight paths (Bfp4_b post1 tuning, Bfp8_b split over several TT_MOPs) with [32,16] in1 tiles.
N16_BFP_LONG_K_CASE_IDS = ("k256-ct1", "k130-ct4-bfp8", "k9-ct2-bfp4-post1")
N16_BFP_LONG_K_CASES = [
    case for case in LONG_K_CASES + ODD_K_CASES if case.id in N16_BFP_LONG_K_CASE_IDS
]
assert len(N16_BFP_LONG_K_CASES) == len(N16_BFP_LONG_K_CASE_IDS)


@blackhole_only
@pytest.mark.parametrize("M,kt,ct,formats", N16_BFP_LONG_K_CASES)
def test_custom_mm_n16_bfp_long_k(formats, M, kt, ct):
    _run_custom_mm(M, kt, ct, formats, DestAccumulation.No, tile_c=N16)


# transpose: each in1 tile holds B^T ([32,32], or [16,32] for N = 16) and the unpacker transposes each face back.
# The full-width cases are the reference for the narrow ones. SplitAcc changes which DEST slot the second k-face
# lands in, so it runs alongside Default.
@blackhole_only
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    tile_c=[DEFAULT_TILE_C_DIM, N16],
    layout=[CustomMmDestLayout.Default, CustomMmDestLayout.DefaultSplitAcc],
    M=[1, 8],
    kt=[1, 2],
    ct=[1, 3, 7],
)
def test_custom_mm_transpose(formats, tile_c, layout, M, kt, ct):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        layout=layout,
        tile_c=tile_c,
        transpose=True,
    )


# HiFi2: each output tile's four MVMULs run again at fidelity phase 1 (the next in1 mantissa bits), SplitAcc only.
# The production shapes (Kimi K3 KDA q/k/v projection: K = 7168, 64 columns per core, Bfp8_b weights, fp32 DEST; LM
# head: 8-row blocks, 160 columns per core, Bfp8_b weights) are the perf cells in perf_custom_mm.py.
HIFI2_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b, DataFormat.Bfp8_b),
]


@blackhole_only
@parametrize(
    formats=HIFI2_FORMATS,
    layout=SPLIT_ACC_LAYOUTS,
    M=[1, 8],
    kt=[1, 2, 9],
    ct=[1, 2, 5],
)
def test_custom_mm_hifi2(formats, layout, M, kt, ct):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        layout=layout,
        math_fidelity=MathFidelity.HiFi2,
    )


@blackhole_only
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32, DataFormat.Bfp8_b)
    ],
    M=[1, 8],
    kt=[2, 9],
    ct=[1, 2],
)
def test_custom_mm_hifi2_fp32_dest(formats, M, kt, ct):
    _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.Yes,
        layout=CustomMmDestLayout.DenseSplitAcc,
        math_fidelity=MathFidelity.HiFi2,
    )


@blackhole_only
@parametrize(layout=SPLIT_ACC_LAYOUTS, ct=[1, 2])
def test_custom_mm_hifi2_multi_call(layout, ct):
    """HiFi2 with only the last of several calls into the same tiles finalizing."""
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    _run_custom_mm(
        8,
        8,
        ct,
        formats,
        DestAccumulation.No,
        CUSTOM_MM_CALLS(num_calls=4),
        layout=layout,
        math_fidelity=MathFidelity.HiFi2,
    )


@blackhole_only
@parametrize(
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    M=[1, 2, 4],
    num_calls=[1, 4],
)
def test_custom_mm_hifi2_default_short_face(dest_acc, M, num_calls):
    """DefaultSplitAcc HiFi2 with in0 faces under 8 rows and ct_dim >= 2 runs phase 1 on rows +32..+63 of each tile.

    Covers 16-bit and fp32 DEST, one call and a chain of finalize = false calls that keep the phase-1 partials there.
    """
    out_format = (
        DataFormat.Float32 if dest_acc == DestAccumulation.Yes else DataFormat.Float16_b
    )
    _run_custom_mm(
        M,
        8,
        2,
        InputOutputFormat(DataFormat.Float16_b, out_format, DataFormat.Bfp8_b),
        dest_acc,
        CUSTOM_MM_CALLS(num_calls=num_calls),
        layout=CustomMmDestLayout.DefaultSplitAcc,
        math_fidelity=MathFidelity.HiFi2,
    )


# 16-bit DEST DenseSplitAcc HiFi2 with ct_dim 2 to 8 runs fidelity phase 1 on scratch rows 256 + 32 * dst_index on,
# and falls back to the shared rows when dst_index + ct_dim > 8. Each case runs such a fallback lead call, packs it,
# and then, without a re-init, runs the scratch calls at dst_index 0, whose scratch rows still hold the lead result.
HIFI2_LEAD_CALL_CASES = [
    pytest.param(
        M, kt, ct, lead, num_calls, id=f"m{M}-k{kt}-ct{ct}-lead{lead}-calls{num_calls}"
    )
    for M, kt, ct, lead, num_calls in (
        (1, 2, 2, 8, 1),
        (8, 2, 2, 8, 1),
        (8, 9, 5, 6, 1),
        (8, 8, 2, 8, 4),
        (1, 8, 5, 6, 4),
    )
]


@blackhole_only
@pytest.mark.parametrize("M,kt,ct,lead,num_calls", HIFI2_LEAD_CALL_CASES)
def test_custom_mm_hifi2_scratch_after_lead_call(M, kt, ct, lead, num_calls):
    """Scratch rows start each accumulation from zero, and the fallback's address-mode and replay swap is undone."""
    _run_custom_mm(
        M,
        kt,
        ct,
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        DestAccumulation.No,
        CUSTOM_MM_CALLS(num_calls=num_calls),
        layout=CustomMmDestLayout.DenseSplitAcc,
        math_fidelity=MathFidelity.HiFi2,
        lead_dst_index=lead,
    )


# The scratch path away from dst_index 0 (ZEROACC face base 16 + 2 * dst_index, scratch rows 256 + 32 * dst_index on),
# at the dst_index + ct_dim == 8 boundary, at ct_dim 8 (the whole upper half), and in SyncFull. A dead lead call
# (packed before the main calls) leaves its result in the main calls' scratch rows. A live one (packed after them)
# must come through intact: in SyncFull a lead at tile 24 leaves the math DEST offset at row 768, in the other half
# of DEST, so a scratch clear that ran before the main call set its own offset would clear the lead tiles instead.
HIFI2_SCRATCH_PLACEMENT_CASES = [
    pytest.param(
        M,
        kt,
        ct,
        dst_index,
        lead,
        lead_live,
        dest_sync,
        id=f"m{M}-k{kt}-ct{ct}-dst{dst_index}-lead{lead}{'live' if lead_live else ''}-sync{dest_sync.name}",
    )
    for M, kt, ct, dst_index, lead, lead_live, dest_sync in (
        (8, 2, 3, 5, 0, False, DestSync.Half),
        (1, 9, 2, 3, 0, False, DestSync.Half),
        (8, 2, 8, 0, 0, False, DestSync.Half),
        (1, 9, 8, 0, 0, False, DestSync.Half),
        (8, 2, 3, 5, 12, False, DestSync.Half),
        (8, 2, 5, 0, 0, False, DestSync.Full),
        (8, 2, 2, 0, 24, True, DestSync.Full),
        (1, 9, 5, 0, 24, True, DestSync.Full),
    )
]


@blackhole_only
@pytest.mark.parametrize(
    "M,kt,ct,dst_index,lead,lead_live,dest_sync", HIFI2_SCRATCH_PLACEMENT_CASES
)
def test_custom_mm_hifi2_scratch_placement(
    M, kt, ct, dst_index, lead, lead_live, dest_sync
):
    """Scratch rows follow dst_index, start from zero, and leave tiles outside them intact."""
    _run_custom_mm(
        M,
        kt,
        ct,
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        DestAccumulation.No,
        layout=CustomMmDestLayout.DenseSplitAcc,
        math_fidelity=MathFidelity.HiFi2,
        lead_dst_index=lead,
        lead_live=lead_live,
        dst_index=dst_index,
        dest_sync=dest_sync,
    )


@blackhole_only
@pytest.mark.parametrize(
    "M,kt,ct",
    [
        pytest.param(8, 256, 2, id="m8-k256-ct2"),
        pytest.param(1, 300, 1, id="m1-k300-ct1"),
    ],
)
def test_custom_mm_hifi2_face_walk_exact(M, kt, ct):
    """HiFi2 across SrcB face walks; the face-walk operands are exact at either fidelity."""
    formats = InputOutputFormat(
        DataFormat.Float16_b, DataFormat.Float16_b, DataFormat.Bfp8_b
    )
    torch_a, torch_b = face_walk_operands(M, kt, ct)
    res = _run_custom_mm(
        M,
        kt,
        ct,
        formats,
        DestAccumulation.No,
        operands=(torch_a, torch_b),
        layout=CustomMmDestLayout.DenseSplitAcc,
        math_fidelity=MathFidelity.HiFi2,
    )
    golden = (torch_a @ torch_b).to(res.dtype)
    assert torch.equal(res, golden), (
        f"custom_mm HiFi2 kt={kt}: {(res != golden).sum().item()} of {res.numel()} "
        "outputs differ from the exact golden"
    )
