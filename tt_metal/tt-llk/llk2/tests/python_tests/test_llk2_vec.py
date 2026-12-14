# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 SFPU activations (llk::vec_*) through the Compute API.

One kernel (llk2_vec_compute_api_test.cpp) picks the activation from a compile-time parameter; only the golden
changes per activation. Stimuli domains, goldens and tolerances are the ones test_eltwise_unary_sfpu.py uses.

test_llk2_vec_exp_recip covers vec_exp and vec_recip in their forms (Exact, Fast, Polynomial) and regions (All,
LeftFaces, LeftFacesEvenColumns, TopFaces)
with torch goldens and per-path tolerances in the style of test_sfpu_sdpa.py, and checks which datums each one writes.
"""

import struct
from dataclasses import dataclass

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import UnarySFPUGolden, get_golden_generator
from helpers.llk_params import (
    ApproximationMode,
    DestAccumulation,
    MathOperation,
    format_dict,
)
from helpers.param_config import parametrize
from helpers.sfpu_accuracy_budget import accuracy_contract
from helpers.sfpu_domains import exclude_undefined, for_op_pipeline
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import DEST_SYNC, TemplateParameter
from helpers.utils import passed_test
from llk2_paths import cpp_source, include_dirs

# The llk::VecFunction enumerator (resolver/vec_function.h) for each activation, and the harness op whose golden,
# domain and tolerance it uses.
VEC_FUNCTIONS = {
    "silu": ("Silu", MathOperation.Silu),
    "tanh": ("Tanh", MathOperation.Tanh),
    "gelu": ("Gelu", MathOperation.Gelu),
    "gelu_tanh": ("GeluTanh", MathOperation.GeluTanh),
    "relu_max": ("ReluMax", MathOperation.ReluMax),
    "sigmoid": ("Sigmoid", MathOperation.Sigmoid),
    "hardsigmoid": ("Hardsigmoid", MathOperation.Hardsigmoid),
    "hardtanh": ("Hardtanh", MathOperation.Hardtanh),
    "selu": ("Selu", MathOperation.Selu),
    "softplus": ("Softplus", MathOperation.Softplus),
    "log": ("Log", MathOperation.Log),
}

# Activations the target kernel also runs in their fast (approximate) form.
HAS_FAST_FORM = {"tanh", "gelu", "gelu_tanh", "sigmoid"}

# Where the fast form is a different kernel with its own harness op (domain and tolerance), that op.
FAST_FORM_OP = {"sigmoid": MathOperation.SigmoidAppx}


# The llk::Thread enumerator (tensor/tensor.h) for the thread that drives the SFPU.
VEC_THREADS = {"math": "Math", "pack": "Pack"}


@dataclass
class LLK2_VEC(TemplateParameter):
    function: str
    form: str  # llk::VecForm: Exact, Fast or Polynomial
    thread: str
    rows: int
    cols: int
    scale: int = 0x3F800000  # exp's input scale, an FP32 bit pattern
    region: str = "All"  # llk::VecRegion: All, LeftFaces, LeftFacesEvenColumns or TopFaces
    chunk_tiles: int = 0  # tiles per call (one tile row); 0: the whole tensor in one call

    def convert_to_cpp(self) -> str:
        return (
            '#include "resolver/vec_function.h"\n'
            '#include "tensor/tensor.h"\n'
            f"constexpr auto VEC_FUNCTION = llk::VecFunction::{self.function};\n"
            f"constexpr auto VEC_FORM = llk::VecForm::{self.form};\n"
            f"constexpr auto VEC_REGION = llk::VecRegion::{self.region};\n"
            f"constexpr auto VEC_THREAD = llk::Thread::{self.thread};\n"
            f"constexpr std::uint32_t ROWS = {self.rows};\n"
            f"constexpr std::uint32_t COLS = {self.cols};\n"
            f"constexpr std::uint32_t VEC_SCALE = {self.scale:#010x}u;\n"
            f"constexpr std::uint32_t VEC_CHUNK_TILES = {self.chunk_tiles};"
        )


def _variants():
    variants = []
    for name in VEC_FUNCTIONS:
        for fast in (False, True) if name in HAS_FAST_FORM else (False,):
            variants.append((name, fast))
    return variants


# bf16 in both Dest modes; fp32 in the 32-bit Dest mode, unpacked straight to Dest.
FORMATS_AND_DEST = [
    (
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        DestAccumulation.No,
    ),
    (
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        DestAccumulation.Yes,
    ),
    (InputOutputFormat(DataFormat.Float32, DataFormat.Float32), DestAccumulation.Yes),
]


@parametrize(
    variant=_variants(),
    format_and_dest=FORMATS_AND_DEST,
    thread=list(VEC_THREADS),
    input_dimensions=[[32, 32], [64, 64]],
)
def test_llk2_vec(variant, format_and_dest, thread, input_dimensions):
    name, fast = variant
    formats, dest_acc = format_and_dest
    function, mathop = VEC_FUNCTIONS[name]
    if fast:
        mathop = FAST_FORM_OP.get(name, mathop)
    approx_mode = ApproximationMode.Yes if fast else ApproximationMode.No
    torch.manual_seed(0)

    spec_A = exclude_undefined(
        mathop,
        for_op_pipeline(
            mathop,
            formats.input_format,
            formats.output_format,
            approx_mode=approx_mode,
        ).spec_A,
    )
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec_A,
    )

    golden = get_golden_generator(UnarySFPUGolden)(
        mathop,
        src_A,
        formats.output_format,
        dest_acc,
        formats.input_format,
        input_dimensions,
    )

    configuration = TestConfig(
        cpp_source("llk2_vec_compute_api_test.cpp"),
        formats,
        templates=[
            DEST_SYNC(),
            LLK2_VEC(
                function,
                "Fast" if fast else "Exact",
                VEC_THREADS[thread],
                input_dimensions[0],
                input_dimensions[1],
            ),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=formats.input_format.is_32_bit()
        and dest_acc == DestAccumulation.Yes,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )

    res = configuration.run().result
    assert len(res) == len(
        golden
    ), "Result tensor and golden tensor are not of the same length"

    contract = accuracy_contract(
        mathop,
        output_format=formats.output_format,
        input_format=formats.input_format,
        approx_mode=approx_mode,
        dest_acc=dest_acc,
        arch=TestConfig.CHIP_ARCH,
    )
    res_tensor = torch.tensor(res, dtype=format_dict[formats.output_format])
    assert passed_test(
        golden, res_tensor, formats.output_format, **contract.tolerance_kwargs()
    ), "Assert against golden failed"


# ---- The SDPA functions: exp (score and statistics forms) and reciprocal ----

TILE_DATUMS = 1024
FACE_DATUMS = 256
FACE_DIM = 16

FP32_ONE = 0x3F800000
SDPA_SCALE = 0x3DB504F3  # 1 / sqrt(128) = 0.08838834764831845, Wan 2.2's head dim; bf16 0x3DB5 = 0.08837890625


def _fp32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _bf16(bits: int) -> float:
    """The FP32 pattern truncated to bf16, as 1.0's exp takes its scale (scale_fp32 >> 16)."""
    return _fp32(bits & 0xFFFF0000)


def _tile_masks():
    """Datums of one tile, in the tile order L1 holds (four 16 x 16 faces, row-major each), that a walk writes."""
    i = torch.arange(TILE_DATUMS)
    face = i // FACE_DATUMS
    col = i % FACE_DIM
    left = face % 2 == 0  # faces 0 and 2: tile columns 0..15
    return {
        "all": torch.ones(TILE_DATUMS, dtype=torch.bool),
        "left": left,  # 1.0's VectorMode::C
        "left_even": left & (col % 2 == 0),  # VecRegion::LeftFacesEvenColumns
        "top": face < 2,  # faces 0 and 1: tile rows 0..15, VecRegion::TopFaces (1.0's VectorMode::R)
    }


# name: (llk::VecFunction, llk::VecRegion, the datums that region writes, the forms run on it)
SDPA_FUNCTIONS = {
    # The fast exp is unclamped Schraudolph, right for scale x in [-88, 0.72]: scores after max subtraction.
    "exp": ("Exp", "All", "all", ("Exact", "Fast")),
    "exp_left_faces": ("Exp", "LeftFaces", "left", ("Exact",)),
    "exp_even_columns": (
        "Exp",
        "LeftFacesEvenColumns",
        "left_even",
        ("Polynomial", "Exact"),
    ),
    "recip": ("Reciprocal", "All", "all", ("Exact", "Fast")),
    "recip_left_faces": ("Reciprocal", "LeftFaces", "left", ("Exact", "Fast")),
    "exp_top_faces": ("Exp", "TopFaces", "top", ("Exact",)),  # ext.vec_region_top_faces (llk-regen U09)
    "recip_top_faces": ("Reciprocal", "TopFaces", "top", ("Exact",)),
}

# (atol, rtol), bf16 out. The fast exp is Schraudolph: up to 3.1% off by construction (modelled), plus the bf16 store
# truncating its low mantissa bit (0.8%). The others: twice the bf16 step, as test_sfpu_sdpa.py's bf16 rows, with an
# atol far below the smallest output (exp(-20) ~ 2e-9, 1 / 1e4) so it never decides a comparison.
SDPA_TOLERANCES = {
    ("exp", "Fast"): (1e-12, 5e-2),
    ("exp", "Exact"): (1e-12, 1.6e-2),
    ("exp_left_faces", "Exact"): (1e-12, 1.6e-2),
    ("exp_even_columns", "Exact"): (1e-12, 1.6e-2),
    ("exp_even_columns", "Polynomial"): (1e-12, 1.6e-2),
    ("recip", "Fast"): (1e-12, 1.6e-2),
    ("recip", "Exact"): (1e-12, 1.6e-2),
    ("recip_left_faces", "Fast"): (1e-12, 1.6e-2),
    ("recip_left_faces", "Exact"): (1e-12, 1.6e-2),
    ("exp_top_faces", "Exact"): (1e-12, 1.6e-2),
    ("recip_top_faces", "Exact"): (1e-12, 1.6e-2),
}


# rtol with Float32 data and results in a 32-bit Dest: no bf16 store, so what each function computes there. Measured
# on the board: the fast exp 3.12e-2 (Schraudolph's own error), the exact exp and reciprocal 1.2e-7 (one FP32 ulp), the
# polynomial exp 3.6e-6, the fast reciprocal 5.6e-3.
SDPA_FP32_RTOL = {
    ("exp", "Fast"): 3.2e-2,
    ("exp", "Exact"): 5e-7,
    ("exp_left_faces", "Exact"): 5e-7,
    ("exp_even_columns", "Exact"): 5e-7,
    ("exp_even_columns", "Polynomial"): 1e-5,
    ("recip", "Fast"): 8e-3,
    ("recip", "Exact"): 5e-7,
    ("recip_left_faces", "Fast"): 8e-3,
    ("recip_left_faces", "Exact"): 5e-7,
    ("exp_top_faces", "Exact"): 5e-7,
    ("recip_top_faces", "Exact"): 5e-7,
}


def _sdpa_variants():
    variants = []
    for name, (_, _, _, forms) in SDPA_FUNCTIONS.items():
        scales = (FP32_ONE, SDPA_SCALE) if name.startswith("exp") else (FP32_ONE,)
        for form in forms:
            for scale in scales:
                variants.append((name, form, scale))
    return variants


def _sdpa_stimulus(name, form, scale, tiles):
    """bf16 inputs. exp: scale * x uniform over its range (so the scale moves every output); recip: log-uniform."""
    n = tiles * TILE_DATUMS
    if name.startswith("recip"):
        x = torch.exp(torch.empty(n).uniform_(0.0, torch.log(torch.tensor(1e4)).item()))
    else:
        lo, hi = (-16.0, 0.5) if form == "Fast" else (-20.0, 5.0)
        x = torch.empty(n).uniform_(lo, hi) / _fp32(scale)
    return x.to(torch.bfloat16)


def _sdpa_golden(name, form, scale, x):
    xf = x.to(torch.float32)
    if name.startswith("recip"):
        return 1.0 / xf
    # The fast exp folds the FP32 scale into its constants; the others multiply by it rounded to bf16.
    s = _fp32(scale) if form == "Fast" else _bf16(scale)
    return torch.exp(xf * s)


@parametrize(
    variant=_sdpa_variants(),
    dest_acc=[
        DestAccumulation.No,
        DestAccumulation.Yes,
    ],  # SDPA's is 16-bit; the 32-bit Dest takes other SFPI forms
    thread=list(VEC_THREADS),
    input_dimensions=[[32, 64]],
)
def test_llk2_vec_exp_recip(variant, dest_acc, thread, input_dimensions):
    run_vec_exp_recip(variant, dest_acc, thread, input_dimensions)


# exp's half-face bodies on one tile, two tiles in a row and three in a column ([96, 32]: three tiles in one call).
@parametrize(
    variant=[
        ("exp_even_columns", form, scale)
        for form in ("Polynomial", "Exact")
        for scale in (FP32_ONE, SDPA_SCALE)
    ],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    thread=list(VEC_THREADS),
    input_dimensions=[[32, 32], [32, 64], [96, 32]],
)
def test_llk2_vec_exp_even_columns_grids(variant, dest_acc, thread, input_dimensions):
    run_vec_exp_recip(variant, dest_acc, thread, input_dimensions)


# The fast exp's block walk (llk_lib/vec.h, vec_block_walk): every tile of a tensor in one call, the Dest row counter
# running on from tile to tile and the SFPU pipeline drained once. [1, 2] and [1, 4] tiles fit either Dest mode's
# section; [1, 8] and [2, 4] are a whole 16-bit section (SDPA's exp block), the longest walk there is: 512 rows.
# Every datum of every tile is compared, so a tile boundary that lost or repeated a row shows. The pack behind the
# exp takes the tensor from the SFPU on the SFPU's own thread and across the math -> pack hand-off.
@parametrize(
    variant=[("exp", "Fast", scale) for scale in (FP32_ONE, SDPA_SCALE)],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    thread=list(VEC_THREADS),
    input_dimensions=[[32, 64], [32, 128], [32, 256], [64, 128]],
)
def test_llk2_vec_exp_block_walk(variant, dest_acc, thread, input_dimensions):
    tiles = input_dimensions[0] * input_dimensions[1] // TILE_DATUMS
    if dest_acc == DestAccumulation.Yes and tiles > 4:
        pytest.skip("a 32-bit Dest section holds 4 tiles")
    run_vec_exp_recip(variant, dest_acc, thread, input_dimensions)


# The same functions on Float32 data in a 32-bit Dest (the input goes straight to Dest, 32 bits; the result is packed
# as Float32): what the function itself computes there, without the bf16 store's rounding. One tile row of two tiles,
# and the fast exp's block walk over a whole 32-bit section.
@parametrize(
    variant=_sdpa_variants(),
    thread=list(VEC_THREADS),
    input_dimensions=[[32, 64]],
)
def test_llk2_vec_exp_recip_fp32(variant, thread, input_dimensions):
    run_vec_exp_recip(
        variant, DestAccumulation.Yes, thread, input_dimensions, DataFormat.Float32
    )


@parametrize(
    variant=[("exp", "Fast", scale) for scale in (FP32_ONE, SDPA_SCALE)],
    thread=list(VEC_THREADS),
    input_dimensions=[[32, 128], [64, 64]],
)
def test_llk2_vec_exp_block_walk_fp32(variant, thread, input_dimensions):
    run_vec_exp_recip(
        variant, DestAccumulation.Yes, thread, input_dimensions, DataFormat.Float32
    )


def run_vec_exp_recip(
    variant, dest_acc, thread, input_dimensions, data_format=DataFormat.Float16_b
):
    name, form, scale = variant
    function, region, footprint, _ = SDPA_FUNCTIONS[name]
    formats = InputOutputFormat(data_format, data_format)
    tiles = input_dimensions[0] * input_dimensions[1] // TILE_DATUMS
    torch.manual_seed(0)

    # Tiles in L1 order: the stimulus is generated in that order, so the footprint masks index it directly.
    src_A = _sdpa_stimulus(name, form, scale, tiles).to(format_dict[data_format])
    src_B = torch.zeros_like(src_A)
    written = _tile_masks()[footprint].repeat(tiles)
    golden = torch.where(
        written, _sdpa_golden(name, form, scale, src_A), src_A.to(torch.float32)
    )

    configuration = TestConfig(
        cpp_source("llk2_vec_compute_api_test.cpp"),
        formats,
        templates=[
            DEST_SYNC(),
            LLK2_VEC(
                function,
                form,
                VEC_THREADS[thread],
                input_dimensions[0],
                input_dimensions[1],
                scale,
                region,
            ),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tiles,
            tile_count_B=tiles,
            tile_count_res=tiles,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=data_format.is_32_bit() and dest_acc == DestAccumulation.Yes,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )

    res = configuration.run().result
    assert len(res) == len(
        golden
    ), "Result tensor and golden tensor are not of the same length"
    res_tensor = torch.tensor(res, dtype=format_dict[formats.output_format])

    # What the function must not write keeps its input, bit for bit.
    untouched = ~written
    assert torch.equal(
        res_tensor[untouched].to(torch.float32), src_A[untouched].to(torch.float32)
    ), f"{name} wrote outside its footprint ({footprint})"

    atol, rtol = SDPA_TOLERANCES[(name, form)]
    if data_format == DataFormat.Float32:
        rtol = SDPA_FP32_RTOL[(name, form)]
        rel = (res_tensor.float() - golden).abs() / golden.abs().clamp(min=atol)
        assert (
            rel.max().item() <= rtol
        ), f"{name}: off by {rel.max().item():.3g} relative at datum {rel.argmax().item()} (rtol={rtol:g})"
        return
    assert passed_test(
        golden, res_tensor, formats.output_format, custom_atol=atol, custom_rtol=rtol
    ), f"Assert against golden failed (atol={atol:g}, rtol={rtol:g})"


# ---- relu (llk-regen U09 TI-3): 1.0's relu_tile, bit for bit ----

RELU_SPECIALS_FP32 = [0.0, -0.0, float("inf"), float("-inf"), float("nan"), -float("nan"), 1e-40, -1e-40, 1e-30, -1e-30,
                      3.0e38, -3.0e38, 1.0, -1.0, 2.5, -2.5]


def _relu_golden_bits(x):
    """relu_tile: lanes below +0.0 (negatives, -0.0, -inf, negative denormals, -NaN) become +0.0; every other
    datum keeps its bits. Computed on the bit patterns so NaN payloads and denormals are compared exactly."""
    bits = x.view(torch.int32) if x.dtype == torch.float32 else x.view(torch.int16)
    return torch.where(bits < 0, torch.zeros_like(x), x)


@parametrize(
    format_and_dest=FORMATS_AND_DEST,
    thread=list(VEC_THREADS),
    input_dimensions=[[32, 32], [64, 64]],
)
def test_llk2_vec_relu(format_and_dest, thread, input_dimensions):
    formats, dest_acc = format_and_dest
    data_format = formats.input_format
    tiles = input_dimensions[0] * input_dimensions[1] // TILE_DATUMS
    n = tiles * TILE_DATUMS
    torch.manual_seed(0)
    x = torch.empty(n).normal_(0.0, 3.0)
    if data_format == DataFormat.Float32:
        # fp32 straight to a 32-bit Dest: the specials (denormals, NaNs) reach the SFPU unchanged.
        x[: len(RELU_SPECIALS_FP32)] = torch.tensor(RELU_SPECIALS_FP32)
    src_A = x.to(format_dict[data_format])
    src_B = torch.zeros_like(src_A)
    golden = _relu_golden_bits(src_A)

    configuration = TestConfig(
        cpp_source("llk2_vec_compute_api_test.cpp"),
        formats,
        templates=[
            DEST_SYNC(),
            LLK2_VEC("Relu", "Exact", VEC_THREADS[thread], input_dimensions[0], input_dimensions[1]),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tiles,
            tile_count_B=tiles,
            tile_count_res=tiles,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=data_format.is_32_bit() and dest_acc == DestAccumulation.Yes,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = configuration.run().result
    assert len(res) == len(golden), "Result tensor and golden tensor are not of the same length"
    res_tensor = torch.tensor(res, dtype=format_dict[formats.output_format])
    view = torch.int32 if data_format == DataFormat.Float32 else torch.int16
    diff = res_tensor.view(view) != golden.view(view)
    assert not diff.any(), f"relu: {int(diff.sum())} datums differ in bits, first at {int(diff.nonzero()[0])}"


# ---- log (llk-regen u01-log): LLK 1.0's ULP budget, measured with the ULP sweep's own machinery ----
#
# The Log rows of sfpu_accuracy_budget_bh.yaml are LLK 1.0's measured max ULP over x in (0, inf), per input format,
# output format and Dest mode. test_llk2_vec_log_ulp feeds llk::vec_log exactly what test_unary_sfpu_ulp.py feeds
# 1.0's log (ulp_sweep.sweep_spec: every normal bf16 / fp16 value and zero, or the 65,024-sample FP32 stride, 64
# tiles), builds the same golden (fp64 torch.log through UnarySFPUGolden), masks the same lanes (ulp_sweep.Swept:
# ranked) and holds every lane of each gated domain entry to that entry's figure. 64 tiles do not fit a Dest section:
# the kernel runs them as 16 calls of 4 tiles (VEC_CHUNK_TILES).

LOG_SWEEP_TILES = 64
LOG_SWEEP_CHUNK = 4  # tiles per call: a 32-bit Dest's half-sync section


def _log_sweep_cells():
    from helpers import ulp_sweep

    return [
        pytest.param(
            cell, id=f"in:{cell[0].name}-out:{cell[1].name}-dest_acc:{cell[3].name}"
        )
        for cell in ulp_sweep.sweep_cells()
        if cell[2] == ApproximationMode.No
    ]


def _run_log(formats, dest_acc, thread, src_A, form="Exact", chunk_tiles=0, function="Log"):
    tiles = src_A.numel() // TILE_DATUMS
    configuration = TestConfig(
        cpp_source("llk2_vec_compute_api_test.cpp"),
        formats,
        templates=[
            DEST_SYNC(),
            LLK2_VEC(
                function,
                form,
                VEC_THREADS[thread],
                32,
                32 * tiles,
                chunk_tiles=chunk_tiles,
            ),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            torch.zeros_like(src_A),
            formats.input_format,
            formats.output_format,
            tile_count_A=tiles,
            tile_count_B=tiles,
            tile_count_res=tiles,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=formats.input_format.is_32_bit()
        and dest_acc == DestAccumulation.Yes,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = configuration.run().result
    assert len(res) == src_A.numel()
    return torch.tensor(res, dtype=format_dict[formats.output_format])


def _worst_lanes(src, golden, result, distance, band, n=12):
    """The n worst lanes of band: input (and its bits), result, golden, ULP, for a failure message."""
    flat = torch.where(band.flatten(), distance.flatten().to(torch.float64), torch.tensor(-1.0, dtype=torch.float64))
    order = torch.argsort(flat, descending=True)[:n]
    bits = src.flatten().view(torch.int32 if src.dtype == torch.float32 else torch.int16)
    return "worst lanes: " + "; ".join(
        f"#{int(i)} x={float(src.flatten()[i]):.9g} (0x{int(bits[i]) & (0xFFFFFFFF if src.dtype == torch.float32 else 0xFFFF):x})"
        f" got {float(result.flatten()[i]):.9g} want {float(golden.flatten()[i]):.9g} ({int(distance.flatten()[i])})"
        for i in order
    )


@pytest.mark.parametrize("cell", _log_sweep_cells())
def test_llk2_vec_log_ulp(cell):
    from helpers import ulp_sweep
    from helpers.sfpu_accuracy_budget import domains_of
    from helpers.ulp import FLUSH_SUBNORMAL_OUTPUTS, ulp_distance, ulp_stats
    from helpers.ulp_domains import usable_budget_ceiling

    in_fmt, out_fmt, approx_mode, dest_acc = cell
    if in_fmt == DataFormat.Float16 and TestConfig.TEST_TARGET.run_simulator:
        # ttsim refuses the copy's FP16 SrcA beside a BF16 SrcB ("UnsupportedFunctionality: tensix_elw_op: fp16
        # src_a_fmt=1 src_b_fmt=0"): the copy's, not log's. These cells run on the board.
        pytest.skip("ttsim: FP16 SrcA copy unsupported")
    formats = InputOutputFormat(in_fmt, out_fmt)
    dims = [32, 32 * LOG_SWEEP_TILES]
    src_A, _, _, _ = generate_stimuli(
        stimuli_format_A=in_fmt,
        input_dimensions_A=dims,
        stimuli_format_B=in_fmt,
        input_dimensions_B=dims,
        spec_A=ulp_sweep.sweep_spec(in_fmt),
    )
    golden = get_golden_generator(UnarySFPUGolden)(
        MathOperation.Log,
        ulp_sweep.golden_input(src_A, in_fmt, dest_acc),
        out_fmt,
        dest_acc,
        in_fmt,
        dims,
    )
    result = _run_log(formats, dest_acc, "math", src_A, chunk_tiles=LOG_SWEEP_CHUNK)

    swept = ulp_sweep.Swept(
        src_A, golden, result, in_fmt, out_fmt, dest_acc, MathOperation.Log, approx_mode
    )
    mask = swept.ranked
    distance = ulp_distance(golden, result, flush_subnormals=FLUSH_SUBNORMAL_OUTPUTS)
    domains, _ = domains_of(
        MathOperation.Log,
        output_format=out_fmt,
        input_format=in_fmt,
        approx_mode=approx_mode,
        dest_acc=dest_acc,
        arch=TestConfig.CHIP_ARCH,
    )
    x = swept.received.to(torch.float64)
    stats = ulp_stats(distance, mask)
    print(
        f"LOG_ULP {in_fmt.name}->{out_fmt.name} dest_acc={dest_acc.name}: max {stats['max']} "
        f"mean {stats['mean']:.5f} over {stats['lanes']} lanes; budget "
        f"{[(d.low, d.high, d.ulp) for d in domains]}; nonfinite failures {int(swept.nonfinite_failures.sum())}"
    )
    assert not swept.nonfinite_failures.any(), "log disagrees with the golden about a non-finite value"
    gated = [d for d in domains if d.ulp is not None and d.ulp <= usable_budget_ceiling(out_fmt)]
    assert gated, f"no gated Log budget for {cell}"
    for d in gated:
        band = mask & (x >= d.low) & (x < d.high)
        assert band.any()
        worst = int(distance[band].max())
        assert worst <= d.ulp, f"x in [{d.low}, {d.high}): {worst} ULP over LLK 1.0's {d.ulp}; " + _worst_lanes(
            src_A, golden, result, distance, band
        )


@pytest.mark.parametrize("cell", _log_sweep_cells())
def test_llk2_vec_log_input_probe(cell):
    """What log's ULP sweep hands the SFPU, through the same copy: relu, the identity on x >= 0, bit for bit."""
    from helpers import ulp_sweep

    in_fmt, out_fmt, _, dest_acc = cell
    if in_fmt == DataFormat.Float16 and TestConfig.TEST_TARGET.run_simulator:
        pytest.skip("ttsim: FP16 SrcA copy unsupported")
    dims = [32, 32 * LOG_SWEEP_TILES]
    src_A, _, _, _ = generate_stimuli(
        stimuli_format_A=in_fmt,
        input_dimensions_A=dims,
        stimuli_format_B=in_fmt,
        input_dimensions_B=dims,
        spec_A=ulp_sweep.sweep_spec(in_fmt),
    )
    src_A = src_A.abs()
    result = _run_log(
        InputOutputFormat(in_fmt, out_fmt), dest_acc, "math", src_A, chunk_tiles=LOG_SWEEP_CHUNK, function="Relu"
    ).to(torch.float64)
    want = src_A.to(format_dict[out_fmt]).to(torch.float64)
    differ = (result != want) & ~(torch.isnan(result) & torch.isnan(want))
    lanes = torch.nonzero(differ).flatten()[:16].tolist()
    print(
        f"LOG_INPUT_PROBE {in_fmt.name}->{out_fmt.name} dest_acc={dest_acc.name}: {int(differ.sum())} lanes differ; "
        + "; ".join(f"x={float(src_A[i]):.9g} got {float(result[i]):.9g} want {float(want[i]):.9g}" for i in lanes)
    )


# ---- log: the special values and the fast form ----

LOG_SPECIALS = [
    0.0, -0.0, float("inf"), float("-inf"), float("nan"), -float("nan"), 1.0, -1.0, -10.0, 2.0, 0.5,
    1e-40, -1e-40, 2.0**-130, 2.0**-126, -(2.0**-126), 3.0e38, -3.0e38, 1.0 - 2.0**-8, 1.0 + 2.0**-7,
]


def _log_reference(x):
    """torch.log in fp64, with the hardware's view of a subnormal: zero (file comment of llk_lib/vec/log.h)."""
    xd = x.to(torch.float64)
    tiny = torch.finfo(x.dtype).tiny if x.dtype != torch.float64 else 2.0**-126
    xd = torch.where(xd.abs() < tiny, torch.zeros_like(xd), xd)
    return torch.log(xd)


@pytest.mark.parametrize("form", ["Exact", "Fast"])
@pytest.mark.parametrize("format_and_dest", FORMATS_AND_DEST)
@pytest.mark.parametrize("thread", list(VEC_THREADS))
def test_llk2_vec_log_specials(form, format_and_dest, thread):
    formats, dest_acc = format_and_dest
    dtype = format_dict[formats.input_format]
    torch.manual_seed(0)
    x = torch.exp(torch.empty(2 * TILE_DATUMS).uniform_(-20.0, 20.0))
    x[: len(LOG_SPECIALS)] = torch.tensor(LOG_SPECIALS)
    src_A = x.to(dtype)
    res = _run_log(formats, dest_acc, thread, src_A, form=form).to(torch.float64)
    ref = _log_reference(src_A.to(torch.float32) if dtype == torch.bfloat16 else src_A)

    nan_ref, nan_res = torch.isnan(ref), torch.isnan(res)
    if formats.output_format != DataFormat.Float32:
        # The packer's rounding to an 8-bit exponent turns a NaN into +inf (Packers/FormatConversion.md, "Rounding"):
        # a NaN lane reads +inf in bf16, whichever SFPU NaN it was.
        bad = nan_ref & ~(torch.isposinf(res) | torch.isnan(res))
        assert not bad.any(), "a NaN lane is not NaN / +inf: " + "; ".join(
            f"x={float(src_A[i]):.9g} got {float(res[i]):.9g}" for i in torch.nonzero(bad).flatten().tolist()
        )
        nan_res = nan_ref.clone()
        res = torch.where(nan_ref, torch.nan, res)
    assert torch.equal(nan_ref, nan_res), f"NaN lanes differ: {torch.nonzero(nan_ref ^ nan_res).flatten().tolist()}"
    inf_ref = torch.isinf(ref)
    assert torch.equal(inf_ref, torch.isinf(res)) and torch.equal(
        ref[inf_ref], res[inf_ref]
    ), f"infinite lanes differ: {torch.nonzero(inf_ref ^ torch.isinf(res)).flatten().tolist()}"
    one = src_A.to(torch.float64) == 1.0
    assert torch.all(res[one] == 0) and not torch.signbit(res[one]).any(), "ln(1) must be +0"
    finite = ~nan_ref & ~inf_ref
    rel = ((res[finite] - ref[finite]).abs() / ref[finite].abs().clamp(min=1e-30)).max().item()
    # bf16 out: one bf16 step (2^-8 relative at worst); FP32 out: the exact form 1 FP32 ULP, the fast one its 1.3e-4.
    limit = 2.0**-7 if formats.output_format != DataFormat.Float32 else (2.0**-22 if form == "Exact" else 2e-4)
    assert rel <= limit, f"finite lanes off by {rel:.3g} relative (limit {limit:g})"
