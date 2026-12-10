# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 matmul: back-to-back matmuls that differ in one field of their configuration, or in none.

llk-lib skips matmul's math configure when the math thread is still programmed for the same configuration
(llk_lib/matmul.h, matmul_configure_once), and the unpack configure when the unpackers are still programmed for the same
unpack parameters (llk_lib/unpack.h, unpack_configure_once). The kernel (llk2_matmul_cache_compute_api_test.cpp) runs
a sequence of matmuls, each into its own output slot (or two matmuls of one Plan around a copy, vec or reduce,
which must make the second one configure again); consecutive calls differ in one field (transpose_in1, the output
shape and the held operand, only K, an in0 window, the two Src formats swapped, UInt8 / Int8 signedness, a tiny in0)
or repeat the call before (a reuse). A configuration reused when it must not be shows up as a slot that holds what the
previous call's configuration computes.

Oracle: slot i of the sequence must be byte-identical to call i run alone (SOLO = i), which is the launch's first
matmul and always configures. The integer sequence is also checked against exact int64 goldens. Each sequence also
checks that the calls it alternates give different results, so a sequence cannot pass by computing one thing.
"""

from dataclasses import dataclass

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, MathFidelity, format_dict
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    MATH_FIDELITY,
    TemplateParameter,
)
from helpers.tilize_untilize import tilize_block
from llk2_common import TILE_DATUMS, TILE_DIM, tilize_operands, unwrap_case
from llk2_paths import cpp_source, include_dirs

SIDE = 2  # buffers A and B: [SIDE x SIDE] tiles
SLOT_TILES = 2  # every output slot: room for 2 tiles
SEQUENCES = {"transpose": 0, "shape": 1, "formats": 2, "integers": 3, "tiny": 4}
# matmul(P), X, matmul(P): X must forget the math configuration (verifier finding F-2)
PROBE_FORGOTTEN = 0x3F803F80  # the kernel's probe_forgotten (probe_held = 0x40004000)
BETWEEN = ["copy", "copy_dest", "vec_silu", "vec_exp", "reduce", "silu_glu", "triangle_solve"]
SEQUENCES.update({name: 5 + i for i, name in enumerate(BETWEEN)})
# Calls per sequence, and the output tiles of each call (the rest of its slot is not written).
CALL_TILES = {
    "transpose": [1, 1, 1, 1, 1],
    "shape": [2, 2, 2, 2, 1, 2, 2],
    "formats": [1, 1, 1, 1, 1],
    "integers": [1, 1, 1, 1, 1, 1],
    "tiny": [1, 1, 1, 1, 1],
    **{name: [1, 1, 1] for name in BETWEEN},
    "silu_glu": [2, 1, 2],  # calls 0 and 2: x@[w0 w1]
    "triangle_solve": [2, 1, 2],
}
# Pairs of calls whose results must differ (the field the sequence changes matters).
MUST_DIFFER = {
    "transpose": [(0, 1)],
    "shape": [(0, 3), (1, 6)],
    "formats": [(0, 1), (2, 3)],
    "integers": [(0, 2)],
    "tiny": [(0, 1)],
    **{name: [(0, 1)] for name in BETWEEN},
}


@dataclass
class LLK2_MATMUL_CACHE(TemplateParameter):
    seq: int
    solo: int

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t SEQ = {self.seq};\n"
            f"constexpr int SOLO = {self.solo};\n"
            f"constexpr std::uint32_t SLOT_TILES = {SLOT_TILES};"
        )


F16B, F32, BFP8 = DataFormat.Float16_b, DataFormat.Float32, DataFormat.Bfp8_b
CASES = [
    # (sequence, formats, Dest accumulation, fidelity)
    ("transpose", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.LoFi),
    ("transpose", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("shape", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.HiFi2),
    ("shape", InputOutputFormat(BFP8, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("formats", InputOutputFormat(F16B, F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("formats", InputOutputFormat(BFP8, F16B, F16B), DestAccumulation.No, MathFidelity.LoFi),
    ("integers", InputOutputFormat(DataFormat.UInt8, DataFormat.Int32, DataFormat.UInt8), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("tiny", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.HiFi4),
    ("tiny", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.LoFi),
    ("copy", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.HiFi4),
    ("copy", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("copy_dest", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    # (silu with a 16-bit Dest: the products are large enough that silu(v) rounds to v; must_differ would fail)
    ("vec_silu", InputOutputFormat(F16B, F16B, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("vec_silu", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.LoFi),
    ("vec_exp", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.HiFi2),
    ("vec_exp", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("reduce", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.HiFi4),
    ("reduce", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("silu_glu", InputOutputFormat(F16B, F16B, F16B), DestAccumulation.Yes, MathFidelity.LoFi),
    ("silu_glu", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("triangle_solve", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("triangle_solve", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.LoFi),
]


def _stimuli(seq, formats):
    dims = [SIDE * TILE_DIM, SIDE * TILE_DIM]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=dims,
        stimuli_format_B=formats.input_B,
        input_dimensions_B=dims,
    )
    if seq == "integers":
        # The harness's UInt8 stimuli stay below 128; a signed read must change the operand (as in
        # test_llk2_unpack_signedness.py).
        src_A = torch.as_tensor(src_A)
        generator = torch.Generator().manual_seed(7)
        high = torch.randint(128, 256, src_A.shape, generator=generator).to(src_A.dtype)
        src_A = torch.where(torch.rand(src_A.shape, generator=generator) < 0.25, high, src_A)
        assert (src_A > 127).any()
        src_B = src_A
    tilized_A, tilized_B = tilize_operands(src_A, dims, src_B, dims, formats.input_format)
    if formats.input_B != formats.input_format:
        _, tilized_B = tilize_operands(src_B, dims, src_B, dims, formats.input_B)
    return src_A, tilized_A, tile_cnt_A, tilized_B, tile_cnt_B


def _run(seq, solo, formats, dest_acc, fidelity, stimuli):
    _, tilized_A, tile_cnt_A, tilized_B, tile_cnt_B = stimuli
    calls = len(CALL_TILES[seq])
    slots = calls + 1 if seq in BETWEEN else calls  # BETWEEN: slot 3 holds the math thread's white-box word
    configuration = TestConfig(
        cpp_source("llk2_matmul_cache_compute_api_test.cpp"),
        formats,
        templates=[
            MATH_FIDELITY(fidelity),
            DEST_SYNC(),
            LLK2_MATMUL_CACHE(SEQUENCES[seq], solo),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            tilized_A,
            formats.input_format,
            tilized_B,
            formats.input_B,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=slots * SLOT_TILES,
        ),
        dest_acc=dest_acc,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = torch.tensor(configuration.run().result, dtype=format_dict[formats.output_format])
    assert len(res) == slots * SLOT_TILES * TILE_DATUMS, "Result tensor does not hold every slot"
    return res.view(slots, SLOT_TILES * TILE_DATUMS)


def _bits(t):
    """A result as integers of the same width, so that the comparison is of bytes (NaN included)."""
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


@parametrize(case=CASES)
def test_llk2_matmul_cache(case):
    seq, formats, dest_acc, fidelity = unwrap_case(case)
    stimuli = _stimuli(seq, formats)
    calls = CALL_TILES[seq]
    together = _run(seq, -1, formats, dest_acc, fidelity, stimuli)
    alone = [_run(seq, i, formats, dest_acc, fidelity, stimuli)[i] for i in range(len(calls))]

    def written(i, t):
        return _bits(t[: calls[i] * TILE_DATUMS])

    wrong = [i for i in range(len(calls)) if not torch.equal(written(i, together[i]), written(i, alone[i]))]
    assert not wrong, f"{seq}: slots that differ from the same call run alone (as the launch's first matmul): {wrong}"
    def overlap(i, j):  # the tiles both calls wrote (silu_glu: call 0 writes 2, X 1)
        n = min(calls[i], calls[j]) * TILE_DATUMS
        return _bits(together[i][:n]), _bits(together[j][:n])

    same = [(i, j) for i, j in MUST_DIFFER[seq] if torch.equal(*overlap(i, j))]
    assert not same, f"{seq}: calls that should differ give the same result: {same}"

    if seq in BETWEEN:
        # The math thread's record right after X (white box): it must no longer name call 0's configuration.
        word = int.from_bytes(together[len(calls)].contiguous().view(torch.uint8)[:4].numpy().tobytes(), "little")
        assert word == PROBE_FORGOTTEN, f"{seq}: after X the math thread still holds the matmul's configuration (slot 3 word {word:#010x})"

    if seq == "integers":
        src_A = stimuli[0]
        dims = [SIDE * TILE_DIM, SIDE * TILE_DIM]
        as_int = src_A.to(torch.int64).view(dims)
        signed = torch.where(as_int > 127, -(as_int & 0x7F), as_int)
        tile = lambda m: m[:TILE_DIM, :TILE_DIM]  # noqa: E731  the [0, 0] tile of x, as the kernel reads it
        u, s = tile(as_int), tile(signed)
        torch_format = format_dict[formats.output_format]
        golden = {
            0: u @ u, 1: u @ u, 2: s @ s, 3: s @ s, 4: u @ u, 5: s @ u,
        }
        for i, g in golden.items():
            g = tilize_block(g, dimensions=[TILE_DIM, TILE_DIM], stimuli_format=formats.output_format).flatten().to(torch_format)
            assert torch.equal(together[i][:TILE_DATUMS], g), f"integers: slot {i} is not its exact product"
