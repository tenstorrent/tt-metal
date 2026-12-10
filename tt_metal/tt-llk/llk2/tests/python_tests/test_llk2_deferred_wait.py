# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 deferred waits (compute_api/deferred.h): wait_front_deferred handles feeding every op that takes one
(add, sub, mul, matmul, reduce, copy), and a handle released with no op.

The kernel (llk2_deferred_wait_compute_api_test.cpp) runs N_ITER rounds of one op, each on fresh input blocks from
dataflow buffers, its inputs taken with wait_front_deferred as DEFER says (bit 0 in0, bit 1 in1; 0: wait_front for
both, the reference path). Its buffers hand the pages over only when waited for: the kernel scrambles them at start,
and a wait drains the thread's Tensix instructions, restores them and pushes them. An op that unpacks a deferred input
it did not wait for, or waited for only after its first unpack, reads scrambled pages; a wait count off what the
kernel expects (none, or two for one handle), or a deferred buffer whose first wait came before the unpackers were
configured, makes the kernel overwrite the output with NaN. Every case is checked against the op's golden.

With RELEASE_UNCONSUMED each round first takes an extra in0 block with wait_front_deferred and releases it with no op:
that block holds values far off the real ones, so a release that does not pop hands it to the op, and one that does
not wait is a wait count short.

With REFILL each input buffer is one block (a ring the kernel refills every round): from the second round on, the
pages an op reads before its wait hold the previous round's real values, and every round forgets the unpackers'
configuration first, so the configure-before-wait probe checks every round's waits, not only the first's.
"""

from dataclasses import dataclass

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, MathFidelity, format_dict
from helpers.param_config import input_output_formats, parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    MATH_FIDELITY,
    TemplateParameter,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test
from llk2_common import TILE_DIM
from llk2_paths import cpp_source, kernel_test_include_dirs

OPS = {
    "add": 0,
    "sub": 1,
    "mul": 2,
    "matmul": 3,
    "reduce": 4,
    "copy": 5,
    "copy_transpose": 6,  # copy<.transpose>
    "copy_tilize": 7,  # copy<.tilize>: in0 stored row-major
}
COPIES = ("copy", "copy_transpose", "copy_tilize")
N_ITER = 3
CT_DIM = 2  # tile columns of in0, in1 and the output (reduce: in0 only; its output is one tile)
KB_DIM = 2  # matmul: in0's tile columns, in1's tile rows


@dataclass
class LLK2_DEFERRED_WAIT(TemplateParameter):
    op: str
    defer: int
    release_unconsumed: bool
    refill: bool

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t OP = {OPS[self.op]};\n"
            f"constexpr std::uint32_t DEFER = {self.defer};\n"
            f"constexpr bool RELEASE_UNCONSUMED = {str(self.release_unconsumed).lower()};\n"
            f"constexpr bool REFILL = {str(self.refill).lower()};\n"
            f"constexpr std::uint32_t N_ITER = {N_ITER};\n"
            f"constexpr std::uint32_t CT_DIM = {CT_DIM};\n"
            f"constexpr std::uint32_t KB_DIM = {KB_DIM};"
        )


def _bf16(t):
    return t.to(torch.bfloat16).float()


def _tiles(m):
    """[rows, cols] as the unpackers read it: tile by tile, row-major tile order."""
    return tilize_block(
        m, dimensions=list(m.shape), stimuli_format=DataFormat.Float16_b
    ).flatten()


def _round(op, generator):
    """One round's in0, in1 and golden, untilized: in0 [32, X0], in1 [Y1, X1], golden [32, XO]."""
    if op == "matmul":
        x = _bf16(torch.rand(TILE_DIM, KB_DIM * TILE_DIM, generator=generator) - 0.5)
        w = _bf16(
            torch.rand(KB_DIM * TILE_DIM, CT_DIM * TILE_DIM, generator=generator) - 0.5
        )
        return x, w, x @ w
    if op == "reduce":
        x = _bf16(torch.randn(TILE_DIM, CT_DIM * TILE_DIM, generator=generator) * 4)
        w = torch.ones(TILE_DIM, TILE_DIM)  # the scaler
        golden = torch.zeros(TILE_DIM, TILE_DIM)
        golden[:, 0] = x.max(dim=1).values  # max is exact
        return x, w, golden
    x = _bf16(torch.rand(TILE_DIM, CT_DIM * TILE_DIM, generator=generator) * 4 - 2)
    w = _bf16(torch.rand(TILE_DIM, CT_DIM * TILE_DIM, generator=generator) * 4 - 2)
    if op == "copy_transpose":  # each tile transposed in place
        golden = torch.cat(
            [x[:, c * TILE_DIM : (c + 1) * TILE_DIM].T for c in range(CT_DIM)], dim=1
        )
        return x, w, golden
    golden = {"add": x + w, "sub": x - w, "mul": x * w, "copy": x, "copy_tilize": x}[op]
    return x, w, golden


def _cases():
    """(op, defer, release_unconsumed, refill)."""
    cases = []
    for op in OPS:
        for defer in (0, 1) if op in COPIES else (0, 1, 2, 3):
            cases.append((op, defer, False, False))
    # Released with no op: after a deferred in0 (the op waits for the next one), and with both deferred.
    for op in ("add", "matmul", "reduce", "copy"):
        cases.append((op, 1, True, False))
    cases.append(("mul", 3, True, False))
    # Refilled one-block buffers, every round's waits probed: the reference, each op on handles, and a release.
    for op, defer in (("add", 0), ("add", 3), ("sub", 2), ("matmul", 3), ("reduce", 3)):
        cases.append((op, defer, False, True))
    for op in COPIES:
        cases.append((op, 1, False, True))
    cases.append(("mul", 3, True, True))
    return cases


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    case=_cases(),
)
def test_llk2_deferred_wait(formats, case):
    if isinstance(case, tuple) and len(case) == 1:
        (case,) = case
    op, defer, release_unconsumed, refill = case
    generator = torch.Generator().manual_seed(
        OPS[op] * 100 + defer * 10 + release_unconsumed + 5 * refill
    )

    in0_blocks, in1_blocks, goldens = [], [], []
    for _ in range(N_ITER):
        x, w, golden = _round(op, generator)
        if release_unconsumed:
            # The block released unconsumed: far off every real value, so an op that reads it fails the golden.
            in0_blocks.append(_tiles(torch.full_like(x, 1000.0)))
        # copy<.tilize> reads in0 row-major: the block as rows, not tiles.
        in0_blocks.append(x.flatten() if op == "copy_tilize" else _tiles(x))
        in1_blocks.append(_tiles(w))
        goldens.append(_tiles(golden))
    in0 = torch.cat(in0_blocks).to(torch.bfloat16)
    in1 = torch.cat(in1_blocks).to(torch.bfloat16)
    golden = torch.cat(goldens).to(format_dict[formats.output_format])
    tile_datums = TILE_DIM * TILE_DIM

    configuration = TestConfig(
        cpp_source("llk2_deferred_wait_compute_api_test.cpp"),
        formats,
        templates=[
            MATH_FIDELITY(MathFidelity.HiFi4),
            DEST_SYNC(),
            LLK2_DEFERRED_WAIT(op, defer, release_unconsumed, refill),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            in0,
            formats.input_format,
            in1,
            formats.input_format,
            formats.output_format,
            tile_count_A=in0.numel() // tile_datums,
            tile_count_B=in1.numel() // tile_datums,
            tile_count_res=golden.numel() // tile_datums,
        ),
        dest_acc=DestAccumulation.No,
        compile_time_formats=True,
        include_dirs=kernel_test_include_dirs(),
    )

    res = configuration.run().result
    assert len(res) == len(golden), "result and golden differ in length"
    res = torch.tensor(res, dtype=format_dict[formats.output_format])
    assert not torch.isnan(res.float()).any(), (
        "the kernel flagged a wait count or the configure-before-wait order (output overwritten with NaN)"
    )
    if op in COPIES or op == "reduce":
        assert torch.equal(res.float(), golden.float()), "an exact op differs from its golden"
    assert passed_test(golden, res, formats.output_format), "Assert against golden failed"
