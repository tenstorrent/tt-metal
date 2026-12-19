# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Dest row-advance invariant (dest += 2 per op) across chained SFPU ops. See sources/sfpu_addrmod_chain_test.cpp."""

import struct
from dataclasses import dataclass

import pytest
import torch
from conftest import skip_for_quasar
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import TILE_DIM
from helpers.llk_params import ApproximationMode, DestAccumulation
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    APPROX_MODE,
    TemplateParameter,
    generate_input_dim,
)

pytestmark = [skip_for_quasar]

N = TILE_DIM * TILE_DIM
TILES = 4


@dataclass
class CHAIN_MODE(TemplateParameter):
    chain_mode: int = 1

    def convert_to_cpp(self) -> str:
        return f"#define CHAIN_MODE {self.chain_mode}"


def _stim(lo, hi, specials, seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.rand(N, generator=g) * (hi - lo) + lo
    idx = torch.randint(0, N, (len(specials) * 8,), generator=g)
    for k, i in enumerate(idx.tolist()):
        v[i] = specials[k % len(specials)]
    return v


def _hardshrink(x):
    return torch.where(x.abs() > 0.5, x, torch.zeros_like(x))


def _threshold(x):
    return torch.where(x <= 5.0, torch.full_like(x, 10.0), x)


# mode -> (op on tile 0, input range, specials, op on tile 1)
MODES = {
    1: (_hardshrink, (-2.0, 2.0), [0.5, -0.5, 0.0, 0.50001], lambda x: (x < 0).float()),
    2: (
        _threshold,
        (-2.0, 12.0),
        [5.0, 5.0001, 4.9999, 0.0],
        lambda x: (x < 0).float(),
    ),
    3: (_hardshrink, (-2.0, 2.0), [0.5, -0.5, 0.0, 0.50001], lambda x: x * x),
    4: (_threshold, (-2.0, 12.0), [5.0, 5.0001, 4.9999, 0.0], lambda x: x * x),
}


@pytest.mark.parametrize(
    "mode",
    [1, 2, 3, 4],
    ids=[
        "hardshrink_then_ltz",
        "threshold_then_ltz",
        "hardshrink_square_between",
        "threshold_square_between",
    ],
)
def test_addrmod_chain(mode):
    op0, (lo, hi), specials, op1 = MODES[mode]
    fmt = DataFormat.Float32
    formats = InputOutputFormat(fmt, fmt)
    ins = [_stim(lo, hi, specials, 100 + t) for t in range(TILES)]
    src_A = torch.cat(ins)
    src_B = torch.zeros_like(src_A)
    configuration = TestConfig(
        "sources/sfpu_addrmod_chain_test.cpp",
        formats,
        templates=[
            generate_input_dim([TILE_DIM, TILE_DIM], [TILE_DIM, TILE_DIM]),
            APPROX_MODE(ApproximationMode.No),
            CHAIN_MODE(mode),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src_A,
            fmt,
            src_B,
            fmt,
            fmt,
            tile_count_A=TILES,
            tile_count_B=TILES,
            tile_count_res=TILES,
        ),
        dest_acc=DestAccumulation.Yes,
        unpack_to_dest=True,
        compile_time_formats=True,
    )
    configuration.run()
    raw = configuration.variant_stimuli.collect_raw_result_bytes(
        TestConfig.TENSIX_LOCATION
    )
    got = torch.tensor(struct.unpack(f"<{TILES * N}f", raw[: TILES * N * 4]))
    want = torch.cat([op0(ins[0]), op1(ins[1]), ins[2], ins[3]])
    bad = (got.view(torch.int32) != want.view(torch.int32)).nonzero().flatten()
    per_tile = [int(((bad // N) == t).sum()) for t in range(TILES)]
    assert bad.numel() == 0, (
        f"mode {mode}: {bad.numel()} words differ, per tile {per_tile}; first: "
        + ", ".join(
            f"[{i}] in {float(src_A[i])!r} got {float(got[i])!r} want {float(want[i])!r}"
            for i in bad[:6].tolist()
        )
    )
