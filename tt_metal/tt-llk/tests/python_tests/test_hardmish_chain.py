# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Hardmish ADDR_MOD_6 and Prgm0 state across chained SFPU ops. See sources/sfpu_hardmish_chain_test.cpp."""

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
    mode: int = 1

    def convert_to_cpp(self) -> str:
        return f"#define CHAIN_MODE {self.mode}"


def _stim(lo, hi, specials, seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.rand(N, generator=g) * (hi - lo) + lo
    idx = torch.randint(0, N, (len(specials) * 8,), generator=g)
    for k, i in enumerate(idx.tolist()):
        v[i] = specials[k % len(specials)]
    return v


def _hardmish(x):
    return x * torch.clamp(0.5 * x + 1.0, 0.0, 1.0)


def _ltz(x):
    return (x < 0).float()


# mode -> op on tile 1
MODES = {1: _ltz, 2: _hardmish}


@pytest.mark.parametrize(
    "mode",
    [1, 2],
    ids=["hardmish_then_ltz", "hardmish_twice_one_init"],
)
def test_hardmish_chain(mode):
    op1 = MODES[mode]
    fmt = DataFormat.Float32
    formats = InputOutputFormat(fmt, fmt)
    ins = [_stim(-4.0, 4.0, [0.0, -2.0, 2.0, -0.0], 100 + t) for t in range(TILES)]
    src_A = torch.cat(ins)
    src_B = torch.zeros_like(src_A)
    configuration = TestConfig(
        "sources/sfpu_hardmish_chain_test.cpp",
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
    want = torch.cat([_hardmish(ins[0]), op1(ins[1]), ins[2], ins[3]])
    # Guard tiles are exact; operated tiles allow SFPMAD fusion rounding.
    ok = torch.isclose(got, want, rtol=1e-5, atol=1e-6)
    ok[2 * N :] = got.view(torch.int32)[2 * N :] == want.view(torch.int32)[2 * N :]
    bad = (~ok).nonzero().flatten()
    per_tile = [int(((bad // N) == t).sum()) for t in range(TILES)]
    assert bad.numel() == 0, (
        f"mode {mode}: {bad.numel()} words differ, per tile {per_tile}; first: "
        + ", ".join(
            f"[{i}] in {float(src_A[i])!r} got {float(got[i])!r} want {float(want[i])!r}"
            for i in bad[:6].tolist()
        )
    )
