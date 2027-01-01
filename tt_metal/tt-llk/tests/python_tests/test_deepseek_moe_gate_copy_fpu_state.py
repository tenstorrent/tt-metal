# SPDX-FileCopyrightText: © 2027 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Regression test: the Wormhole deepseek MoE gate COPY path must not disturb later 16-bit DEST accumulations.

Without a stall between its MOVA2D and ELW op, a gate that directly follows an fp32 DEST op leaves some FPU lanes
accumulating too high. The gate's own output stays correct, so the gate tests cannot see it. Wormhole only: the
Blackhole copies get the same stall and check together.
"""

import torch
from conftest import wormhole_only
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestSync, MathFidelity
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    MATH_FIDELITY,
    NUM_FACES,
    TILE_COUNT,
)

pytestmark = wormhole_only

FORMATS = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)

REPETITIONS = 16

# A value whose 16-bit accumulated square changes when a lane adds too much.
ACCUMULATE_VALUE = 1 + 41 / 128


@parametrize(num_faces=[1, 2, 4])
def test_deepseek_moe_gate_copy_fpu_state(num_faces):
    # parametrize hands a single axis over as a one-element tuple.
    (num_faces,) = num_faces
    generator = torch.Generator().manual_seed(0)

    def operand():
        fp32, gate = torch.randn(2, 1024, generator=generator)
        accumulate = torch.full((1024,), ACCUMULATE_VALUE)
        return torch.cat([fp32, gate, accumulate]).to(torch.bfloat16)

    configuration = TestConfig(
        "sources/deepseek_moe_gate_copy_fpu_state_test.cpp",
        FORMATS,
        templates=[
            MATH_FIDELITY(MathFidelity.HiFi4),
            DEST_SYNC(DestSync.Full),
        ],
        runtimes=[
            TILE_COUNT(REPETITIONS + 1),
            NUM_FACES(num_faces, num_faces, num_faces),
        ],
        variant_stimuli=StimuliConfig(
            operand(),
            DataFormat.Float16_b,
            operand(),
            DataFormat.Float16_b,
            DataFormat.Float16_b,
            tile_count_A=3,
            tile_count_B=3,
            tile_count_res=REPETITIONS + 1,
            num_faces=num_faces,
        ),
    )
    result = torch.tensor(configuration.run().result, dtype=torch.bfloat16)
    result = result.reshape(REPETITIONS + 1, -1)

    # Repetition 0 ran without the gate.
    wrong = (result[1:] != result[0]).any(dim=1).nonzero().flatten().tolist()
    assert not wrong, (
        f"{len(wrong)} of {REPETITIONS} accumulations after the gate differ from the one without it, "
        f"first at repetition {wrong[0] + 1}"
    )
