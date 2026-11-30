# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the free-running bar's calibration hooks (stack_floor.py) do what the floor and the fault scores claim,
on the tiny reference stack. Component noise of level 0 changes nothing and noise > 0 moves every stream tap; each
fault leaves the steps before it untouched and moves the steps after it; the reference is restored afterwards."""

import torch

from models.demos.deepseek_v3_d_p.reference.glm_5_4 import glm54_stack_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import loop as loop_ref
from models.demos.deepseek_v3_d_p.reference.glm_5_4.tests.helpers import (
    tiny_gate_weights,
    tiny_glm54_config,
    tiny_layer_weights,
)
from models.demos.deepseek_v3_d_p.tests.glm54.stack_floor import STREAM_TAPS, component_noise, fault, reference_streams


def _streams():
    seq, chunk = 24, 8  # three chunks, window 4: the carry crosses chunk boundaries
    config = tiny_glm54_config(seq_len=seq)
    layers = [tiny_layer_weights(config, i) for i in range(config.num_hidden_layers)]
    gates = [tiny_gate_weights(config, k) for k in (1, 2)]
    x = torch.randn(1, seq, config.hidden_size, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    return reference_streams(glm54_stack_reference(config, layers, gates, x, chunk_size=chunk))


def _same(a: dict, b: dict) -> dict[str, bool]:
    return {name: torch.equal(a[name], b[name]) for name in STREAM_TAPS}


def test_component_noise_moves_every_tap_and_restores_the_reference():
    originals = (
        loop_ref.glm_decoder_layer_reference,
        loop_ref.glm54_pass2_layer_reference,
        loop_ref.damp_gate_reference,
    )
    clean = _streams()
    with component_noise(0.0, 0.0, seed=0):
        silent = _streams()
    with component_noise(0.1, 0.05, seed=0):
        noisy = _streams()
    assert all(_same(clean, silent).values())
    assert not any(_same(clean, noisy).values())
    assert (
        loop_ref.glm_decoder_layer_reference,
        loop_ref.glm54_pass2_layer_reference,
        loop_ref.damp_gate_reference,
    ) == originals
    assert all(_same(clean, _streams()).values())


def test_faults_move_only_the_steps_after_them():
    clean = _streams()
    with fault("gate 2 skipped"):
        skipped = _same(clean, _streams())
    assert skipped == {
        "layer_0": True,
        "layer_2": True,
        "gate1": True,
        "layer_2.pass2": True,
        "gate2": False,
        "layer_3": False,
    }
    with fault("pass-2 window carry zeroed"):
        no_carry = _same(clean, _streams())
    assert no_carry == {
        "layer_0": True,
        "layer_2": True,
        "gate1": True,
        "layer_2.pass2": False,
        "gate2": False,
        "layer_3": False,
    }
    assert all(_same(clean, _streams()).values())
