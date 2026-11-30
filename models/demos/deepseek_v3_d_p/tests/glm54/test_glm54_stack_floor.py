# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the free-running bar's calibration hooks (stack_floor.py) do what the floor, the site checks and the
fault scores claim, on the tiny reference stack. Component noise of level 0 changes nothing and noise > 0 moves every
stream tap; teacher forcing on the reference's own step outputs reproduces them bit for bit (site errors 0) and on a
perturbed input moves only that site's input; each fault leaves the steps before it untouched and moves the steps
after it; the reference is restored afterwards. The expected-failure split (accuracy.expect_known_failures) passes
exactly the named failures and fails on any other or on a named one that stopped failing."""

import torch

from models.demos.deepseek_v3_d_p.reference.glm_5_4 import glm54_stack_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import loop as loop_ref
from models.demos.deepseek_v3_d_p.reference.glm_5_4.tests.helpers import (
    tiny_gate_weights,
    tiny_glm54_config,
    tiny_layer_weights,
)
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import EXPECTED_FAILURES, expect_known_failures
from models.demos.deepseek_v3_d_p.tests.glm54.stack_floor import (
    STREAM_TAPS,
    _patch_steps,
    _patched,
    component_noise,
    fault,
    reference_streams,
    site_errors,
    step_names,
    teacher_forced,
)

SEQ, CHUNK = 24, 8  # three chunks, window 4: the carry crosses chunk boundaries
CHUNKS = [(s, s + CHUNK) for s in range(0, SEQ, CHUNK)]
CONFIG = tiny_glm54_config(seq_len=SEQ)


def _run():
    layers = [tiny_layer_weights(CONFIG, i) for i in range(CONFIG.num_hidden_layers)]
    gates = [tiny_gate_weights(CONFIG, k) for k in (1, 2)]
    x = torch.randn(1, SEQ, CONFIG.hidden_size, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    return x, glm54_stack_reference(CONFIG, layers, gates, x, chunk_size=CHUNK)


def _streams():
    return reference_streams(_run()[1])


def _all_steps() -> dict[str, torch.Tensor]:
    """Every step's output of the clean stack [S, hidden] FP32 (plus "embed"), recorded through the step hooks."""
    parts = {}

    def layer_step(chunk, name, x, run):
        out = run(x)
        parts.setdefault(name, []).append(out[0].float())
        return out

    def gate_step(chunk, name, x_prev, h, run):
        out = run(x_prev, h)
        parts.setdefault(name, []).append(out.to(h.dtype)[0].float())
        return out

    with _patched(_patch_steps(CONFIG, layer_step, gate_step)):
        x, _ = _run()
    return {"embed": x[0].float(), **{name: torch.cat(p) for name, p in parts.items()}}


def _same(a: dict, b: dict) -> dict[str, bool]:
    return {name: torch.equal(a[name], b[name]) for name in STREAM_TAPS}


def test_component_noise_moves_every_tap_and_restores_the_reference():
    originals = (
        loop_ref.glm_decoder_layer_reference,
        loop_ref.glm54_pass2_layer_reference,
        loop_ref.damp_gate_reference,
    )
    clean = _streams()
    with component_noise(CONFIG, {name: 0.0 for name in step_names(CONFIG)}, seed=0):
        silent = _streams()
    with component_noise(CONFIG, {name: 0.1 for name in step_names(CONFIG)}, seed=0):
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


def test_teacher_forcing_on_the_references_own_steps_reproduces_them():
    steps = _all_steps()
    assert set(steps) == {"embed", *step_names(CONFIG)}
    with teacher_forced(CONFIG, steps, CHUNKS) as forced:
        _run()
    assert all(torch.equal(forced[name], steps[name]) for name in step_names(CONFIG))
    metrics, failures = site_errors(CONFIG, steps, forced)
    assert not failures and all(m["nrmse"] == 0 for m in metrics.values())

    # A perturbed device output of layer 1 changes what layer 2 is fed, and nothing upstream of it.
    perturbed = {**steps, "layer_1": steps["layer_1"] * 1.1}
    with teacher_forced(CONFIG, perturbed, CHUNKS) as forced:
        _run()
    assert all(torch.equal(forced[name], steps[name]) for name in ("layer_0", "layer_1"))
    assert not torch.equal(forced["layer_2"], steps["layer_2"])


def test_expected_failures_match_exactly_the_named_checks(expect_error):
    expected = [f"{prefix}0.96 off 1.0 by more than 0.02" for prefix in EXPECTED_FAILURES]
    assert expect_known_failures(expected) == expected
    # Any other failure still fails, even beside the expected ones.
    with expect_error(AssertionError, "free-running layer_3 PCC"):
        expect_known_failures(expected + ["free-running layer_3 PCC 0.7 < 0.78"])
    # An expected failure that stops failing fails, so its entry is removed when the gap closes.
    with expect_error(AssertionError, "no longer fail"):
        expect_known_failures(expected[1:])
