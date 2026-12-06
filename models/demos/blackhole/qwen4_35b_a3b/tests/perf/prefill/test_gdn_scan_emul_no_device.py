# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the emulation of the stock ``chunk_gated_delta_rule`` (gdn_scan_emul.py) is exact without operand truncation, and the TF32 truncation of the
carried state reproduces the one-sided, length-growing state deficit of the prefill (RESULT.md "prefill state gain")."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import gdn_scan_emul as E  # noqa: E402

H, T = 6, 1024


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    bf = lambda *s: torch.randn(*s, generator=g).bfloat16().float()  # noqa: E731
    q, k, v = bf(H, T, 128), bf(H, T, 128), bf(H, T, 128)
    rate = torch.tensor([1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]).reshape(
        H, 1
    )  # per-token decay: from no memory loss to a short memory
    return q, k, v, -rate.expand(H, T).contiguous(), torch.sigmoid(torch.randn(H, T, generator=g))


def test_exact_emulation_is_the_serial_rule():
    q, k, v, g, beta = inputs()
    ref = E.serial64(k, v, beta, g, {T})[T]
    got = E.emulate(q, k, v, g, beta, {}, {T})[T]
    assert abs(E.gain(got, ref) - 1) < 1e-4
    assert E.pcc(got, ref) > 0.99999


def test_truncation_of_the_state_shrinks_it_and_rounding_or_a_split_does_not():
    q, k, v, g, beta = inputs()
    ref = E.serial64(k, v, beta, g, {T})[T]
    gains = {name: E.gain(E.emulate(q, k, v, g, beta, modes, {T})[T][0], ref[0]) for name, modes in (
        ("trunc", dict(sdecay="trunc")), ("rne", dict(sdecay="rne")), ("split3", dict(sdecay="split3")))}  # fmt: skip
    # head 0 (no decay): the state shrinks by about 0.5 % at 1024 tokens (grows with the length, see below)
    assert gains["trunc"] < 0.998, gains
    assert abs(gains["rne"] - 1) < 2e-3 and abs(gains["split3"] - 1) < 1e-4, gains
    # one-sided and growing with the length: the deficit at 1024 is larger than at 256
    e = E.emulate(q, k, v, g, beta, dict(sdecay="trunc"), {256, T})
    r = E.serial64(k, v, beta, g, {256, T})
    assert E.gain(e[T][0], r[T][0]) < E.gain(e[256][0], r[256][0]) < 1
