# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2 host checks (no device): the RowShift constants and the rollback invariants of the MTP verify round (ttnn/mtp_rows.py).

A round runs two calls per stateful mixer: the x row at position n (phase p) and the d row at n + 1 (phase p + 1).  Uniform rounds then advance 1 (reject:
the GDN ring needs nothing, the PLE ring slot ``(p + 1) % 9`` is restored from its snapshot) or 2 (accept).  The ring models below replay random
accept / reject sequences and compare every window a committed row reads with plain stepping.

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest tests/test_mtp_rows_no_device.py
"""

import random

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import shift_matrices


@pytest.mark.parametrize("live", [1, 4, 8, 16])
def test_shift_matrices(live):
    up, dn, keep = shift_matrices(live)
    x = torch.randn(32, 7)
    assert torch.equal(up @ x, torch.cat([x[live : 2 * live], torch.zeros(32 - live, 7)]))
    assert torch.equal(dn @ x, torch.cat([torch.zeros(live, 7), x[:live], torch.zeros(32 - 2 * live, 7)]))
    assert torch.equal(up @ (dn @ x), torch.cat([x[:live], torch.zeros(32 - live, 7)]))
    assert torch.equal(keep.flatten()[:live], torch.ones(live)) and not keep.flatten()[live:].any()


def test_shift_rejects_more_than_16_users():
    with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest, no fixture
        shift_matrices(17)


# ---- ring models: slot -> the token it holds; a step reads its taps BEFORE writing its own slot ------------------------------------------------------
class Ring:
    def __init__(self, n_slots, taps):
        self.slots, self.taps, self.n = [None] * n_slots, taps, n_slots  # taps: phase -> slots read

    def step(self, phase, token):
        window = tuple(self.slots[s % self.n] for s in self.taps(phase))
        self.slots[phase % self.n] = token
        return window


GDN = dict(n_slots=4, taps=lambda p: [(p + 1) % 4, (p + 2) % 4, (p + 3) % 4])  # the 3 previous rows
PLE = dict(n_slots=9, taps=lambda p: [(p + 3 * j) % 9 for j in range(3)])  # x_{t-9}, x_{t-6}, x_{t-3}


def plain_windows(cfg, stream):
    r = Ring(**cfg)
    return [r.step(pos % cfg["n_slots"], t) for pos, t in enumerate(stream)]


def round_windows(cfg, stream, accept, restore, start=5):
    """Prefill ``start`` plain steps, then uniform rounds: x = stream[n], d = stream[n + 1] (accept) or a wrong token.  Returns the windows read by the
    committed rows, keyed by position."""
    r, n_slots = Ring(**cfg), cfg["n_slots"]
    seen = {pos: r.step(pos % n_slots, stream[pos]) for pos in range(start)}
    n = start
    while n + 1 < len(stream):
        x, ok = stream[n], next(accept)
        d = stream[n + 1] if ok else -1
        seen[n] = r.step(n % n_slots, x)
        snap = r.slots[(n + 1) % n_slots]
        w2 = r.step((n + 1) % n_slots, d)
        if ok:
            seen[n + 1] = w2
            n += 2
        else:
            if restore:
                r.slots[(n + 1) % n_slots] = snap
            n += 1
    return seen


def accept_stream(seed, p=0.6):
    rng = random.Random(seed)
    while True:
        yield rng.random() < p


@pytest.mark.parametrize("seed", range(6))
def test_gdn_ring_needs_no_rollback(seed):
    stream = list(range(100, 160))
    plain = plain_windows(GDN, stream)
    seen = round_windows(GDN, stream, accept_stream(seed), restore=False)
    assert seen and all(seen[pos] == plain[pos] for pos in seen)


@pytest.mark.parametrize("seed", range(6))
def test_ple_ring_rollback_of_one_slot(seed):
    stream = list(range(100, 190))
    plain = plain_windows(PLE, stream)
    seen = round_windows(PLE, stream, accept_stream(seed), restore=True)
    assert seen and all(seen[pos] == plain[pos] for pos in seen)


def test_ple_ring_without_rollback_is_wrong():  # negative control: the snapshot is needed
    stream = list(range(100, 190))
    plain = plain_windows(PLE, stream)
    seen = round_windows(PLE, stream, accept_stream(0, p=0.3), restore=False)
    assert any(seen[pos] != plain[pos] for pos in seen)
