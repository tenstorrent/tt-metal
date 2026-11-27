# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The PLE conv of a verify pass over all k + 1 inputs per user with the histories in prefix slots (tt/ple_slots.py,
QWEN38_SPEC_GDN_SCAN) on the host: the functions the device runs, on a torch stand-in for ttnn, against the per-token
decode (PLE._conv_users: window [history; x], dilated tap mask, sum over the window, SiLU, drop the oldest row; then
Qwen38FlashNextDecoderLayer._ple_decode_users' held-user put-back). Bitwise (torch.equal): each window is built from
the same rows and goes through the same multiply / sum / SiLU, so what is checked is the row arithmetic and the slot
rule over several passes with random accepts, held users, passes shorter than the slots and the settle. The
pre-conv part of PLE.forward is row-wise and runs unchanged on more rows (PLE.forward_rows): not re-checked here.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from models.demos.qwen38_flash_next.tests.test_gdn_verify_rows import TorchOps
from models.demos.qwen38_flash_next.tt.gdn_slots import ple_selection_host, selection_after_commit
from models.demos.qwen38_flash_next.tt.ple_slots import (
    ple_conv_rows,
    ple_settle,
    ple_start_history,
    ple_write_slots,
    slot_masks,
)

USERS, C = 4, 8
KERNEL, DILATION = 4, 3  # checkpoint de4b8e4: conv kernel 4, dilation 3 (PLEConfig)
L = (KERNEL - 1) * DILATION  # history rows


class PleOps(TorchOps):
    def permute(self, x, order, **_):
        self._op()
        return x.permute(order).contiguous()

    def mul(self, a, b, **_):
        return self.multiply(a, b)

    def sum(self, x, dim, keepdim=False, **_):
        self._op()
        return x.sum(dim=dim, keepdim=keepdim)

    def eq(self, x, value, **_):
        self._op()
        return (x == value).float()


def _mask():
    """PLE.conv_window_mask: tap i at window row i * DILATION, zeros elsewhere: [1, 1, L + 1, C]."""
    g = torch.Generator().manual_seed(3)
    mask = torch.zeros(1, 1, L + 1, C)
    for i in range(KERNEL):
        mask[0, 0, i * DILATION] = torch.randn(C, generator=g)
    return mask


def _token_conv(history, x, mask):
    """PLE._conv_users on torch: history [U, 1, L, C], x [1, 1, U, C] -> (SiLU(conv) [1, 1, U, C], next history)."""
    window = torch.cat([history, x.reshape(USERS, 1, 1, C)], dim=2)
    reduced = (window * mask).sum(dim=2, keepdim=True)
    return F.silu(reduced.reshape(1, 1, USERS, C)), window[:, :, 1:].clone()


def _chain(history, x, n, mask):
    """n per-token steps -> (outputs [1, 1, n * U, C] token-major, the history after each input)."""
    outs, after = [], []
    for t in range(n):
        out, history = _token_conv(history, x[:, :, t * USERS : (t + 1) * USERS], mask)
        outs.append(out)
        after.append(history)
    return torch.cat(outs, dim=2), after


def _keep(active):
    flags = torch.as_tensor(active, dtype=torch.float32)[:, None, None, None]
    return SimpleNamespace(ple=flags, ple_hold=1 - flags)


def _sel(sel):
    return ple_selection_host(torch.as_tensor(sel)[None])[0, 0]  # one chip: [U, 1, 1, 1]


def _state(slots, seed=5):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(USERS, 1, L, C, generator=g), torch.randn(USERS, 1, slots - 1, C, generator=g)


def _pass(ops, live, ahead, sel, slots, x, n, mask, keep=None):
    start = ple_start_history(ops, live, ahead, _sel(sel), slots)
    out, ext = ple_conv_rows(ops, x, start, mask, n, USERS)
    ple_write_slots(ops, ext, live, ahead, start, n, keep)
    return out


def test_ple_sel_holds_the_mesh_rows_users():
    sel = torch.tensor([[0, 1, 2, 3], [3, 3, 0, 1]])
    host = ple_selection_host(sel)
    assert tuple(host.shape) == (2, 4, 4, 1, 1, 1) and host.dtype == torch.float32
    for r in range(2):
        for c in range(4):
            assert host[r, c, :, 0, 0, 0].tolist() == sel[r].float().tolist()


@pytest.mark.parametrize("n", [1, 2, 4])
def test_one_pass_from_the_live_history_equals_the_per_token_steps(n):
    mask, slots = _mask(), 4
    live, ahead = _state(slots)
    x = torch.randn(1, 1, n * USERS, C, generator=torch.Generator().manual_seed(n))
    expected, after = _chain(live.clone(), x, n, mask)
    out = _pass(PleOps(), live, ahead, torch.zeros(USERS, dtype=torch.long), slots, x, n, mask)
    assert torch.equal(out, expected)
    assert torch.equal(live, after[0])  # slot 0: the history after input 0
    for t in range(1, n):  # slot t: [live; ahead] rows t .. t + L - 1
        assert torch.equal(torch.cat([live, ahead], dim=2)[:, :, t : t + L], after[t]), f"slot {t}"


def test_k_0_is_the_plain_decode_step():
    mask = _mask()
    live, ahead = _state(slots=4)
    x = torch.randn(1, 1, USERS, C, generator=torch.Generator().manual_seed(8))
    expected, history = _token_conv(live.clone(), x, mask)
    out = _pass(PleOps(), live, ahead, torch.zeros(USERS, dtype=torch.long), 4, x, 1, mask)
    assert torch.equal(out, expected) and torch.equal(live, history)


def test_passes_with_random_accepts_held_users_and_short_passes_follow_the_kept_inputs_only():
    mask, slots = _mask(), 5
    live, ahead = _state(slots)
    truth = live.clone()  # each user's history after the inputs it kept
    sel = torch.zeros(USERS, dtype=torch.long)
    gen = torch.Generator().manual_seed(23)
    for step, n in enumerate([4, 5, 1, 3, 5, 2, 4]):
        active = torch.rand(USERS, generator=gen) > 0.25
        x = torch.randn(1, 1, n * USERS, C, generator=gen)
        expected, after = _chain(truth.clone(), x, n, mask)
        out = _pass(PleOps(), live, ahead, sel, slots, x, n, mask, keep=_keep(active))
        assert torch.equal(out, expected), f"step {step}: outputs"
        kept = torch.randint(1, n + 1, (USERS,), generator=gen)
        for b in range(USERS):
            if active[b]:
                truth[b] = after[kept[b] - 1][b]
        sel = selection_after_commit(kept[None], active[None])[0]
        start = ple_start_history(PleOps(), live, ahead, _sel(sel), slots)
        assert torch.equal(start, truth), f"step {step}: next start"
    ple_settle(PleOps(), live, ahead, _sel(sel), slots)
    assert torch.equal(live, truth)
    start = ple_start_history(PleOps(), live, ahead, _sel(torch.zeros(USERS, dtype=torch.long)), slots)
    assert torch.equal(start, truth)  # sel = 0 reads the live history


def test_a_held_user_keeps_its_history_bitwise():
    mask, slots = _mask(), 4
    live, ahead = _state(slots)
    before = live.clone()
    x = torch.randn(1, 1, 4 * USERS, C, generator=torch.Generator().manual_seed(4))
    active = torch.tensor([True, False, True, False])
    _pass(PleOps(), live, ahead, torch.zeros(USERS, dtype=torch.long), slots, x, 4, mask, keep=_keep(active))
    for b in (1, 3):
        assert torch.equal(live[b], before[b])


def test_op_count_grows_by_one_slice_per_input_and_caller_tensors_are_not_freed():
    """The conv takes one slice per input (its window) and runs everything else once [D, README op count]; the slot
    select costs 4 ops per slot (flat in the pass). No tensor the caller owns is freed."""
    mask, slots = _mask(), 5
    counts = {}
    for n in (2, 3, 4, 5):
        live, ahead = _state(slots)
        x = torch.randn(1, 1, n * USERS, C, generator=torch.Generator().manual_seed(n))
        ops = PleOps()
        out, ext = ple_conv_rows(ops, x, live, mask, n, USERS)
        counts[n] = ops.ops
        assert not any(id(t) in ops.freed for t in (x, live, mask))
    assert counts[3] - counts[2] == counts[4] - counts[3] == counts[5] - counts[4] == 1
    ops = PleOps()
    live, ahead = _state(slots)
    start = ple_start_history(ops, live, ahead, _sel(torch.zeros(USERS, dtype=torch.long)), slots)
    assert ops.ops == 1 + 4 * slots - 1  # concat, then per slot slice / eq / multiply (+ add after the first)
    assert not any(id(t) in ops.freed for t in (live, ahead))


def test_shared_slot_masks_give_the_same_start_without_the_eqs_and_stay_alive():
    """A verify pass makes the selection's slot masks once (slot_masks, Qwen38FlashNextModel._verify_slot_masks) and
    every PLE layer's select takes them: the same start bitwise, no eq per layer, the masks not freed (later layers
    read them)."""
    slots = 5
    gen = torch.Generator().manual_seed(31)
    sel = _sel(torch.randint(0, slots, (USERS,), generator=gen))
    ops = PleOps()
    masks = slot_masks(ops, sel, slots, dtype=torch.float32)
    assert ops.ops == slots
    for layer in range(3):  # layers with their own histories, one set of masks
        live, ahead = _state(slots, seed=40 + layer)
        want = ple_start_history(PleOps(), live, ahead, sel, slots)
        ops = PleOps()
        got = ple_start_history(ops, live, ahead, sel, slots, masks=masks)
        assert torch.equal(got, want), f"layer {layer}"
        assert ops.ops == 1 + 3 * slots - 1  # concat, then per slot slice / multiply (+ add after the first)
        assert not any(id(m) in ops.freed for m in masks)


def test_a_verify_pass_takes_the_rows_path_only_with_the_slots():
    """Qwen38FlashNextDecoderLayer._ple_slots: a verify pass goes to _ple_verify_rows (no per-input snapshots) once
    the switch is on and the ahead rows exist; otherwise the per-input path."""
    from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer as Layer

    class Fake:
        ple_scan_ready = Layer.ple_scan_ready
        _ple_slots = Layer._ple_slots

        def __init__(self, switch, ahead):
            self.ple_prefix_scan, self._ple_ahead = switch, ahead

        def _ple_verify_rows(self, h, slots):
            return "rows"

    verify = SimpleNamespace(mode="verify", steps=[])
    assert Fake(True, object())._ple_slots(None, verify) == "rows"
    for switch, ahead in ((False, object()), (True, None)):
        assert not Fake(switch, ahead).ple_scan_ready
