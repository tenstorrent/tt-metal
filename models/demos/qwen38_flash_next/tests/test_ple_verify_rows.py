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
    ple_tap_conv,
    ple_write_parts,
    ple_write_slots,
    slot_masks,
)

USERS, C = 4, 8
KERNEL, DILATION = 4, 3  # checkpoint de4b8e4: conv kernel 4, dilation 3 (PLEConfig)
L = (KERNEL - 1) * DILATION  # history rows


class PleOps(TorchOps):
    ROW_MAJOR_LAYOUT, TILE_LAYOUT = "row_major", "tile"

    def to_layout(self, x, layout, **_):  # a copy on the device (tilize / untilize), the same values
        self._op()
        return x.clone()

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


# ------------------------------------------------------------------------------------- tap chain (QWEN38_PLE_TAP_CHAIN)
def _taps_of(mask):
    """PLE.conv_taps of a window mask: tap i = mask row i * DILATION, [1, 1, 1, C], oldest first."""
    return [mask[:, :, i * DILATION : i * DILATION + 1].clone() for i in range(KERNEL)]


def _tap_token_conv(history, x, taps):
    """PLE._conv_users with tap_chain, n = 1 (the plain decode step): ple_tap_conv itself."""
    out, after, later = ple_tap_conv(PleOps(), x, history, taps, DILATION, 1, USERS)
    assert later is None
    return out, after


def _tap_pass(ops, live, ahead, sel, slots, x, n, taps, keep=None):
    """Qwen38FlashNextDecoderLayer._ple_verify_rows with the tap chain: start, the conv's parts, the write."""
    start = ple_start_history(ops, live, ahead, _sel(sel), slots)
    out, after_first, later = ple_tap_conv(ops, x, start, taps, DILATION, n, USERS)
    ple_write_parts(ops, after_first, later, live, ahead, start, keep)
    return out


def test_the_tap_chain_is_the_window_conv_up_to_fp32_order():
    """The tap chain computes the window conv (the same 4 taps on the same rows): equal up to the fp32 order of the
    sum, and its next history is the window form's bit for bit (copies)."""
    taps, mask = _taps_of(_mask()), _mask()
    history, _ = _state(4)
    x = torch.randn(1, 1, USERS, C, generator=torch.Generator().manual_seed(2))
    want, want_history = _token_conv(history.clone(), x, mask)
    got, got_history = _tap_token_conv(history.clone(), x, taps)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
    assert torch.equal(got_history, want_history)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_tap_chain_pass_equals_its_per_token_steps(n):
    """A verify pass with the tap chain from the live history is bitwise its n plain decode steps with the tap chain
    (outputs, the live history after input 0, every slot's history)."""
    taps, slots = _taps_of(_mask()), 4
    live, ahead = _state(slots)
    x = torch.randn(1, 1, n * USERS, C, generator=torch.Generator().manual_seed(n))
    history, outs, after = live.clone(), [], []
    for t in range(n):
        out, history = _tap_token_conv(history, x[:, :, t * USERS : (t + 1) * USERS], taps)
        outs.append(out)
        after.append(history)
    got = _tap_pass(PleOps(), live, ahead, torch.zeros(USERS, dtype=torch.long), slots, x, n, taps)
    assert torch.equal(got, torch.cat(outs, dim=2))
    assert torch.equal(live, after[0])
    for t in range(1, n):
        assert torch.equal(torch.cat([live, ahead], dim=2)[:, :, t : t + L], after[t]), f"slot {t}"


def test_tap_chain_passes_with_random_accepts_held_users_and_short_passes():
    """As the window form's slot test: random accepts, held users, passes shorter than the slots, the settle."""
    taps, slots = _taps_of(_mask()), 5
    live, ahead = _state(slots)
    truth = live.clone()
    sel = torch.zeros(USERS, dtype=torch.long)
    gen = torch.Generator().manual_seed(29)
    for step, n in enumerate([4, 5, 1, 3, 5, 2, 4]):
        active = torch.rand(USERS, generator=gen) > 0.25
        x = torch.randn(1, 1, n * USERS, C, generator=gen)
        history, outs, after = truth.clone(), [], []
        for t in range(n):
            out, history = _tap_token_conv(history, x[:, :, t * USERS : (t + 1) * USERS], taps)
            outs.append(out)
            after.append(history)
        got = _tap_pass(PleOps(), live, ahead, sel, slots, x, n, taps, keep=_keep(active))
        assert torch.equal(got, torch.cat(outs, dim=2)), f"step {step}: outputs"
        for b in range(USERS):
            if not active[b]:
                assert torch.equal(live[b], truth[b]), f"step {step}: held user {b} keeps its history"
        kept = torch.randint(1, n + 1, (USERS,), generator=gen)
        for b in range(USERS):
            if active[b]:
                truth[b] = after[kept[b] - 1][b]
        sel = selection_after_commit(kept[None], active[None])[0]
        start = ple_start_history(PleOps(), live, ahead, _sel(sel), slots)
        assert torch.equal(start, truth), f"step {step}: next start"
    ple_settle(PleOps(), live, ahead, _sel(sel), slots)
    assert torch.equal(live, truth)


def test_tap_chain_op_count_is_flat_in_the_rows_and_frees_no_caller_tensor():
    """Every op of the tap chain takes all rows (the count does not grow with n past n = 2); nothing the caller owns
    is freed."""
    taps, counts = _taps_of(_mask()), {}
    for n in (2, 3, 4, 5):
        history, _ = _state(4)
        x = torch.randn(1, 1, n * USERS, C, generator=torch.Generator().manual_seed(n))
        ops = PleOps()
        ple_tap_conv(ops, x, history, taps, DILATION, n, USERS)
        counts[n] = ops.ops
        assert not any(id(t) in ops.freed for t in (x, history, *taps))
    assert counts[2] == counts[3] == counts[4] == counts[5]


def test_the_layer_takes_the_tap_chain_parts(monkeypatch):
    """Qwen38FlashNextDecoderLayer._ple_verify_rows writes the tap chain's parts (PLE.forward_rows returns a pair with
    tap_chain) through ple_write_parts and the window form's ext through ple_write_slots; it frees what it made, not
    the pass's stacked n-gram rows (VerifyPass.ple_rows)."""
    import ttnn
    from models.demos.qwen38_flash_next.tt import decoder_layer as dl

    calls, freed = [], []

    class Fake:
        _ple_verify_rows = dl.Qwen38FlashNextDecoderLayer._ple_verify_rows

        def __init__(self, ext):
            self.layer_idx, self.ple_history, self._ple_ahead = 1, "live", "ahead"
            self._ple_selection = SimpleNamespace(ple_sel="sel", slots=2)
            self.ple = SimpleNamespace(forward_rows=lambda h, emb, start, n: ("injection", ext))

    monkeypatch.setattr(dl, "ple_start_history", lambda *a, **k: "start")
    monkeypatch.setattr(
        dl, "ple_write_parts", lambda ops, a, b, live, ahead, start, keep: calls.append(("parts", a, b))
    )
    monkeypatch.setattr(
        dl, "ple_write_slots", lambda ops, ext, live, ahead, start, n, keep: calls.append(("slots", ext))
    )
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t))
    slots = SimpleNamespace(n_tokens=2, steps=[SimpleNamespace(keep=None)] * 2, ple_rows={1: "emb"})
    assert Fake(("after", "later"))._ple_verify_rows("h", slots) == "injection"
    assert Fake("ext")._ple_verify_rows("h", slots) == "injection"
    assert calls == [("parts", "after", "later"), ("slots", "ext")]
    assert freed == ["after", "later", "start", "ext", "start"]
