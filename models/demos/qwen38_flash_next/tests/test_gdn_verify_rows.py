# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The GDN layer of a verify pass over all k + 1 rows per user (QWEN38_SPEC_GDN_SCAN, tt/gdn.py conv_verify_rows /
verify_rows_inputs / conv_start_window, tt/gdn_slots.py conv_selection_host) on the host: the functions the device runs,
called with a torch stand-in for ttnn (TorchOps), against the per-token decode step (Qwen38GatedDeltaNet.
_verify_token_inputs' window shift + multiply / mac chain + SiLU, forward_decode_row's held-user put-back).

The stand-in does the same elementwise ops in the same order as the device per element, so the comparisons are bitwise
(torch.equal): what they check is the row arithmetic (which rows each slice, concat and one-hot select takes), the slot
rule of the conv window over several passes with random accepts, held users and passes shorter than the slots, the
settle, and k = 0 against the plain step. The one-hot select is a matmul: exact here and on the device (fp32
accumulation of one nonzero bf16 product, _EXACT), on bf16-representable inputs, which the test inputs are.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from models.demos.qwen38_flash_next.tt.gdn import (
    conv_start_window,
    conv_verify_rows,
    verify_keep_rows,
    verify_rows_inputs,
    write_live_window,
)
from models.demos.qwen38_flash_next.tt.gdn_slots import (
    conv_selection_host,
    conv_source_rows,
    own_selection_host,
    ple_selection_host,
    selection_after_commit,
    selection_host_values,
    selection_pack,
    selection_pack_values,
)
from models.demos.qwen38_flash_next.tt.slots import PACK_ALIGN

USERS, TAPS = 4, 4  # users per mesh row (per chip), conv kernel (checkpoint de4b8e4: 4)
NK, NV, DK, DV = 2, 6, 4, 4  # small heads (the device: 4 key heads, 12 value heads, 128 x 128 per chip)
KEY_DIM = NK * DK
C = 2 * KEY_DIM + NV * DV  # q, k, v conv channels


class TorchOps:
    """The ttnn calls conv_verify_rows / verify_rows_inputs make, on torch tensors; counts them (ops) and records
    what was deallocated (freed: a freed tensor must not be one the caller still owns)."""

    def __init__(self):
        self.ops = 0
        self.freed = set()

    def _op(self):
        self.ops += 1

    def concat(self, parts, dim, **_):
        self._op()
        return torch.cat(parts, dim=dim)

    def matmul(self, a, b, **_):
        self._op()
        return a @ b

    def slice(self, x, start, end, output_tensor=None, **_):
        self._op()
        part = x[tuple(slice(s, e) for s, e in zip(start, end))].clone()
        if output_tensor is None:
            return part
        assert part.shape == output_tensor.shape, f"slice {tuple(part.shape)} into {tuple(output_tensor.shape)}"
        output_tensor.copy_(part)
        return output_tensor  # ttnn's too: the caller's buffer, which it must not free

    def multiply(self, a, b, **_):
        self._op()
        return a * b

    def mac(self, a, b, c, **_):
        self._op()
        return a * b + c

    def add(self, a, b, **_):
        self._op()
        return a + b

    def silu(self, x, **_):
        self._op()
        return F.silu(x)

    def copy(self, src, dst, **_):
        self._op()
        assert src.shape == dst.shape, f"copy {tuple(src.shape)} into {tuple(dst.shape)}"
        dst.copy_(src)

    def repeat_interleave(self, x, repeats, dim, **_):
        self._op()
        return torch.repeat_interleave(x, repeats, dim=dim)

    def typecast(self, x, dtype, **_):
        self._op()
        return x.float()

    @staticmethod
    def reshape(x, shape, **_):  # a view on the device too in most cases: not counted
        return x.reshape(shape)

    def deallocate(self, x):
        self.freed.add(id(x))


def _bf16(x):
    return x.to(torch.bfloat16).float()


def _taps(seed=11):
    g = torch.Generator().manual_seed(seed)
    return [_bf16(torch.randn(1, 1, C, generator=g)) for _ in range(TAPS)]


def _rows(n, seed):
    """qkv [1, n * USERS, C], token-major."""
    return _bf16(torch.randn(1, n * USERS, C, generator=torch.Generator().manual_seed(seed)))


def _keep(active):
    flags = torch.as_tensor(active, dtype=torch.float32)
    return SimpleNamespace(conv=flags[None, :, None], conv_hold=(1 - flags)[None, :, None], gate=flags[:, None, None])


def _select(sel, slots):
    """conv_select of one chip: [1, TAPS * USERS, conv_source_rows]."""
    return conv_selection_host(torch.as_tensor(sel)[None], TAPS, slots)[0, 0]


def _token_step(window, x_t, taps):
    """The per-token decode step of every user (_verify_token_inputs): window K taps [1, USERS, C] shifted in place by
    x_t [1, USERS, C] -> SiLU(conv) [1, USERS, C]."""
    for j in range(TAPS - 1):
        window[j] = window[j + 1].clone()
    window[TAPS - 1] = x_t.clone()
    conv = window[0] * taps[0]
    for j in range(1, TAPS):
        conv = window[j] * taps[j] + conv
    return F.silu(conv)


def _chain(window, qkv, n, taps):
    """n per-token steps from window (a list of K taps, not changed) -> (outputs [1, n * USERS, C], the window after
    each input)."""
    window = [w.clone() for w in window]
    outs, after = [], []
    for t in range(n):
        outs.append(_token_step(window, qkv[:, t * USERS : (t + 1) * USERS], taps))
        after.append([w.clone() for w in window])
    return torch.cat(outs, dim=1), after


def _user_window(window, b):
    return torch.stack([w[0, b] for w in window])


def _state(slots, seed=5):
    """live K taps [1, USERS, C] and the ahead slots [slots - 1, USERS, C]: junk no sel = 0 reaches."""
    g = torch.Generator().manual_seed(seed)
    live = [_bf16(torch.randn(1, USERS, C, generator=g)) for _ in range(TAPS)]
    ahead = _bf16(torch.randn(slots - 1, USERS, C, generator=g))
    return live, ahead


def _flat(out):
    """conv_verify_rows' [n, USERS, C] -> the same rows token-major [1, n * USERS, C]."""
    return out.reshape(1, -1, out.shape[-1])


# ------------------------------------------------------------------------------------------------ selection
@pytest.mark.parametrize("slots", [1, 2, 4, 5])
def test_conv_select_is_one_hot_and_sel_0_picks_the_live_window(slots):
    sel = torch.randint(0, slots, (3, USERS), generator=torch.Generator().manual_seed(slots))
    select = conv_selection_host(sel, TAPS, slots)
    assert tuple(select.shape) == (3, USERS, 1, TAPS * USERS, conv_source_rows(TAPS, slots, USERS))
    assert torch.equal(select.sum(-1), torch.ones_like(select.sum(-1)))  # one source row per output row
    for c in range(USERS):  # every chip of a mesh row holds the row's select
        assert torch.equal(select[:, c], select[:, 0])
    identity = _select(torch.zeros(USERS, dtype=torch.long), slots)
    assert torch.equal(identity[0, :, : TAPS * USERS], torch.eye(TAPS * USERS))
    assert not identity[0, :, TAPS * USERS :].any()  # sel = 0 never reads the ahead rows


def test_sel_after_commit_is_kept_minus_one_and_0_for_held_users():
    kept = torch.tensor([[1, 4, 2, 3], [4, 4, 1, 1]])
    active = torch.tensor([[True, True, False, True], [False, True, True, True]])
    sel = selection_after_commit(kept, active)
    assert torch.equal(sel[active], (kept - 1)[active])
    assert not sel[~active].any()


@pytest.mark.parametrize("slots", [1, 2, 4, 8])
def test_one_packed_selection_write_unpacks_to_the_four_tensors_bitwise(slots):
    """GdnSlotSelection.write: one packed row per chip, unpacked on device by slices and bitcasts (_unpack_device),
    must give each chip exactly what the four separate writes gave it."""
    rows = 3
    sel = torch.randint(0, slots, (rows, USERS), generator=torch.Generator().manual_seed(10 + slots))
    pack = selection_pack(USERS, TAPS, slots)
    assert pack.width % PACK_ALIGN == 0 and all(offset % PACK_ALIGN == 0 for offset, _ in pack.fields.values())
    row = pack.host(selection_pack_values(sel, TAPS, slots))  # int32 [rows, cols, 1, width]
    assert tuple(row.shape) == (rows, USERS, 1, pack.width)

    def field(name, dtype):  # pack.field on device, then the bitcast: the same 32 bits read as dtype
        offset, width = pack.fields[name]
        bits = row[:, :, 0, offset : offset + width].contiguous()
        return bits if dtype is torch.int32 else bits.view(dtype)

    assert torch.equal(field("sel", torch.int32), selection_host_values(sel).reshape(rows, USERS, -1))
    assert torch.equal(field("own", torch.float32), own_selection_host(sel).reshape(rows, USERS, 1))
    assert torch.equal(field("ple", torch.float32), ple_selection_host(sel).reshape(rows, USERS, USERS))
    select = conv_selection_host(sel, TAPS, slots)  # [rows, cols, 1, taps * cols, source rows]
    conv = field("conv", torch.float32).reshape(rows, USERS, 1, TAPS * USERS, -1)  # the device reshape
    assert torch.equal(conv, select)
    assert torch.equal(conv.bfloat16().float(), select)  # the bf16 typecast is exact (0 / 1)


# ------------------------------------------------------------------------------------------------ conv over all rows
@pytest.mark.parametrize("n", [1, 2, 4])
def test_one_pass_from_the_live_window_equals_the_per_token_steps(n):
    taps, slots = _taps(), 4
    live, ahead = _state(slots)
    qkv = _rows(n, seed=n)
    expected, after = _chain(live, qkv, n, taps)
    ops = TorchOps()
    out = conv_verify_rows(ops, live, ahead, _select(torch.zeros(USERS, dtype=torch.long), slots), qkv, taps, n, USERS)
    assert tuple(out.shape) == (n, USERS, C)
    assert torch.equal(_flat(out), expected)
    for j in range(TAPS):
        assert torch.equal(live[j], after[0][j])  # slot 0: the window after input 0
    assert torch.equal(ahead[: n - 1], qkv[0, USERS:].reshape(n - 1, USERS, C))  # slots 1 .. n - 1: inputs 1 .. n - 1


def test_k_0_is_the_plain_decode_step():
    """One input per user from sel = 0: the output and the live window are the plain step's (forward_decode's window
    shift and conv), whatever the ahead rows hold."""
    taps = _taps()
    live, ahead = _state(slots=4)
    qkv = _rows(1, seed=3)
    plain = [w.clone() for w in live]
    expected = _token_step(plain, qkv, taps)
    out = conv_verify_rows(
        TorchOps(), live, ahead, _select(torch.zeros(USERS, dtype=torch.long), 4), qkv, taps, 1, USERS
    )
    assert torch.equal(_flat(out), expected)
    assert all(torch.equal(a, b) for a, b in zip(live, plain))


def test_passes_with_random_accepts_held_users_and_short_passes_follow_the_kept_inputs_only():
    """Several passes: each user's outputs equal a per-token chain that only ever saw the inputs it kept (accept
    a = 0 .. n - 1), a held user's window does not move, passes shorter than the slots leave the rest alone; the
    settle at the end puts every user's window into the live taps and sel = 0 then reads exactly them."""
    taps, slots = _taps(), 5  # k up to 4
    live, ahead = _state(slots)
    truth = [w.clone() for w in live]  # each user's window after the inputs it kept
    sel = torch.zeros(USERS, dtype=torch.long)
    gen = torch.Generator().manual_seed(17)
    for step, n in enumerate([4, 5, 1, 3, 5, 2, 4]):
        active = torch.rand(USERS, generator=gen) > 0.25
        qkv = _rows(n, seed=100 + step)
        expected, after = _chain(truth, qkv, n, taps)
        ops = TorchOps()
        out = conv_verify_rows(ops, live, ahead, _select(sel, slots), qkv, taps, n, USERS, keep=_keep(active))
        assert torch.equal(_flat(out), expected), f"step {step}: outputs"  # held users' rows too (unused, but defined)
        kept = torch.randint(1, n + 1, (USERS,), generator=gen)
        for b in range(USERS):
            if active[b]:
                for j in range(TAPS):
                    truth[j][0, b] = after[kept[b] - 1][j][0, b]
        sel = selection_after_commit(kept[None], active[None])[0]
        start = conv_start_window(TorchOps(), live, ahead, _select(sel, slots))  # what the next pass starts from
        for b in range(USERS):
            assert torch.equal(start[:, b], _user_window(truth, b)), f"step {step}, user {b}"
    window = conv_start_window(TorchOps(), live, ahead, _select(sel, slots))  # settle
    write_live_window(TorchOps(), window, live, USERS)
    assert all(torch.equal(a, b) for a, b in zip(live, truth))
    start = conv_start_window(TorchOps(), live, ahead, _select(torch.zeros(USERS, dtype=torch.long), slots))
    assert all(torch.equal(start[j : j + 1], truth[j]) for j in range(TAPS))


def test_a_held_user_keeps_its_live_window_bitwise():
    taps, slots = _taps(), 4
    live, ahead = _state(slots)
    before = [w.clone() for w in live]
    active = torch.tensor([True, False, True, False])
    conv_verify_rows(
        TorchOps(),
        live,
        ahead,
        _select(torch.zeros(USERS, dtype=torch.long), slots),
        _rows(4, 9),
        taps,
        4,
        USERS,
        keep=_keep(active),
    )
    for b in (1, 3):
        assert torch.equal(_user_window(live, b), _user_window(before, b))


def test_the_ops_do_not_grow_with_the_rows_and_caller_tensors_are_not_freed():
    """Every op of the conv takes all rows: the op count of a pass is the same at every n (2 more when the pass is
    shorter than the slots: the untouched ahead rows are put back) [D, the README's per-row count]. No tensor the
    caller owns is freed."""
    taps, slots = _taps(), 5
    counts = {}
    for n in (2, 3, 4, 5):
        live, ahead = _state(slots)
        qkv = _rows(n, seed=n)
        keep = _keep(torch.tensor([True, True, False, True]))
        ops = TorchOps()
        conv_verify_rows(
            ops, live, ahead, _select(torch.zeros(USERS, dtype=torch.long), slots), qkv, taps, n, USERS, keep=keep
        )
        counts[n] = ops.ops
        owned = [*live, ahead, qkv, *taps, keep.conv, keep.conv_hold]
        assert not any(id(t) in ops.freed for t in owned)
    # the short passes concat the untouched rows back and copy; a full one slices straight into ahead
    assert counts[2] == counts[3] == counts[4] == counts[5] + 3


@pytest.mark.parametrize("n", [1, 3, 5])
def test_keep_rows_once_per_pass_change_nothing_but_the_op_count(n):
    """verify_keep_rows built once per pass (the model's _verify_slot_masks) and handed to conv_verify_rows and
    verify_rows_inputs: the same outputs, live window, ahead slots and recurrence inputs bit for bit as each layer
    building them itself, 3 ops less per layer, and the per-pass masks are not freed by a layer."""
    taps, slots = _taps(), 5
    keep = _keep(torch.tensor([True, False, True, True]))
    results = {}
    for once in (False, True):
        live, ahead = _state(slots)
        qkv = _rows(n, seed=7 + n)
        gen = torch.Generator().manual_seed(n)
        beta_all, g_all = torch.rand(1, n * USERS, NV, generator=gen), -torch.rand(1, n * USERS, NV, generator=gen)
        rows = verify_keep_rows(TorchOps(), keep, TAPS, n) if once else None
        ops = TorchOps()
        sel = torch.tensor([0, 1, 0, 2]) if n > 1 else torch.zeros(USERS, dtype=torch.long)
        out = conv_verify_rows(ops, live, ahead, _select(sel, slots), qkv, taps, n, USERS, keep=keep, keep_rows=rows)
        dims = (NK, NV, DK, DV, KEY_DIM)
        inputs = verify_rows_inputs(ops, out, beta_all, g_all, n, USERS, dims, keep.gate, gate_rows=rows and rows.gate)
        if rows is not None:
            assert not any(id(t) in ops.freed for t in (rows.conv, rows.conv_hold, rows.gate))
        results[once] = (out, live, ahead, inputs, ops.ops)
    (out0, live0, ahead0, in0, ops0), (out1, live1, ahead1, in1, ops1) = results[False], results[True]
    assert torch.equal(out0, out1) and torch.equal(ahead0, ahead1)
    assert all(torch.equal(a, b) for a, b in zip(live0, live1))
    assert all(torch.equal(a, b) for a, b in zip(in0, in1))
    assert ops0 - ops1 == 3


# ------------------------------------------------------------------------------------------------ recurrence inputs
def _token_inputs(conv_t, beta_t, g_t, gate):
    """_verify_token_inputs' q / k / v / beta / g of one input (B = USERS rows), _hold_paused, typecast to fp32."""
    B = USERS
    q = conv_t[0, :, :KEY_DIM].reshape(B, NK, DK)
    k = conv_t[0, :, KEY_DIM : 2 * KEY_DIM].reshape(B, NK, DK)
    v = conv_t[0, :, 2 * KEY_DIM :].reshape(B, NV, DV)
    q = torch.repeat_interleave(q, NV // NK, dim=1).reshape(B, 1, NV, DK)
    k = torch.repeat_interleave(k, NV // NK, dim=1).reshape(B, 1, NV, DK)
    v = v.reshape(B, 1, NV, DV)
    beta, g = beta_t.reshape(B, 1, NV), g_t.reshape(B, 1, NV)
    if gate is not None:
        beta, g = beta * gate, g * gate
    return [x.float() for x in (q, k, v, beta, g)]


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("n", [1, 4])
def test_recurrence_inputs_of_all_rows_are_the_per_token_inputs_concatenated(n, held):
    gen = torch.Generator().manual_seed(n)
    rows = n * USERS
    conv = _bf16(torch.randn(1, rows, C, generator=gen))
    beta_all, g_all = torch.rand(1, rows, NV, generator=gen), -torch.rand(1, rows, NV, generator=gen)
    gate = _keep(torch.tensor([True, False, True, True])).gate if held else None
    ops = TorchOps()
    got = verify_rows_inputs(ops, conv, beta_all, g_all, n, USERS, (NK, NV, DK, DV, KEY_DIM), gate)
    per_token = [
        _token_inputs(*(x[:, t * USERS : (t + 1) * USERS] for x in (conv, beta_all, g_all)), gate) for t in range(n)
    ]
    for i, name in enumerate(("q", "k", "v", "beta", "g")):
        assert torch.equal(got[i], torch.cat([p[i] for p in per_token], dim=0)), name
    assert not any(id(t) in ops.freed for t in (conv, beta_all, g_all))


class _DtypeOps(TorchOps):
    """TorchOps that keep bf16 tensors bf16 (the conv output, beta) and honour a binary op's output dtype, as the device
    does: a cast is only what it is, so a missing or extra one shows in the result's dtype."""

    def multiply(self, a, b, dtype=None, **_):
        self._op()
        out = a.float() * b.float()
        return out if dtype is not None or a.dtype == torch.float32 else out.to(a.dtype)

    def typecast(self, x, dtype, **_):
        self._op()
        self.casts = getattr(self, "casts", 0) + 1
        return x.float()


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("n", [1, 4])
def test_cast_once_gives_the_same_recurrence_inputs_with_fewer_casts(n, held):
    """TEN-151 cast_once: one fp32 cast of the conv output (and beta's only without a gate) gives q, k, v, beta, g bit
    for bit as the five casts after the cuts, all fp32; the caller's conv / beta_all / g_all are not freed."""
    gen = torch.Generator().manual_seed(20 + n)
    rows = n * USERS
    conv = torch.randn(n, USERS, C, generator=gen).to(torch.bfloat16)  # conv_verify_rows' output layout, bf16
    beta_all = torch.rand(1, rows, NV, generator=gen).to(torch.bfloat16)  # sigmoid's bf16
    g_all = -torch.rand(1, rows, NV, generator=gen)  # the fp32 g gate
    gate = _keep(torch.tensor([True, False, True, True])).gate if held else None
    dims = (NK, NV, DK, DV, KEY_DIM)
    five, once = _DtypeOps(), _DtypeOps()
    want = verify_rows_inputs(five, conv, beta_all, g_all, n, USERS, dims, gate)
    got = verify_rows_inputs(once, conv, beta_all, g_all, n, USERS, dims, gate, cast_once=True)
    for name, a, b in zip(("q", "k", "v", "beta", "g"), want, got):
        assert b.dtype == torch.float32 and torch.equal(a.view(torch.int32), b.view(torch.int32)), name
    assert (five.casts, once.casts) == (5, 1 if held else 3)
    assert not any(id(t) in once.freed for t in (conv, beta_all, g_all))


class _NoSliceShape(tuple):
    """A shape that, like ttnn.Shape, takes an int index but no slice."""

    def __getitem__(self, i):
        if isinstance(i, slice):
            raise TypeError("ttnn.Shape takes no slice")
        return tuple.__getitem__(self, i)


class _DeviceLike:
    """A torch tensor behind a ttnn-like shape (the 11-26 Galaxy run failed on conv.shape[:-1])."""

    def __init__(self, t):
        self.t = t
        self.shape = _NoSliceShape(t.shape)


class _UnwrapOps(TorchOps):
    def slice(self, x, start, end, **kw):
        return super().slice(x.t if isinstance(x, _DeviceLike) else x, start, end, **kw)


def test_recurrence_inputs_take_a_ttnn_like_shape():
    gen = torch.Generator().manual_seed(9)
    n, rows = 2, 2 * USERS
    conv = _bf16(torch.randn(n, USERS, C, generator=gen))
    beta_all, g_all = torch.rand(1, rows, NV, generator=gen), -torch.rand(1, rows, NV, generator=gen)
    dims = (NK, NV, DK, DV, KEY_DIM)
    got = verify_rows_inputs(_UnwrapOps(), _DeviceLike(conv), beta_all, g_all, n, USERS, dims, None)
    want = verify_rows_inputs(TorchOps(), conv, beta_all, g_all, n, USERS, dims, None)
    assert all(torch.equal(a, b) for a, b in zip(got, want))
