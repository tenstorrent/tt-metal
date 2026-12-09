# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared builders and checks of the aten_scatter pre-migration suite.

The reference and the tolerances are the golden suite's own (``eval/golden_tests/aten_scatter/helpers.py``), pure
torch on the CPU, never the op:

- ``pytorch_aten_scatter``: torch's in-place op (index_copy_ / index_fill_ / index_add_ / index_reduce_ / scatter_ /
  scatter_reduce_) on a clone of x.
- ``check_scatter``: the result is x itself (same buffer, shape, dtype, layout); every element no index entry aims at
  keeps its bits (NaN payloads included); written elements are torch's (plain writes bit for bit, int32 and amax / amin
  exact, float sum / prod / mean within the golden float32-accumulation bound); x's tile padding holds its fill or 0.
- the inputs: seeded data (``make_values``), seeded index patterns (``make_index``) and uploads whose tile padding
  holds poison (x: NaN / -2^30, src: 2^127 / 2^30 + 128, the index: x.size(dim) - 1).

The operation is only ever called through the suite's route fixture, passed in as ``op``.
"""

from __future__ import annotations

import types

import torch
import ttnn

from eval.golden_tests.aten_scatter import helpers as golden

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
TILE = ttnn.TILE_LAYOUT

_BIT_VIEW = {torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.int32: torch.int32}


def bits(t):
    """The exact bits of a torch tensor (NaN payloads, -0.0)."""
    return t.contiguous().view(_BIT_VIEW[t.dtype])


def padded_bits(t):
    """A device tensor's whole padded readback, as bits: its logical part and its tile padding."""
    return bits(t.cpu().to_torch_with_padded_shape())


def entries(device):
    return device.num_program_cache_entries()


def fresh_cache(device):
    """A known program-cache state: enabled and empty."""
    device.enable_program_cache()
    device.clear_program_cache()
    assert entries(device) == 0, "the program cache did not clear"


def make_call(inputs, dtype, *, reduce=None, extras=None, seed=0):
    """Seeded torch data of one call, as the golden harness builds it: (x, index, src), src a Python number when the
    inputs' src_shape is None. extras: "x" / "src" (golden.make_values kinds), "index" (a golden.make_index pattern),
    "value" (the number src)."""
    extras = extras or {}
    _, x_shape, _, _, src_shape = inputs
    plain = reduce is None
    x = golden.make_values(x_shape, dtype, extras.get("x", "random" if plain else "normal"), seed=seed)
    index = golden.make_index(inputs, extras.get("index", "distinct" if plain else "uniform"), seed=seed + 1)
    if src_shape is None:
        src = extras.get("value", 1.0)
    else:
        src = golden.make_values(src_shape, dtype, extras.get("src", "random" if plain else "normal"), seed=seed + 2)
    return x, index, src


def upload_x(device, dtype, x):
    return golden.upload_x(x, device, dtype=dtype, layout=TILE)


def upload_index(device, inputs, index):
    return golden.upload_index(index, device, size=golden.index_size(inputs), layout=TILE)


def upload_src(device, dtype, src):
    return golden.upload_src(src, device, dtype=dtype, layout=TILE)


def call_kwargs(mode, reduce=None, include_self=True, *, explicit=False, **extra):
    """The keyword arguments of a call. Unless ``explicit``, the defaults (reduce None, include_self True) are left
    out, so every plain call also exercises them."""
    kwargs = {"mode": mode}
    if explicit or reduce is not None:
        kwargs["reduce"] = reduce
    if explicit or include_self is not True:
        kwargs["include_self"] = include_self
    kwargs.update(extra)
    return kwargs


def run(
    op,
    device,
    inputs,
    dtype,
    *,
    reduce=None,
    include_self=True,
    extras=None,
    seed=0,
    x=None,
    index=None,
    src=None,
    tx=None,
    ti=None,
    ts=None,
    explicit_defaults=False,
    **extra_kwargs,
):
    """One call through ``op``, checked against torch. Builds the seeded data unless given; uploads it unless the device
    tensors are given (``tx`` with ``x`` its current values: a call on an x an earlier call wrote). Returns a namespace
    with the device tensors, x's values after the call and ``delta``: the program-cache entries the call itself added
    (measured around the op only: uploads and readbacks stay outside)."""
    mode, _, dim, _, _ = inputs
    if x is None or index is None or src is None:
        bx, bi, bs = make_call(inputs, dtype, reduce=reduce, extras=extras, seed=seed)
        x = bx if x is None else x
        index = bi if index is None else index
        src = bs if src is None else src
    tx = upload_x(device, dtype, x) if tx is None else tx
    ti = upload_index(device, inputs, index) if ti is None else ti
    ts = upload_src(device, dtype, src) if ts is None else ts
    src_is_tensor = isinstance(ts, ttnn.Tensor)
    index_before = padded_bits(ti)
    src_before = padded_bits(ts) if src_is_tensor else None
    x_memory_config = tx.memory_config()
    expected = golden.pytorch_aten_scatter(x, dim, index, src, mode=mode, reduce=reduce, include_self=include_self)

    before = entries(device)
    out = op(tx, dim, ti, ts, **call_kwargs(mode, reduce, include_self, explicit=explicit_defaults, **extra_kwargs))
    delta = entries(device) - before
    dispatches = op.last_dispatches

    if index.numel() > 0:
        # one program per call: the source route dispatches exactly one generic_op, the native route none
        assert dispatches == (1 if op.mode == "source" else 0), f"{op.mode} route made {dispatches} generic_op calls"
    golden.check_scatter(
        out,
        tx,
        x_before=x,
        expected=expected,
        inputs=inputs,
        index=index,
        src=src,
        reduce=reduce,
        include_self=include_self,
        dtype=dtype,
        expected_layout=TILE,
    )
    assert out.memory_config() == x_memory_config, "the result must stay where x is"
    assert torch.equal(padded_bits(ti), index_before), "the index (or its padding) changed"
    if src_is_tensor:
        assert torch.equal(padded_bits(ts), src_before), "src (or its padding) changed"
    x_after = ttnn.to_torch(tx).reshape(x.shape)
    return types.SimpleNamespace(out=out, tx=tx, ti=ti, ts=ts, x=x_after, expected=expected, delta=delta)


def addresses(result):
    """The device addresses of one call's x, index and src (None for a number src)."""
    src = result.ts.buffer_address() if isinstance(result.ts, ttnn.Tensor) else None
    return result.tx.buffer_address(), result.ti.buffer_address(), src
