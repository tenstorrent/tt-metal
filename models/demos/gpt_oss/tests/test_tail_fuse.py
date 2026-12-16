# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_TAIL_FUSE: a lane round's tail (dflash/batched.py BatchedDFlashRunner: _unpack, the drafter's argmax combine +
draft -> verify glue, the verify argmax combine + _next_inputs) as the op chains vs the fused programs
(fused_decode/kernels/tail_fuse.cpp + one all-gather of the packed (value, index) per combine), on a 1 x 4 mesh, from
the same random LM-head logits (BFP8, the even split: 50272 columns per device, a padded vocabulary on the last
device; tie-heavy rows: a few logit values, so the devices' maxima tie), lookup drafts that force every acceptance
length 0 .. B - 1, users at the KV cap (LANE_KCAP on / off) and at the length limit (limit 0, start + c). Asserts every
output bit for bit on every device (the unpacked inputs, d_tok, the verify token input, v_tok, the next round's
packed inputs; d_tok from the drafter head's first row when the head skips row tile 0), checks v_tok / the next
inputs against a host reference, and times both chains traced.

    pytest models/demos/gpt_oss/tests/test_tail_fuse.py -s      (DFLASH_TAIL_DEVICES=a,b,c,d: the ring's chips)
    python3 -m models.demos.gpt_oss.tests.test_tail_fuse [--devices a,b,c,d]
"""

import os
import time
from types import SimpleNamespace

import pytest
import torch

import models.demos.gpt_oss.tt.dflash.batched as bm
import ttnn
from models.demos.gpt_oss.tt.dflash.batched import BatchedDFlashRunner as R
from models.demos.gpt_oss.tt.dflash.batched import _Argmax

PER_DEV, MASK, ITERS = 50272, 200018, 100
CASES = [(4, 8), (8, 8), (16, 8), (32, 8), (8, 4)]  # (lane users, block rows): rows 32 .. 256


def _rep(mesh, t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def _state(mesh, U, B, starts, lasts, kcap, limit, look, vocab):
    """A lane's persistent round state as BatchedDFlashRunner.__init__ / _set_inputs build it."""
    rows = U * B
    put = lambda t: _rep(mesh, t, ttnn.float32, ttnn.TILE_LAYOUT)
    s = SimpleNamespace(mesh=mesh, users=U, block=B, rows=rows, lane=SimpleNamespace(tail_ok=False))
    z = torch.zeros(U, dtype=torch.int32)
    s.d_tokens = _rep(mesh, torch.zeros(1, rows, dtype=torch.int32), ttnn.uint32)
    s.pos = [_rep(mesh, z, ttnn.int32) for _ in range(B)] + [
        _rep(mesh, torch.zeros(rows, dtype=torch.int32), ttnn.int32)
    ]
    s.bound = _rep(mesh, z, ttnn.int32)
    s.pos_rows = _rep(mesh, torch.zeros(1, rows, dtype=torch.int32), ttnn.uint32)
    s.unpack_i = [(t, [U]) for t in s.pos[:B]] + [(s.pos[B], [rows]), (s.bound, [U])]
    s.unpack_u = [(s.d_tokens, [1, rows]), (s.pos_rows, [1, rows])]
    toks = torch.full((1, rows), MASK, dtype=torch.int32)
    toks[0, :U] = torch.tensor(lasts, dtype=torch.int32)
    st = torch.tensor(starts, dtype=torch.int32)
    steps = st[None] + torch.arange(B)[:, None]
    s.in_i = _rep(mesh, torch.cat([steps.reshape(-1), steps.T.reshape(-1), st + B - 1]).reshape(1, -1), ttnn.int32)
    s.in_u = _rep(mesh, torch.cat([toks.reshape(-1), steps.reshape(-1)]).reshape(1, -1), ttnn.uint32)
    s.limit = put(torch.tensor(limit, dtype=torch.float32).reshape(1, 1, 1, U))
    s.kcap = put(torch.tensor(kcap, dtype=torch.float32).reshape(1, 1, 1, U))
    s.look = put(look)
    s.iota8 = put(torch.arange(B).float().reshape(1, 1, B, 1).expand(1, 1, B, U).contiguous())
    s.mask_rest = put(torch.full((1, 1, 1, rows - U), float(MASK)))
    s.first_step = put((torch.arange(rows) < U).float().reshape(1, 1, 1, rows))
    s.draft = SimpleNamespace(mask_token_id=MASK, argmax=_Argmax(PER_DEV, vocab))
    s.verify = SimpleNamespace(argmax=_Argmax(PER_DEV, vocab))
    return s


def _logits(mesh, rows, D, vocab, g):
    """[1, 1, rows, D x PER_DEV] BFP8 split over the devices: even rows a few values (ties within and across devices),
    odd rows Gaussian; every 5th row its maximum in the padded vocabulary (excluded by the combine)."""
    x = torch.randn(rows, D * PER_DEV, generator=g)
    x[0::2] = torch.randint(-6, 3, (len(range(0, rows, 2)), D * PER_DEV), generator=g).float() / 4
    x[0::5, vocab:] = 8.0
    x[3::7, : D * PER_DEV // 2] = x[3::7].max()  # (a long tie)
    return ttnn.from_torch(x.reshape(1, 1, rows, -1), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3))  # fmt: skip


def _bits(t):
    """Per device: a torch tensor of t's raw values (FP32 as int32 bits)."""
    out = []
    for x in ttnn.get_device_tensors(t):
        x = ttnn.to_torch(x).reshape(-1)
        out.append(x.view(torch.int32) if x.dtype == torch.float32 else x.to(torch.int64))
    return out


def _same(name, a, b, r0=0):
    for d, (x, y) in enumerate(zip(_bits(a), _bits(b))):
        bad = (x[r0:] != y[r0:]).nonzero().reshape(-1)
        assert bad.numel() == 0, f"{name} device {d}: {bad.numel()} entries differ, first at {r0 + int(bad[0])}"


def _ref(U, B, d_tok, v_tok, starts, kcap, limit, kcap_on):
    """Host acceptance (as _next_inputs, integer math): next in_i / in_u."""
    rows = U * B
    ii, iu = [0] * (2 * rows + U), [MASK] * (2 * rows)
    for u in range(U):
        k = 0
        while k < B - 1 and d_tok[(k + 1) * U + u] == v_tok[k * U + u]:
            k += 1
        bnd = starts[u] + B - 1
        if kcap_on:
            k = min(k, int(kcap[u]) - bnd + B - 1)
        iu[u] = int(v_tok[k * U + u]) if 0 <= k < B else 0
        s2 = min(bnd + k - (B - 2), int(limit[u]))
        for i in range(B):
            ii[i * U + u] = ii[rows + u * B + i] = s2 + i
            iu[rows + i * U + u] = max(0, s2 + i)
        ii[2 * rows + u] = s2 + B - 1
    return ii, iu


def _old(s, d_out, v_out):
    R._unpack(s)
    d_tok, v_tokens = R._draft_tail(s, d_out, free=False)
    v_tok = s.verify.argmax.combine(v_out, s.mesh)
    R._next_inputs(s, d_tok, v_tok)
    return [d_tok, v_tokens, v_tok]


def _new(s, dp, vp):
    R._unpack(s)
    d_tok, v_tokens = bm._tail_draft(s, dp)
    return [d_tok, v_tokens, bm._tail_accept(s, vp, d_tok)]


def _traced(mesh, fn):
    for t in fn():
        t.deallocate(True)
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    outs = fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(ITERS):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    us = (time.perf_counter() - t0) / ITERS * 1e6
    ttnn.release_trace(mesh, tid)
    for t in outs:
        t.deallocate(True)
    return us


def check(mesh, U, B, kcap_on, seed=0):
    rows, D = U * B, mesh.get_num_devices()
    vocab = D * PER_DEV - 512  # (the last device's last 512 columns: padded vocabulary)
    g = torch.Generator().manual_seed(seed + 1000 * U + B)
    bm.LANE_KCAP = kcap_on
    s0 = (U // 32) * 32  # (BatchedDraft.draft: the head skips row tile 0 at 32 users; those rows stay unwritten)
    dl, vl = _logits(mesh, rows - s0, D, vocab, g), _logits(mesh, rows, D, vocab, g)
    starts = torch.randint(0, 120000, (U,), generator=g).tolist()
    lasts = torch.randint(0, vocab, (U,), generator=g).tolist()
    kcap = [1.0e7 if u % 3 else float(starts[u] + (u % 10) - 1) for u in range(U)]  # (cap -1 .. 8 drafts)
    limit = [[1.0e7, 0.0, float(starts[u] + u % 9)][u % 3] for u in range(U)]
    am = _Argmax(PER_DEV, vocab)
    v_out = am.device(vl)
    post = am.host(v_out)
    look = torch.full((1, 1, rows, 1), -1.0)
    for u in range(U):  # (lookup drafts: user u's first u % B drafts match the target, the next one does not)
        kt = u % B
        for i in range(1, B):
            if u % 4 != 3 and i <= kt:
                look[0, 0, i * U + u, 0] = post[(i - 1) * U + u]
            elif u % 4 != 3 and i == kt + 1:
                look[0, 0, i * U + u, 0] = (post[(i - 1) * U + u] + 1) % vocab
    look[0, 0, 0, 0] = 7.0  # (a row-0 lookup: d_tok takes it, the verify block keeps the last token)
    so = _state(mesh, U, B, starts, lasts, kcap, limit, look, vocab)
    sn = _state(mesh, U, B, starts, lasts, kcap, limit, look, vocab)
    sn.lane.tail_ok = True
    assert bm._tail_supported(sn), "shapes outside DFLASH_TAIL_FUSE"
    d_out = am.device(dl, rows)
    dp, vp = am.device(dl, rows, packed=True)[0], am.device(vl, packed=True)[0]
    oo, on = _old(so, d_out, v_out), _new(sn, dp, vp)
    for st in (0, 1):  # (st 1: the next round's unpack, from the acceptance's in_i / in_u)
        for (a, _), (b, _) in zip(so.unpack_i + so.unpack_u, sn.unpack_i + sn.unpack_u):
            _same(f"unpack {st}", a, b)
        if st == 0:
            _same("d_tok", oo[0], on[0], r0=s0)
            _same("v_tokens", oo[1], on[1])
            _same("v_tok", oo[2], on[2])
            _same("in_i", so.in_i, sn.in_i)
            _same("in_u", so.in_u, sn.in_u)
            R._unpack(so)
            R._unpack(sn)
    dt = ttnn.to_torch(ttnn.get_device_tensors(on[0])[0]).reshape(-1).long().tolist()
    vt = ttnn.to_torch(ttnn.get_device_tensors(on[2])[0]).reshape(-1).long().tolist()
    assert vt == post, "v_tok vs the host combine"
    ii, iu = _ref(U, B, dt, vt, starts, kcap, limit, kcap_on)
    assert ttnn.to_torch(ttnn.get_device_tensors(sn.in_i)[0]).reshape(-1).tolist() == ii, "in_i vs host"
    assert ttnn.to_torch(ttnn.get_device_tensors(sn.in_u)[0]).reshape(-1).long().tolist() == iu, "in_u vs host"
    t_old = _traced(mesh, lambda: _old(so, d_out, v_out))
    t_new = _traced(mesh, lambda: _new(sn, dp, vp))
    print(f"lane {U} x {B} (rows {rows}) kcap {kcap_on}: bit-exact; traced tail {t_old:.1f} -> {t_new:.1f} us "
          f"({t_old - t_new:.1f} us saved)")  # fmt: skip
    for t in oo + on + list(d_out) + list(v_out) + [dp, vp, dl, vl]:
        t.deallocate(True)
    return t_old, t_new


def _open(ids=None):
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    kw = dict(physical_device_ids=ids) if ids else {}
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=16384, trace_region_size=32 << 20, **kw)


def _close(mesh):
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _ids():
    e = os.environ.get("DFLASH_TAIL_DEVICES")
    return [int(x) for x in e.split(",")] if e else None


@pytest.fixture(scope="module")
def mesh():
    m = _open(_ids())
    yield m
    _close(m)


@pytest.mark.parametrize("kcap_on", [False, True])
@pytest.mark.parametrize("U,B", CASES)
def test_tail_fuse(mesh, U, B, kcap_on):
    check(mesh, U, B, kcap_on)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--devices", default=None, help="comma-separated physical chip ids of a 4-chip ring")
    a = p.parse_args()
    m = _open([int(x) for x in a.devices.split(",")] if a.devices else _ids())
    try:
        for U, B in CASES:
            for kc in (False, True):
                check(m, U, B, kc)
    finally:
        _close(m)
