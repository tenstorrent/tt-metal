# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_SAMPLE lanes (dflash/batched.py _LaneSample, fused_decode/kernels/lane_sample.cpp) on a 1 x 4 mesh:
1. greedy (top_k 1) ids == the argmax path's (_Argmax.device + combine) on the same BFP8 logits, every device;
2. sampled ids == a host reference of the same integer sampler over the global top-32 (rows without a tie at the
   32nd value), every device identical;
3. the empirical draw distribution of one fixed row over many positions vs the exact softmax (chi2);
4. eager time of topk + gather + sample vs argmax + combine.

    pytest models/demos/gpt_oss/tests/test_lane_sample.py -s
"""

import struct
import time

import pytest
import torch

import ttnn
from models.demos.gpt_oss.tt.dflash.batched import _Argmax, _LaneSample

PER_DEV, VOCAB = 50272, 201088
EXP = [round((2**24) * 2 ** (-f / 256)) for f in range(257)]


def _bf16_key(x):
    b = (struct.unpack("<I", struct.pack("<f", float(x)))[0] >> 16) & 0xFFFF
    if (b & 0x7FFF) == 0:
        b = 0
    k = b - 0x10000 if b & 0x8000 else b
    return k ^ 0x7FFF if k < 0 else k


def _key_q32(key):
    """sample_row.hpp key_q32: the BF16 value in Q32 (the weights' logit precision)."""
    b = (key ^ 0x7FFF if key < 0 else key) & 0xFFFF
    e = (b >> 7) & 0xFF
    if e == 0:
        return 0
    m = (b & 0x7F) | 0x80
    sh = e - 102
    v = m << min(sh, 54) if sh >= 0 else (0 if sh < -8 else m >> -sh)
    return -v if b & 0x8000 else v


def _scaled_q8(a, inv_t):
    """sample_row.hpp scaled_q8: floor(a inv_t / 2^40), saturated to 32 bits."""
    return min((a * inv_t) >> 40, 0xFFFFFFFF)


def _mix32(x):
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def _draw(keys, ids, seed, inv_t, top_k, top_p, pos):
    K = 32 if top_k <= 0 or top_k > 32 else top_k
    order = sorted(range(len(keys)), key=lambda i: (-keys[i], ids[i]))[:K]
    tk, ti = [keys[i] for i in order], [ids[i] for i in order]
    if len(ti) == 1:
        return ti[0]
    v0 = _key_q32(tk[0])
    tw = []
    for k in tk:
        x = _scaled_q8(v0 - _key_q32(k), inv_t)
        y = (x * 94548 + 32768) >> 16
        n2 = y >> 8
        tw.append(0 if n2 >= 25 else EXP[y & 255] >> n2)
    keep = len(tw)
    total = sum(tw)
    if top_p < 65536:
        need = (total * top_p + 65535) >> 16
        c = 0
        for j, w in enumerate(tw):
            c += w
            if c >= need:
                keep = j + 1
                break
        total = sum(tw[:keep])
    u = _mix32(seed ^ _mix32((pos * 0x9E3779B9 + 0x632BE5AB) & 0xFFFFFFFF))
    t = (total * u) >> 32
    c = 0
    for j in range(keep):
        c += tw[j]
        if c > t:
            return ti[j]
    return ti[keep - 1]


def _open():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=16384, trace_region_size=32 << 20)


@pytest.fixture(scope="module")
def mesh():
    m = _open()
    yield m
    ttnn.close_mesh_device(m)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _rep(mesh, t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def _logits(mesh, x):
    t = ttnn.from_torch(x.reshape(1, 1, x.shape[0], -1), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3))  # fmt: skip
    back = torch.cat([ttnn.to_torch(d).float().reshape(x.shape[0], -1) for d in ttnn.get_device_tensors(t)], dim=-1)
    return t, back  # (back: the BFP8 values as stored)


def _ids(t):
    return [ttnn.to_torch(d).float().reshape(-1).long().tolist() for d in ttnn.get_device_tensors(t)]


@pytest.mark.parametrize("U,B", [(4, 8), (8, 8), (16, 8), (32, 4), (32, 8)])
def test_lane_sample(mesh, U, B):
    rows = U * B
    g = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, 4 * PER_DEV, generator=g) * 2.5
    x[1::3, :4000] += 6.0  # (a peaked head)
    x[0::5, VOCAB:] = 30.0  # (padded vocabulary columns: never drawn)
    lg, back = _logits(mesh, x)
    back[:, VOCAB:] = -1e30
    am, ls = _Argmax(PER_DEV, VOCAB), _LaneSample(PER_DEV, VOCAB)
    pos_h = (torch.arange(rows, dtype=torch.int32) * 7 + 1000).reshape(1, rows)
    pos = _rep(mesh, pos_h, ttnn.uint32)

    def run(samp):
        words = _LaneSample.param_words(samp)
        prm = _rep(mesh, torch.tensor(words, dtype=torch.int32).reshape(1, 4 * U), ttnn.uint32)
        out = ls.device(lg)
        tok = ls.sample(ls.gather(out), mesh, pos, prm, U)
        for t in out:
            t.deallocate(True)
        ids = _ids(tok)
        tok.deallocate(True)
        prm.deallocate(True)
        assert all(i == ids[0] for i in ids[1:]), "devices disagree"
        return ids[0], words

    # 1. greedy == the argmax path
    ref = am.combine(am.device(lg), mesh)
    ref_ids = _ids(ref)[0]
    got, _ = run([(u + 1, 0.0, 1, 1.0) for u in range(U)])
    bad = [r for r in range(rows) if got[r] != ref_ids[r]]
    print(f"U {U} B {B}: greedy mismatches {len(bad)} / {rows}")
    assert not bad, bad[:8]

    # 2. sampled == the host reference
    samp = [
        (1234 + 17 * u, [1.0, 0.7, 1.3, 0.5, 0.03][u % 5], [32, 20, 5, 32, 32][u % 5], [1.0, 1.0, 1.0, 0.9, 1.0][u % 5])
        for u in range(U)
    ]
    got, words = run(samp)
    nchk = nbad = nval = 0
    for r in range(rows):
        v, i = torch.topk(back[r], 33)
        tie = float(v[31]) == float(v[32])  # (a tie at the 32nd value: which tied id topk keeps is unspecified)
        w = words[4 * (r % U) : 4 * (r % U) + 4]
        keys = [_bf16_key(a) for a in v[:32].tolist()]
        exp = _draw(keys, i[:32].tolist(), w[0], w[1], w[2], w[3], int(pos_h[0, r]))
        if _bf16_key(back[r, got[r]]) != _bf16_key(back[r, exp]):
            nval += 1  # (the drawn value itself differs: always a failure)
        elif not tie:
            nchk += 1
            nbad += exp != got[r]
    print(f"U {U} B {B}: sampled rows {rows}: value mismatches {nval}; exact-id rows {nchk}, id mismatches {nbad}")
    assert nval == 0 and nbad == 0

    # 3. one fixed row's draws over positions vs the exact softmax (T 1, top_k 32)
    if U == 32 and B == 8:
        row = back[1].clone()
        xx = row.reshape(1, -1).expand(rows, -1).contiguous()
        xx[:, VOCAB:] = 0.0
        lg2, back2 = _logits(mesh, xx)
        v, i = torch.topk(back2[0, :VOCAB], 32)
        p = torch.softmax(v.double(), 0).numpy()
        cnt = {}
        prm = _rep(mesh, torch.tensor(_LaneSample.param_words([(99, 1.0, 32, 1.0)] * U), dtype=torch.int32)
                   .reshape(1, 4 * U), ttnn.uint32)  # fmt: skip
        n = 0
        for rep in range(40):
            ph = (torch.arange(rows, dtype=torch.int32) + rep * rows + 5).reshape(1, rows)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(ph, dtype=ttnn.uint32,
                                                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), pos)  # fmt: skip
            out = ls.device(lg2)
            tok = ls.sample(ls.gather(out), mesh, pos, prm, U)
            for t in out:
                t.deallocate(True)
            for y in _ids(tok)[0]:
                cnt[y] = cnt.get(y, 0) + 1
                n += 1
            tok.deallocate(True)
        # by value (BFP8 logits tie: which tied ids fill the 32nd place is unspecified)
        vals = [float(a) for a in v.tolist()]
        pv, ev = {}, {}
        for a, q in zip(vals, p):
            pv[a] = pv.get(a, 0.0) + q
        row0 = back2[0]
        for y, c in cnt.items():
            a = float(row0[y])
            ev[a] = ev.get(a, 0) + c / n
        outside = sum(c for a, c in ev.items() if a not in pv)
        keys = [a for a in pv if pv[a] > 5.0 / n]
        chi2 = sum((ev.get(a, 0.0) - pv[a]) ** 2 / pv[a] * n for a in keys) / max(1, len(keys) - 1)
        print(
            f"draws {n}: outside top-32 values {outside:.4f}, chi2/df {chi2:.2f} over {len(keys)} values, "
            f"max |emp - p| {max(abs(ev.get(a, 0.0) - pv[a]) for a in pv):.4f}"
        )
        assert outside == 0.0 and chi2 < 2.0

    # 4. eager time
    prm = _rep(mesh, torch.tensor(words, dtype=torch.int32).reshape(1, 4 * U), ttnn.uint32)
    for name, fn in (("argmax+combine", lambda: am.combine(am.device(lg), mesh)),
                     ("topk+sample", lambda: ls.sample(ls.gather(ls.device(lg)), mesh, pos, prm, U))):  # fmt: skip
        fn()
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(20):
            fn()
        ttnn.synchronize_device(mesh)
        print(f"U {U} B {B}: {name} {(time.perf_counter() - t0) / 20 * 1e3:.3f} ms eager")
