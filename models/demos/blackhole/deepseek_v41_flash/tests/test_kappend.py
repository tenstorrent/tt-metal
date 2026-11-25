# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_KAPPEND (ol_kappend.key_append): the 2n paged_update_cache of the owner layers' key append as one program, bit equality of both slabs vs the stock calls (one device): random update rows,
-1 skips, several block indices of one user hitting the SAME tile row, entries at tile / slab edges, head slab (entries < n_head), 40 launches back to back; traced us A/B."""
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import ol_kappend

TRACE = [{"trace_region_size": 20000000}]
NL, NH = 256, 96


def traced_us(device, fn, k=8, reps=20):
    def cap(kk):
        tid = ttnn.begin_trace_capture(device, cq_id=0)
        for _ in range(kk):
            fn()
        ttnn.end_trace_capture(device, tid, cq_id=0)
        return tid

    def run(tid):
        for _ in range(3):
            ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)
        t0 = time.perf_counter()
        for _ in range(reps):
            ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)
        return (time.perf_counter() - t0) / reps * 1e6

    t1, tk = cap(1), cap(k)
    return (run(tk) - run(t1)) / (k - 1)


def _slab(device, t):
    return ttnn.from_torch(
        t, device=device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _ents(device, v):
    return ttnn.from_torch(
        torch.tensor(v, dtype=torch.int32),
        device=device,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _rand_ents(g, U, n, hi, p_skip=0.3):
    out = []
    base = [int(torch.randint(0, hi - 4, (1,), generator=g)) for _ in range(U)]
    for j in range(n):
        v = []
        for u in range(U):
            r = float(torch.rand(1, generator=g))
            if r < p_skip:
                v.append(-1)
            elif r < 0.6:
                v.append(base[u] + j)  # neighbouring rows of one user: same tile row
            else:
                v.append(int(torch.randint(0, hi, (1,), generator=g)))
        out.append(v)
    return out


@pytest.mark.parametrize("device_params", TRACE, indirect=True)
@pytest.mark.parametrize("U,n", [(4, 2), (4, 3), (2, 2), (1, 2), (8, 2), (4, 4)])
def test_kappend(device, U, n):
    g = torch.Generator().manual_seed(100 + U * 10 + n)
    kcfg = ttnn.create_sharded_memory_config(
        shape=(32, 128),
        core_grid=ttnn.num_cores_to_corerangeset(U, ttnn.CoreCoord(8, 8), row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    c0 = (torch.randn(U, 1, NL, 128, generator=g) * 3).to(torch.bfloat16)
    h0 = (torch.randn(U, 1, NH, 128, generator=g) * 3).to(torch.bfloat16)
    ca, ha = _slab(device, c0), _slab(device, h0)
    cb, hb = _slab(device, c0), _slab(device, h0)

    def mk_kjs(seed):
        kk = (torch.randn(U, n, 128, generator=torch.Generator().manual_seed(seed)) * 2).to(torch.bfloat16)
        outs = []
        for j in range(n):
            t = torch.zeros(1, U, 32, 128, dtype=torch.bfloat16)
            t[0, :, 0, :] = kk[:, j]
            outs.append(
                ttnn.to_memory_config(
                    ttnn.from_torch(t, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), kcfg
                )
            )
        return outs

    def stock(kjs, ents, entsh):
        for j in range(n):
            ttnn.experimental.paged_update_cache(ca, kjs[j], update_idxs_tensor=ents[j], page_table=None)
            ttnn.experimental.paged_update_cache(ha, kjs[j], update_idxs_tensor=entsh[j], page_table=None)

    bad = 0
    for it in range(40):
        ev = _rand_ents(g, U, n, NL)
        if it == 0:
            ev = [[0] * U for _ in range(n)]  # tile row 0, slot 0
        elif it == 1:
            ev = [[NL - 1 - (j % 2)] * U for j in range(n)]  # slab end
        elif it == 2:
            ev = [[-1] * U for _ in range(n)]  # all skip
        hv = [[(e if 0 <= e < NH else -1) for e in row] for row in ev]
        kjs = mk_kjs(1000 + it)
        ents, entsh = [_ents(device, r) for r in ev], [_ents(device, r) for r in hv]
        stock(kjs, ents, entsh)
        ol_kappend.key_append(kjs, cb, hb, ents, entsh, U, n)
        a = (ttnn.to_torch(ca).float(), ttnn.to_torch(ha).float())
        b = (ttnn.to_torch(cb).float(), ttnn.to_torch(hb).float())
        d = int((a[0] != b[0]).sum()) + int((a[1] != b[1]).sum())
        if d:
            print(f"kappend U={U} n={n} it={it}: {d} elements differ ents={ev}", flush=True)
        bad += d
    print(f"kappend U={U} n={n}: {bad} elements differ over 40 launches", flush=True)
    kjs = mk_kjs(7)
    ev = _rand_ents(g, U, n, NL, p_skip=0.0)
    ents = [_ents(device, r) for r in ev]
    entsh = [_ents(device, [(e if e < NH else -1) for e in r]) for r in ev]
    ts = traced_us(device, lambda: stock(kjs, ents, entsh))
    tf = traced_us(device, lambda: ol_kappend.key_append(kjs, cb, hb, ents, entsh, U, n))
    print(f"kappend U={U} n={n}: stock {ts:.1f} us, fused {tf:.1f} us", flush=True)
    assert bad == 0


@pytest.mark.parametrize("device_params", TRACE, indirect=True)
def test_kappend_bucket_guard(device):
    """U_slab != U (decode bucket: the slab has more users than the update rows): kappend_ok must refuse (the caller then runs the stock paged_update_cache path), and key_append must not be used."""
    U, Us, n = 2, 4, 2
    g = torch.Generator().manual_seed(5)
    ca = _slab(device, (torch.randn(Us, 1, NL, 128, generator=g) * 3).to(torch.bfloat16))
    ha = _slab(device, (torch.randn(Us, 1, NH, 128, generator=g) * 3).to(torch.bfloat16))
    kcfg = ttnn.create_sharded_memory_config(
        shape=(32, 128),
        core_grid=ttnn.num_cores_to_corerangeset(U, ttnn.CoreCoord(8, 8), row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    kjs = [
        ttnn.to_memory_config(
            ttnn.from_torch(
                torch.zeros(1, U, 32, 128, dtype=torch.bfloat16),
                device=device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            ),
            kcfg,
        )
        for _ in range(n)
    ]
    ents = [_ents(device, [0] * U) for _ in range(n)]
    assert not ol_kappend.kappend_ok(kjs, ca, ha, ents, ents, U, n)
    assert ol_kappend.kappend_ok(kjs, ca, ha, ents, ents, Us, n) is False  # kjs has U rows, not Us: also refused
