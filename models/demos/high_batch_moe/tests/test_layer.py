# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import ttnn

from ..config import StreamConfig
from ..layer import MoE, device_params
from ..weights import chunk_base, slice_packets

POOL_TILES = 797
W_SCALE = 2.0**-6


def exact_weights(*shape, gen, bits=4):
    """Random weights exact in bfp4 (bits 4: k / 8 * W_SCALE) or bfp8 (bits 8: k / 128 * W_SCALE) as bf16."""
    m = 1 << (bits - 1)
    return torch.randint(1 - m, m, shape, generator=gen, dtype=torch.int8).to(torch.bfloat16) * (W_SCALE / m)


def expert_pages(rcfg, sc: StreamConfig, n_own):
    """Pages (tiles) of a chip's slices tensor holding n_own experts (weights.slice_layout: chunks padded to 8)."""
    _, pke = chunk_base(rcfg, sc.CHT)
    return -(-n_own * pke // 8) * 8 * sc.CHT


def expert_slices(mesh, pools, pages, w_dt):
    """Each chip's slices tensor [pages * 32, 32] (w_dt) on device: its pool [POOL_TILES * 32, 32] repeated."""
    pool_t = ttnn.from_torch(
        pools.reshape(-1, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    rep = ttnn.repeat(pool_t, ttnn.Shape([-(-pages // POOL_TILES), 1]))
    ttnn.deallocate(pool_t)
    cut = ttnn.slice(rep, [0, 0], [pages * 32, 32])
    ttnn.deallocate(rep)
    out = ttnn.typecast(cut, w_dt)
    ttnn.deallocate(cut)
    return out


def expert_weights(rcfg, sc: StreamConfig, pools, chip, i):
    """(wg [H, I], wu [H, I], wd [I, H]) fp32 of chip's own expert i (its local index), read back from its pool:
    weights.slice_layout inverted."""
    KT, KTD, HT, P = rcfg.KT, rcfg.PAIRS, rcfg.HT, rcfg.PAIRS
    ch0, pke = chunk_base(rcfg, sc.CHT)
    pool = pools[chip].view(POOL_TILES, 32, 32)
    gu = torch.empty(KT, 2 * P, 32, 32, dtype=torch.bfloat16)
    dn = torch.empty(KTD, HT, 32, 32, dtype=torch.bfloat16)
    for j in range(rcfg.GC):
        c, _, k0, ksl, ds, dc, _ = rcfg.core_geom(j)
        q = i * pke + ch0[j] + torch.arange(slice_packets(rcfg, sc.CHT, j)[1])  # the core's chunks
        pages = ((q // 8) * sc.CHT * 8 + q % 8).unsqueeze(1) + 8 * torch.arange(sc.CHT).unsqueeze(0)
        tiles = pool[pages.flatten() % POOL_TILES]
        g0, ng = rcfg.gu_cols(j)
        ngu = ksl * ng
        gu[k0 : k0 + ksl, g0 : g0 + ng] = tiles[:ngu].reshape(ksl, ng, 32, 32)
        dn[:, ds : ds + dc] = tiles[ngu:].reshape(KTD, dc, 32, 32)
    gu = gu.permute(0, 2, 1, 3).reshape(KT * 32, P, 2, 32)  # (common.interleave_gu: 32-column tiles g0 u0 g1 u1 ..)
    wd = dn.permute(0, 2, 1, 3).reshape(KTD * 32, HT * 32)
    return gu[:, :, 0].reshape(KT * 32, -1).float(), gu[:, :, 1].reshape(KT * 32, -1).float(), wd.float()


def make_case(plan, bits):
    gen = torch.Generator().manual_seed(1234)
    lc = plan.lc
    router = torch.eye(lc.H, lc.nexp, dtype=torch.bfloat16)
    shared = [exact_weights(*shape, gen=gen, bits=bits) / 2 for shape in [(lc.H, lc.IS), (lc.H, lc.IS), (lc.IS, lc.H)]]
    pools = exact_weights(32, POOL_TILES * 32, 32, gen=gen, bits=bits)
    packed = expert_slices(plan.mesh, pools, expert_pages(plan.cfg, plan.sc, 20), plan.cfg.w_dt)
    plan.bind(router, *shared, packed)
    return pools, shared


def inputs(plan, seed):
    lc = plan.lc
    gen = torch.Generator().manual_seed(seed)
    x = torch.zeros(32, lc.TX, lc.H, dtype=torch.bfloat16)
    for rows in x[:, : lc.T]:
        rows[:, lc.nexp :].normal_(generator=gen)
        idx = torch.rand(lc.T, lc.nexp, generator=gen).topk(lc.K).indices
        rows.scatter_(1, idx, torch.linspace(1, 3, lc.K, dtype=x.dtype).expand(lc.T, -1))
    # Keep one home expert on the checked token, and change its activation on replay.
    for chip, row in [(0, 0), (31, lc.T - 1)]:
        if not x[chip, row, chip * 20]:
            x[chip, row, :640][x[chip, row, :640] == 1] = 0
        x[chip, row, chip * 20] = 4
    return x


def reference(plan, x, pools, shared, logits=None):
    def expert(w):
        g, u, d = w
        return (torch.nn.functional.silu(x @ g.float()) * (x @ u.float())) @ d.float()

    logits, ids = (x[:640] if logits is None else logits).topk(12)
    y = expert(shared)
    for p, e in zip(logits.softmax(0), ids.tolist()):
        chip, idx = next((i, group.index(e)) for i, group in enumerate(plan.owners) if e in group)
        y += p * expert(expert_weights(plan.cfg, plan.sc, pools, chip, idx))
    return y


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [device_params()], indirect=True)
@pytest.mark.parametrize("method", ["WS", "EP4WS8", "EP8WS4", "EP32"])
@pytest.mark.parametrize("bits", [4, 8])
def test_layer(mesh_device, method, bits, expect_error):
    torch.set_num_threads(4)
    plan = MoE(mesh_device, 728, method, bits)
    if bits == 4 and method in ("EP4WS8", "EP8WS4"):
        sch = plan.table["sch"]
        for pos, order in sch["order"].items():
            for slot in range(4):
                assert sch["held"][pos, slot] == order[slot::4]
    pools, shared = make_case(plan, bits)
    assert plan.w13.dtype == plan.w2.dtype == plan.cfg.w_dt
    assert plan.scfg.fidelity == plan.cfg.math_fidelity
    assert (plan.scfg.x_dt, plan.scfg.h_dt) == (plan.cfg.x_dt, plan.cfg.h_dt)

    def host(x):
        return ttnn.from_torch(
            x.flatten(0, 1),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        )

    x = inputs(plan, 11)
    device = ttnn.to_device(host(x), mesh_device)
    try:
        plan.capture(device)
        for seed, chip, idx in [(11, 0, 0), (12, 31, plan.lc.T - 1)]:
            if seed != 11:
                x = inputs(plan, seed)
                ttnn.copy_host_to_device_tensor(host(x), device)
            y = plan.replay()
            ttnn.synchronize_device(mesh_device)
            plan.check_capacity()
            actual = ttnn.to_torch(ttnn.get_device_tensors(y)[chip]).float()[idx]
            expected = reference(plan, x[chip, idx].float(), pools, shared)
            pcc = torch.corrcoef(torch.stack((expected, actual)))[0, 1]
            print(method, bits, seed, pcc, actual.norm(), expected.norm(), flush=True)
            assert pcc > 0.998
            assert (actual - expected).norm() < 0.08 * expected.norm()
        if method == "EP32" and bits == 4:
            # More than eight experts for a token on one owner must be reported.
            x[0, 0, :640] = 0
            x[0, 0, :12] = 3
            ttnn.copy_host_to_device_tensor(host(x), device)
            plan.replay()
            with expect_error(RuntimeError, "Routing capacity"):
                plan.check_capacity()
    finally:
        plan.release()


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [device_params()], indirect=True)
def test_packed_weights(mesh_device):
    """Exercise the complete 640-expert packing path independently of the tile pools."""
    torch.set_num_threads(8)
    plan = MoE(mesh_device, 160, "EP32", 4)
    gen = torch.Generator().manual_seed(5)
    h, i = plan.lc.H, plan.lc.I
    gate = exact_weights(h, i, gen=gen)
    up = exact_weights(h, i, gen=gen)
    down = exact_weights(i, h, gen=gen)
    # The same expert at every index makes the expected weighted sum
    # independent of the routing order. The replay test checks ownership.
    packed = plan.pack(*(w.expand(640, -1, -1) for w in (gate, up, down)))
    router = torch.eye(h, 640, dtype=torch.bfloat16)
    zeros = torch.zeros(h, plan.lc.IS, dtype=torch.bfloat16)
    plan.bind(router, zeros, zeros, zeros.T.contiguous(), packed)
    x = inputs(plan, 98)
    device = ttnn.from_torch(
        x.flatten(0, 1),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )
    y = plan.forward(device)
    plan.check_capacity()
    tokens = x[17, :8].float()
    expected = (torch.nn.functional.silu(tokens @ gate.float()) * (tokens @ up.float())) @ down.float()
    actual = ttnn.to_torch(ttnn.get_device_tensors(y)[17])[:8].float()
    assert (actual - expected).norm() < 0.08 * expected.norm()
