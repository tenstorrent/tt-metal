# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DRAM-streamed vs L1-resident weights for the GLM-5.3 attention projections, per chip of a TP8 (8 x 1) stage.

Each projection's per-chip slice, one decode tile row through it, traced:

* DRAM: as the decode runs it today: ``DecodeLinear`` (DRAM WIDTH_SHARDED, ``decode_mm_ds``) where the shape splits,
  else ``decode_mm`` on the interleaved weight;
* L1: the weight WIDTH_SHARDED in L1 on the cores ``matmul_decode`` computes on (``MatmulDecode(resident=True)``):
  ``l1`` the whole call (activation resharded in, output back to DRAM, as a drop-in replacement), ``l1 op`` the bare
  ``matmul_decode`` with the activation already sharded and the output left in L1 (``op t32``: a 32-row tile, which
  the op runs on the general block matmul LLKs; ``op t8 / t4 / t2``: its preferred ``[h, 32]`` tile row block, on
  custom_mm).

qkv_a, q_b and the indexer's wq_b are read inside the fused ``mla.qkv_decode`` op in the real layer; their rows here
time the projection alone. The whole layer with o_proj and W_uv in L1: ``GLM_ATTN_L1_W=1`` on test_attention_perf.

    pytest models/experimental/glm53/tests/decode/test_attention_l1_weights.py -s
"""

from __future__ import annotations

import torch
from loguru import logger

import ttnn
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tt.common import DRAM, DecodeLinear, MatmulDecode, TPContext, decode_mm

# name, K, N (per chip at TP8), dtype, the DRAM path's fidelity (as attention.py builds it)
PROJ = [
    ("qkv_a (+ idx wk, weights)", 6144, 352, ttnn.bfloat8_b, "hifi4"),
    ("q_b", 2048, 2048, ttnn.bfloat4_b, "hifi4"),
    ("idx wq_b", 2048, 512, ttnn.bfloat4_b, "hifi4"),
    ("W_uv (grouped)", 512, 2048, ttnn.bfloat4_b, "hifi4"),
    ("o_proj", 2048, 6144, ttnn.bfloat4_b, "lofi"),
]


SMALL_TILES = (8, 4, 2)


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def test_attention_weights_dram_vs_l1(column) -> None:
    ctx = TPContext(column)
    dev = ctx.device
    torch.manual_seed(0)
    rows = []
    for name, k, n, dt, fid in PROJ:
        w_t = torch.randn(k, n) / k**0.5
        x_t = torch.zeros(1, 1, 32, k)
        x_t[0, 0, 0] = torch.randn(k)
        up = lambda t, d: ttnn.from_torch(
            t, dtype=d, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=ctx.replicate()
        )
        x = up(x_t, ttnn.bfloat16)
        want = (x_t[0, 0, 0] @ w_t).float()
        first = lambda y: ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))[0, 0, 0, :n].float()

        dram = DecodeLinear(ctx, up(w_t, dt), ckc=getattr(ctx, fid), free_src=True)
        how = "decode_mm_ds" if dram.w_ds is not None else "decode_mm"
        pcc_dram = _pcc(first(dram(x)), want)
        t_dram = traced_us(dev, lambda: dram(x))

        w_dram = up(w_t, dt)
        l1 = MatmulDecode(ctx, w_dram, resident=True)
        ttnn.deallocate(w_dram)
        pcc_l1 = _pcc(first(l1(x)), want)
        t_l1 = traced_us(dev, lambda: l1(x))
        xs = ttnn.to_memory_config(x, l1._width_sharded(l1.a_grid, 32, k // l1.a_cores))
        out_mem = l1._width_sharded(l1.b_grid, 32, n // l1.b_cores)
        t_op = traced_us(dev, lambda: ttnn.experimental.matmul_decode(xs, l1.w_l1, output_mem_config=out_mem))
        # matmul_decode's preferred activation: an [h, 32] tile row block (custom_mm, h rows per in0 tile; the 32-row
        # tile above falls back to the general block matmul LLKs), output on the weight cores in the same tile
        t_small, pcc_small = {}, {}
        for h in SMALL_TILES:
            tile = ttnn.Tile([h, 32])
            xh = ttnn.from_torch(
                x_t[:, :, :h],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                tile=tile,
                device=dev,
                memory_config=l1._width_sharded(l1.a_grid, h, k // l1.a_cores),
                mesh_mapper=ctx.replicate(),
            )
            mem_h = l1._width_sharded(l1.b_grid, h, n // l1.b_cores)
            op = lambda: ttnn.experimental.matmul_decode(xh, l1.w_l1, output_mem_config=mem_h)
            y = op()
            pcc_small[h] = _pcc(ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))[0, 0, 0, :n], want)
            ttnn.deallocate(y)
            t_small[h] = traced_us(dev, op)
            ttnn.deallocate(xh)
        shard_kb = k * (n // l1.b_cores) * (1.0625 if dt == ttnn.bfloat8_b else 0.5625) / 1024
        rows.append(
            (name, k, n, dt, how, t_dram, t_l1, t_op, t_small, l1.b_cores, shard_kb, pcc_dram, pcc_l1, pcc_small)
        )
        for t in (x, xs, l1.w_l1):
            ttnn.deallocate(t)
        del dram, l1

    hdr = f"{'weight':27s} {'K x N':>12s} {'dtype':>6s} {'DRAM path':>13s} {'DRAM us':>8s} {'L1 us':>7s} "
    hdr += f"{'op t32':>7s} " + " ".join(f"{f'op t{h}':>7s}" for h in SMALL_TILES)
    hdr += f" {'cores':>5s} {'KB/core':>7s} {'pcc DRAM':>8s} {'pcc L1':>8s} " + " ".join(
        f"{f'pcc t{h}':>8s}" for h in SMALL_TILES
    )
    lines = [hdr]
    tot = [0.0] * (3 + len(SMALL_TILES))
    for name, k, n, dt, how, td, tl, to, ts, c, kb, pd, pl, ps in rows:
        dts = "bf8" if dt == ttnn.bfloat8_b else "bf4"
        vals = [td, tl, to] + [ts[h] for h in SMALL_TILES]
        lines.append(
            f"{name:27s} {f'{k}x{n}':>12s} {dts:>6s} {how:>13s} {td:8.1f} {tl:7.1f} {to:7.1f} "
            + " ".join(f"{ts[h]:7.1f}" for h in SMALL_TILES)
            + f" {c:5d} {kb:7.0f} {pd:8.5f} {pl:8.5f} "
            + " ".join(f"{ps[h]:8.5f}" for h in SMALL_TILES)
        )
        tot = [a + b for a, b in zip(tot, vals)]
    lines.append(
        f"{'total':27s} {'':>12s} {'':>6s} {'':>13s} {tot[0]:8.1f} {tot[1]:7.1f} {tot[2]:7.1f} "
        + " ".join(f"{v:7.1f}" for v in tot[3:])
    )
    logger.info("TP8 per-chip attention projections, traced us per call:\n" + "\n".join(lines))
    for r in rows:
        pd, pl, ps = r[-3], r[-2], r[-1]
        assert min([pd, pl, *ps.values()]) > 0.99, f"{r[0]}: pcc DRAM {pd:.4f} L1 {pl:.4f} small tiles {ps}"


def test_verify_projections(column) -> None:
    """The verify step's (two tokens, [2, 32] tiles) output projections, per chip of a TP8 stage, against torch and
    timed against the single-token DRAM path: W_uv per head (batched matmul_decode, block diagonal over the heads)
    then o_proj (matmul_decode), both weights as DRAM slabs (``MatmulDecodeDram``), each op writing the next one's
    input layout (no reshard / reshape): o_lat in W_uv's WIDTH_SHARDED A, W_uv's token-major [2, h * vd] row multicast
    to every o_proj core (its replicated A), o_proj's sharded output summed in place by width_sharded_all_reduce."""
    from models.experimental.glm53.tt.common import MatmulDecodeDram

    ctx = TPContext(column)
    dev = ctx.device
    torch.manual_seed(0)
    h, kvl, vd, d, t = 8, 512, 256, 6144, 2
    up = lambda x, dt=ttnn.bfloat16, tile=None: ttnn.from_torch(
        x, dtype=dt, layout=ttnn.TILE_LAYOUT, tile=tile, device=dev, memory_config=DRAM, mesh_mapper=ctx.replicate()
    )
    # the references use the weights as stored (bfloat4_b round trip), so the pcc measures the ops, not the format
    bf4 = lambda w: ttnn.to_torch(ttnn.from_torch(w, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()
    w_uv = bf4(torch.randn(kvl, h * vd) / kvl**0.5).reshape(kvl, h, vd).permute(1, 0, 2)
    w_o = bf4(torch.randn(h * vd, d) / (h * vd) ** 0.5)
    o_lat = torch.randn(1, h, t, kvl)
    tile = ttnn.Tile([t, 32])

    uv = MatmulDecodeDram(ctx, up(w_uv.permute(1, 0, 2).reshape(1, 1, kvl, h * vd), ttnn.bfloat4_b), batch=h)
    o_mm = MatmulDecodeDram(ctx, up(w_o, ttnn.bfloat4_b))
    # o_lat as flash_mqa_decode writes it in the layer: straight into W_uv's A layout
    x = ttnn.from_torch(
        o_lat,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=tile,
        device=dev,
        memory_config=uv.a_mem(t),
        mesh_mapper=ctx.replicate(),
    )
    first = lambda y: ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()

    # W_uv: folded to the token-major [T, h * vd] row and multicast whole to every o_proj core
    row = uv(x, output_core_grid=o_mm.b_grid)
    n_dest = o_mm.b_grid.num_cores()
    assert tuple(row.shape) == (1, 1, n_dest * t, h * vd) and row.get_tile().tile_shape[0] == t, row.shape
    want_row = torch.einsum("bhtk,hkv->bthv", o_lat, w_uv).reshape(1, 1, t, h * vd)
    replicas = first(row).reshape(n_dest, t, h * vd)
    assert torch.equal(replicas, replicas[:1].expand_as(replicas)), "the o_proj cores' row replicas differ"
    out = o_mm(row)  # replicated A
    assert tuple(out.shape) == (1, 1, t, d), out.shape
    want = replicas[0] @ w_o  # o_proj on the row W_uv produced
    ar = lambda: ttnn.experimental.deepseek.width_sharded_all_reduce(
        out, cluster_axis=ctx.axis, num_links=1, topology=ttnn.Topology.Linear
    )
    red = ar()
    assert red.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    pcc = {
        "W_uv row": _pcc(replicas[0], want_row),
        "o_proj": _pcc(first(out), want),
        "all-reduce": _pcc(first(red), want * ctx.tp),
    }
    t_uv = traced_us(dev, lambda: uv(x, output_core_grid=o_mm.b_grid))
    t_o = traced_us(dev, lambda: o_mm(row))
    t_ar = traced_us(dev, ar)

    # the single-token path for scale: the grouped W_uv (decode_mm, 32-row tile) and DecodeLinear o_proj
    x32 = up(torch.nn.functional.pad(o_lat[0, :, 0][None, None], (0, 0, 0, 32 - h)))
    w_uv_cat = up(w_uv.permute(1, 0, 2).reshape(1, 1, kvl, h * vd), ttnn.bfloat4_b)
    t_uv1 = traced_us(dev, lambda: decode_mm(ctx, x32, w_uv_cat, ckc=ctx.hifi4))
    o1 = DecodeLinear(ctx, up(w_o, ttnn.bfloat4_b), ckc=ctx.lofi, free_src=True)
    r32 = up(torch.zeros(1, 1, 32, h * vd))
    t_o1 = traced_us(dev, lambda: o1(r32))
    logger.info(
        f"verify projections TP{ctx.tp} (2 tokens, [2,32] tiles, DRAM slabs): W_uv {t_uv:.1f} us, o_proj {t_o:.1f} "
        f"us, all-reduce {t_ar:.1f} us | 1-token path: grouped W_uv {t_uv1:.1f} us, o_proj {t_o1:.1f} us | pcc "
        + ", ".join(f"{k} {v:.5f}" for k, v in pcc.items())
    )
    assert min(pcc.values()) > 0.99, pcc
