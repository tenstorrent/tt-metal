# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 chunked-prefill probe: the DSA cache ops on an M4-shaped (SP8 x TP1) stage.

Checks, before the chunked layer is built on them:
  1. init_kvpe_cache + update_padded_kv_cache write chunks into a user-major, block-cyclic cache at tp=1, for the
     256-wide latent (bf16 or fp8_e4m3, ROW_MAJOR) and the 128-wide pooled index keys (bfp8, TILE, chunk_local/4);
  2. high_bw_all_gather (full-mesh, slot-selected prefix) works on this fabric, and in which row order it lands
     (chip-major block-cyclic, which sparse_sdpa expects, or natural);
  3. two users written interleaved stay isolated.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc, is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache

SP, C, MAX_SEQ, USERS, LAYERS, CHUNKS = 8, 2048, 16384, 2, 2, 3


def _orders(n_rows: int, chunk_local: int):
    """Natural position of each row of a gathered [n_rows] buffer, for the two candidate orders."""
    slab = SP * chunk_local
    nslab = n_rows // slab
    chip_major = [s * slab + c * chunk_local + r for c in range(SP) for s in range(nslab) for r in range(chunk_local)]
    return {"chip-major": torch.tensor(chip_major), "natural": torch.arange(n_rows)}


def _probe(mesh, name, width, rows_scale, dtype, layout):
    """rows_scale: 1 for the latent (one row per token), 4 for pooled index keys (one row per 4 tokens)."""
    seq = MAX_SEQ // rows_scale
    cl = C // SP // rows_scale
    cache = init_kvpe_cache(width, mesh, seq, tuple(mesh.shape), 0, LAYERS, num_users=USERS, dtype=dtype,
                            layout=layout, tp_axis=1, bank_aligned=True)
    g = torch.Generator().manual_seed(5)
    truth = {u: torch.randn(CHUNKS * C // rows_scale, width, generator=g) for u in range(USERS)}
    mapper = ttnn.ShardTensor2dMesh(mesh, tuple(mesh.shape), dims=(0, None))
    for k in range(CHUNKS):  # interleave users chunk by chunk
        for u in range(USERS):
            rows = truth[u][k * C // rows_scale : (k + 1) * C // rows_scale]  # natural order; chip c = block c
            x = ttnn.from_torch(rows.reshape(SP, 1, cl, width), device=mesh, dtype=ttnn.bfloat16,
                                layout=ttnn.ROW_MAJOR_LAYOUT if layout == ttnn.ROW_MAJOR_LAYOUT else ttnn.TILE_LAYOUT,
                                mesh_mapper=mapper)
            if dtype != ttnn.bfloat16:
                x = ttnn.typecast(x, dtype)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache, x, slot_idx=u, layer_idx=1, num_layers=LAYERS, kv_actual_global=k * C // rows_scale,
                cluster_axis=0, valid_global=(k + 1) * C // rows_scale, tp_axis=1,
            )
    buf = ttnn.from_torch(torch.zeros(1, 1, seq, width), device=mesh, dtype=ttnn.bfloat16, layout=layout,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    if dtype != ttnn.bfloat16:
        buf = ttnn.typecast(buf, dtype)
    n = CHUNKS * C // rows_scale
    ok = True
    # Per-chip cache read-back: which truth rows did the WRITE put where?
    for c, dev in enumerate(ttnn.get_device_tensors(cache)):
        local = _host(dev)  # [USERS*LAYERS, 1, seq/SP, width]
        for u in range(USERS):
            rows = local[u * LAYERS + 1, 0, : CHUNKS * cl]
            m = _match(truth[u], rows)
            exp = torch.tensor([(j // cl) * (SP * cl) + c * cl + j % cl for j in range(CHUNKS * cl)])
            if c in (0, SP - 1):
                logger.info(f"{name} chip {c} user {u}: write matches block-cyclic expectation: "
                            f"{bool((m == exp).all())}")
            ok &= bool((m == exp).all())
    orders = _orders(n, cl)

    def hbag_full(u):
        return ttnn.experimental.high_bw_all_gather(
            cache, dim=2, output_tensor=buf, num_links=1, cluster_axis=None, full_mesh_outer_axis=0,
            input_batch_index=u * LAYERS + 1, gathered_dim_size=n)

    def hbag_axis0(u):
        return ttnn.experimental.high_bw_all_gather(
            cache, dim=2, output_tensor=buf, num_links=1, cluster_axis=0,
            input_batch_index=u * LAYERS + 1, gathered_dim_size=n)

    def slice_all_gather(u):
        b = u * LAYERS + 1
        part = ttnn.slice(cache, [b, 0, 0, 0], [b + 1, 1, CHUNKS * cl, width])  # this slot's populated rows
        return ttnn.all_gather(part, dim=2, cluster_axis=0, num_links=1, topology=ttnn.Topology.Linear)

    gather_ok = {}
    for gname, fn in (("hbag full-mesh", hbag_full), ("hbag axis0", hbag_axis0), ("slice+all_gather", slice_all_gather)):
        try:
            res = []
            for u in range(USERS):
                devs = ttnn.get_device_tensors(fn(u))
                good = []
                for c in (0, SP - 1):  # every chip must hold the whole prefix
                    got = _host(devs[c]).reshape(-1, width)
                    m = _match(truth[u], got[: max(n, got.shape[0])])[:n]
                    hit = [k for k, perm in orders.items() if m.shape[0] == n and bool((m == perm).all())]
                    good.append(hit[0] if hit else None)
                    if not hit:
                        logger.info(f"{name} {gname} user {u} chip {c}: rows -> truth {_runs(m)}")
                res.append(good)
            logger.info(f"{name} {gname}: order per (user, chip 0/7) = {res}")
            gather_ok[gname] = all(g is not None for r in res for g in r)
        except Exception as e:
            logger.error(f"{name} {gname}: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
            gather_ok[gname] = False
    logger.info(f"{name}: gather variants usable: {gather_ok}")
    ok &= any(gather_ok.values())
    return ok


def _host(t):
    """Device tensor -> float32 torch (fp8 cannot be converted on the host, so cast it on device first)."""
    if t.dtype == ttnn.fp8_e4m3:
        t = ttnn.typecast(t, ttnn.bfloat16)
    return ttnn.to_torch(t).float()


def _match(truth, rows):
    """For each row, the index of the truth row it equals (cosine nearest; -1 if none is close)."""
    t = torch.nn.functional.normalize(truth.float(), dim=-1)
    r = torch.nn.functional.normalize(rows.float(), dim=-1)
    sim, idx = (r @ t.T).max(-1)
    return torch.where(sim > 0.98, idx, torch.full_like(idx, -1))


def _runs(m):
    """Compress an index list into runs 'a..b' of consecutive values."""
    out, start, prev = [], None, None
    for v in m.tolist():
        if start is not None and v == prev + 1 and v != -1:
            prev = v
            continue
        if start is not None:
            out.append(f"{start}..{prev}" if prev != start else f"{start}")
        start = prev = v
    if start is not None:
        out.append(f"{start}..{prev}" if prev != start else f"{start}")
    return ", ".join(out[:24]) + (" ..." if len(out) > 24 else "")


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(fabric_payload_size=moe_fabric_payload(DeepSeekV3Config)),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        )
    ],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1800)
def test_m4_cache_probe(mesh_device, device_params):
    logger.info(f"fabric config: {ttnn.get_fabric_config(mesh_device)}")
    results = {}
    for name, width, scale, dtype, layout in (
        ("latent bf16 RM", 256, 1, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        ("latent fp8 RM", 256, 1, ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT),
        ("index keys bfp8 TILE", 128, 4, ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
    ):
        try:
            results[name] = _probe(mesh_device, name, width, scale, dtype, layout)
        except Exception as e:  # keep probing the other formats
            logger.error(f"{name}: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
            results[name] = False
    logger.info(f"probe results: {results}")
    assert results["latent bf16 RM"] and results["index keys bfp8 TILE"], results
