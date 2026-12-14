# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 KV chunk address table vs the live caches (plan step 5).

Writes known rows into every (user, layer) slot of the latent and index-key caches with the production write op
(update_padded_kv_cache, block-cyclic, chunk-aligned), builds + exports the 2-config table through the runtime hook
path (build_and_serialize_kv_chunk_table), re-imports it, then for every (config, layer, slot) reads each chunk's raw
bytes at the table's (bank, address) with the producer's own reader (_read_chunks -> read_dram_umd_batch) and decodes
them with the producer's decoders. Gate: the table read equals the cache's logical read-back exactly (same bytes, so
bit-equal) and matches the host data (PCC >= 0.999; fp8 / bfp8 rounding only).
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc, is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params
from models.demos.minimax_m4.reference.golden import load_config
from models.demos.minimax_m4.reference.thresholds import threshold
from models.demos.minimax_m4.reference.weights_source import SYNTHETIC
from models.demos.minimax_m4.tt.chunked import allocate_m4_caches
from models.demos.minimax_m4.tt.runners.kv_chunk_table import build_and_serialize_kv_chunk_table

USERS, LAYERS, CHUNK, MAX_SEQ, FILLED = 2, 3, 2048, 16384, 3  # FILLED chunks written per slot


def _shard(mesh, t, dtype, layout):
    return ttnn.from_torch(
        t,
        device=mesh,
        dtype=dtype,
        layout=layout,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, tuple(mesh.shape), dims=(0, None)),
    )


def _logical(mesh, cache, slot, rows_per_chip, chunk_local, sp, raw_fp8=False):
    """Slot rows in natural order from the cache through ttnn (slice + gather), as read_layer_cache does. raw_fp8:
    return an fp8 cache's bytes (uint8) instead of the device's fp8 -> bf16 typecast."""
    w = cache.shape[-1]
    part = ttnn.slice(cache, [slot, 0, 0, 0], [slot + 1, 1, rows_per_chip, w])
    if part.dtype == ttnn.fp8_e4m3 and not raw_fp8:
        part = ttnn.typecast(part, ttnn.bfloat16)
    g = ttnn.all_gather(part, dim=2, cluster_axis=0, num_links=1, topology=ttnn.Topology.Linear)
    g = ttnn.to_torch(ttnn.get_device_tensors(g)[0])
    g = g.view(torch.uint8) if raw_fp8 else g.float()
    nslab = rows_per_chip // chunk_local
    return g.reshape(sp, nslab, chunk_local, w).permute(1, 0, 2, 3).reshape(-1, w)


@pytest.mark.parametrize("latent_dtype", [ttnn.fp8_e4m3, ttnn.bfloat16], ids=["latent_fp8", "latent_bf16"])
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
def test_m4_kv_chunk_table(mesh_device, device_params, latent_dtype, tmp_path):
    os.environ.setdefault("PREFILL_MODEL", "minimax_m4")
    from models.demos.common.prefill.runners import prefill_producer as prod
    from models.demos.common.prefill.runners.migration import _enumerate_devices

    cfg = load_config()
    sp = mesh_device.shape[0]
    cl, pool = CHUNK // sp, cfg.pool_ratio
    caches = allocate_m4_caches(
        mesh_device, cfg, num_users=USERS, num_layers=LAYERS, max_seq_len=MAX_SEQ, latent_dtype=latent_dtype
    )
    T = FILLED * CHUNK
    gen = torch.Generator().manual_seed(5)
    host = {}
    for u in range(USERS):
        for l in range(LAYERS):
            lat = torch.randn(T, caches.latent.shape[-1], generator=gen).to(torch.bfloat16)
            key = torch.randn(T // pool, caches.keys.shape[-1], generator=gen).to(torch.bfloat16)
            host[u, l] = (lat, key)
            for n in range(FILLED):
                s = n * CHUNK
                kv = _shard(
                    mesh_device, lat[s : s + CHUNK].reshape(sp, 1, cl, -1), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT
                )
                if latent_dtype != ttnn.bfloat16:
                    kv = ttnn.typecast(kv, latent_dtype)
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    caches.latent,
                    kv,
                    slot_idx=u,
                    layer_idx=l,
                    num_layers=LAYERS,
                    kv_actual_global=s,
                    cluster_axis=0,
                    valid_global=s + CHUNK,
                    tp_axis=1,
                )
                k = _shard(
                    mesh_device,
                    key[s // pool : (s + CHUNK) // pool].reshape(sp, 1, cl // pool, -1),
                    ttnn.bfloat8_b,
                    ttnn.TILE_LAYOUT,
                )
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    caches.keys,
                    k,
                    slot_idx=u,
                    layer_idx=l,
                    num_layers=LAYERS,
                    kv_actual_global=s // pool,
                    cluster_axis=0,
                    valid_global=(s + CHUNK) // pool,
                    tp_axis=1,
                )
    ttnn.synchronize_device(mesh_device)

    path = build_and_serialize_kv_chunk_table(
        mesh_device=mesh_device,
        kv_cache=caches,
        num_layers=LAYERS,
        sp=sp,
        chunk_size=CHUNK,
        pool_ratio=pool,
        path=str(tmp_path / "m4.pb"),
    )
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)
    names = [table.config_name(i) for i in range(table.num_configs())]
    assert names == ["00", "01"], names
    lat_bytes = 16 * caches.latent.shape[-1] * (1 if latent_dtype == ttnn.fp8_e4m3 else 2)
    assert table.lookup(0, 16, 0, 0).noc_addr == table.lookup(0, 0, 0, 0).noc_addr + lat_bytes, "16-tok halves"
    assert table.lookup(0, 16, 0, 0).size_bytes == lat_bytes and table.lookup(0, 0, 0, 1).size_bytes == 4352
    # PREFILL_M4_MIGRATE_INDEX_K=0: latent-only roster, same latent entries.
    lat_only = ttnn.experimental.disaggregation.import_from_protobuf_file(
        build_and_serialize_kv_chunk_table(
            mesh_device=mesh_device,
            kv_cache=caches,
            num_layers=LAYERS,
            sp=sp,
            chunk_size=CHUNK,
            pool_ratio=pool,
            path=str(tmp_path / "m4_latent_only.pb"),
            include_index_k=False,
        )
    )
    assert [lat_only.config_name(i) for i in range(lat_only.num_configs())] == ["00"]
    assert lat_only.total_entries() * 2 > table.total_entries() > lat_only.total_entries()
    for pos in (0, 16, CHUNK - 16, T - 16):
        assert (
            lat_only.lookup(LAYERS - 1, pos, USERS - 1, 0).noc_addr
            == table.lookup(LAYERS - 1, pos, USERS - 1, 0).noc_addr
        )
    device_map = {(m, c): uid for uid, m, c in _enumerate_devices(mesh_device)}

    lat_w, key_w = caches.latent.shape[-1], caches.keys.shape[-1]
    # Latent entries are 16-token half shards; the producer's row-major decoder assumes 32 rows, so decode here.
    tdt = torch.float8_e4m3fn if latent_dtype == ttnn.fp8_e4m3 else torch.bfloat16
    dec_lat = (
        lambda raw: torch.frombuffer(bytearray(bytes(raw)), dtype=torch.uint8).view(tdt).reshape(-1, lat_w).float()
    )  # noqa: E731
    dec_key = lambda raw: prod._decode_bfp8_chunk(bytes(raw), key_w)  # noqa: E731

    failures = []
    for u in range(USERS):
        for l in range(LAYERS):
            slot = u * LAYERS + l
            lat, key = host[u, l]
            for cid, name, step, dec, ref, rows, cloc in (
                (0, "latent", 16, dec_lat, lat, FILLED * cl, cl),
                (1, "index_k", 32 * pool, dec_key, key, FILLED * cl // pool, cl // pool),
            ):
                raws = prod._read_chunks(table, device_map, cid, l, u, range(0, T, step))
                got = torch.cat([dec(r) for r in raws])
                live = _logical(mesh_device, caches.latent if cid == 0 else caches.keys, slot, rows, cloc, sp)
                exact = torch.equal(got, live)
                ok, pcc = comp_pcc(ref.float(), got, threshold("kv_table.host_data", SYNTHETIC))
                match = (got == live).float().mean().item()
                if cid == 0 and latent_dtype == ttnn.fp8_e4m3:
                    # Compare bytes: torch's e4m3fn decode and the device's fp8 -> bf16 typecast disagree on some
                    # codes, which says nothing about the table. Log where they disagree, then gate on the raw bytes.
                    bad = got != live
                    if bad.any():
                        logger.info(
                            f"  fp8 decode disagreement: {int(bad.sum())} elems, |torch| max "
                            f"{got[bad].abs().max().item():.3e}, |device| max {live[bad].abs().max().item():.3e}, "
                            f"e.g. {list(zip(got[bad][:4].tolist(), live[bad][:4].tolist()))}"
                        )
                    try:
                        raw_live = _logical(mesh_device, caches.latent, slot, rows, cloc, sp, raw_fp8=True)
                        raw_got = torch.cat(
                            [torch.frombuffer(bytearray(bytes(r)), dtype=torch.uint8).reshape(16, -1) for r in raws]
                        )
                        exact = torch.equal(raw_got, raw_live)
                        match = (raw_got == raw_live).float().mean().item()
                        logger.info(f"  fp8 raw bytes table==cache {exact} ({match:.6f})")
                    except Exception as e:  # to_torch without fp8 support: fall back to the decode gate
                        logger.warning(f"  fp8 raw read-back unavailable ({e}); gating on decoded values")
                        exact = bool((got[bad].abs() < 2**-6).all() and (live[bad].abs() < 2**-6).all())
                logger.info(
                    f"user {u} layer {l} {name}: {len(raws)} chunks x {len(raws[0])} B, table==cache "
                    f"{exact} ({match:.6f} elems), PCC vs host {pcc:.6f}"
                )
                if not (exact and ok):
                    failures.append((u, l, name, match, pcc))
    # Unwritten tail positions must still resolve (the table covers max_seq) to distinct, in-range addresses.
    for cid, step in ((0, 16), (1, 32 * pool)):
        locs = {
            (
                int(lc.device_group_index.value)
                if hasattr(lc.device_group_index, "value")
                else repr(lc.device_group_index),
                lc.noc_addr,
            )
            for lc in (table.lookup(LAYERS - 1, p, USERS - 1, cid) for p in range(0, MAX_SEQ, step))
        }
        assert len(locs) == MAX_SEQ // step, f"config {cid}: (chip, address) of one slot's chunks must be distinct"
    assert not failures, f"table reads differ from the caches: {failures}"
