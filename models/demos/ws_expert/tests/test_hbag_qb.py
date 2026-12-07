# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""high_bw_all_gather on the QuietBox (4 x p300c, a 1 x 4 FABRIC_1D_RING: TT_MESH_GRAPH_DESC_PATH a 1 x 4 RING
descriptor, 2 links a pair) over the fabric router's max packet payload, from the fabric default (4 bfp8 tiles,
4352 B) to the Blackhole maximum (14 tiles, 15232 B). The op sizes its packets to the router's payload
(get_tt_fabric_max_payload_size_bytes), so the sweep is the op's packet size too.

Timing: wall clock over HBAG_ITERS back-to-back launches (one synchronize at the end; the realtime device profiler
returns no records in this build), median of HBAG_SAMPLES such batches after a warm-up batch: host dispatch overhead
is included, so the rates are slight underestimates. A ring all-gather moves 3 shards into every chip
over 4 link directions (2 links x 2 directions): a link direction carries 0.75 shards, so link-direction rate =
receive rate / 4 (shard bytes x 3 / time / 4). No output check (timing only; the op's own tests check it).

Environment: HBAG_ROWS (rows a chip, default 65536), HBAG_SAMPLES (default 5), HBAG_ITERS (default 20), HBAG_LINKS
(links a ring edge, default 2), HBAG_FABRIC (a ttnn.FabricConfig name, default FABRIC_1D_RING), HBAG_MESH (1x4, default, or 4x1: the mesh opened as
4 x 1 and gathered on axis 0, with a 4 x 1 RING descriptor), HBAG_CHECK=1 (every chip's output against the shards, bit
for bit)."""

import os
import statistics
import time

import pytest
import torch

import ttnn

TILE = 1088  # bfp8 tile bytes: the fabric's payload unit
PAYLOADS = [TILE * n for n in range(4, 15)]  # 4352 (the default) .. 15232 (Blackhole's max)
ROWS = int(os.environ.get("HBAG_ROWS", "65536"))
SAMPLES = int(os.environ.get("HBAG_SAMPLES", "5"))
ITERS = int(os.environ.get("HBAG_ITERS", "20"))
LINKS = int(os.environ.get("HBAG_LINKS", "2"))
MESH = (4, 1) if os.environ.get("HBAG_MESH", "1x4") == "4x1" else (1, 4)  # (4x1: gather on axis 0)
AXIS = 0 if MESH == (4, 1) else 1
# (dtype, width, layout, page bytes): bfp8 tiles fill any payload of whole tiles exactly; bf16 rows (1152 B) and bf16
# tiles (2048 B) leave part of it empty (floor(payload / page) pages a packet)
FORMATS = {
    "bfp8_tiles": (ttnn.bfloat8_b, 576, ttnn.TILE_LAYOUT, 1088),
    "bf16_rows": (ttnn.bfloat16, 576, ttnn.ROW_MAJOR_LAYOUT, 1152),
    "bf16_tiles": (ttnn.bfloat16, 576, ttnn.TILE_LAYOUT, 2048),
}


def _params(payload, fabric=None):
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = payload
    return {
        "fabric_config": fabric or getattr(ttnn.FabricConfig, os.environ.get("HBAG_FABRIC", "FABRIC_1D_RING")),
        "fabric_router_config": cfg,
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
        "l1_small_size": 2048,
    }


def hbag_perf(mesh, fmt, rows, axis=AXIS, links=LINKS):
    """(median ns, receive GB/s a chip, link-direction GB/s, samples ms) of one all-gather on the mesh's `axis` (None:
    one ring over every chip, the fabric's snake)."""
    dtype, width, layout, page = FORMATS[fmt]
    n = mesh.get_num_devices() if axis is None else mesh.shape[axis]
    if axis is None:
        shard = ttnn.ShardTensorToMesh(mesh, dim=2)
    else:
        shard = ttnn.ShardTensor2dMesh(mesh, dims=(2, None) if axis == 0 else (None, 2), mesh_shape=tuple(mesh.shape))
    x = ttnn.from_torch(
        torch.rand(1, 1, rows * n, width, dtype=torch.bfloat16),
        dtype=dtype,
        layout=layout,
        device=mesh,
        mesh_mapper=shard,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = ttnn.from_torch(
        torch.zeros(1, 1, rows * n, width, dtype=torch.bfloat16),
        dtype=dtype,
        layout=layout,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    assert ttnn.get_device_tensors(x)[0].buffer_aligned_page_size() == page
    run = lambda: ttnn.experimental.high_bw_all_gather(x, dim=2, output_tensor=out, cluster_axis=axis, num_links=links)

    def batch():
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(ITERS):
            run()
        ttnn.synchronize_device(mesh)
        return (time.perf_counter() - t0) * 1e9 / ITERS

    batch()
    ns = [batch() for _ in range(SAMPLES)]
    if os.environ.get("HBAG_CHECK") == "1":  # every chip's output is the concatenation of the shards, bit for bit
        want = torch.cat([ttnn.to_torch(t) for t in ttnn.get_device_tensors(x)], dim=2)
        if axis == 1:
            want = torch.cat([ttnn.to_torch(t) for t in ttnn.get_device_tensors(x)[:n]], dim=2)
        for c, t in enumerate(ttnn.get_device_tensors(out)):
            got = ttnn.to_torch(t)
            assert torch.equal(got, want), f"chip {c}: output differs from the gathered shards"
        print(f"HBAG_QB check: every chip's output equals the gathered shards ({fmt})")
    med = statistics.median(ns)
    pages = rows * (width // 32) // 32 if layout == ttnn.TILE_LAYOUT else rows
    recv = pages * page * (n - 1) / med
    return med, recv, recv / (2 * links), [round(v / 1e6, 3) for v in ns]


@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
@pytest.mark.parametrize(
    "device_params", [_params(p) for p in PAYLOADS], ids=[f"p{p}" for p in PAYLOADS], indirect=True
)
@pytest.mark.parametrize("fmt", list(FORMATS))
def test_hbag_qb_payload(mesh_device, fmt):
    payload = ttnn.get_tt_fabric_max_payload_size_bytes()
    page = FORMATS[fmt][3]
    print(f"HBAG_QB fabric {ttnn.get_fabric_config()}")
    per_pkt = max(1, payload // page) * page
    med, recv, link, samples = hbag_perf(mesh_device, fmt, ROWS)
    print(
        f"HBAG_QB payload {payload} {fmt} (page {page}: {per_pkt} B a packet, {100 * per_pkt / payload:.0f}% of the "
        f"payload) rows {ROWS}: {med / 1e6:.3f} ms, receive {recv:.1f} GB/s a chip = {link:.2f} GB/s a link "
        f"direction ({100 * link / 50:.1f}% of 400G) samples {samples}"
    )
