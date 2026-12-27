# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The out-projection + reduce-scatter P3 phases (ttnn/fused/p3_outrs: kind 3 outproj + sum) in their harness with P3's
release / round protocol, against the reference (each device's gated row x its BF8 out-projection, the four partials
summed in rank order), over several layers per call and back-to-back calls (the round parity and the global started
count carry across launches), at the default kernel-config ring and the ring +48 KB; then the harness timing."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    download_shards,
    pcc,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import p3_outrs as po
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import started as fused_started

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

PCC_MIN = 0.9999
ITERATIONS, CALLS, TIMED = 3, 2, 16
_ROUTER = ttnn.FabricRouterConfig()
_ROUTER.max_packet_payload_size_bytes = 8192  # the round is one 5120 B packet per device (default payload 4352 B)
_PARAMS = {**DEVICE_PARAMS, "trace_region_size": 4_000_000, "fabric_router_config": _ROUTER}
_RING = {**_PARAMS, "worker_l1_size": 1_460_288 - 49_152}


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS, _RING], indirect=True, ids=["ring_default", "ring_plus48k"])
def test_p3_outrs_phases_against_reference(mesh_device, device_params):
    rng = torch.Generator().manual_seed(1717)
    devices = po.DEVICES
    w_host = 0.02 * torch.randn(devices, po.VALUE_WIDTH, po.HIDDEN, generator=rng)
    weight, w_q = po.upload_weight(mesh_device, w_host)
    harness = po.Harness(mesh_device)
    print(
        f"RESULT p3_outrs placement xchg {harness.pl.xchg} sums {harness.pl.sums} workers "
        f"{sorted(harness.pl.workers.items(), key=lambda kv: kv[1])}",
        flush=True,
    )
    t = dict(
        weight=weight,
        block_out=upload(
            mesh_device,
            torch.zeros(devices, 1, 32, po.LOCAL_HIDDEN),
            ttnn.bfloat16,
            shard_dim=0,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        ),
        stamps=ttnn.from_torch(
            torch.zeros(1, 1, harness.pl.gx * harness.pl.gy, 8, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        ),
        timeline=ttnn.from_torch(
            torch.zeros(1, 1, 1, 256, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        ),
    )
    for call in range(CALLS):
        # each call: a fresh gated row per device (rows 1-31 random: the phases read row 0 only)
        gated_host = torch.randn(devices, 1, 32, po.VALUE_WIDTH, generator=rng).bfloat16()
        t["gated"] = upload(mesh_device, gated_host, ttnn.bfloat16, shard_dim=0, memory_config=ttnn.L1_MEMORY_CONFIG)
        harness.run(t, ITERATIONS)
        ttnn.synchronize_device(mesh_device)
        ref = po.reference(gated_host[:, 0, 0, :], w_q)
        got = [s.float()[0, 0] for s in download_shards(t["block_out"])]
        for d in range(devices):
            v = pcc(got[d][0], ref[d])
            rest_zero = bool(torch.all(got[d][1:] == 0))
            print(
                f"RESULT p3_outrs call {call} device {d} block_out PCC {v:.6f} max_abs="
                f"{float((got[d][0] - ref[d]).abs().max()):.3e} rows1_31_zero={rest_zero}",
                flush=True,
            )
            assert v >= PCC_MIN, f"call {call} device {d}: PCC {v:.6f}"
            assert rest_zero, f"call {call} device {d}: block_out rows 1-31 not zero"
        ttnn.deallocate(t["gated"])
    # timing: TIMED layers in one call, the exchange core's per-phase marks (µs at AICLK 1350 MHz), medians over the
    # layers after the first, per device
    t["gated"] = upload(
        mesh_device,
        torch.randn(devices, 1, 32, po.VALUE_WIDTH, generator=rng).bfloat16(),
        ttnn.bfloat16,
        shard_dim=0,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    harness.run(t, TIMED)
    ttnn.synchronize_device(mesh_device)
    ring = "plus48k" if device_params.get("worker_l1_size") else "default"
    for d, row in enumerate(download_shards(t["timeline"])):
        us = po.phase_us(row.reshape(-1).tolist(), TIMED)
        med = {k: sorted(v[1:])[len(v[1:]) // 2] for k, v in us.items()}
        print(
            f"RESULT p3_outrs timing ring={ring} device {d} "
            + " ".join(f"{k}={v:.2f}" for k, v in med.items())
            + f" layer={sum(med.values()):.2f} us (median of {TIMED - 1})",
            flush=True,
        )
    print(f"RESULT p3_outrs spec cbs {po.spec()['cbs']} defines {po.DEFINES}")
    fused_started._GLOBALS.clear()
