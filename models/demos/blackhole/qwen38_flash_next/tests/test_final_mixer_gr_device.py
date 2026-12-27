# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""final_mixer_gr (the final mixer on the fused GR read, two programs) versus the final mixer's chain (22 programs) on
the same random weights and residual rows: PCC, max error and the per-call cost of both under trace replay."""

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_shards, pcc
from models.demos.blackhole.qwen38_flash_next.ttnn import final_mixer as fm
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    Qwen38MeshContract,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import dram_sharded_weight_memory_config

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)


def _replay_ms(mesh, run, count):
    run()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(count):
        run()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        times.append((time.perf_counter() - start) * 1e3)
    ttnn.release_trace(mesh, trace)
    return statistics.median(times)


def _weights(mesh, dtype, rng):
    """Random final-mixer weights in the decode layouts (as Qwen38TTNNFinalMixerWeights.from_checkpoint uploads them)."""

    tp, flat, rank = fm.TP_SIZE, fm.FLAT_LOCAL_WIDTH, fm.RESIDUAL_RANK
    prepared = {
        "norm_scale": (
            (1.0 + 0.1 * torch.randn(1, fm.RESIDUAL_BRANCHES, 1, fm.HIDDEN_SIZE, generator=rng)) / 4
        ).float(),
        "down": (torch.randn(1, 1, tp * flat, rank, generator=rng) * 0.02).to(torch.bfloat16),
        "up": (torch.randn(1, 1, rank, tp * flat, generator=rng) * 0.05).to(torch.bfloat16),
    }
    out_map = ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3))
    in_map = ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 2))

    def upload(value, _name, dt, mapper, memory_config):
        return ttnn.from_torch(
            value.contiguous(),
            dtype=dt,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=memory_config,
            mesh_mapper=mapper,
        )

    return fm.Qwen38TTNNFinalMixerWeights(
        norm_scale=upload(prepared["norm_scale"], "", ttnn.float32, out_map, ttnn.DRAM_MEMORY_CONFIG),
        down=upload(prepared["down"], "", dtype, in_map, dram_sharded_weight_memory_config(mesh, flat, rank)),
        up=upload(prepared["up"], "", dtype, out_map, dram_sharded_weight_memory_config(mesh, rank, flat)),
        replicated_anchor=ttnn.from_torch(
            torch.zeros(1, 1, 1, 1, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
        ),
        namespace="backbone",
        weight_dtype=dtype,
        **fm._gr_layout(prepared, upload, dtype, in_map, out_map, mesh),
    )


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 8_000_000}], indirect=True)
def test_final_mixer_gr_against_chain(mesh_device):
    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh_device.get_device_ids()))
    rng = torch.Generator().manual_seed(811)
    weights = _weights(mesh_device, ttnn.bfloat8_b, rng)
    assert weights.gr_down_inject is not None, "final_mixer_gr must be on (a default)"
    mixer = fm.Qwen38TTNNFinalMixer(mesh_device, contract, weights)
    if mixer.gr_refusal is not None:
        # the model opens its profile's line descriptor (QB, QB2: qb*_1x4_line_mesh_graph_descriptor.textproto); a ring
        # mesh keeps the chain, as the GR modules' fused reads need the same line
        pytest.skip(
            f"final_mixer_gr refused this mesh (set TT_MESH_GRAPH_DESC_PATH to the line descriptor): "
            f"{mixer.gr_refusal}"
        )
    fused_gr = mixer._gr
    for seed in (1, 2, 3):
        host = (
            torch.randn(1, fm.RESIDUAL_BRANCHES, 1, fm.HIDDEN_SIZE, generator=torch.Generator().manual_seed(seed)) * 2
        )
        residual = ttnn.from_torch(
            host.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
        )
        mixer._gr = None
        chain = torch.cat([s.float().reshape(-1, fm.LOCAL_HIDDEN_SIZE)[0] for s in download_shards(mixer(residual))])
        mixer._gr = fused_gr
        fused = torch.cat([s.float().reshape(-1, fm.LOCAL_HIDDEN_SIZE)[0] for s in download_shards(mixer(residual))])
        p = pcc(fused, chain)
        err = float((fused - chain).abs().max())
        rel = float((fused - chain).norm() / chain.norm())
        print(
            f"RESULT final_mixer_gr seed {seed} PCC {p:.6f} max_abs={err:.4e} rel={rel:.3e} "
            f"bitwise={torch.equal(fused, chain)}"
        )
        assert p > 0.9999 and rel < 1e-2
    mixer._gr = None
    chain_us = (
        (
            _replay_ms(mesh_device, lambda: ttnn.deallocate(mixer(residual)), 50)
            - _replay_ms(mesh_device, lambda: ttnn.deallocate(mixer(residual)), 10)
        )
        / 40
        * 1e3
    )
    mixer._gr = fused_gr
    fused_us = (
        (
            _replay_ms(mesh_device, lambda: ttnn.deallocate(mixer(residual)), 50)
            - _replay_ms(mesh_device, lambda: ttnn.deallocate(mixer(residual)), 10)
        )
        / 40
        * 1e3
    )
    print(f"RESULT final_mixer_gr per_call_us chain={chain_us:.2f} fused={fused_us:.2f}")
