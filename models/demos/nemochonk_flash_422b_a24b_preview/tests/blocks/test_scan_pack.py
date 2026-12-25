# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check SP row packing and the seven preparation terms before running the recurrence."""

from time import perf_counter

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.kda.config import KDA_PREP_OUTPUT_BF16_MASK
from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import device_scalar
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.gdp import STEPS, scan_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.tt.scan_pack import ScanPacker


def _inputs(mesh, t, *, live=None):
    seed = torch.Generator().manual_seed(2945)

    def rand(*shape):
        return torch.randn(t, 12, *shape, generator=seed).bfloat16()

    q, k, v, decay, beta = rand(128), rand(3, 128), rand(3, 64), rand(), rand(3)

    if live is not None:
        decay = -decay.abs() * 0.125
        for x in (k, v, decay, beta):
            x[live:] = torch.nan

    def send(x, memory):
        return ttnn.from_torch(
            x.reshape(1, t, -1).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=memory,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def by_owner(x):
        return x.reshape(t, 4, 3, 3, -1).transpose(2, 3)

    inputs = [
        send(q, ttnn.L1_MEMORY_CONFIG),
        send(by_owner(k), ttnn.L1_MEMORY_CONFIG),
        send(by_owner(v), ttnn.L1_MEMORY_CONFIG),
        send(torch.nn.functional.pad(decay, (0, 20)), ttnn.DRAM_MEMORY_CONFIG),
        send(torch.nn.functional.pad(beta.transpose(1, 2), (0, 20)), ttnn.L1_MEMORY_CONFIG),
    ]
    return inputs, (q, k, v, decay, beta)


@stage_mesh(trace_region_size=12 << 20)
def test_scan_pack(mesh_device, device_params):
    mesh, t = mesh_device, 640
    inputs, (q, k, v, decay, beta) = _inputs(mesh, t)
    pack = ScanPacker(mesh, t)

    def check(result, n):
        want = scan_inputs(q, k, v, decay, beta)
        want["beta"] = torch.nn.functional.pad(want["beta"], (0, 20))
        want["v"] = torch.nn.functional.pad(want["v"].reshape(1, STEPS * t, 12, 64), (0, 64)).flatten(2)
        for name, target in want.items():
            target[:, n * STEPS :].zero_()
            actual = ttnn.to_torch(ttnn.get_device_tensors(result[name])[0])
            torch.testing.assert_close(actual, target, rtol=0, atol=0)

    # Reuse the buffers after a full packet. Check the second RISC's
    # half-tile boundary and the first untouched tile after a short prefix.
    for n in (640, 1, 15, 16, 17, 31, 32, 33, 320, 639, 640):
        check(pack(*inputs, n), n)
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    result = pack(*inputs, t)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    try:
        start = perf_counter()
        for i in range(20):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        print(f"Flash scan pack {(perf_counter()-start)*1e6/20:.2f} us")
        check(result, t)
    finally:
        ttnn.release_trace(mesh, tid)


@stage_mesh(trace_region_size=12 << 20)
def test_compact_gdp_terms(mesh_device, device_params):
    """Match all seven K3.1 terms on rank zero, including the last partial chunk."""
    mesh, t = mesh_device, 640
    pack = ScanPacker(mesh, t)
    prepare = ttnn.experimental.kda.prepare_chunk_recurrence
    config = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    for live in (640, 1, 11, 22, 31, 32, 33, 638, 639):
        inputs, _ = _inputs(mesh, t, live=live)
        # Pack every row, including NaNs. Only the device bounds mask the partial tile.
        packed = pack(*inputs, t)
        options = dict(
            num_heads=12,
            output_bf16_mask=KDA_PREP_OUTPUT_BF16_MASK,
            compute_kernel_config=config,
            actual_start=device_scalar(mesh, 0),
            actual_end=device_scalar(mesh, STEPS * live),
        )
        baseline = prepare(*(packed[n] for n in ("q", "k", "v", "gate", "beta")), **options)
        inputs[3] = ttnn.to_memory_config(inputs[3], ttnn.L1_MEMORY_CONFIG)
        direct = prepare(*inputs, compact_gdp=True, **options)
        chunks = (STEPS * live + 31) // 32
        for actual, expected in zip(direct, baseline, strict=True):
            assert actual.dtype == expected.dtype and actual.shape == expected.shape

            def active(y):
                return ttnn.to_torch(ttnn.get_device_tensors(y)[0])[:, :chunks]

            torch.testing.assert_close(active(actual), active(expected), atol=0, rtol=0)
