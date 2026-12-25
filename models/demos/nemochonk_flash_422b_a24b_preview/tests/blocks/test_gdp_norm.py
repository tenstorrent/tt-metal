# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Keep the KDA gate and check the GDP order, row selection and per-head weights."""
from time import perf_counter

import torch

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.norm import compute_config


@stage_mesh(trace_region_size=16 << 20)
def test_gdp_norm(mesh_device, device_params, expect_error):
    mesh = mesh_device
    g = torch.Generator().manual_seed(137)
    h, n, v = 3, 2560, 64

    def random(*shape):
        return torch.randn(*shape, generator=g)

    def send(x):
        return ttnn.from_torch(x, device=mesh, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    for step, silu, dt in [
        (3, True, torch.bfloat16),
        (3, True, torch.float32),
        (4, True, torch.bfloat16),
        (4, True, torch.float32),
        (1, False, torch.float32),
        (1, True, torch.float32),
    ]:
        first = step > 1
        pick = 2 if first else 0
        x = random(h, step * n, v).to(dt)
        a = random(1, n, 2112 + h * v).bfloat16()
        w = random(h, 1, v).bfloat16() if first else random(v).bfloat16()
        gate = a[0, :, 2112:].reshape(n, h, v).transpose(0, 1).float()
        act = torch.nn.functional.silu(gate) if silu else torch.sigmoid(gate)
        selected = x[:, pick::step].float()
        norm_input = selected * act if first else selected
        y = torch.nn.functional.rms_norm(norm_input, (v,), eps=1e-5) * w.float()
        expect = (y if first else y * act).transpose(0, 1).reshape(1, n, h * v)
        args = [send(z) for z in (x, a, w)]

        def run(**extra):
            return ttnn.experimental.kda.sigmoid_gated_rms_norm(
                *args,
                num_heads=h,
                gate_column_offset=2112,
                silu_gate=silu,
                output_dtype=ttnn.bfloat16,
                compute_kernel_config=compute_config(mesh),
                **extra,
            )

        kwargs = dict(input_row_stride=step, input_row_offset=pick, gate_before_norm=True) if first else {}
        z = run(**kwargs)
        got = ttnn.to_torch(ttnn.get_device_tensors(z)[0]).float()
        err = (got - expect).norm() / expect.norm()
        print("Flash gate", first, silu, "error", float(err))
        assert err < 0.01
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        y = run(**kwargs)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        try:
            ttnn.synchronize_device(mesh)
            t = perf_counter()
            for _ in range(25):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            print("Flash gate us", 1e6 * (perf_counter() - t) / 25)
            for chip in ttnn.get_device_tensors(y):
                torch.testing.assert_close(ttnn.to_torch(chip).float(), got, rtol=0, atol=0)
        finally:
            ttnn.release_trace(mesh, tid)
        if first:
            for stride, offset in ((0, 0), (step, step), (7, 0)):
                with expect_error(RuntimeError, "stride must divide"):
                    run(input_row_stride=stride, input_row_offset=offset)
