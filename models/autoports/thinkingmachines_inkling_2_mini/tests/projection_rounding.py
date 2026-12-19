# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exact raw half-pair encodings on all workers, with signed even and odd ties."""

import torch

from ..tt.attention.rounding import WORKERS, decode, samples


def reference(x, high, low, pad):
    def encode(y, shift, precision):
        scaled = y * (2.0**shift)
        m, e = torch.frexp(scaled)
        mag = torch.ldexp(torch.round(m * 2**precision) / (2**precision), e)
        flushed = torch.copysign(torch.zeros_like(scaled), scaled)
        value = torch.where(scaled.abs() < 2**-14, flushed, mag).half()
        assert value.isfinite().all()
        return value

    a = encode(x, high, 11 - pad)
    b = encode(x - a.float() / 2**high, low, 11)
    return torch.stack((a.view(torch.int16), b.view(torch.int16)), -1)


def inputs():
    x = samples()
    # At successive binades, stress every tie for both leading precisions
    # and the normal-range cutoffs for all scale factors.
    vals = []
    for shift in (6, 11, 13, 16, 18):
        bits = (127 - 14 - shift) << 23
        vals.extend((bits - 1, bits, bits + 1))
    for frac in (6, 10):
        step = 1 << (23 - frac)
        for i in range(1 << frac):
            bits = (127 << 23) + step * i + step // 2
            vals.extend((bits - 1, bits, bits + 1))
    ties = torch.tensor(vals, dtype=torch.int32).view(torch.float32)
    x.flatten()[: 2 * len(ties)] = torch.cat((ties, -ties))
    return x


def run(mesh):
    import ttnn

    from ..tt.layer import buffer, kernel, workers

    coords, cores = workers(WORKERS)
    x = inputs()
    source = ttnn.from_torch(
        x, dtype=ttnn.float32, device=mesh, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    cfg.enable_trisc2_rvv = True
    for high, low, pad in ((6, 16, 0), (6, 13, 4), (11, 18, 4)):
        expected = reference(x, high, low, pad)
        spec = ttnn.ProgramDescriptor(
            kernels=[
                kernel(
                    "vector_io.cpp",
                    cores,
                    [source],
                    ttnn.WriterConfigDescriptor(),
                    [(c, [source.buffer_address(), output.buffer_address(), i]) for i, c in enumerate(coords)],
                ),
                kernel(
                    "../attention/rounding.cpp",
                    cores,
                    [],
                    cfg,
                    defines=[
                        ("INK_CHECK_PROJECTION", "1"),
                        ("INK_CHECK_HIGH", str(high)),
                        ("INK_CHECK_LOW", str(low)),
                        ("INK_CHECK_PAD", str(pad)),
                        ("INKLING_LOW_WO", "1"),
                        ("INKLING_FP16_KV", "1"),
                    ],
                ),
            ],
            cbs=[buffer(cores, i, ttnn.float32, 1) for i in (0, 16)],
            semaphores=[],
        )
        ttnn.generic_op([source, output], spec)
        for rank, tensor in enumerate(ttnn.get_device_tensors(output)):
            actual = decode(ttnn.to_torch(tensor).view(torch.int32))
            print(
                "projection words",
                high,
                low,
                pad,
                rank,
                "mismatch",
                (actual != expected).reshape(-1, 2).sum(0).tolist(),
                flush=True,
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    import ttnn

    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1328 * 1024)
    try:
        run(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
