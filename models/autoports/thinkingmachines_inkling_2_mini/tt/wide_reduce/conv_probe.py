# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check fused TP addition, page transitions, history preservation and residual output."""

import argparse

import torch

import ttnn

from ..decoder.weights import put
from ..layer import buffer, kernel, workers
from ..platform_probe import traced_us
from . import WideReduce


def check_decode(mesh, start, valid, base, before, raw, aux, wide):
    """Replay the first up-to-16 tokens through the decoder's convolution kernel."""
    count = min(16, valid)
    pos = torch.full((1, 16), -1, dtype=torch.int32)
    pos[0, :count] = torch.arange(start, start + count)
    x = put(mesh, raw[:32], tile=True)
    y = put(mesh, torch.zeros_like(base[:16]))
    arrays = [put(mesh, base[:16]), y, put(mesh, before), aux["taps"], put(mesh, pos), aux["pages"]]
    coords, cores = workers(72)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    cfg.enable_trisc2_rvv = True
    shared = [count, 1, int(aux["add_base"])]
    desc = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../conv/probe_reader.cpp",
                cores,
                [x],
                ttnn.ReaderConfigDescriptor(),
                [(c, [i, x.buffer_address()]) for i, c in enumerate(coords)],
            ),
            kernel(
                "../conv/probe_writer.cpp",
                cores,
                [arrays[0], *arrays[3:]],
                ttnn.WriterConfigDescriptor(),
                [(c, [i, *shared, *[a.buffer_address() for a in arrays]]) for i, c in enumerate(coords)],
            ),
            kernel("../conv/probe_compute.cpp", cores, [], cfg, [(c, shared) for c in coords]),
        ],
        cbs=[buffer(cores, cb, ttnn.float32, n) for cb, n in ((17, 1), (32, 3), (33, 1))],
        semaphores=[],
    )
    ttnn.generic_op([x, *arrays], desc)
    for d, w in zip(ttnn.get_device_tensors(y), ttnn.get_device_tensors(wide)):
        decoded, grouped = ttnn.to_torch(d)[:count], ttnn.to_torch(w)[:count]
        print("decode max abs", float((decoded - grouped).abs().max()))
        torch.testing.assert_close(grouped, decoded, atol=0, rtol=0)


def check(mesh, reduction, start, valid, add, dynamic=False, *, control=None):
    rows = (valid + 31) // 32 * 32
    rng = torch.Generator().manual_seed(5876 + start)

    def rand(*sizes):
        return torch.randn(*sizes, generator=rng)

    values = rand(4, rows, 2304)
    base = rand(rows, 2304)
    taps = rand(4, 2304)
    table_size = 16 * ((start + valid + 2047) // 2048)
    table = torch.full((1, table_size + (16 if dynamic else 0)), -1, dtype=torch.int32)
    if dynamic:
        table[0, -2:] = torch.tensor([start, valid])
    first = max(start - 3, 0) // 128
    end = (start + valid + 127) // 128
    table[0, first:end] = torch.randperm(end - first, generator=rng).int()
    history = rand((end - first) * 3, 2304)
    before = history.clone()

    def slot(p):
        return int(table[0, p // 128]) * 3 + p % 128 % 3

    raw = (values[0] + values[1]) + (values[2] + values[3])

    def reference():
        prefix = torch.zeros(3, 2304)
        for d in range(1, min(start, 3) + 1):
            prefix[-d] = history[slot(start - d)]
        seq = torch.cat((prefix, raw))
        expected = raw * taps[0]
        for lag in range(1, 4):
            # Emulate one FP32 fused multiply-add by widening before the multiply.
            expected = (expected.double() + taps[lag].double() * seq[3 - lag : 3 - lag + rows].double()).float()
        expected = (expected + raw) * 0.44721359549995794
        if add:
            expected += base
        expected[valid:] = 0
        for i in range(valid):
            history[slot(start + i)] = raw[i]

        return expected

    expected = reference()
    x = put(mesh, list(values), tile=True)
    out = put(mesh, torch.full_like(base, float("nan")))
    cache = put(mesh, before)
    coefficients = taps.view(4, 72, 32).transpose(0, 1).reshape(72, 128)
    aux = dict(
        base=put(mesh, base),
        history=cache,
        taps=put(mesh, coefficients),
        pages=put(mesh, table),
        start=0 if dynamic else start,
        valid_rows=None if dynamic else valid,
        dynamic=dynamic,
        add_base=add,
    )

    def baseline():
        if control is None:
            return None
        exact = put(mesh, torch.full_like(base, float("nan")))
        params = dict(aux, history=put(mesh, before))
        control.run(x, exact, **params)
        return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(exact)]

    original = baseline()

    def verify():
        for r, (y, ring) in enumerate(zip(ttnn.get_device_tensors(out), ttnn.get_device_tensors(cache))):
            actual = ttnn.to_torch(y)
            after = ttnn.to_torch(ring)
            if original is not None:
                torch.testing.assert_close(actual, original[r], rtol=0, atol=0)
            if not torch.equal(after, history):
                print("ring", table[0, first:end].tolist(), "unchanged", (after == before).all(1).tolist())
                pool = torch.cat([raw, before])
                indices = (after[:, None, :8] == pool[None, :, :8]).all(2)
                print("raw indices", indices.nonzero().tolist())
                print("raw expected", (history[:, None, :8] == pool[None, :, :8]).all(2).nonzero().tolist())
                print("samples", after[:6, :4], history[:6, :4])
                print("output max by block", (actual - expected).abs().reshape(-1, 32 * 2304).amax(1))
                for tensor in (x, aux["pages"], aux["base"]):
                    v = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)])
                    ref = values if tensor is x else (table if tensor is aux["pages"] else base).expand_as(v)
                    print("upload", v.shape, (v - ref).abs().max().item())
            torch.testing.assert_close(after, history, rtol=0, atol=0)
            assert torch.count_nonzero(actual[valid:]) == 0
            print(
                "rank",
                r,
                "max abs",
                float((actual - expected).abs().max()),
                "different",
                int((actual != expected).sum()),
            )
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    print("conv", start, valid, rows, add, "dynamic", dynamic, flush=True)
    reduction.run(x, out, **aux)
    verify()
    check_decode(mesh, start, valid, base, before, raw, aux, out)
    # Timing replays at exact page boundaries do not clobber prefix slots.
    if start % 128 == 0:
        program = reduction.program(x, out, **aux)
        tensors = [x, aux["base"], cache, aux["taps"], aux["pages"], out]
        print("us", traced_us(mesh, lambda: ttnn.generic_op(tensors, program), repeats=16))
        verify()
        if dynamic and start == 0:
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                ttnn.generic_op(tensors, program)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            try:
                start, valid = 5, rows - 9
                table[0, -2:] = torch.tensor([start, valid])
                before = history.clone()
                expected = reference()
                host = ttnn.from_torch(
                    table, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
                )
                ttnn.copy_host_to_device_tensor(host, aux["pages"])
                original = baseline()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                print("changed metadata", start, valid)
                verify()
                check_decode(mesh, start, valid, base, before, raw, aux, out)
            finally:
                ttnn.release_trace(mesh, trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coalesce", action="store_true")
    p.add_argument("--vector", action="store_true")
    p.add_argument("--groups", type=int, nargs="+", default=[0])
    opts = p.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        for group in opts.groups:
            print("group", group, flush=True)
            reduction = WideReduce(mesh, group=group, coalesce=opts.coalesce, vector=opts.vector)
            control = WideReduce(mesh, group=group, coalesce=opts.coalesce) if opts.vector else None
            for args in (
                (0, 128, True, True),
                (2047, 579, True, True),
                (32768, 2048, True, True),
                (0, 128, False),
                (1, 1, True),
                (2, 31, False),
                (125, 7, True),
                (2047, 579, True),
                (2048, 128, True),
                (32767, 2048, False),
                (32768, 512, True),
                (32768, 1024, True),
                (32768, 2048, True),
            ):
                check(mesh, reduction, *args, control=control)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
