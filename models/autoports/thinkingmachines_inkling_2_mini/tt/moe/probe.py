# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate routing, weight streaming and the local MoE partial on each TP rank."""

import argparse
import itertools
import os
from pathlib import Path

import torch

from ...reference.weights import Checkpoint
from ..roofline import VISITS
from .program import FP32_COPIES, buffers, pack, semaphores


def validate_grid(mesh, root, *, extended=False):
    """Validate the coordinates consumed by the DM kernels on every rank before issuing a multicast."""
    import ttnn

    from ..layer import buffer, kernel, workers

    if extended:
        from .prefill.grid import extended_grid

        coords, cores, routes = extended_grid(mesh)
        print("Wide grid rectangle count", routes[108], flush=True)
    else:
        coords, cores = workers(72)
    physical = [mesh.worker_core_from_logical_core(c) for c in coords]

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([len(coords), 32, 32]), ttnn.uint32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    path = root / "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gr_read/kernels/noc_probe.cpp"
    probe = kernel(
        path,
        cores,
        [out],
        ttnn.WriterConfigDescriptor(),
        [(c, [out.buffer_address(), i]) for i, c in enumerate(coords)],
    )
    desc = ttnn.ProgramDescriptor(kernels=[probe], cbs=[buffer(cores, 0, ttnn.uint32, 1)], semaphores=[])
    ttnn.generic_op([out, out], desc)
    dm = torch.stack([ttnn.to_torch(t).long()[:, 0, :4] for t in ttnn.get_device_tensors(out)])
    print("NoC0/1 X", dm[0, :9, 0].tolist(), "Y", dm[0, ::9, 1].tolist())
    assert torch.equal(dm, dm[0].expand_as(dm))
    origin = dm[0, 0]
    assert torch.equal(dm[:, :, :2], dm[:, :, 2:])
    assert torch.equal(dm[0, :, :2], torch.tensor([(c.x, c.y) for c in physical]))
    if extended:
        print("Additional NoC0/1 XY", dm[0, 72:, :2].tolist(), flush=True)
        assert [x | (y << 8) for x, y in dm[0, :, :2].tolist()] == routes[:108]
    for i, observed in enumerate(dm[0, :72]):
        # Verify the full extent of each multicast rectangle, including the gap between them.
        left = origin[0] + (2 if i % 9 >= 7 else 0)
        assert tuple(observed[:2]) == (left + i % 9, origin[1] + i // 9)


def program(
    tensors,
    rows,
    writer_rows=0,
    early=False,
    *,
    precision=None,
    diagnostic=(),
    planes=1,
    fine_a=False,
    route_sum=False,
    expert_sum=0,
    mask_low=False,
    capture=False,
):
    import ttnn

    from ..fabric import fp32_compute_config
    from ..layer import buffer, kernel, workers

    x, *weights, out = tensors
    coords, cores = workers(72)
    assert 1 <= rows <= 32
    copies = (*FP32_COPIES, 42) if "GROUP" in diagnostic else FP32_COPIES
    if {"FOLD_ONE", "ONE_SEND", "ONE_SPLIT"}.intersection(diagnostic):
        need = {"FOLD", "FOLD_PAIR", "FOLD_ACT", "FOLD_ONE", "SINGLE"}
        blocked = {"PUSH", "ROWSEND", "FORWARD", "RELAY", "ROWCAST", "COLUMNSEND", "FOLD_LINE", "FOLD_FAN"}
        if (
            not (early and rows == 1 and need.issubset(diagnostic))
            or blocked.intersection(diagnostic)
            or {"ONE_SPLIT", "ONE_SEND"}.issubset(diagnostic)
        ):
            raise ValueError("Nine-row exchange requires an early one-token activation with direct writes or reads")
    if {"FOLD_KEEP", "FOLD_MATES"}.intersection(diagnostic):
        need = {"FOLD", "FOLD_PAIR", "FOLD_ACT", "ROWSEND", "SINGLE", "BLOCK", "GROUP"}
        incompatible = {
            "FOLD_BOTH",
            "FOLD_BURST",
            "W2",
            "PUSH",
            "FORWARD",
            "RELAY",
            "ROWCAST",
            "COLUMNSEND",
            "TWIN",
            "TANDEM",
        }
        if not early or not need.issubset(diagnostic) or incompatible.intersection(diagnostic):
            raise ValueError("Repeated weights require early grouped row sends and ordinary W2 stripes")
    if "FOLD_JOIN" in diagnostic and (not {"FOLD", "FOLD_PAIR"}.issubset(diagnostic) or "PUSH" in diagnostic):
        raise ValueError("Dual output slots require complete folded waves")
    if "FOLD_OVERLAP" in diagnostic and "FOLD_JOIN" not in diagnostic:
        raise ValueError("Alternating ring capture needs dual down slots")
    if "FOLD_BLEND" in diagnostic and "FOLD_BOTH" not in diagnostic:
        raise ValueError("Blended rows need shared gate and up streams")
    if "FOLD_BOTH" in diagnostic and (
        not early
        or not {"FOLD", "FOLD_PAIR"}.issubset(diagnostic)
        or {"FOLD_BURST", "FOLD_PUSH"}.intersection(diagnostic)
    ):
        raise ValueError("Shared pairs require early folded reads without compact push or long bursts")
    if {"FOLD_SLOT", "FOLD_FAN"}.intersection(diagnostic) and "FOLD_LINE" not in diagnostic:
        raise ValueError("Full compact stripes and direct publication both need face lines")
    if "FOLD_FAN" in diagnostic and (not early or {"PUSH", "ROWSEND"}.intersection(diagnostic)):
        raise ValueError("Direct publication requires early dedicated compact transfers")
    if "FOLD_LINE" in diagnostic:
        unsafe = {"FOLD_ACT", "RELAY", "ROWCAST", "PACKET", "FORWARD", "COLUMNSEND"}
        if (
            not {"FOLD", "FOLD_PAIR"}.issubset(diagnostic)
            or unsafe.intersection(diagnostic)
            or {"FOLD_PUSH", "ROWSEND"}.issubset(diagnostic)
            or not 1 <= rows <= 16
        ):
            raise ValueError("Compact faces need one to three ordinary folded rows with direct or row unicast")
    if "FOLD_SHORT" in diagnostic and not ({"FOLD", "SINGLE", "SITU"}.issubset(diagnostic) and early):
        raise ValueError("The short gate needs early folded SiTU")
    if "FOLD_GLU" in diagnostic and "FOLD_SHORT" not in diagnostic:
        raise ValueError("The combined gate needs short SiTU")
    if "FOLD_PUSH" in diagnostic and (
        not {"FOLD", "PUSH", "FOLD_PAIR"}.issubset(diagnostic) or "FOLD_ACT" in diagnostic or not early or rows != 1
    ):
        raise ValueError("Folded push requires compact early B1 pairs")
    if "FOLD" in diagnostic:
        if (
            capture
            or mask_low
            or fine_a
            or expert_sum
            or ("PUSH" in diagnostic and "FOLD_PUSH" not in diagnostic)
            or {"CACHE", "AHEAD", "W13", "WEIGHT_MASK"}.intersection(diagnostic)
            or planes != 8
            or not writer_rows
        ):
            raise ValueError("Folded rows need sorted, trimmed XA and ordinary high masks")
        copies = (*copies, 62)
    compute = fp32_compute_config(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        unpack_to_dest_fp32=copies,
        math_approx_mode=False,
    )
    factor = []
    if precision is not None:
        assert rows <= 16
        factor = [weights.pop().buffer_address()]
    addresses = [w.buffer_address() for w in weights]
    flags = [("INK_MOE_WRITER_ROWS", str(writer_rows))] if writer_rows else []
    if tuple(weights[0].shape) == (32, 2304, 32):
        flags.append(("INK_ROUTE_PLANES", "8"))
    if writer_rows:
        flags.append(("INK_MOE_TRIM", "1"))
    if precision is not None:
        flags.append(("INK_MOE_OUTER", "1"))
        flags.extend(("INK_MOE_LOW_" + term, "1") for term in precision)
    if early and writer_rows:
        flags.append(("INK_MOE_EARLY", "1"))
    flags.extend(("INK_MOE_" + name, "1") for name in diagnostic)
    if {"CACHE_PAIR", "CACHE_LINE"}.intersection(diagnostic):
        blocked = {"FOLD", "FOLD_PAIR", "WEIGHT_MASK", "ROWCAST", "ROWSEND", "RELAY", "FORWARD", "W13", "PACKET"}
        if (
            rows != 1
            or not early
            or not writer_rows
            or planes != 8
            or fine_a
            or mask_low
            or expert_sum
            or blocked.intersection(diagnostic)
            or not {"SINGLE", "CACHE", "AHEAD"}.issubset(diagnostic)
        ):
            raise ValueError("The compact ordered probe requires one token with cached high masks")
        if "CACHE_PAIR" in diagnostic:
            flags.append(("INK_MOE_FOLD_PAIR", "1"))
        if "CACHE_LINE" in diagnostic:
            flags.append(("INK_MOE_LINE_ROWS", "1"))
    pair = "ORDER_PAIR" in diagnostic
    if pair:
        need = {"CACHE", "AHEAD", "WEIGHT_MASK", "WIDE_LOAD"}
        incompatible = {"FOLD", "MASK_BATCH", "W13", "FOLD_PAIR", "PUSH", "TWIN", "TANDEM"}
        if (
            not early
            or not writer_rows
            or mask_low
            or planes != 8
            or expert_sum
            or fine_a
            or not need.issubset(diagnostic)
            or incompatible.intersection(diagnostic)
            or not {"FIRST_LOW", "DIRECT_LOW"}.intersection(diagnostic)
        ):
            raise ValueError("Ordered pairs require early wide-load weight masks with first or direct low terms")
        flags.append(("INK_MOE_FOLD_PAIR", "1"))
    if "FOLD_LINE" in diagnostic:
        flags.append(("INK_MOE_LINE_ROWS", str(min(rows, 3))))
    extra = [addresses[2]] if writer_rows else []
    scratch = [buffer(cores, 51, ttnn.bfloat16, 16)] if writer_rows else []
    if "FOLD_BURST" in diagnostic:
        if not {"FOLD", "FOLD_PAIR"}.issubset(diagnostic):
            raise ValueError("Each folded weight burst needs a paired gate and up projection")
        scratch.append(
            ttnn.CBDescriptor(
                total_size=32 * 2048,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048) for i in (56, 57)
                ],
            )
        )
    if "FOLD" in diagnostic:
        scratch.append(buffer(cores, 62, ttnn.float32, 2))
    if capture:
        if (
            planes != 8
            or rows != 1
            or "PUSH" in diagnostic
            or tuple(out.shape) != (1440 if expert_sum in (1, 2) else 432, 32, 32)
        ):
            raise ValueError(
                "Projection snapshots need B1, eight planes, sorted workers and 6 or 20 output tiles per core"
            )
        flags.append(("INK_MOE_CAPTURE", "1"))
        scratch.extend((buffer(cores, 61, ttnn.float32, 4), buffer(cores, 62, ttnn.float32, 14)))
    if route_sum:
        if tuple(weights[0].shape) != (32, 2304, 32):
            raise ValueError("Router sums require eight route planes")
        flags.append(("INK_ROUTE_SUM", "1"))
    if mask_low:
        if planes != 8:
            raise ValueError("Masking low terms requires eight projection planes")
        flags.append(("INK_MOE_MASK_LOW", "1"))
    if expert_sum:
        if planes != 8 or expert_sum not in (1, 2, 3):
            raise ValueError("Expert sums require eight projection planes and mode 1, 2 or 3")
        flags.append(("INK_MOE_SUM", str(expert_sum)))
    if fine_a:
        if planes != 8:
            raise ValueError("Packed activation tails require eight planes")
        flags.append(("INK_MOE_FINE_A", "1"))
    if planes != 1:
        if planes != 8 or precision != "XA" or {"TWIN", "TANDEM"}.intersection(diagnostic):
            raise ValueError("Expert planes require XA and unsplit gate/up readers")
        compute.enable_trisc2_rvv = True
        flags.append(("INK_MOE_PLANES", "8"))
        scratch.append(buffer(cores, 56 if pair else 60, ttnn.bfloat16, 32 if pair else 24))
    if {"ROWCAST", "ROWSEND"}.intersection(diagnostic) and "FORWARD" not in diagnostic:
        if not writer_rows:
            raise ValueError("Row exchange requires trimmed waves")
        # Pairs place sparse masks on the 32-page ring instead.
        pages = 32 if planes == 8 and not pair else 24
        scratch.append(buffer(cores, 55 if planes == 8 else 3, ttnn.bfloat16, pages))
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../moe/probe_reader.cpp",
                cores,
                weights,
                ttnn.ReaderConfigDescriptor(),
                [(c, [*addresses, i, *factor]) for i, c in enumerate(coords)],
                flags,
            ),
            kernel(
                "../moe/probe_writer.cpp",
                cores,
                [x, out],
                ttnn.WriterConfigDescriptor(),
                [(c, [x.buffer_address(), out.buffer_address(), i, rows, *extra]) for i, c in enumerate(coords)],
                flags,
            ),
            kernel("../moe/probe_compute.cpp", cores, [], compute, [(c, [i]) for i, c in enumerate(coords)], flags),
        ],
        cbs=[
            buffer(cores, 0, ttnn.bfloat16, 72),
            buffer(cores, 1, ttnn.bfloat16, 16),
            buffer(cores, 16, ttnn.float32, 1),
            *buffers(cores, gate_scratch=expert_sum >= 2, fold="FOLD" in diagnostic, mates="FOLD_MATES" in diagnostic),
            *scratch,
        ],
        semaphores=semaphores(cores),
    )


def upload(mesh, host, shard=False):
    import ttnn

    mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(mesh)
    dtype = {torch.float32: ttnn.float32, torch.bfloat16: ttnn.bfloat16}[host.dtype]
    values = ttnn.from_torch(host.contiguous(), layout=ttnn.TILE_LAYOUT, dtype=dtype, mesh_mapper=mapper)
    return ttnn.to_device(values, mesh)


def cpu_packed(packed, x, ids, scale, *, factors=None, low_a=False, fine_a=False):
    """Run the same TP partition and BF16 round points in torch using the kernel layouts."""
    result = []
    for _, _, pair, down in packed:
        y = torch.zeros_like(x)
        for expert in ids.unique():
            rows, slots = torch.where(ids == expert)
            a = pair.view(128, 9, 2, 2304, 32)[expert].float()
            gate, up = (x[rows] @ a).permute(1, 2, 0, 3).flatten(2).unbind()
            if factors is not None:
                gate = gate * factors[expert, 0]
                up = up * factors[expert, 0]
            act = (gate / 4).tanh() * gate.sigmoid() * (up / 25).tanh() * 100
            scaled = act * scale[rows, slots, None]
            if factors is not None:
                scaled *= factors[expert, 1]
            weighted = scaled.bfloat16().float()
            if fine_a:
                weighted = (scaled.view(torch.int32) & -2).view(torch.float32)
            elif low_a:
                weighted += (scaled - weighted).bfloat16().float()
            b = down.view(128, 72, 288, 32)[expert].float()
            y[rows] += (weighted @ b).transpose(0, 1).flatten(1)
        result.append(y)
    return torch.stack(result)


def stats(y, ref):
    return (float((y - ref).norm() / ref.norm()), float((y * ref).sum() / ref.square().sum()))


def report_times(t, waves):
    """Elapsed times on each worker for the last replay, in microseconds at 1350 MHz."""

    def report(name, start, stop, workers=72):
        dt = ((t[:, :workers, stop] - t[:, :workers, start]) % 2**32).float() / 1350
        print(f"{name} median {dt.median():.2f} max {dt.max():.2f} us", end="  ")

    report("stage", 0, 55)
    report("route", 0, 5)
    report("top8", 3, 4, 1)
    print()
    report("pair read", 64, 65)
    report("down read", 112, 66)
    report("pair+SiTU", 5, 6)
    report("gather", 7, 8)
    report("down tail", 8 + (waves - 1) * 3, 55)
    print()


def check(mesh, visit, batches, root, variants=(0,), early=False):
    golden = root / "models/autoports/thinkingmachines_inkling_2_mini/reference/artifacts/micro_fp32"
    g = torch.load(golden / f"layer_{visit:02d}.pt", weights_only=True)
    ckpt = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    w = ckpt.layer(VISITS[visit], dtype=torch.bfloat16)
    w["mlp.gate.bias"] = ckpt.tensor(f"layers.{VISITS[visit]}.mlp.gate.bias")
    packed = [pack(w, rank) for rank in range(4)]
    del w
    x = g["mlp_input"].bfloat16().float()
    router, bias = packed[0][:2]
    scores = (x @ router.float()).transpose(0, 1).flatten(1).sigmoid()
    ids = (scores + bias[:, 0].flatten()).topk(8).indices
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(1, keepdim=True) * 8
    assert torch.equal(ids.sort(dim=1).values, g["router_ids"].sort(dim=1).values)
    expected = cpu_packed(packed, x, ids, weights)
    err, gain = stats(expected.sum(0), g["moe"])
    print(f"visit {visit} packed CPU vs FP32 rel {err:.6g} gain {gain:.7g}", flush=True)
    assert err < 0.015 and abs(gain - 1) < 0.005
    if mesh is None:
        return
    import ttnn

    from ..platform_probe import traced_us

    tensors = [upload(mesh, x.bfloat16()), upload(mesh, router), upload(mesh, bias)]
    for column in (2, 3):
        tensors.append(upload(mesh, torch.cat([p[column] for p in packed]), shard=True))
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([144, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    tensors.append(out)
    previous = None
    for rows, writer_rows in itertools.product(batches, variants):
        print("writer rows", writer_rows)
        desc = program(tensors, rows, writer_rows, early)
        union = ids[:rows].unique().numel()
        floor = (2304 * 128 + 3 * 2304 * 288 * union) * 2 / 512000
        print(f"launch rows {rows} union {union} useful DRAM floor {floor:.2f} us", flush=True)
        us = traced_us(mesh, lambda: ttnn.generic_op(tensors, desc), repeats=16)
        data = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
        device = data[:, :72].transpose(1, 2).reshape(4, 32, 2304)[:, :rows]
        raw = data[:, 72:].reshape(4, 72, 2, 16, 2, 16).transpose(3, 4).reshape(4, 72, 64, 16)
        record = raw[:, 0, 16 : 16 + rows]
        times = raw.flatten(2).view(torch.int32)[:, :, 768:].long()
        report_times(times, (union + 7) // 8)
        device_ids, device_weights = record[:, :, :8].view(torch.int32), record[:, :, 8:]
        output = device.sum(0)
        err, gain = stats(output, g["moe"][:rows])
        rank_err, _ = stats(device, expected[:, :rows])
        delta = float((device_weights - weights[:rows]).abs().max())
        print(f"{us:.2f} us rel {err:.6g} gain {gain:.7g} per-rank rel {rank_err:.6g} max route delta {delta:.5g}")
        print("first row", device_ids[0, 0].tolist(), device_weights[0, 0].tolist(), flush=True)
        assert torch.equal(device_ids.long(), ids[:rows].expand_as(device_ids))
        assert delta < 0.005
        assert err < 0.015 and abs(gain - 1) < 0.005 and rank_err < 0.007
        if previous is not None:
            n = min(len(previous), rows)
            print("batch overlap", n, "max abs", float((previous[:n] - output[:n]).abs().max()))
            torch.testing.assert_close(previous[:n], output[:n], atol=1e-6, rtol=1e-5)
        previous = output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--visits", nargs="+", type=int, default=[0, 5, 18, 23, 47])
    ap.add_argument("--rows", nargs="+", type=int, default=[1, 16, 32])
    ap.add_argument("--writer-rows", type=int, choices=range(9), nargs="+", default=[0])
    ap.add_argument("--early", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    root = Path(os.environ.get("TT_METAL_HOME", Path.cwd()))
    if args.cpu:
        for visit in args.visits:
            check(None, visit, args.rows, root)
        return
    import ttnn

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), worker_l1_size=1368 * 1024, l1_small_size=24576, trace_region_size=33554432
    )
    try:
        validate_grid(mesh, root)
        for visit in args.visits:
            check(mesh, visit, args.rows, root, args.writer_rows, args.early)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
