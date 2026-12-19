# SPDX-License-Identifier: Apache-2.0
"""Isolated BF16 index score and 16-peer packet experiment on a 4-chip mesh."""

import argparse
from pathlib import Path

import torch

import ttnn

from ....probe import traced_us
from ....terminal.head import compute

HERE = Path(__file__).resolve().parent
LANES, SHARDS, WORDS = 16, 6, 384
MODES = ("paired control", "resident IQ", "resident IQ + exchange", "resident IQ + exchange + DRAM keys")


def tiled(t):
    groups, rows, cols = t.shape
    assert rows == 32 and cols % 32 == 0
    return t.reshape(groups, 2, 16, cols // 32, 2, 16).permute(0, 3, 1, 4, 2, 5).contiguous().flatten()


def data(*, common_products=False):
    rng = torch.Generator().manual_seed(478)

    def rand(n):
        return torch.randn((LANES, 32, n), generator=rng).bfloat16()

    q, k, w = rand(128), rand(128), rand(1)
    if common_products:
        # SrcB supplies seven leading significand bits including the
        # hidden bit in both of the first two phases. Generate inputs
        # whose last two phases would multiply by zero. All precision
        # levels and the CPU reference receive the identical operands.
        q.view(torch.int16).bitwise_and_(-2)
    expected = (
        (torch.einsum("gri,kci->gkrc", q.float(), k.float()).relu() * w.float()[:, None]).unflatten(2, (4, 8)).sum(2)
    )
    lower = rand(1)[:, :8] * 4
    lower[:, 0] = -4096
    lower[:, 1] = 4096
    basis = torch.tensor([2 ** (j // 2 + 8 * (j % 2)) for j in range(8)], dtype=torch.bfloat16)
    powers = basis.repeat_interleave(2).expand(LANES, 8, 16)
    # The first eight rows of faces 0, 1, 2 hold the threshold and
    # mask basis vectors in the normal score protocol.
    bounds = torch.zeros((LANES, 32, 32), dtype=torch.bfloat16)
    bounds[:, :8, :16] = lower
    bounds[:, :8, 16:] = powers
    bounds[:, 16:24, :16] = powers * 16
    packed = w.expand(LANES, 32, 32).clone()
    packed[:, :8, 16:] = lower
    packed[:, 8:16, 16:] = powers
    packed[:, 16:24, 16:] = powers * 16
    parts = [tiled(q), tiled(k), tiled(w.expand(LANES, 32, 32)), tiled(bounds), tiled(packed), k.flatten()]
    return torch.cat(parts).view(-1, 512), expected


def plan(
    mesh, x, y, mode, rounds, retained=False, *, pack_blend=False, switch=False, fold=False, packet=0, row=0, phases=4
):
    assert not retained or mode == 0
    assert not pack_blend or (mode == 0 and not retained)
    assert not switch or pack_blend
    assert row in (0, 1, 2)
    assert not row or (mode == 0 and not retained and not fold)
    assert packet in (0, 1, 2, 3)
    assert not packet or (mode == 0 and not retained and not fold)
    workers = [[ttnn.CoreCoord(j % 8, 2 * s + j // 8) for j in range(LANES)] for s in range(SHARDS - 1)]
    workers.append([ttnn.CoreCoord(8 + j % 2, j // 2) for j in range(LANES)])
    assert len({(c.x, c.y) for group in workers for c in group}) == SHARDS * LANES
    ct = [512, 96, 6144, 128, 0, 32, 0, 0, 8, 4, 6, mode, rounds]
    for t in (x, y):
        ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    def grid(points):
        return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in points])

    def kernel(name, args, cores, config):
        defines = ("OWN_QUERIES", "SPLIT_INDEX", "MAX_SCORES", "BLEND_AND_SCREEN", "KEY_MASKS")
        if packet:
            defines += ("NEMO_PROBE_PACKET",)
            if packet >= 2:
                defines += ("NEMO_PROBE_META",)
            if packet == 3 and name == "math.cpp":
                defines += ("NEMO_TWIN_SCORE",)
        if fold and name == "math.cpp":
            assert not (mode or retained or pack_blend)
            defines += ("NEMO_FOLD_MASK",)
        if retained and name == "math.cpp":
            defines += ("RETAINED_PAIRS",)
        if pack_blend and name == "math.cpp":
            defines += ("NEMO_PROBE_PACK_BLEND",)
            if switch:
                defines += ("NEMO_PROBE_PACK_SWITCH",)
        options = [(flag, "1") for flag in defines]
        if row and name == "math.cpp":
            options.append(("NEMO_PROBE_ROW", str(row)))
        return ttnn.KernelDescriptor(
            kernel_source=str(HERE / name),
            config=config,
            core_ranges=cores,
            defines=options,
            compile_time_args=ct,
            runtime_args=args,
        )

    compute_args = ttnn.RuntimeArgs()
    dm_args = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]
    by_noc = [[], []]
    for s, group in enumerate(workers):
        peers = [(p.x << 16) | p.y for p in map(mesh.worker_core_from_logical_core, group)]
        for j, c in enumerate(group):
            compute_args[c.x][c.y] = [j]
            side = (c.x + c.y) % 2
            by_noc[side].append(c)
            dm_args[side][c.x][c.y] = [j, s * LANES + j, x.buffer_address(), y.buffer_address(), *peers]

    all_cores = grid(by_noc[0] + by_noc[1])
    config = compute()
    if phases != 4:
        assert phases in (2, 3) and mode == 0 and not any((retained, pack_blend, switch, fold, packet, row))
        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi3 if phases == 3 else ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
    kernels = [kernel("math.cpp", compute_args, all_cores, config)]
    nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
    for side, group in enumerate(by_noc):
        dm = ttnn.DataMovementConfigDescriptor
        kernels.extend(
            [
                kernel(
                    "read.cpp",
                    dm_args[side],
                    grid(group),
                    dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[side]),
                ),
                kernel(
                    "write.cpp",
                    dm_args[side],
                    grid(group),
                    dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[1 - side]),
                ),
            ]
        )

    cbs = []
    # Mailboxes occupy the same addresses on every worker. The audit
    # tensor is a separate diagnostic and does not share any payload.
    for index, tiles in [(38, 36), (39, (rounds + 31) // 32), (3, 64), (4, 16), (5, 8), (6, 64), (7, 8), (41, 16)]:
        size, dtype = (4096, ttnn.float32) if index == 7 else (2048, ttnn.bfloat16)
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)
        if packet and index == 7:
            fmt = ttnn.CBFormatDescriptor(
                buffer_index=index, data_format=dtype, page_size=2048, tile=ttnn.TileDescriptor(ttnn.Tile([16, 32]))
            )
        cbs.append(
            ttnn.CBDescriptor(
                total_size=tiles * size,
                core_ranges=all_cores,
                format_descriptors=[fmt],
            )
        )
    sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, all_cores, 0) for i in range(7)]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)


def verify(output, expected, mode, rounds, reference):
    # The last round always has the same key rotation for both lengths.
    blocks = output.reshape(SHARDS, LANES, LANES + rounds // 24, WORDS)
    packets = blocks[:, :, :LANES]
    samples = blocks[:, :, LANES:].reshape(SHARDS, LANES, rounds, LANES)
    if mode == 1:
        packets = packets.transpose(1, 2)
        samples = samples.transpose(1, 3)
    if reference is None:
        assert mode == 0
        reference = packets[0].contiguous().clone()
    assert torch.equal(packets, reference.expand_as(packets))
    # Independently verify the first live faces and signed threshold
    # extremes against the CPU, including both 16-key masks per row.
    fp = reference.view(torch.float32)
    score = torch.cat([fp[:, :, :128], fp[:, :, 256:]], -1).reshape(LANES, LANES, 2, 8, 16)
    score = score.transpose(2, 3).flatten(3)
    error = float((score - expected.roll(1 - rounds, 1)).norm() / expected.norm())
    assert error < 0.003, error
    masks = reference[:, :, 128:256].reshape(LANES, LANES, 8, 16) & 65535
    assert (masks[:, :, 0, :2] == 65535).all() and (masks[:, :, 1, :2] == 0).all()
    r = torch.arange(rounds)[:, None]
    cols = (torch.arange(LANES)[None, :] + r - rounds + 1) % LANES
    exact = reference[:, cols, (r // LANES) & 127]
    assert torch.equal(samples, exact.expand_as(samples))
    return reference, error


def run(
    mesh,
    retained_pairs=False,
    pack_blend=False,
    fold_mask=False,
    short_packet=False,
    short_pack_blend=False,
    twin_score=False,
    twin_pack=False,
    row_score=False,
    row_pack=False,
    common_products=False,
):
    assert (
        sum(
            (
                retained_pairs,
                pack_blend,
                fold_mask,
                short_packet,
                short_pack_blend,
                twin_score,
                twin_pack,
                row_score,
                row_pack,
                common_products,
            )
        )
        <= 1
    )
    host, expected = data(common_products=common_products)
    x = ttnn.from_torch(
        host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, device=mesh
    )
    reference = None
    cases = [(i, name, False, False, False) for i, name in enumerate(MODES)]
    if retained_pairs:
        cases = [cases[0], (0, "retained pairs", True, False, False)]
    if pack_blend:
        cases = [
            cases[0],
            (0, "PACK blend", False, True, False),
            (0, "PACK blend with transitions", False, True, True),
        ]
    if fold_mask:
        cases = [cases[0], (0, "paired mask rows", False, False, False), cases[0]]
    layout = {}
    if short_packet or short_pack_blend:
        cases = [
            cases[0],
            (0, "two-face scores", False, False, False),
            (0, "two-face + combined metadata", False, False, False),
        ]
        layout = {1: 1, 2: 2}
        if short_pack_blend:
            cases.extend(
                [
                    (0, "two-face + combined metadata + PACK", False, True, False),
                    (0, "two-face + combined metadata + PACK with transitions", False, True, True),
                ]
            )
            layout.update({3: 2, 4: 2})
        cases.append(cases[0])
    if twin_score or twin_pack:
        cases = [
            cases[0],
            (0, "two-face + combined metadata", False, False, False),
            (0, "two-face + twin score", False, False, False),
        ]
        layout = {1: 2, 2: 3}
        if twin_pack:
            cases.extend(
                [
                    (0, "two-face + twin PACK", False, True, False),
                    (0, "two-face + twin PACK with transitions", False, True, True),
                ]
            )
            layout.update({3: 3, 4: 3})
        cases.append(cases[0])
    rows = {}
    if row_score or row_pack:
        # Isolate K-loop scheduling from IQ reuse and run the same
        # transitions through the pre-existing exact payload auditor.
        if row_score:
            cases = [
                cases[0],
                (0, "paired K row", False, False, False),
                (0, "paired two-key row", False, False, False),
                (0, "two-face + twin score", False, False, False),
                (0, "twin K row", False, False, False),
                (0, "twin two-key row", False, False, False),
                cases[0],
            ]
            rows = {1: 1, 2: 2, 4: 1, 5: 2}
            layout = {3: 3, 4: 3, 5: 3}
        else:
            cases = [
                cases[0],
                (0, "two-face + twin PACK", False, True, False),
                (0, "twin PACK K row", False, True, False),
                (0, "twin PACK two-key row", False, True, False),
                (0, "twin PACK two-key row with transitions", False, True, True),
                cases[0],
            ]
            rows = {2: 1, 3: 2, 4: 2}
            layout = {1: 3, 2: 3, 3: 3, 4: 3}
    phases = (4, 3, 2, 3, 4)
    if common_products:
        cases = [(0, f"common products HiFi{n}", False, False, False) for n in phases]
    for index, (mode, name, retained, packed, switch) in enumerate(cases):
        times = []
        lengths = (24, 264)
        for rounds in lengths:
            y = ttnn.allocate_tensor_on_device(
                ttnn.Shape([SHARDS * LANES * (LANES + rounds // 24), WORDS]),
                ttnn.int32,
                ttnn.ROW_MAJOR_LAYOUT,
                mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            pd = plan(
                mesh,
                x,
                y,
                mode,
                rounds,
                retained,
                pack_blend=packed,
                switch=switch,
                fold=fold_mask and index == 1,
                packet=layout.get(index, 0),
                row=rows.get(index, 0),
                phases=phases[index] if common_products else 4,
            )
            us = traced_us(mesh, lambda: ttnn.generic_op([x, y], pd), group=1)
            times.append(us)
            results = ttnn.get_device_tensors(y)
            assert len(results) == 4
            for part in results:
                reference, error = verify(ttnn.to_torch(part), expected, mode, rounds, reference)
            print(name, "rounds", rounds, "us", us, "relative error", error, "packets exact on 4 ranks", flush=True)
        cycles = 1350 * (times[1] - times[0]) / (LANES * (lengths[1] - lengths[0]))
        print(name, "cycles per page", cycles, "P811008 stream us/query", cycles * 4160 / (1350 * 512), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument("--retained-pairs", action="store_true")
    probe.add_argument("--pack-blend", action="store_true")
    probe.add_argument("--fold-mask", action="store_true")
    probe.add_argument("--short-packet", action="store_true")
    probe.add_argument("--short-pack-blend", action="store_true")
    probe.add_argument("--twin-score", action="store_true")
    probe.add_argument("--twin-pack", action="store_true")
    probe.add_argument("--row-score", action="store_true")
    probe.add_argument("--row-pack", action="store_true")
    probe.add_argument("--common-products", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        run(
            device,
            args.retained_pairs,
            args.pack_blend,
            args.fold_mask,
            args.short_packet,
            args.short_pack_blend,
            args.twin_score,
            args.twin_pack,
            args.row_score,
            args.row_pack,
            args.common_products,
        )
    finally:
        ttnn.close_mesh_device(device)
