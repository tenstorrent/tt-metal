# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Descriptor extension and raw K operand checks for the key helpers."""


def first_owner(helper):
    return 32 * (helper // 16) + helper % 16


def setup(mesh, cores, xy, batch, active, flags, pos, pages, kv, witness, buffers):
    import ttnn

    from ..layer import buffer, kernel

    names = dict(flags)
    required = {"INK_HEAD_CACHE", "INK_BYTE_KV", "INK_OFFSET_KV", "INK_NINTH_BIT", "INK_CARRY_BYTES", "INK_SAT_BYTES"}
    if required - names.keys() or {"INK_BURST_KV", "INK_TAGGED_KV", "INK_KV_WINDOW"} & names.keys():
        raise ValueError("The key probe requires ordinary packets and offset-nine SAT")
    timed = "INKLING_TIMING" in names
    if timed != (witness is None):
        raise ValueError("Collect key witnesses only on untimed launches")
    # Leave (0,9) and (1,9) available for the decoder's fabric links.
    spans = ((9, 0, 10, 7), (0, 8, 10, 8), (2, 9, 6, 9))
    coords = [ttnn.CoreCoord(x, y) for a, b, c, d in spans for y in range(b, d + 1) for x in range(a, c + 1)]
    helpers = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, b), ttnn.CoreCoord(c, d)) for a, b, c, d in spans])
    scope = ttnn.CoreRangeSet([*cores.ranges(), *helpers.ranges()])
    physical = [mesh.worker_core_from_logical_core(c) for c in coords]
    helper_xy = [p.x | (p.y << 8) for p in physical]
    if len(set(helper_xy + xy)) != 104:
        raise ValueError("The 72 owners and 32 helpers must be disjoint")
    # Replace only the original CB21. One shared descriptor provides the
    # same address on every worker even if other CBs have different sizes.
    if "INK_FUSED_KEY_HELPER" not in names:
        buffers[1] = buffer(scope, 21, ttnn.bfloat16, 32)
    elif not active or not timed:
        raise ValueError("The fused helper requires active mode without the standalone witness")
    buffers.extend(
        [
            buffer(helpers, 0, ttnn.bfloat16, 4 * 32),
            buffer(helpers, 1, ttnn.bfloat16, 4),
            buffer(helpers, 2, ttnn.bfloat16, 4),
            buffer(helpers, 4, ttnn.uint32, 17),
        ]
    )
    compute = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4)
    compute.enable_trisc2_rvv = True

    def stage(name, config, tensors):
        args = [t.buffer_address() for t in tensors]
        runtime = []
        for i, coord in enumerate(coords):
            first = first_owner(i)
            params = [int(active)]
            if name == "reader":
                params.extend([first, batch])
            elif name == "writer":
                params.extend([xy[first], xy[first + 16], first])
            runtime.append((coord, [*params, *args]))
        return kernel(f"../attention/key_{name}.cpp", helpers, tensors, config, runtime, flags)

    return (
        scope,
        helper_xy,
        [
            stage("reader", ttnn.ReaderConfigDescriptor(), [pos, pages, kv]),
            stage("writer", ttnn.WriterConfigDescriptor(), [] if timed else [witness]),
            stage("compute", compute, []),
        ],
    )


def plan_samples(positions, batch, short):
    # Match the logical page assignment for B1/2/4/8/16 physical splits.
    splits = 32 >> (batch - 1).bit_length()
    for owner in range(64):
        user, split = divmod(owner % 32, splits)
        if user >= batch or positions[user] < 0:
            continue
        pos = positions[user]
        if short and batch == 1 and pos < 384:
            split //= 3
        for slot in range(2):
            page = pos // 128 - split - 2 * slot * splits
            if page >= 0:
                yield owner, slot, user, page


def key_words(storage, ids, groups):
    import torch

    from .packing import unpack_codes

    source = storage[ids]
    rows = torch.arange(len(ids))
    hi = source[rows, groups].int()
    code = unpack_codes(source[:, 4:].view(torch.bfloat16))[rows, groups].int() & 255
    # Decode the exact words produced by carry + saturating expansion,
    # including the high ninth bit and any ignored low sign or LSB.
    mag = ((hi & 0x7C01) - ((9 << 10) - 1)).clamp_min(0)
    lo = mag + ((hi >= 0).int() << 15) + 4 * code
    # Each 128-square matrix has 16 tiles in transposed tile order.
    return (
        torch.stack([hi, lo], dim=1).short().view(-1, 2, 4, 32, 4, 32).permute(0, 1, 4, 2, 3, 5).reshape(-1, 32, 32, 32)
    )


def check_samples(witness, packed, table, positions, batch, active, extra):
    import torch

    import ttnn

    expected = list(plan_samples(positions[0].tolist(), batch, "INK_HEAD_SHORT" in extra)) if active else []
    ids = [int(table[u, p]) for _, _, u, p in expected]
    groups = [owner // 32 for owner, *_ in expected]
    indices = [2 * owner + slot for owner, slot, *_ in expected]
    for rank, tensor in enumerate(ttnn.get_device_tensors(witness)):
        actual = ttnn.to_torch(tensor).contiguous().view(torch.int16).reshape(128, 32, 32, 32)
        target = torch.zeros_like(actual)
        if expected:
            target[indices] = key_words(packed[rank], ids, groups)
        torch.testing.assert_close(actual, target, rtol=0, atol=0)
    print("exact high and low K samples per rank", len(expected), flush=True)
