# SPDX-License-Identifier: Apache-2.0
"""B1 DSA projection schedules with the same BF16 weights and column order."""

from pathlib import Path

import ttnn

from ..dense import coords

TT = Path(__file__).resolve().parents[1]


def channel(mode, bank, slot, current):
    # Hold physical placement, weight order and credits fixed. The output
    # projection starts only after all three W1 readers on a bank retire.
    assert 0 <= mode <= 12 and 0 <= current < 4
    if mode < 4:
        return (current + mode) % 4
    if mode < 8:
        return mode - 4
    if mode == 8:
        return bank % 4
    if mode == 9:
        return slot
    if mode == 10:
        return (bank + slot) % 4
    if mode == 11:
        return (bank - slot) % 4
    return (slot + 2 * (bank // 4)) % 4


def configure(layer, reader, writer, compute, cbs, sems, fragment, projection=None):
    stage = layer.stage
    profile = stage.index_timing
    if profile is not None and profile.shape[-2] == 88:
        writer.defines = [*writer.defines, ("NEMO_PROFILE", str(profile.buffer_address()))]
        writer.compile_time_args = [
            *writer.compile_time_args,
            *ttnn.TensorAccessorArgs(profile).get_compile_time_args(),
        ]
        cbs.append(layer._cb(51, ttnn.bfloat16, 2048, 1))
    schedule = stage.projection_schedule
    lead = stage.active_index_lead
    if lead is not None:
        assert schedule == 2 and stage.active_index_mode == "all_digits" and stage.weight_queue == (6, 4)
        assert projection is None and not stage.scan_trial and len(stage.ready) == 1
        assert lead[0] in (0, 32, 64) and lead[1] in (4096, 16384)
    if stage.scan_trial:
        assert schedule == 2 and stage.active_index_mode == "all_digits"
    if not schedule:
        return
    assert layer.readers == 3 and layer.cols == 3 and stage.out_k == 32
    # Each input column holds 32 outputs. The index query is padded to
    # 18 columns, and the index head weights are padded to two columns.
    active = ttnn.RuntimeArgs()
    stream = ttnn.RuntimeArgs()
    defer = schedule in (2, 3)
    output = projection is not None and projection.output
    if output:
        assert schedule == 2 and stage.active_index_mode == "all_digits" and not (stage.scan_trial & 2)
        assert projection.pages in (64, 80) and stage.weight_queue == (6, 4)
        local = ("NEMO_DSA_LOCAL_W2", str(projection.pages))
        cbs.append(layer._cb(19, ttnn.bfloat16, 2048, 128))
        writer.defines = [*writer.defines, local]
        if projection.mode == "later":
            writer.defines = [*writer.defines, ("NEMO_DSA_LATE_W2", "1")]
    if lead is not None or (
        schedule == 3
        and stage.active_index_mode in ("dual_group", "group_tags", "group_digits", "all_digits")
        and stage.cache[2].shape[-1] == 512
        and stage.cache[1].shape[-1] * stage.cache[-1] <= 131072
    ):
        assert len(stage.ready) == 1
        flag = ("NEMO_EARLY_INDEX", str(stage.ready[0]))
        writer.defines = [*writer.defines, flag]
        for kernel in fragment:
            kernel.defines = [*kernel.defines, flag]
            if lead is not None:
                kernel.defines = [*kernel.defines, ("NEMO_INDEX_LEAD", "1")]
    depth = reader.compile_time_args[5]
    for core, bank, slot, vc in layer.assignments:
        vc = channel(stage.projection_vc, bank, slot, vc)
        idx = bank * 3 + slot
        cols = {21: 1, 23: 2}.get(idx, 3)
        active[core.x][core.y] = [0, cols, 1]
        data = [layer.weights.buffer_address(), bank, vc, slot, 0, 0, 0, 0, cols * 96]
        if defer:
            peers = [peer for peer, b, s, _ in layer.assignments if b == bank and s != slot]
            assert len(peers) == 2
            data.extend(coords(layer.mesh_device, peers))
        if projection is not None:
            assert schedule == 2 and len(data) == 11 and stage.active_index_mode in ("all_digits", "tp_bitmap_pad")
            data.extend(projection.read(layer, idx, cols))
            if output:
                args = writer.runtime_args[core.x][core.y]
                assert len(args) == 9 and args[6] == idx
                writer.runtime_args[core.x][core.y] = [*args, *projection.write(idx)]
        stream[core.x][core.y] = data
    defines = [("NEMO_SHARED_WEIGHT_CB", "1"), ("NEMO_EARLY_GATE", "1"), ("NEMO_REBALANCE", "1")]
    if defer:
        if output:
            defines.append(local)
        else:
            defines.extend([("NEMO_DEFER_W2", "1"), ("NEMO_BANK_PEERS", "2")])
        peers = layer.cores
        if projection is not None and projection.relays is not None:
            # Bank peers and expert relays are disjoint. Register the
            # same semaphore address on both sets, initialized per launch.
            assert not (stage.scan_trial & 2)
            peers = peers.merge(projection.relays)
            if output:
                writer.defines = [*writer.defines, ("NEMO_DSA_HANDOFF", "6")]
            else:
                defines.append(("NEMO_DSA_HANDOFF", "6"))
        sems.append(ttnn.SemaphoreDescriptor(6, ttnn.CoreType.WORKER, peers, 0))
    if projection is not None:
        defines.append(("NEMO_DSA_STAGED", "1"))
    if lead is not None:
        assert layer.peers == coords(layer.mesh_device, [c for c, *_ in layer.assignments])
        defines.extend([("NEMO_INDEX_PREFIX", str(lead[0])), ("NEMO_INDEX_PACKET", str(lead[1]))])
    if stage.scan_trial & 2:
        assert set(layer.peers) == set(coords(layer.mesh_device, [c for c, *_ in layer.assignments]))
        defines.append(("NEMO_DSA_W2_GATE", "1"))
    reader.kernel_source = str(TT / "gdp" / "projection" / "mixed_read.cpp")
    reader.runtime_args = stream
    reader.compile_time_args = [3 * 96, 4 * 32, 32, depth, 1]
    credits = stage.weight_queue[1]
    if credits:
        assert 2 <= credits <= depth and defer
        defines.append(("NEMO_GDP_INFLIGHT", str(credits)))
    reader.defines = defines
    compute.kernel_source = str(TT / "batch" / "project.cpp")
    compute.runtime_args = active
    compute.defines = [("NEMO_REBALANCE", "1")] + ([local] if output else [])
    if stage.scan_trial & 4:
        compute.defines = [*compute.defines, ("NEMO_STRIPE_UNPACK", "1")]
    writer.defines = [*writer.defines, ("NEMO_SHORT_INDEXER", "1")]
