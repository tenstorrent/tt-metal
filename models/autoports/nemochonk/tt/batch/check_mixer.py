# SPDX-License-Identifier: Apache-2.0
"""Independent positions, permuted recurrent lanes and distinct KV pages in one trace."""

import argparse
import itertools
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..attention import Attention, upload
from ..check_dense import check, check_ffn_tp
from ..dsa.check import projections
from ..gdp.cases import fixtures
from ..gdp.op import tp_decode
from ..mixer import GDP, Mixer
from ..probe import traced_us
from .mixed import TRIALS
from .mixer import bind_mixer
from .wide import Boundary


def run(
    b,
    ckpt,
    index,
    folder,
    batches,
    depth,
    striped,
    flush_cols,
    overlap,
    control,
    profile,
    local_input,
    tile16=False,
    rebalance=False,
    gather=0,
    tiled_readout=False,
    readout_mode=0,
    both_gates=False,
    scatter_readout=False,
    paired_conv=False,
    defer_state=False,
    schedule=0,
    inactive=False,
    state_vc=-1,
    reset_vc=False,
    release=0,
    replicas=False,
):
    mesh = b.mesh_device
    sparse = ckpt.config["hybrid_layer_pattern"][index] == "*"
    if GDP.bfp8_from is not None and index >= GDP.bfp8_from:
        if replicas:
            assert not sparse and GDP.shadow_v and rebalance and schedule == 97 and batches == [16] and control
        rebalance = replicas
    layer = Mixer(
        mesh, ckpt, index, Attention if sparse else GDP, 3 if sparse else 4, rebalance=rebalance and not sparse
    )
    gold = torch.load(folder / f"layer_{index:02d}.pt", weights_only=True, mmap=True)

    def w(k):
        return ckpt(f"layers.{index}.attention." + k)

    pos = torch.tensor([0, 17, 235, 511, *range(119, 131)], dtype=torch.int32)
    inputs = gold["input"][pos]
    res = b.alloc(9, inputs)
    out = b.residuals[1]
    positions = torch.full((1, 32), -1, dtype=torch.int32)
    positions[0, :16] = pos
    if inactive:
        assert control and not sparse and batches == [16]
        positions[0, [1, 2, 6, 7, 11, 12, 15]] = -1
    places = torch.arange(15, -1, -1, dtype=torch.int32)
    lanes = torch.zeros((1, 32), dtype=torch.int32)
    lanes[0, :16] = places
    if sparse:
        _, kv, _, ik, _ = projections(gold["attention_input"], w)
        table = torch.arange(256, dtype=torch.int32).reshape(16, 16).flip(0)
        layer.stage.cache = (
            upload(mesh, positions),
            upload(mesh, table),
            upload(mesh, kv.repeat(16, 1)),
            upload(mesh, ik.repeat(16, 1)),
            32,
        )
    else:
        _, history, state, _, _, _ = fixtures(w, gold["attention_input"], pos.tolist())
        layer.stage.batch_depth = depth
        layer.stage.striped = striped
        layer.stage.flush_cols = flush_cols
        layer.stage.routing = (upload(mesh, lanes), upload(mesh, positions))

    def readback(x, update, batch):
        return [
            ttnn.to_torch(part)[..., :limit].contiguous().view(torch.uint8).clone()
            for t, limit in [
                (x, 96 * batch),
                (update, 96 * batch),
                (out, 288 * batch),
                (layer.stage.history, None),
                (layer.stage.state, None),
            ]
            for part in ttnn.get_device_tensors(t)
        ]

    for batch in batches:
        print("testing", index, "batch", batch, flush=True)
        expected = None
        if not sparse:
            if control:
                layer.stage.reset(history.flip(0), state.flip(0))
                layer.stage.batch_waves = False
                layer.stage.batch_overlap = False
                layer.stage.local_input = False
                layer.stage.tile16 = False
                layer.stage.batch_rebalance = False
                layer.stage.batch_gather = 0
                layer.stage.tiled_readout = False
                layer.stage.batch_readout_mode = 0
                layer.stage.both_gates = False
                layer.stage.scatter_readout = False
                layer.stage.paired_conv = False
                layer.stage.defer_state = False
                layer.stage.batch_schedule = 0
                baseline, x, update = bind_mixer(layer, b, 0, res, out, batch)
                baseline()
                expected = readback(x, update, batch)
            if profile and batch == 16:
                layer.stage.batch_profile = ttnn.empty(
                    [128, 16],
                    device=mesh,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            layer.stage.batch_waves = True
            layer.stage.batch_overlap = overlap
            layer.stage.local_input = local_input
            layer.stage.tile16 = tile16
            layer.stage.batch_rebalance = rebalance
            layer.stage.batch_gather = gather
            layer.stage.tiled_readout = tiled_readout
            layer.stage.batch_readout_mode = readout_mode
            layer.stage.both_gates = both_gates
            layer.stage.scatter_readout = scatter_readout
            layer.stage.paired_conv = paired_conv
            layer.stage.defer_state = defer_state
            layer.stage.batch_schedule = schedule
            layer.stage.state_vc = state_vc
            layer.stage.reset_vc = reset_vc
            layer.stage.direct_release = release
            layer.stage.reset(history.flip(0), state.flip(0))
        op, x, update = bind_mixer(layer, b, 0, res, out, batch)
        if inactive:
            before = readback(x, update, batch)[12:]
        op()
        if not sparse and tp_decode():
            check_ffn_tp(b.sites[0][0], update, batch, label="GDP")
        if expected is not None:
            mismatches = {}
            outputs = readback(x, update, batch)
            for i, (a, actual) in enumerate(zip(expected, outputs)):
                if not torch.equal(a, actual):
                    name = ("normalized", "update", "residual", "history", "state")[i // 4]
                    diff = a != actual
                    if i < 12:
                        per_user = diff.unflatten(-1, (batch, -1)).movedim(-2, 0)
                    else:
                        per_user = diff.reshape(16, -1).flip(0)
                    mismatches[name, i % 4] = per_user.reshape(len(per_user), -1).sum(1).tolist()
            assert not mismatches, (batch, mismatches)
            print("identical", batch, flush=True)
            if inactive:
                # The test reverses the mapping between user and lane.
                idle = places[positions[0, :16] < 0].long()
                for old, new in zip(before, outputs[12:]):
                    assert torch.equal(old.reshape(16, -1)[idle], new.reshape(16, -1)[idle])
                print("inactive lanes unchanged", idle.tolist(), flush=True)
                continue
        subset = pos[:batch]
        good = bool(check("normalized", x, gold["attention_input"][subset]))
        good &= bool(check("update", update, gold["attention_output"][subset]))
        good &= bool(check("residual", out, gold["post_attention"][subset]))
        assert good
        op2, _, _ = bind_mixer(layer, b, 1, res, out, batch)
        us = traced_us(mesh, lambda: (op(), op2()), group=4) / 2
        print(f"layer {index} B{batch} {us:.3f} us")
        if profile and batch == 16:
            for rank, t in enumerate(ttnn.get_device_tensors(layer.stage.batch_profile)):
                raw = ttnn.to_torch(t).long()
                events = ((raw - raw[0, 0] + 2**31) % 2**32 - 2**31).double() / 1350
                events -= events[:, 0].amin()
                for phase, data in [
                    ("projection", events[:32, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14]]),
                    ("input/gather/fanout/sync", events[:32, [12, 13, 15, 1]]),
                    ("reader", events[32:80, 1:7]),
                    ("read/history/conv", events[32:80, 7:13]),
                    ("writer", events[80:128, 1:5]),
                    *([("release", events[80:128, 5:6])] if defer_state or schedule & 32 else []),
                ]:
                    print(f"rank {rank} {phase} max us", (data.amax(0) * 10).round().div(10).tolist())
            layer.stage.batch_profile = None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--layers", nargs="+", type=int, default=[0, 5, 64, 70])
    p.add_argument("--batches", nargs="+", type=int, default=[2, 4, 8, 16])
    p.add_argument("--depth", type=int, nargs="+", default=[4])
    p.add_argument("--striped", action="store_true")
    p.add_argument("--flush-cols", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--head-waves", action="store_true")
    p.add_argument("--local-input", action="store_true")
    p.add_argument("--overlap", action="store_true")
    p.add_argument("--tile16", action="store_true")
    p.add_argument("--tiled-readout", action="store_true")
    p.add_argument("--rebalance", action="store_true")
    p.add_argument("--mixed-replicas", action="store_true", help="Compare B16 mixed W1 layouts at schedule 97")
    p.add_argument(
        "--mixed-w1",
        nargs="+",
        choices=tuple(TRIALS),
        help="Compare B16 shadow V reads and unpacking with the served BF16 depth of ten",
    )
    p.add_argument(
        "--gather",
        type=int,
        choices=(*range(8), 13, 21, 29, 37, 45),
        nargs="+",
        default=[0],
        help="Use 13/21/29 to finish the B16 pairwise exchange with direct fanout after 2/4/8 stripes. "
        "37 interleaves K chunks and 45 also releases complete prefixes.",
    )
    p.add_argument("--gdp-readout", type=int, choices=range(4), nargs="+", default=[0])
    p.add_argument("--both-gates", action="store_true")
    p.add_argument("--scatter-readout", action="store_true")
    p.add_argument("--paired-conv", action="store_true")
    p.add_argument("--defer-state", action="store_true")
    p.add_argument(
        "--schedule",
        type=int,
        nargs="+",
        choices=[s for s in range(256) if not s & 64 or s & 32],
        default=[0],
        help="B16 GDP. Bits 0–5 defer W2 (pace for protected), combine 8-row groups (BF16), rotate state reads, preload states, "
        "pull readout tiles and defer paired state writes until W2 finishes. Bit 6 combines "
        "two independent triangular solves and requires bit 5. Bit 7 swaps the recurrence NoCs.",
    )
    p.add_argument(
        "--state-vc",
        type=int,
        nargs="+",
        choices=range(-1, 6),
        default=[-1],
        help="B16 recurrent VC, -1 inherited, 0–3 fixed, 4 by worker, 5 by row pair and head",
    )
    p.add_argument(
        "--release",
        type=int,
        choices=range(6),
        nargs="+",
        default=[0],
        help="B16 W2 output. 0 baseline, 1 direct to receive, 2 also retain all waves, 3 gather all, 4 push to senders, 5 push and replicate",
    )
    p.add_argument("--reset-vc", action="store_true", help="Restore default VC 1 at the end of each GDP reader")
    p.add_argument("--control", action="store_true")
    a = p.parse_args()
    GDP.head_waves = a.head_waves
    if a.mixed_w1:
        assert GDP.shadow_v and a.control and a.batches == [16] and a.schedule == [97]
        assert a.depth == [6] and a.gather == [5] and a.state_vc == [5] and a.gdp_readout == [1]
        GDP.pair_decode = True
        GDP.value_depth = 10
    if a.state_vc != [-1] or a.reset_vc or any(a.release):
        assert a.batches == [16] and a.control and not a.head_waves
        a.overlap = True
    if any(g >= 8 for g in a.gather):
        assert a.batches == [16] and a.control
    if any(g >= 32 for g in a.gather):
        assert not a.tile16 and not any(s & 2 for s in a.schedule)
        a.rebalance = True
    if any(a.schedule):
        assert a.batches == [16] and a.control and not a.tile16
        a.rebalance = True
        if any(s & 48 for s in a.schedule):
            assert not a.scatter_readout
            a.tiled_readout = True
        if any(s & 44 for s in a.schedule):
            assert not a.local_input
            a.both_gates = True
    if a.defer_state:
        assert not a.scatter_readout
        a.paired_conv = a.tiled_readout = True
    if a.paired_conv:
        assert a.batches == [16] and a.control and not a.local_input
        a.both_gates = True
    if a.rebalance or any(a.gdp_readout) or a.both_gates:
        assert not a.head_waves
        a.overlap = True
    if a.scatter_readout:
        a.tiled_readout = True
    if a.tiled_readout:
        assert not a.head_waves
    if any(a.gather) or a.tiled_readout:
        a.striped = True
    if a.profile:
        a.striped = a.flush_cols = True
    if a.head_waves:
        a.striped = True
    if a.overlap or a.local_input or a.tile16:
        a.striped = a.flush_cols = True
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        b = Boundary(mesh)
        for i in a.layers:
            paired = a.paired_conv or any(s & 32 for s in a.schedule)
            guard = (False, True) if paired and ckpt.config["hybrid_layer_pattern"][i] == "M" else (False,)
            if a.mixed_replicas or a.mixed_w1:
                assert GDP.bfp8_from is not None and i >= GDP.bfp8_from
            for depth, gather, mode, schedule, state_vc, release, trial, inactive, replicas in itertools.product(
                a.depth,
                a.gather,
                a.gdp_readout,
                a.schedule,
                a.state_vc,
                a.release,
                a.mixed_w1 or ("control",),
                guard,
                (False, True) if a.mixed_replicas else (False,),
            ):
                if a.mixed_w1:
                    b.mixed_w1 = trial
                    print("mixed W1", trial, TRIALS[trial], flush=True)
                if a.mixed_replicas:
                    print("mixed replicas", int(replicas), flush=True)
                if a.state_vc != [-1] or a.reset_vc:
                    assert ckpt.config["hybrid_layer_pattern"][i] == "M"
                    print("state VC", state_vc, "reset", a.reset_vc, flush=True)
                if any(a.release):
                    assert ckpt.config["hybrid_layer_pattern"][i] == "M"
                    print("release", release, flush=True)
                if any(a.schedule):
                    assert ckpt.config["hybrid_layer_pattern"][i] == "M"
                    print("schedule", schedule, flush=True)
                if any(a.gdp_readout):
                    print("batch readout", mode, flush=True)
                print("depth", depth, "striped", a.striped, flush=True)
                if any(a.gather):
                    print("gather", gather, flush=True)
                run(
                    b,
                    ckpt,
                    i,
                    a.folder,
                    a.batches,
                    depth,
                    a.striped,
                    a.flush_cols,
                    a.overlap,
                    a.control,
                    a.profile,
                    a.local_input,
                    a.tile16,
                    a.rebalance,
                    gather,
                    a.tiled_readout,
                    mode,
                    a.both_gates,
                    a.scatter_readout,
                    a.paired_conv,
                    a.defer_state,
                    schedule,
                    inactive,
                    state_vc,
                    a.reset_vc,
                    release,
                    replicas,
                )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
