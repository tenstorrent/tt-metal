# SPDX-License-Identifier: Apache-2.0
"""Check one batched shortcut MoE including per-row routing and synchronized replay."""

import argparse
from itertools import product
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..batch.wide import Boundary
from ..check_dense import check, check_ffn_tp
from ..dense import ring
from ..dispatch import DEFAULT_RING_KIB, worker_l1_size
from ..probe import traced_us
from . import MoE
from .multi import bind_moe


def unpack(tensor, count):
    return ring.tile_rows_to_flat(ttnn.to_torch(ttnn.get_device_tensors(tensor)[0]), 1024 * count).reshape(count, 1024)


def diagnose_routing(index, view, gold, pos, gate, bias):
    """Compare routing at the fp32 shortcut, captured shortcut and device sigmoid."""
    batch = len(pos)
    expected = gold["expert_ids"][pos]
    ids = unpack(view["selected"], batch).view(torch.int32)[:, :10].long()
    device = unpack(view["scores"], batch).view(torch.float32)[:, :512]
    parts = 3 if MoE.gate_fraction else 2 if MoE.correction else 1
    data = ttnn.to_torch(ttnn.get_device_tensors(view["shortcut"])[0]).float()
    x = ring.tile_rows_to_flat(data, batch * parts * 3072).reshape(batch, parts, 3072)[:, -2:].sum(1)
    ref = gold["shortcut"][pos]
    fp32 = (ref @ gate.T).sigmoid() + bias
    logits = x @ gate.T
    sigmoid = logits.sigmoid()
    replay = sigmoid + bias
    if view.get("gate_capture") is not None:
        raw = unpack(view["gate_capture"], batch).view(torch.float32)[:, :512] * 0.5
        parts_x = ring.tile_rows_to_flat(data, batch * parts * 3072).reshape(batch, parts, 3072)
        assert torch.isfinite(raw).all()
        for key, diff in (("projection", raw - logits), ("activation", device - raw.sigmoid())):
            print("gate stage", key, "mean_abs", diff.abs().mean().item(), "max_abs", diff.abs().max().item())
        torch.save(
            dict(
                x=parts_x[:, -2:],
                latent=parts_x[:, 0],
                gate=gate,
                projected=raw,
                sigmoid=device,
                fp32=ref,
                bias=bias,
                positions=pos,
            ),
            f"gate_{index}_b{batch}.pt",
        )
    error = (device - sigmoid).abs()
    print(f"gate L{index} B{batch} mean_sigmoid_error={error.mean():.9g} max_sigmoid_error={error.max():.9g}")
    actual = device + bias
    margins = fp32.topk(11).values
    rows = (ids.sort().values != expected.sort().values).any(-1)
    rows[(margins[:, 9] - margins[:, 10]).argmin()] = True
    for row in rows.nonzero().flatten().tolist():
        gain = x[row].dot(ref[row]) / ref[row].dot(ref[row])
        residue = (x[row] - ref[row] * gain).norm() / ref[row].norm()
        cuts = fp32[row].topk(11).indices[9:].tolist()
        changed = set(expected[row].tolist()) ^ set(ids[row].tolist())
        print(
            f"router L{index} row={row} pos={pos[row]} gain={gain:.9f} residual={residue:.8g}",
            "expected",
            expected[row].tolist(),
            "selected",
            ids[row].tolist(),
            "device_topk",
            actual[row].topk(10).indices.tolist(),
        )
        for expert in cuts + sorted(changed.difference(cuts)):
            print(
                f"expert={expert} fp32={fp32[row, expert]:.9f} replay={replay[row, expert]:.9f}"
                f" device={actual[row, expert]:.9f} bias={bias[expert]:.9f}"
                f" replay_logit={logits[row, expert]:.9f} device_sigmoid={device[row, expert]:.9f}"
            )


def validate(batch, view, gold, pos, bias):
    good = True
    selected = unpack(view["selected"], batch)
    ids = selected.view(torch.int32)[:, :10].long()
    weights = selected.view(torch.float32)[:, 16:26]
    probs = unpack(view["scores"], batch).view(torch.float32)
    expected = gold["expert_ids"][pos]
    print("routes", ids[0].tolist(), ids[-1].tolist(), "fp32", expected[0].tolist(), expected[-1].tolist())
    print("weights", weights[0].tolist())
    same = ids.sort(-1).values == expected.sort(-1).values
    print("exact sets", same.all(-1).sum().item(), "/", batch)
    if MoE.correction:
        good &= bool(same.all())
    good &= torch.equal(ids.sort().values, (probs + bias).topk(10).indices.sort().values)
    if good:
        raw = probs.gather(-1, ids)
        good &= torch.allclose(weights, raw / raw.sum(-1, keepdim=True) * 3.16, rtol=0.0005, atol=0.0001)
    for name in ("shortcut", "ffn_input", "routed_output", "ffn_output", "output"):
        good &= bool(
            check(
                name,
                view[name],
                gold[name][pos],
                halves=MoE.correction and name == "shortcut",
                separate=bool(MoE.gate_fraction and name == "shortcut"),
            )
        )
    return good


def padded_check(model, b, args, pos, reference, settings, *, startup=False, idle=False):
    """Keep every active TP replica exact, including lanes after holes."""
    from ..runtime import Runtime

    rt = Runtime(model.mesh, sampler=False)
    positions = rt.zeros(1, 32)
    batch = args[-1]
    assert batch in (8, 16) and settings["reuse"]

    def outputs(view):
        return [
            ring.tile_rows_to_flat(ttnn.to_torch(t), batch * 3 * 3072).reshape(batch, -1).clone()
            for t in ttnn.get_device_tensors(view["output"])
        ]

    base = outputs(reference)
    expected = unpack(reference["selected"], batch).view(torch.int32).clone()
    op, view = bind_moe(model, b, 0, *args, positions=positions, **settings)
    other, _ = bind_moe(model, b, 1, *args, positions=positions, **settings)
    index = torch.arange(batch)
    for active in (
        index >= 0,
        index <= batch // 2,
        *((index < 11, index < 12, index >= 4) if startup else ()),
        *((index % 4 != 0, index < 13, index >= 3, index < 14) if idle else ()),
        index < batch - 1,
        index % 3 != 0,
        index == batch - 1,
        index < 0,
        index >= 0,
    ):
        mask = torch.full((1, 32), -1, dtype=torch.int32)
        mask[0, :batch][active] = pos[:batch][active].int()
        rt.put(positions, mask)
        us = traced_us(model.mesh, lambda: (op(), other()), group=2) / 2
        routes = unpack(view["selected"], batch).view(torch.int32)
        assert torch.equal(routes[active, :10], expected[active, :10])
        if idle:
            assert torch.equal(routes[active, 16:26], expected[active, 16:26])
        assert not routes[~active, :10].count_nonzero() and not routes[~active, 16:26].count_nonzero()
        for actual, ref in zip(outputs(view), base, strict=True):
            assert torch.equal(actual[active], ref[active])
            assert actual.isfinite().all()
        print("padded", active.int().tolist(), round(us, 3), "us", flush=True)


def schedules(p, a):
    """Keep the usual Cartesian product or pin the B16 shared-read comparison to release settings."""
    if not a.release_shared:
        return product(a.batch_networks, a.early_tp, a.route_input, [0], a.shared_depth)
    if not (
        MoE.dual
        and MoE.gate_fraction == 3
        and a.batches == [16]
        and a.profile
        and a.skip_inactive
        and not a.padded
        and a.shared_depth[0] == 1
    ):
        p.error("--release-shared needs --dual --gate-fraction 3 and --batches 16 --profile --skip-inactive")
    # Keep the ordinary all-zero schedule as a cross-check before
    # replaying the release control and deeper buffers. Vary only CB3.
    for key, value in {
        "pipeline": 1,
        "reuse": 96,
        "striped": 1,
        "fast_dual": 1,
        "dual_phases": 2,
        "stripe_unpack": 3,
        "cache_level": 6,
        "batch_networks": 0,
        "early_tp": 0,
        "route_input": 0,
    }.items():
        if getattr(a, key) not in (p.get_default(key), [value]):
            p.error(f"--release-shared sets {key}")
        setattr(a, key, [value])
    return [(0, 0, 0, 0, 1), *((14, 5, 2, 16, depth) for depth in a.shared_depth)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--layers", nargs="+", type=int, default=[5])
    p.add_argument("--batches", nargs="+", type=int, default=[2, 4, 8, 16])
    p.add_argument("--routing", nargs="+", type=int, choices=range(16), default=[MoE.batch_routing])
    p.add_argument("--skip-inactive", action="store_true")
    p.add_argument("--padded", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--depth", nargs="+", type=int, default=[4])
    p.add_argument("--pipeline", nargs="+", type=int, choices=[0, 1], default=[0])
    p.add_argument("--precise", action="store_true", default=MoE.precise)
    p.add_argument("--correction", action="store_true", default=MoE.correction)
    p.add_argument("--wide-fp32", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reuse", nargs="+", type=int, default=[0])
    p.add_argument(
        "--credits", nargs="+", default=[",".join(map(str, MoE.credits))], help="W1,W2 in-flight cache entries"
    )
    p.add_argument("--evict", nargs="+", type=int, choices=(0, 1), default=[int(MoE.evict)])
    p.add_argument("--early-tp", nargs="+", type=int, choices=range(8), default=[0])
    p.add_argument("--route-input", nargs="+", type=int, choices=(0, 1, 2, 3, 5, 6, 7), default=[0])
    p.add_argument("--cache-level", nargs="+", type=int, choices=range(7), default=[MoE.cache_level])
    p.add_argument("--striped", nargs="+", type=int, choices=(0, 1), default=[0])
    p.add_argument("--reader-mode", type=int, nargs="+", choices=range(8), default=[MoE.reader_mode])
    p.add_argument("--bank-mode", type=int, choices=range(10), nargs="+", default=[MoE.bank_mode])
    p.add_argument("--tagged-reads", nargs="+", type=int, choices=range(4), default=[MoE.tagged_reads])
    p.add_argument("--first-stripe", nargs="+", type=int, choices=range(10), default=[0])
    p.add_argument("--half-row", nargs="+", type=int, choices=(0, 1), default=[int(MoE.half_row)])
    p.add_argument("--tail-tiles", nargs="+", type=int, choices=(0, 1), default=[int(MoE.tail_tiles)])
    p.add_argument("--parallel-shortcut", type=int, nargs="+", choices=(0, 1), default=[int(MoE.parallel_shortcut)])
    p.add_argument("--row-activation", type=int, nargs="+", choices=(0, 1), default=[int(MoE.row_activation)])
    p.add_argument("--compare-native-w1", action="store_true")
    p.add_argument("--shared-depth", type=int, nargs="+", choices=(1, 2, 3), default=[1])
    p.add_argument(
        "--release-shared", action="store_true", help="Compare shared W2 buffer depths on B16 release routing"
    )
    p.add_argument("--stride", type=int, help="Select 16 equally-spaced reference rows")
    p.add_argument(
        "--capture-gate", action="store_true", help="Retain pre-sigmoid FP32 logits in striped gate validation"
    )
    p.add_argument("--diagnose-routing", action="store_true", help="Replay the gate on the captured shortcut")
    p.add_argument(
        "--batch-networks",
        type=int,
        nargs="+",
        choices=range(16),
        default=[0],
        help="On B16 read weights over NoC1 for down=1, up=2, gate=4 and shared=8",
    )
    p.add_argument("--plane-reads", nargs="+", type=int, choices=range(10), default=[MoE.plane_reads])
    p.add_argument("--publish-activation", type=int, nargs="+", choices=range(8), default=[MoE.publish_activation])
    p.add_argument("--steady-up", nargs="+", type=int, choices=(0, 1, 2), default=[MoE.steady_up])
    p.add_argument("--stripe-unpack", nargs="+", type=int, choices=range(4), default=[MoE.stripe_unpack])
    p.add_argument("--fast-dual", nargs="+", type=int, choices=(0, 1), default=[int(MoE.fast_dual)])
    p.add_argument("--dual-phases", nargs="+", type=int, choices=(2, 3, 4), default=[MoE.dual_phases])
    p.add_argument("--compare-input-passes", action="store_true", help="Exact input-group BFP8_B: four vs two phases")
    p.add_argument(
        "--idle-sweep", type=int, choices=range(4), help="Bracket both B16 idle-row trials at a fixed startup mask"
    )
    p.add_argument("--lane-sweep", action="store_true", help="Compare B16 per-bank reader network assignment")
    p.add_argument("--lead-sweep", action="store_true", help="Compare B16 first-tile weight reads")
    p.add_argument("--rank-sweep", action="store_true", help="Compare B16 serial and two-mover top-10")
    p.add_argument("--transfer-sweep", action="store_true", help="Compare B16 activation delivery and shared reads")
    p.add_argument("--startup-sweep", action="store_true", help="Overlap B16 top-k and cache setup")
    p.add_argument("--scale-sweep", action="store_true", help="Compare either exponent source on release B16")
    a = p.parse_args()
    plans = tuple(schedules(p, a))
    if a.startup_sweep and (not a.release_shared or a.shared_depth != [1, 3] or a.scale_sweep):
        p.error("--startup-sweep requires --release-shared --shared-depth 1 3 without --scale-sweep")
    if a.idle_sweep is not None and (
        not a.release_shared or a.shared_depth != [1, 3] or a.scale_sweep or a.startup_sweep or a.first_stripe != [0]
    ):
        p.error("--idle-sweep needs --release-shared --shared-depth 1 3 without other sweeps or first stripe")
    if sum((a.lead_sweep, a.rank_sweep, a.lane_sweep)) > 1:
        p.error("Choose one rank, lead or lane sweep")
    if (a.lane_sweep or a.lead_sweep or a.rank_sweep) and (a.transfer_sweep or a.routing != [0]):
        p.error("Lane, lead and rank sweeps fix the routing modes and exclude --transfer-sweep")
    if (a.lane_sweep or a.lead_sweep or a.rank_sweep or a.transfer_sweep) and (
        not a.release_shared
        or a.shared_depth != [1, 3]
        or a.scale_sweep
        or a.startup_sweep
        or a.idle_sweep is not None
        or a.first_stripe != [0]
        or a.publish_activation != [0]
    ):
        p.error("These sweeps require --release-shared --shared-depth 1 3 without other sweeps or overrides")
    if (
        a.lane_sweep or a.lead_sweep or a.rank_sweep or a.transfer_sweep or a.startup_sweep or a.idle_sweep is not None
    ) and (
        a.evict != [1]
        or a.tagged_reads != [0]
        or a.plane_reads != [0]
        or a.credits != ["3,3"]
        or a.bank_mode not in ([None], [1])
        or a.half_row != [0]
        or a.parallel_shortcut != [1]
    ):
        p.error("Startup and idle sweeps require parallel routing with ordinary three-credit next-use caching")
    if a.scale_sweep:
        if not a.release_shared or a.shared_depth != [1] or a.plane_reads != [0] or a.tagged_reads != [0]:
            p.error("--scale-sweep requires --release-shared with baseline plane reads, tags and shared depth")
        initial, release = plans
        plans = [(initial, 0, 0), *((release, mode, tags) for tags in (0, 3) for mode in range(3)), (release, 0, 0)]
    else:
        plans = [(plan, 0, None) for plan in plans]
    if a.startup_sweep:
        initial, release, deep = plans
        plans = [(*initial, 0), (*release, 0), *((*deep, mask) for mask in (0, 1, 2, 3, 0))]
    else:
        plans = [(*plan, 0) for plan in plans]
    if a.transfer_sweep:
        initial, release, deep = plans
        # Retain the ordinary exact control. Warm and repeat the full
        # startup setting at depth three, varying one path at a time.
        transfers = (0, 1, 2, 4, 8, 12, 5, 6, 9, 10, 13, 14, 0)
        plans = [(*initial, 0), (*release, 0), *((*deep[:-1], 3, move) for move in transfers)]
    else:
        plans = [(*plan, 0) for plan in plans]
    if a.rank_sweep or a.lead_sweep:
        initial, release, deep = plans
        ranks = ((0, 0, 0), (1, 0, 0), (0, 9, 0), (1, 9, 0), (0, 0, 0))
        if a.lead_sweep:
            ranks = ((0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 9, 0), (1, 9, 1), (1, 9, 2), (0, 0, 0))
        plans = [(*initial, None), (*release, None), *((*deep[:-2], 3, 0, rank) for rank in ranks)]
    else:
        plans = [(*plan, None) for plan in plans]
    if a.lane_sweep:
        initial, release, deep = plans
        plans = [(*initial, 0), (*release, 0), *((*deep[:-3], 3, 0, None, lane) for lane in (*range(9), 0))]
    else:
        plans = [(*plan, 0) for plan in plans]
    if a.compare_input_passes and (MoE.dual or not MoE.input_groups or MoE.half_row or a.dual_phases != [4]):
        p.error("Comparing BFP8_B phases requires single-stream full-row input groups")
    if a.dual_phases != [4] and not MoE.dual:
        p.error("Reducing phases requires split expert operands")
    if a.shared_depth[0] != 1 or (max(a.shared_depth) > 1 and a.batches != [16]):
        p.error("Compare --shared-depth 1 N at --batches 16")
    if any(a.batch_networks) and (
        a.batch_networks[0] or a.batches != [16] or not MoE.dual or a.striped != [1] or a.pipeline != [1]
    ):
        p.error("Compare --batch-networks 0 N with --dual --batches 16 --striped 1 --pipeline 1")
    if any(a.plane_reads) and not MoE.dual:
        p.error("Plane reads require split expert operands")
    if any(a.publish_activation) and (
        a.publish_activation[0]
        or not MoE.dual
        or a.fast_dual != [1]
        or a.dual_phases != [2]
        or a.stripe_unpack != [3]
        or a.pipeline != [1]
        or set(a.batches) - {8, 16}
    ):
        p.error(
            "Use --publish-activation 0 N with split two-phase --stripe-unpack 3 --fast-dual 1 --pipeline 1 and batches 8 or 16"
        )
    if any(a.fast_dual) and not MoE.dual:
        p.error("Source-only changes require split expert operands")
    if a.compare_native_w1:
        MoE.bfp8_w1 = True
    MoE.skip_inactive = a.skip_inactive
    MoE.precise, MoE.correction = a.precise, a.correction
    dtype = ttnn.float32 if a.wide_fp32 else ttnn.bfloat16
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        b = Boundary(mesh, wide_fp32=a.wide_fp32)
        positions = None
        if a.release_shared:
            from ..runtime import Runtime

            b.retain_decode = 3
            # All lanes active, using the release masking kernels.
            positions = Runtime(mesh, sampler=False).zeros(1, 32)
        for index in a.layers:
            print("layer", index)
            model = MoE(mesh, ckpt, index, a.cache)
            if a.release_shared:
                model.wide.scalar_mode = "both"
            if a.capture_gate:
                if not a.diagnose_routing or a.striped != [1]:
                    raise ValueError("--capture-gate requires --diagnose-routing --striped 1")
                model.gate_capture = b.scratch("raw_gate", 1)
            bias = ckpt(f"layers.{index}.router_biases")
            gold = torch.load(a.folder / f"layer_{index:02d}.pt", weights_only=True, mmap=True)
            pos = torch.tensor([0, 17, 235, 511, *range(119, 131)])
            if a.stride is not None:
                if not 0 < a.stride or a.stride * 15 >= len(gold["input"]):
                    raise ValueError("Stride needs sixteen valid source rows")
                pos = torch.arange(16) * a.stride
            old = b.alloc(9, gold["input"][pos], dtype=dtype)
            res = b.alloc(9, gold["post_attention"][pos], dtype=dtype)
            gate_rows = {}
            for batch in a.batches:
                print("binding", batch)
                args = (old, res, b.residuals[1], batch)
                baseline = {}
                for depth in a.depth:
                    for (
                        pipeline,
                        reuse,
                        striped,
                        tail,
                        activation,
                        parallel,
                        half,
                        first_stripe,
                        tagged,
                        mode,
                        readers,
                        evict,
                        level,
                        credits,
                        routing,
                        stripe_unpack,
                        fast_dual,
                        phases,
                        plane_reads,
                        (
                            (networks, early_tp, route_input, split, shared_depth),
                            share_scale,
                            trial_tags,
                            startup,
                            transfer,
                            rank,
                            lane,
                        ),
                        steady_up,
                        publish,
                        native_w1,
                    ) in product(
                        a.pipeline,
                        a.reuse,
                        a.striped,
                        a.tail_tiles,
                        a.row_activation,
                        a.parallel_shortcut,
                        a.half_row,
                        a.first_stripe,
                        a.tagged_reads,
                        a.bank_mode,
                        a.reader_mode,
                        a.evict,
                        a.cache_level,
                        a.credits,
                        a.routing,
                        a.stripe_unpack,
                        a.fast_dual,
                        ([4, 2] if a.compare_input_passes else a.dual_phases),
                        a.plane_reads,
                        plans,
                        a.steady_up,
                        a.publish_activation,
                        (False, True) if a.compare_native_w1 else (False,),
                    ):
                        if a.transfer_sweep:
                            model.batch_transfer = transfer
                            print("transfer", transfer, flush=True)
                        if a.rank_sweep or a.lead_sweep:
                            bisect, routing, lead = rank or (0, 0, 0)
                            if a.lead_sweep:
                                model.batch_lead = lead
                                print("lead", lead, flush=True)
                            model.batch_bisect = bool(bisect)
                            print("rank split", bisect, flush=True)
                        if a.lane_sweep:
                            model.batch_lanes = lane
                            print("lanes", lane, flush=True)
                        if a.startup_sweep or a.transfer_sweep or a.rank_sweep or a.lead_sweep or a.lane_sweep:
                            model.batch_startup = startup
                            print("startup", startup, flush=True)
                        model.batch_native_w1 = native_w1
                        print("native W1", native_w1, flush=True)
                        if any(a.route_input):
                            assert batch == 16 and a.route_input[0] == 0
                            print("route input", route_input, flush=True)
                        if any(a.early_tp):
                            assert batch == 16 and a.early_tp[0] == 0
                            print("early TP", early_tp, flush=True)
                        if a.release_shared:
                            print("networks, early TP, input, expansion", networks, early_tp, route_input, split)
                            model.split_expansion = split
                        model.early_tp = early_tp
                        model.route_input = route_input
                        model.batch_networks = networks
                        model.shared_depth = shared_depth
                        if max(a.shared_depth) > 1:
                            print("shared depth", shared_depth, flush=True)
                        if any(a.batch_networks):
                            print("B16 networks", networks, flush=True)
                        if a.scale_sweep:
                            tagged = trial_tags
                            print("rebuild exponent", share_scale, "tags", tagged, flush=True)
                        model.share_scale = share_scale
                        model.plane_reads = plane_reads
                        print("plane reads", plane_reads, flush=True)
                        model.publish_activation = publish
                        if any(a.publish_activation):
                            print("publish activation", publish, flush=True)
                        model.steady_up = steady_up
                        print("steady up", steady_up, flush=True)
                        if a.compare_input_passes:
                            model.input_phases = phases
                            print("input phases", phases, flush=True)
                        else:
                            model.dual_phases = phases
                            print("dual phases", phases, flush=True)
                        model.stripe_unpack = stripe_unpack
                        print("stripe unpack", stripe_unpack, flush=True)
                        model.fast_dual = bool(fast_dual)
                        print("fast_dual", fast_dual, flush=True)
                        MoE.batch_routing = routing
                        print("routing", routing, flush=True)
                        MoE.reader_mode = readers
                        MoE.evict = bool(evict)
                        print("evict", evict, flush=True)
                        MoE.cache_level = level
                        c1, c2 = map(int, credits.split(","))
                        MoE.credits = (c1, c2)
                        print("credits", credits, flush=True)
                        print("cache level", level, flush=True)
                        print("reader mode", readers, flush=True)
                        MoE.bank_mode = mode
                        print("bank mode", mode, flush=True)
                        MoE.tagged_reads = tagged
                        print("tagged_reads", tagged, flush=True)
                        model.first_stripe = first_stripe
                        print("first stripe", first_stripe, flush=True)
                        MoE.half_row = bool(half)
                        print("half_row", half, flush=True)
                        MoE.parallel_shortcut = bool(parallel)
                        print("parallel_shortcut", parallel, flush=True)
                        MoE.row_activation = bool(activation)
                        print("row_activation", activation, flush=True)
                        MoE.tail_tiles = bool(tail)
                        print("tail_tiles", tail, flush=True)
                        print("depth", depth, "pipeline", pipeline, "reuse", reuse, "striped", striped, flush=True)

                        def bind(m):
                            return bind_moe(
                                m,
                                b,
                                0,
                                *args,
                                depth=depth,
                                pipeline=pipeline,
                                profile=a.profile,
                                positions=positions,
                                reuse=reuse,
                                striped=striped,
                            )

                        if model.routed_precision or model.shared_tp:
                            from .check import check_projection

                            op, view = check_projection(model, bind, gold, pos[:batch], ckpt, index)
                        else:
                            op, view = bind(model)
                            op()
                        if model.shared_tp:
                            check_ffn_tp(b.sites[0][0], view["ffn_output"], batch, view["routed_output"])
                        if model.gate_accumulators != 1 or model.gate_fraction:
                            # Check all 512 raw gate scores bitwise on every rank
                            # and all overlapping rows of the requested buckets.
                            for rank, tensor in enumerate(ttnn.get_device_tensors(view["scores"])):
                                data = ring.tile_rows_to_flat(ttnn.to_torch(tensor), batch * 1024)
                                for row, bits in enumerate(data.view(torch.int32).reshape(batch, 512)):
                                    assert torch.equal(gate_rows.setdefault(row, bits.clone()), bits), (
                                        "gate scores",
                                        index,
                                        batch,
                                        rank,
                                        row,
                                    )
                        for rank, t in enumerate(ttnn.get_device_tensors(view["output"])):
                            actual = ttnn.to_torch(t).clone()
                            assert torch.equal(actual, baseline.setdefault(rank, actual))
                        selected = unpack(view["selected"], batch).view(torch.int32)
                        for key, value in (("ids", selected[:, :10]), ("weights", selected[:, 16:26])):
                            assert torch.equal(value, baseline.setdefault(key, value.clone())), key
                        if a.diagnose_routing:
                            diagnose_routing(index, view, gold, pos[:batch], ckpt(f"layers.{index}.gate.weight"), bias)
                        assert validate(batch, view, gold, pos[:batch], bias)
                        other, _ = bind_moe(
                            model,
                            b,
                            1,
                            *args,
                            depth=depth,
                            pipeline=pipeline,
                            reuse=reuse,
                            striped=striped,
                            positions=positions,
                        )
                        us = traced_us(mesh, lambda: (op(), other()), group=2) / 2
                        print(f"layer {index} B{batch} {us:.3f} us depth={depth} pipeline={pipeline}")
                        assert validate(batch, view, gold, pos[:batch], bias)
                        if a.padded:
                            assert not a.profile
                            padded_check(
                                model,
                                b,
                                args,
                                pos,
                                view,
                                dict(depth=depth, pipeline=pipeline, reuse=reuse, striped=striped),
                            )
                        if a.profile:
                            marks = (
                                unpack(view["selected"], batch)[0].view(torch.int32)[32 : 32 + 9 * 16].reshape(9, 16)
                            )
                            times = (marks - marks[8, 0]) / 1350
                            for label, line in zip(
                                [
                                    "shared_w",
                                    "gate_w",
                                    "latent_w",
                                    "expert_w",
                                    "shared",
                                    "gate",
                                    "latent",
                                    "expert",
                                    "route",
                                ],
                                times,
                            ):
                                print("events", label, " ".join(f"{t:.2f}" if abs(t) < 2000 else "-" for t in line))
                        if a.idle_sweep is not None and shared_depth == 3:
                            model.batch_startup = a.idle_sweep
                            for trial in (0, 1, 2, 0):
                                model.batch_idle = trial
                                print("idle", trial, "startup", model.batch_startup, flush=True)
                                padded_check(
                                    model,
                                    b,
                                    args,
                                    pos,
                                    view,
                                    dict(depth=depth, pipeline=pipeline, reuse=reuse, striped=striped),
                                    startup=True,
                                    idle=True,
                                )
                            model.batch_startup = 0
                        if (
                            a.startup_sweep or a.transfer_sweep or a.rank_sweep or a.lead_sweep or a.lane_sweep
                        ) and shared_depth == 3:
                            padded_check(
                                model,
                                b,
                                args,
                                pos,
                                view,
                                dict(depth=depth, pipeline=pipeline, reuse=reuse, striped=striped),
                                startup=True,
                            )
                            if a.transfer_sweep:
                                # Production uses the full idle-row bypass. Validate both
                                # activation-release counters even when no terms are sent.
                                original_idle = model.batch_idle
                                try:
                                    model.batch_idle = 2
                                    print("transfer bypass", transfer, flush=True)
                                    padded_check(
                                        model,
                                        b,
                                        args,
                                        pos,
                                        view,
                                        dict(depth=depth, pipeline=pipeline, reuse=reuse, striped=striped),
                                        startup=True,
                                        idle=True,
                                    )
                                finally:
                                    model.batch_idle = original_idle
            # Drop both replay closures before allocating the next layer's
            # goldens. They retain sharded inputs even after trace release.
            del op, other, args, view, old, res, model
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
